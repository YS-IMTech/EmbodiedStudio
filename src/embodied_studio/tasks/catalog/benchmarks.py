"""Install benchmark archives and select tasks without importing task code.

Local, HTTPS and Hugging Face collections use the same archive checks and registry.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
import zipfile

from embodied_studio.json_files import write_json
from embodied_studio.resources.distribution import MAX_DOWNLOAD_BYTES, download_archive, unpack_archive
from embodied_studio.tasks.catalog.robocha40 import archive_path
from embodied_studio.tasks.core import safe_path

REGISTRY = "registry.json"
FORMAT = "embodied-studio.benchmark-installation"
# index.json at a collection root: tasks/<ID>/{input,runtime,full} archive records and robot resource groups.
COLLECTION_FORMAT = "embodied-studio.benchmark-collection"
PROFILES = ("runtime", "full")


def benchmark_root(root=None):
    """Resolve a caller-selected or environment-selected installation root."""
    return Path(root or os.environ.get("EMBODIED_STUDIO_BENCHMARKS", "datasets/robocha-40")).expanduser().absolute()


def _metadata(path):
    from embodied_studio.tasks.packages.task_bundle import MAX_METADATA_BYTES

    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Invalid benchmark metadata: " + str(path))
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Benchmark metadata must be an object")
    return value


def _names(selection):
    """Upper-case task IDs from a string or a list of comma-separated parts."""
    raw = [selection] if isinstance(selection, str) else list(selection)
    return [name.strip().upper() for part in raw for name in part.split(",") if name.strip()]


def _identities(selection, available):
    available = set(available)
    names = _names(selection)
    if names == ["ALL"]:
        return sorted(available)
    if not names or "ALL" in names or len(names) != len(set(names)):
        raise ValueError("Select all or a nonempty list of distinct task IDs")
    unknown = set(names) - available
    if unknown:
        raise ValueError("Unknown or uninstalled task IDs: " + ", ".join(sorted(unknown)))
    return names


def _identity(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z][A-Z0-9_-]{0,63}", value):
        raise ValueError("Invalid benchmark task ID")
    return value


@contextmanager
def _lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield stream


def _registry(root):
    path = root / REGISTRY
    data = _metadata(path) if path.exists() else {"format": FORMAT, "tasks": {}}
    if data.get("format") != FORMAT or not isinstance(data.get("tasks"), dict):
        raise ValueError("Invalid benchmark installation registry")
    for identity, profiles in data["tasks"].items():
        _identity(identity)
        if not isinstance(profiles, dict) or set(profiles) - set(PROFILES):
            raise ValueError("Invalid registered benchmark profile")
        for profile, entry in profiles.items():
            if (
                not isinstance(entry, dict)
                or entry.get("id") != identity
                or entry.get("profile") != profile
                or not isinstance(entry.get("archive"), str)
                or not isinstance(entry.get("collection"), str)
                or not isinstance(entry.get("shared_assets"), list)
                or type(entry.get("bytes")) is not int
            ):
                raise ValueError("Invalid benchmark registry entry")
            path = safe_path(root, entry["archive"])
            if path.is_symlink():
                raise ValueError("Registered benchmark archives must not be symlinks")
    return data


def list_benchmarks(root=None):
    """Return installed profiles, including resolved archive and task metadata."""
    root = benchmark_root(root)
    data = _registry(root)
    return [
        {**entry, "archive": str(safe_path(root, entry["archive"])), "root": str(root)}
        for identity in sorted(data["tasks"])
        for profile, entry in sorted(data["tasks"][identity].items())
    ]


def check_profile(profile):
    """An installable benchmark profile: runtime or full."""
    if profile not in PROFILES:
        raise ValueError("Profile must be runtime or full")


def select_benchmarks(tasks="all", *, root=None, profile="runtime"):
    check_profile(profile)
    entries = {entry["id"]: entry for entry in list_benchmarks(root) if entry["profile"] == profile}
    if not entries:
        raise ValueError(f"No {profile} benchmarks are installed; run benchmark download first")
    if _names(tasks) == ["ALL"]:
        from embodied_studio.tasks.catalog.robocha40 import TASK_IDS

        missing = set(TASK_IDS) - set(entries)
        if missing:
            raise ValueError(
                "RoboCha-40 all requires all 40 Runtime tasks; missing "
                + ", ".join(sorted(missing))
                + ". Download materials or select explicit installed IDs."
            )
    return [entries[name] for name in _identities(tasks, entries)]


def inspect_archive(path, *, profile="runtime"):
    """Verify the requested profile with the same payload checks as evaluation."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Benchmark archive must be a regular file")
    check_profile(profile)
    with tempfile.TemporaryDirectory(prefix=".benchmark-check-") as temporary:
        return unpack_archive(path, Path(temporary), expected_profile=profile)


def install_benchmarks(source=None, *, root=None, tasks="all", profile="runtime", revision=None):
    """Copy/download selected profiles, verify, and atomically register them.

    ``source`` accepts a local RoboCha-40 directory, an HTTPS collection, or an
    explicit ``hf://owner/dataset`` repository, all with one layout:
    ``index.json``, ``input/<ID>.zip``, ``runtime/<ID>.zip``, ``full/<ID>.zip`` and
    ``shared-assets/`` (the robot files every package references, stored once).
    Existing differing registrations are never overwritten. Reinstalling the
    same task version is idempotent. Full archives are fetched only on request.
    """
    check_profile(profile)
    official = source is None or source == ""
    if official:
        from embodied_studio.tasks.catalog.robocha40 import release_source

        release = release_source()
        source = release["source"]
        revision = revision or release.get("revision")
    root = benchmark_root(root)
    if root.is_symlink():
        raise ValueError("Benchmark root must not be a symlink")
    parsed = urlparse(str(source))
    hf = parsed.scheme == "hf"
    https = parsed.scheme == "https"
    if parsed.scheme and not (hf or https):
        raise ValueError("Use a local collection directory, HTTPS collection or hf://owner/dataset")
    dataset = (
        https
        and parsed.netloc == "huggingface.co"
        and re.fullmatch(r"/datasets/[\w-][\w.-]*/[\w-][\w.-]*/?", parsed.path) is not None
    )
    if https and (
        not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or (revision is not None and not dataset)
    ):
        raise ValueError("Use an HTTPS collection URL without credentials, query, fragment or revision")
    if dataset:
        # A Hugging Face dataset URL reads the collection at the configured revision.
        source = str(source).rstrip("/") + "/resolve/" + (revision or "main")
    if hf:
        repo = (parsed.netloc + parsed.path).strip("/")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo) or parsed.query or parsed.fragment:
            raise ValueError("Use hf://owner/dataset with an optional separate revision")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as error:
            raise ValueError("Install the optional 'huggingface_hub' package for HF downloads") from error
    elif not https:
        source = Path(source).expanduser().resolve(strict=True)
        if not source.is_dir() or root.resolve().is_relative_to(source):
            raise ValueError("Install into a separate directory outside the source collection")
    root.mkdir(parents=True, exist_ok=True)
    with _lock(root / ".install.lock"), tempfile.TemporaryDirectory(prefix=".download-", dir=root) as temporary:
        from embodied_studio.tasks.packages.task_bundle import MAX_METADATA_BYTES

        def get(relative, *, max_bytes=MAX_METADATA_BYTES):
            destination = safe_path(Path(temporary), relative)
            if hf:
                return Path(
                    hf_hub_download(
                        repo_id=repo, filename=relative, repo_type="dataset", revision=revision, local_dir=temporary
                    )
                )
            if https:
                destination.parent.mkdir(parents=True, exist_ok=True)
                download_archive(str(source).rstrip("/") + "/" + quote(relative), destination, max_bytes)
                return destination
            return safe_path(source, relative)

        try:
            index = _metadata(get("index.json"))
        except HTTPError as error:
            if error.code != 404:
                raise
            raise ValueError(
                "Collection index.json is unavailable. Choose a complete local collection "
                "or a source with published task packages."
            ) from error
        if (
            index.get("format") != COLLECTION_FORMAT
            or not isinstance(index.get("name"), str)
            or not isinstance(index.get("tasks"), dict)
        ):
            raise ValueError("Source must contain a benchmark collection index (" + COLLECTION_FORMAT + ")")
        for identity in index["tasks"]:
            _identity(identity)
        if official:
            from embodied_studio.tasks.catalog.robocha40 import TASK_IDS

            if set(index["tasks"]) != set(TASK_IDS):
                raise ValueError("The official RoboCha-40 index must contain all 40 task IDs")
        selected = _identities(tasks, index["tasks"])
        registry = _registry(root)
        installed = []
        if (root / "assets").is_symlink():
            raise ValueError("Shared asset root must not be a symlink")
        (root / "assets").mkdir(exist_ok=True)
        from embodied_studio.tasks.packages.package_input import external_assets_root
        from embodied_studio.tasks.packages.robot_resources import PREFIXES, install_robot_resources

        for identity in selected:
            item = index["tasks"][identity]
            record = item.get(profile) if isinstance(item, dict) else None
            if not isinstance(record, dict):
                raise ValueError(f"The collection has no {profile} archive for {identity}")
            name, size = record.get("file"), record.get("bytes")
            if (
                name != archive_path(profile, identity)
                or type(size) is not int
                or size <= 0
                or size > MAX_DOWNLOAD_BYTES
            ):
                raise ValueError("Invalid archive metadata: " + identity)
            previous = registry["tasks"].get(identity, {}).get(profile)
            destination = safe_path(root, f"{identity}/{profile}/{identity}.zip")
            if destination.exists():
                if destination.is_symlink() or destination.stat().st_size != size:
                    raise FileExistsError("Existing archive differs; it was not overwritten: " + str(destination))
                archive = destination
            else:
                incoming = get(name, max_bytes=size)
                if incoming.is_symlink() or not incoming.is_file() or incoming.stat().st_size != size:
                    raise ValueError("Archive size differs: " + identity)
                archive = Path(temporary) / (identity + "-" + profile + ".zip")
                shutil.copyfile(incoming, archive)
            task = inspect_archive(archive, profile=profile)
            if task["id"] != identity:
                raise ValueError("Archive task identity differs: " + identity)
            if previous is not None and (previous["bytes"] != size or previous["version"] != task["version"]):
                raise FileExistsError("Different task version already installed; choose another root: " + identity)
            with zipfile.ZipFile(archive) as packaged:
                if any(member.startswith(("assets/", "resources/")) for member in packaged.namelist()):
                    raise ValueError(
                        "Collection archives carry no shared assets; shared-assets/ supplies them: " + identity
                    )
            resource_groups = install_robot_resources(
                task, index, lambda path: get(path, max_bytes=MAX_DOWNLOAD_BYTES), root / "assets"
            )
            prefixes = tuple(PREFIXES[group] for group in resource_groups)
            uncovered = sorted(asset for asset in task["shared_assets"] if not asset.startswith(prefixes))
            if uncovered:
                raise ValueError(
                    "Declared shared assets are outside the collection's robot groups: " + ", ".join(uncovered[:3])
                )
            external_assets_root(task, root / "assets")
            if archive != destination:
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.link(archive, destination)
            entry = {
                "id": identity,
                "profile": profile,
                "collection": index["name"],
                "archive": destination.relative_to(root).as_posix(),
                "bytes": size,
                "shared_assets": sorted(task["shared_assets"]),
                "resource_groups": resource_groups,
                **{key: task[key] for key in ("version", "task_name", "environment", "seed")},
            }
            registry["tasks"].setdefault(identity, {})[profile] = entry
            write_json(root / REGISTRY, registry, durable=True, private=True)
            installed.append({**entry, "archive": str(destination), "root": str(root)})
        return {
            "status": "installed",
            "root": str(root),
            "profile": profile,
            "tasks": installed,
            "count": len(installed),
            "assets_root": str(root / "assets"),
            "code_executed": False,
        }

"""Fixed-task transport and its cache. Downloading never executes task code."""

import fcntl
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen
import zipfile

from embodied_studio.tasks.core import inspect_task, safe_path, shared_resources, validate_manifest

# The largest task archive a fetch, a benchmark install or a Studio Runtime upload accepts.
MAX_DOWNLOAD_BYTES = 8 * 1024**3


def bundles_assets(directory):
    """True when a payload carries shared assets; otherwise an assets root supplies them."""
    assets = Path(directory) / "assets"
    return assets.is_dir() and any(path.is_file() for path in assets.rglob("*"))


def verify_payload(directory):
    if any(p.is_symlink() for p in directory.rglob("*")):
        raise ValueError("Distribution payload must not contain symlinks")
    manifest = inspect_task(directory / "task")
    expected = {"task/task.json", *("task/" + p for p in manifest["files"])}
    # A payload either bundles every declared shared asset or none of them; collection
    # packages bundle none and take them from the collection's shared assets.
    if bundles_assets(directory):
        for name in manifest["shared_assets"]:
            path = safe_path(directory / "assets", name)
            if not path.is_file() or path.is_symlink():
                raise ValueError("Missing shared asset: " + name)
            expected.add("assets/" + name)
    if {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()} != expected:
        raise ValueError("Distribution contains missing or undeclared files")
    return manifest


def pack_task(package, output, *, assets_root=None):
    """Bundle an already saved version and exactly its declared shared resources."""
    package, output = Path(package).resolve(), Path(output).absolute()
    manifest = inspect_task(package)
    files = {"task/" + n: safe_path(package, n) for n in ["task.json", *manifest["files"]]}
    files.update({"assets/" + name: path for name, path in shared_resources(manifest, assets_root).items()})
    if output.is_relative_to(package):
        raise ValueError("Archive must be outside the fixed task")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                item.compress_type = zipfile.ZIP_DEFLATED
                item.external_attr = (stat.S_IFREG | 0o644) << 16
                with archive.open(item, "w", force_zip64=True) as dest, path.open("rb") as source:
                    shutil.copyfileobj(source, dest, 1024 * 1024)
        # Re-read the actual archive: it must unpack to exactly the declared payload.
        with tempfile.TemporaryDirectory(dir=output.parent) as check:
            unpack_archive(temporary, Path(check))
        os.link(temporary, output)  # Exclusive publication; never replace a release.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"archive": str(output), "bytes": output.stat().st_size, "registered": False}


def _task_archive(source, expected_profile=None):
    from embodied_studio.tasks.packages.task_bundle import MAX_METADATA_BYTES, archive_entries

    items = archive_entries(source)
    entries = {item.filename: item for item in items}
    profile = "full" if "bundle.json" in entries else "runtime"
    if expected_profile is not None and profile != expected_profile:
        raise ValueError(f"Expected a {expected_profile.title()} package, found {profile.title()}")
    task_entry = entries.get("task/task.json")
    if task_entry is None or task_entry.file_size > MAX_METADATA_BYTES:
        raise ValueError("Task archive requires a bounded task/task.json manifest")
    if profile == "runtime" and any(not name.startswith(("task/", "assets/")) for name in entries):
        raise ValueError("Archive entry is outside the Runtime format")
    return items, profile


def _payload_name(name, profile):
    """The payload path of an archive entry; None for the editable files of a Full package."""
    if profile == "full":
        if name.startswith("resources/"):
            return "assets/" + name[len("resources/") :]
        return name if name.startswith("task/") else None
    return name


def unpack_archive(archive, directory, *, expected_profile=None):
    """Verify either transport format, extracting only its execution payload."""
    (directory / "assets").mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        items, profile = _task_archive(source, expected_profile)
        if profile == "full":
            from embodied_studio.tasks.packages.task_bundle import inspect_bundle

            inspect_bundle(archive)  # Includes all archived sources, without importing code.
        for item in items:
            name = _payload_name(item.filename, profile)
            if name is None:
                continue
            target = safe_path(directory, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(item) as stream, target.open("xb") as dest:
                shutil.copyfileobj(stream, dest, 1024 * 1024)
    return verify_payload(directory)


def download_archive(source, archive, byte_limit):
    parsed = urlparse(str(source))
    if parsed.scheme:
        if parsed.scheme != "https" or parsed.username or parsed.password:
            raise ValueError("Use an HTTPS URL without embedded credentials or a local path")
        incoming = urlopen(str(source), timeout=60)
        if urlparse(incoming.geturl()).scheme != "https":
            incoming.close()
            raise ValueError("Task download redirected outside HTTPS")
    else:
        incoming = Path(source).open("rb")
    size = 0
    with incoming, archive.open("xb") as destination:
        while chunk := incoming.read(1024 * 1024):
            size += len(chunk)
            if size > byte_limit:
                raise ValueError("Task archive exceeds the declared download limit")
            destination.write(chunk)


def _same_bytes(member, path):
    """True when an open archive member holds exactly the bytes of ``path``."""
    with member, path.open("rb") as cached:
        while chunk := member.read(1024 * 1024):
            if cached.read(len(chunk)) != chunk:
                return False
        return not cached.read(1)


def _same_payload(archived, profile, directory):
    """True when an archive's payload has the file set of ``directory`` and every file is byte-equal."""
    entries = {}
    for item in archived.infolist():
        name = _payload_name(item.filename, profile)
        if name is not None:
            entries[name] = item
    if entries.keys() != {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}:
        return False
    return all(
        item.file_size == (directory / name).stat().st_size and _same_bytes(archived.open(item), directory / name)
        for name, item in entries.items()
    )


def fetch_task(source, cache, *, collection="local"):
    """Read a local or HTTPS archive, then atomically cache its payload by collection, version, id and profile.

    Use only trusted publishers: task packages contain executable Python. No automatic registration.
    """
    if not isinstance(collection, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", collection):
        raise ValueError("Invalid collection name")
    cache = Path(cache).absolute()
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=cache) as scratch:
        archive = Path(scratch) / "task.zip"
        if urlparse(str(source)).scheme:
            download_archive(source, archive, MAX_DOWNLOAD_BYTES)
            source = archive
        elif Path(source).stat().st_size > MAX_DOWNLOAD_BYTES:
            raise ValueError("Task archive exceeds the declared download limit")
        source = Path(source)
        with zipfile.ZipFile(source) as archived:
            _, profile = _task_archive(archived)
            declared = json.loads(archived.read("task/task.json"))
        validate_manifest(declared)
        task_id, version = declared["id"], declared["version"]
        final = cache / collection / version / task_id / profile
        cached_archive = final.parent / (profile + ".zip")
        different = (
            f"A different {profile} archive of {task_id}@{version} is already cached in {collection}; "
            "choose another cache"
        )
        final.parent.mkdir(parents=True, exist_ok=True)
        with (final.parent / (profile + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if final.exists():
                if final.is_symlink() or not cached_archive.is_file():
                    raise ValueError(different)
                manifest = verify_payload(final)
                with zipfile.ZipFile(source) as archived:
                    if not _same_payload(archived, profile, final):
                        raise ValueError(different)
                    if profile == "full":
                        from embodied_studio.tasks.packages.task_bundle import full_project

                        full_project(json.loads(archived.read("bundle.json")))
            else:
                if source != archive:
                    download_archive(source, archive, MAX_DOWNLOAD_BYTES)
                payload = Path(scratch) / "payload"
                payload.mkdir()
                manifest = unpack_archive(archive, payload, expected_profile=profile)
                if (manifest["id"], manifest["version"]) != (task_id, version):
                    raise ValueError("Task archive changed while it was fetched")
                if cached_archive.exists():
                    # Left by an interrupted fetch: it must be this archive.
                    if not filecmp.cmp(archive, cached_archive, shallow=False):
                        raise ValueError(different)
                else:
                    os.link(archive, cached_archive)
                payload.rename(final)
    external = bool(manifest["shared_assets"]) and not bundles_assets(final)
    return {
        "package": str(final / "task"),
        # None: the archive bundles no shared assets; the caller selects the assets root.
        "assets_root": None if external else str(final / "assets"),
        "archive": str(cached_archive),
        "collection": collection,
        "id": task_id,
        "version": version,
        "profile": profile,
        "registered": False,
    }

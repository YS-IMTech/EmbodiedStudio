"""Fetch or verify a pinned resource group without downloading unrelated assets."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import time
import urllib.request

MANIFEST = Path(__file__).resolve().parents[2] / "configs/resources.json"
COLLECTION = MANIFEST.with_name("robocha-40.json")


def destination_path(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    if name.is_absolute() or not name.parts or ".." in name.parts or "\\" in relative:
        raise ValueError(f"Invalid resource path: {relative}")
    target = root.joinpath(*name.parts)
    if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
        raise ValueError(f"Resource path leaves the selected destination: {relative}")
    return target


def matches(path: Path, entry: dict) -> bool:
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    if "sha256" not in entry:
        return True
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == entry["sha256"]


def acquire(root: Path, entry: dict, verify_only: bool = False) -> dict:
    target = destination_path(root, entry["path"])
    if matches(target, entry):
        return {"path": entry["path"], "status": "verified", "bytes": entry["bytes"]}
    if target.exists():
        raise ValueError(f"Existing file differs; preserve it and choose a clean destination: {target}")
    if verify_only:
        raise ValueError(f"Missing resource: {target}")
    if not entry["url"].startswith("https://"):
        raise ValueError("Resource URLs must use HTTPS")
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(3):
        partial = None
        try:
            request = urllib.request.Request(entry["url"], headers={"User-Agent": "EmbodiedStudio-resource-fetch/1"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Resource redirected outside HTTPS")
                with tempfile.NamedTemporaryFile(prefix=".download-", dir=target.parent, delete=False) as stream:
                    partial = Path(stream.name)
                    count = 0
                    while chunk := response.read(1024 * 1024):
                        count += len(chunk)
                        if count > entry["bytes"]:
                            raise ValueError(f"Resource exceeds its pinned size: {entry['path']}")
                        stream.write(chunk)
            if not matches(partial, entry):
                raise ValueError(
                    f"Downloaded resource does not match its configs/resources.json entry: {entry['path']}"
                )
            # Do not replace a file created by another process during download.
            target.hardlink_to(partial)
            partial.unlink()
            return {"path": entry["path"], "status": "downloaded_verified", "bytes": entry["bytes"]}
        except (OSError, ValueError) as exc:
            last_error = exc
            if partial is not None:
                partial.unlink(missing_ok=True)
            if target.exists():
                if matches(target, entry):
                    return {"path": entry["path"], "status": "verified", "bytes": entry["bytes"]}
                raise ValueError(f"Destination appeared during download: {target}") from exc
            if attempt < 2:
                time.sleep(attempt + 1)
    raise RuntimeError(f"Could not fetch {entry['path']}: {last_error}") from last_error


def fetch(group: str, destination: Path, *, verify_only=False, workers=4) -> dict:
    manifest = json.loads(MANIFEST.read_text())
    selected = manifest["groups"][group]
    revision, files = selected.get("revision"), selected["files"]
    if revision is None:
        # A group without its own revision holds RoboCha-40 shared assets, read at the collection's revision.
        release = json.loads(COLLECTION.read_text())
        revision = release["revision"]
        base = f"{release['source'].rstrip('/')}/resolve/{revision}/shared-assets/"
        files = [{**entry, "url": base + entry["path"]} for entry in files]
    destination = Path(destination).absolute()
    if destination.is_symlink():
        raise ValueError("Choose a real resource destination, not a symlink")
    # Validate the whole selection before writing any files.
    for entry in files:
        destination_path(destination, entry["path"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda item: acquire(destination, item, verify_only), files))
    return {
        "status": "verified",
        "group": group,
        "destination": str(destination),
        "revision": revision,
        "bytes": sum(x["bytes"] for x in records),
        "files": records,
        "qualification": "Resource identity only; runtime execution is checked separately.",
    }


def main():
    manifest = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(manifest["groups"]), required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9), metavar="1..8")
    args = parser.parse_args()
    print(json.dumps(fetch(args.group, args.destination, verify_only=args.verify_only, workers=args.workers), indent=2))


if __name__ == "__main__":
    main()

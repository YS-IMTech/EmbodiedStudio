"""Read review evidence by identity: content hashes, exact JSON pointers and relocated originals."""

from __future__ import annotations

import json
from pathlib import Path

from embodied_studio.authoring.review.quality_policy import DOMAINS
from embodied_studio.tasks.core import content_hash, file_hash, safe_path

TEXT_SUFFIXES = {".py", ".json", ".jsonl", ".yaml", ".yml", ".txt", ".md", ".log", ".usda"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def encode(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def json_pointer(value, pointer):
    for part in pointer[1:].split("/") if pointer else []:
        part = part.replace("~1", "/").replace("~0", "~")
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def pointer_part(value):
    return str(value).replace("~", "~0").replace("/", "~1")


def reference_aliases(files, read):
    """Resolve relocated originals by indexed hash, never by a filesystem search."""
    by_hash = {}
    for name, digest in files.items():
        by_hash.setdefault(digest, []).append(name)
    candidates = {}

    def add(name, digest):
        if isinstance(name, str) and isinstance(digest, str) and digest in by_hash:
            candidates.setdefault(name, set()).update(by_hash[digest])

    def visit(value):
        if isinstance(value, dict):
            directory, artifacts = value.get("directory"), value.get("artifacts")
            if (
                isinstance(directory, str)
                and isinstance(artifacts, dict)
                and not Path(directory).is_absolute()
                and ".." not in Path(directory).parts
            ):
                # Native/build receipts name original files under their output
                # directory. The review relocates the same bytes into evidence.
                # Resolve that documented path only when its hash exists in the
                # immutable catalog; do not search the live workspace.
                for name, digest in artifacts.items():
                    if isinstance(name, str) and not Path(name).is_absolute() and ".." not in Path(name).parts:
                        add(directory.rstrip("/") + "/output/" + name, digest)
            for key in ("file", "path", "project_relative_file", "source"):
                add(value.get(key), value.get("sha256"))
            for key, item in value.items():
                if "/" in key or Path(key).suffix:
                    add(key, item)
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    for name in files:
        if Path(name).suffix == ".json" and any(term in name for term in ("evidence", "provenance", "index")):
            data = read(name)
            if len(data) <= 512 * 1024:
                try:
                    value = json.loads(data)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    # Indexed source files may retain failed/partial outputs.
                    # Keep their original bytes in the catalog, without aliases.
                    continue
                visit(value)
    # Identical aliases are interchangeable content, but retain deterministic
    # canonical paths and never claim hash equivalence proves the semantics.
    # Stable asset symbols resolve only to captured, hash-bound originals.
    for name, digest in files.items():
        if "Robots/" in name:
            relative = name.split("Robots/", 1)[1]
            add("${ROBOTS_PATH}/" + relative, digest)
    return {
        name: sorted(matches, key=lambda n: (n.startswith("additional/"), len(n), n))[0]
        for name, matches in candidates.items()
        if len({files[n] for n in matches}) == 1
    }


def evidence_reader(directory, review, additional_evidence=()):
    """External bytes need declared identity and provenance, never current-code fallback.

    A binding is an exact JSON pointer in this immutable review containing the
    external file's hash. Unbound supporting material is allowed, but visibly
    labelled as such; it cannot claim qualification or an executed test.
    """
    directory = Path(directory)

    def read(name):
        return safe_path(directory, name).read_bytes()

    files, extras = dict(review["files"]), {}
    for item in additional_evidence:
        name = item["source_id"]
        if not name.startswith("additional/") or name in files:
            raise ValueError("Additional evidence needs a unique additional/ source_id")
        path = Path(item["path"]).resolve(strict=True)
        if not path.is_file() or file_hash(path) != item["sha256"]:
            raise ValueError("Additional evidence identity changed")
        if not item.get("provenance"):
            raise ValueError("Additional evidence must describe its original provenance")
        if not set(item.get("domains", ())) <= set(DOMAINS) or not item.get("domains"):
            raise ValueError("Additional evidence needs explicit review domains")
        binding = item.get("binding")
        if binding:
            bound = binding["file"]
            if bound not in review["files"]:
                raise ValueError("Additional evidence binding is outside the immutable review")
            data = read(bound)
            if content_hash(data) != review["files"][bound]:
                raise ValueError("Additional evidence binding changed")
            if json_pointer(json.loads(data), binding["json_pointer"]) != item["sha256"]:
                raise ValueError("Additional evidence does not match its exact review binding")
        extras[name] = {**item, "path": str(path)}
        files[name] = item["sha256"]

    def checked(name):
        data = Path(extras[name]["path"]).read_bytes() if name in extras else read(name)
        if content_hash(data) != files[name]:
            raise ValueError("Task critic source changed during snapshot")
        return data

    return files, extras, checked

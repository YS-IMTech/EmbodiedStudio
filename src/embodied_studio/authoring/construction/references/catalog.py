"""Read an explicitly located construction library catalog without choosing or executing tools.

The index is pinned when opened. Matching produces candidates, and the caller
selects entry IDs; a matching name or a resolved dependency is not native support.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path, PurePosixPath

_MAX_BYTES = 4 * 1024 * 1024
_IDENTITY_FIELDS = ("id", "version", "kind", "matches", "requires")


class CatalogError(ValueError):
    """The requested reference bytes or declared dependencies are invalid."""


def _text(value, context):
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{context} must be nonempty text")
    return value


def _relative(value):
    _text(value, "Entry path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in ("", ".", "..") for part in value.split("/"))
        or any(character in value for character in ("\\", "\x00", ":"))
    ):
        raise CatalogError("Entry path must be canonical and relative")
    return value


def _object(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise CatalogError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise CatalogError(f"Invalid JSON constant: {value}")

    try:
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise CatalogError(f"Invalid reference JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise CatalogError("Reference JSON must be an object")
    return value


def _matches(value):
    if not isinstance(value, dict):
        raise CatalogError("Reference matches must be an object")
    for key, item in value.items():
        _text(key, "Match field")
        _text(item, "Match value")


class ReferenceCatalog:
    """Read the library index and its entries; no fixed physical-type dispatch."""

    def __init__(self, directory: Path):
        try:
            self._directory = Path(directory).resolve(strict=True)
        except OSError as exc:
            raise CatalogError(f"Cannot open catalog: {exc}") from exc
        index = _object(self._read_file("index.json"))
        if index.get("document_type") != "construction-library-index":
            raise CatalogError("Unsupported construction index format")
        self._version = _text(index.get("version"), "Catalog version")
        if not isinstance(index.get("entries"), list):
            raise CatalogError("Catalog entries must be a list")
        self._metadata = {}
        for item in index["entries"]:
            if not isinstance(item, dict):
                raise CatalogError("Index entry must be an object")
            for field in ("id", "version", "kind"):
                _text(item.get(field), f"Entry {field}")
            _relative(item.get("path"))
            _matches(item.get("matches"))
            if not isinstance(item.get("requires"), list):
                raise CatalogError("Entry dependencies must be a list")
            for dependency in item["requires"]:
                _text(dependency, "Dependency ID")
            if item["id"] in self._metadata:
                raise CatalogError(f"Duplicate entry ID: {item['id']}")
            self._metadata[item["id"]] = copy.deepcopy(item)

    def _read_file(self, relative: str) -> bytes:
        try:
            path = (self._directory / _relative(relative)).resolve(strict=True)
            if not path.is_relative_to(self._directory):
                raise CatalogError("Reference path leaves the catalog")
            if not path.is_file():
                raise CatalogError("Reference must be a regular file")
            with path.open("rb") as stream:
                raw = stream.read(_MAX_BYTES + 1)
        except (OSError, RuntimeError) as exc:
            raise CatalogError(f"Cannot read reference {relative}: {exc}") from exc
        if len(raw) > _MAX_BYTES:
            raise CatalogError("Reference exceeds the catalog size limit")
        return raw

    def _load(self, entry_id: str) -> dict:
        if entry_id not in self._metadata:
            raise CatalogError(f"Missing entry or dependency: {entry_id}")
        metadata = self._metadata[entry_id]
        entry = _object(self._read_file(metadata["path"]))
        if entry.get("document_type") != "construction-library-entry":
            raise CatalogError(f"Unsupported entry format: {entry_id}")
        for field in _IDENTITY_FIELDS:
            if entry.get(field) != metadata[field]:
                raise CatalogError(f"Index/entry mismatch for {entry_id}: {field}")
        sources = entry.get("source_files", {})
        if not isinstance(sources, dict) or any(not isinstance(item, dict) for item in sources.values()):
            raise CatalogError(f"Entry source files must be path objects: {entry_id}")
        files = {}
        for item in sources.values():
            try:
                files[item.get("path")] = self._read_file(item.get("path")).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise CatalogError(f"Source file is not UTF-8 text: {entry_id}") from exc
        return {"content": entry, "files": files}

    def _identity(self) -> dict:
        return {
            "catalog_version": self._version,
            "native_construction_performed": False,
            "qualification": "reference_only",
        }

    def find(self, *, kind: str | None = None, matches: dict | None = None) -> dict:
        """Return all exact metadata matches, including zero or many candidates.

        This reads the pinned index only. Read selected IDs to verify entry
        contents and dependencies. Semantic interpretation belongs to the agent.
        """
        if kind is not None:
            _text(kind, "Kind")
        query = {} if matches is None else copy.deepcopy(matches)
        _matches(query)
        candidates = [
            copy.deepcopy(item)
            for _, item in sorted(self._metadata.items())
            if (kind is None or item["kind"] == kind)
            and all(item["matches"].get(key) == value for key, value in query.items())
        ]
        result = {
            **self._identity(),
            "query": {"kind": kind, "matches": query},
            "candidates": candidates,
            "entry_content_checked": False,
        }
        if not candidates:
            vocabulary = {}
            for item in self._metadata.values():
                for key, value in item["matches"].items():
                    vocabulary.setdefault(key, set()).add(value)
            result["discovery"] = {
                "kinds": sorted({item["kind"] for item in self._metadata.values()}),
                "match_values": {key: sorted(values) for key, values in sorted(vocabulary.items())},
                "hint": (
                    "Filters are exact metadata matches, not free-text search. Use these values or an empty query; "
                    "do not guess synonyms. Classification entries are not executable or qualified methods."
                ),
            }
        return result

    def read(self, entry_ids: list[str]) -> dict:
        """Return exact selected contents, their source file text and their transitive reference closure.

        Dependencies may describe mixed-type mechanisms. Resolution does not
        assert their compatibility, apply profiles or execute referenced code.
        """
        if not isinstance(entry_ids, list) or not entry_ids:
            raise CatalogError("Select a nonempty list of reference IDs")
        roots = sorted({_text(item, "Entry ID") for item in entry_ids})
        state = {}
        loaded = {}
        resolved = []
        stack = [(entry_id, False) for entry_id in reversed(roots)]
        while stack:
            entry_id, exiting = stack.pop()
            if exiting:
                state[entry_id] = "done"
                resolved.append(loaded[entry_id])
                continue
            if state.get(entry_id) == "done":
                continue
            if state.get(entry_id) == "visiting":
                raise CatalogError(f"Reference dependency cycle: {entry_id}")
            loaded[entry_id] = self._load(entry_id)
            state[entry_id] = "visiting"
            stack.append((entry_id, True))
            dependencies = loaded[entry_id]["content"]["requires"]
            stack.extend((dependency, False) for dependency in reversed(dependencies))
        return {
            **self._identity(),
            "document_type": "construction-reference-selection",
            "root_entry_ids": roots,
            "entries": resolved,
            "entry_content_checked": True,
        }

"""Bounded discovery and exact reads from a frozen review's content catalog.

Catalog entries describe availability, not execution or quality. A reference is
resolved only against these immutable identities; no live filesystem search,
author verdict or approximate filename match can supply an original.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
import re

from embodied_studio.authoring.review.evidence.evidence_reader import json_pointer
from embodied_studio.authoring.tools.media import VIDEO_SUFFIXES

CATALOG_PREFIX = "catalog:page:"
CATALOG_BYTES = 24 * 1024
# Source fragments: a video timestamp, or a range of 1-based text lines.
TIMESTAMP = re.compile(r"t:(?:0|[1-9]\d*)(?:\.\d+)?")
LINE_RANGE = re.compile(r"L([1-9][0-9]*)-L([1-9][0-9]*)")


def request_name(value):
    """The source name of a read request: its exact source followed by its selector."""
    if isinstance(value, dict) and set(value) == {"source", "selector"}:
        source, selector = value["source"], value["selector"]
        if isinstance(source, str) and isinstance(selector, str):
            return source + selector
    raise ValueError("Evidence read requests need an exact source and a selector")


def canonical_order(name):
    return (name.startswith("additional/"), name.startswith("editable/source/inputs/"), len(name), name)


class ReviewCatalog:
    def __init__(self, files, read, aliases=()):
        self.files, self.read, self.aliases = dict(files), read, dict(aliases)
        self.by_hash = {}
        for name, digest in sorted(self.files.items(), key=lambda item: canonical_order(item[0])):
            self.by_hash.setdefault(digest, []).append(name)

    def resolve(self, original):
        source, separator, fragment = original.partition("#")
        if source.startswith(CATALOG_PREFIX):
            if separator or not re.fullmatch(r"catalog:page:(0|[1-9][0-9]*)", source):
                return {"request": original, "status": "invalid_selector"}
            return {"request": original, "status": "catalog", "source": source}
        if source in self.files:
            matches = [source]
        elif source in self.aliases:
            matches = [self.aliases[source]]
        elif source.startswith("sha256:"):
            matches = self.by_hash.get(source[7:], [])
        elif PurePosixPath(source).is_absolute() and any(
            marker in source for marker in ("/src/embodied_studio/", "/Robots/")
        ):
            # A path recorded on the capturing machine may address an exact captured source.
            # Never read that absolute path or fall back to the live filesystem.
            marker = next(m for m in ("/src/embodied_studio/", "/Robots/") if m in source)
            relative = source[source.index(marker) + 1 :]
            matches = [name for name in self.files if name == relative or name.endswith("/" + relative)]
        elif not source or PurePosixPath(source).is_absolute() or ".." in PurePosixPath(source).parts:
            return {"request": original, "status": "invalid_source"}
        else:
            matches = [name for name in self.files if name.endswith("/" + source)]
        if not matches:
            return {
                "request": original,
                "status": "not_in_snapshot",
                "semantics": "Existence outside this snapshot is unknown, not proven absent.",
            }
        identities = {self.files[name] for name in matches}
        if len(identities) != 1:
            return {
                "request": original,
                "status": "ambiguous",
                "candidates": sorted(matches)[:16],
                "candidate_count": len(matches),
            }
        resolved = min(matches, key=canonical_order)
        if fragment:
            try:
                if PurePosixPath(resolved).suffix.lower() in VIDEO_SUFFIXES:
                    if not TIMESTAMP.fullmatch(fragment):
                        raise ValueError("Invalid video timestamp selector")
                    return {
                        "request": original,
                        "status": "resolved",
                        "source": resolved + "#" + fragment,
                        "sha256": self.files[resolved],
                        "equivalent_paths": sorted(matches),
                    }
                data = self.read(resolved).decode("utf-8")
                if fragment.startswith(("/", "@")):
                    value = json_pointer(json.loads(data), fragment.split("@", 1)[0])
                    if "@" in fragment:
                        selector = fragment.split("@", 1)[1]
                        if not re.fullmatch(r"(?:(?:keys|chars):)?\d+:\d+", selector):
                            raise ValueError("Invalid projection selector")
                        keys = selector.startswith("keys:")
                        chars = selector.startswith("chars:")
                        start, end = map(int, selector.removeprefix("keys:").removeprefix("chars:").split(":"))
                        if not isinstance(
                            value, dict if keys else str if chars else list
                        ) or not 0 <= start < end <= len(value):
                            raise ValueError("Projection is outside the original")
                else:
                    match = LINE_RANGE.fullmatch(fragment)
                    if not match or not 1 <= int(match[1]) <= int(match[2]) <= len(data.splitlines()):
                        raise ValueError("Invalid source line selector")
            except (ValueError, KeyError, IndexError, TypeError, UnicodeError):
                return {"request": original, "status": "invalid_selector", "source": resolved}
        return {
            "request": original,
            "status": "resolved",
            "source": resolved + (separator + fragment if separator else ""),
            "sha256": self.files[resolved],
            "equivalent_paths": sorted(matches),
        }

    def pages(self, classify, domains, suffixes):
        """Interleave roles and deduplicate content without losing path aliases."""
        groups = {}
        for digest, names in self.by_hash.items():
            eligible = [
                name
                for name in names
                if PurePosixPath(name).suffix.lower() in suffixes and set(classify(name)[0]).intersection(domains)
            ]
            if not eligible:
                continue
            name = min(eligible, key=lambda n: (classify(n)[2], canonical_order(n)))
            relevant, role, priority, *_ = classify(name)
            row = {
                "source": name,
                "content_id": "sha256:" + digest,
                "role": role,
                "domains": sorted(set(relevant).intersection(domains)),
            }
            aliases = [n for n in names if n != name]
            if aliases:
                row.update(aliases=aliases[:4], omitted_alias_count=max(0, len(aliases) - 4))
            groups.setdefault((priority, role), []).append(row)
        ordered = []
        for priority in sorted({key[0] for key in groups}):
            roles = [
                sorted(rows, key=lambda row: row["source"])
                for key, rows in sorted(groups.items())
                if key[0] == priority
            ]
            for index in range(max(map(len, roles))):
                ordered.extend(rows[index] for rows in roles if index < len(rows))
        pages, page, size = [], [], 0
        for row in ordered:
            encoded = len(json.dumps(json.dumps(row, ensure_ascii=True)).encode())
            if page and size + encoded > CATALOG_BYTES:
                pages.append(page)
                page, size = [], 0
            # Metadata can be adversarial too. Do not let a giant filename
            # evade the envelope bound or claim a truncated path is readable.
            if encoded > CATALOG_BYTES:
                # The exact content ID is still readable even if a hostile
                # path cannot fit. Do not silently erase its availability.
                row = {
                    "source": row["content_id"],
                    "content_id": row["content_id"],
                    "role": row["role"],
                    "domains": row["domains"],
                    "path_display": "omitted_size_limit",
                }
                encoded = len(json.dumps(json.dumps(row, ensure_ascii=True)).encode())
            page.append(row)
            size += encoded
        if page or not pages:
            pages.append(page)
        return pages


def catalog_view(pages, page):
    if type(page) is not int or not 0 <= page < len(pages):
        raise ValueError("Evidence catalog page is outside the frozen catalog")
    return {
        "source": CATALOG_PREFIX + str(page),
        "page": page,
        "page_count": len(pages),
        "next_page": CATALOG_PREFIX + str(page + 1) if page + 1 < len(pages) else None,
        "entries": pages[page],
        "semantics": (
            "These are frozen availability metadata, NOT original source, images, tests or measurements. "
            "Only evidence_index lists originals actually supplied in this request. Request an exact "
            "source/content_id with an optional #/JSON/pointer or #Lstart-Lend selector, or the next_page. "
            "An absent catalog entry does not prove no physical experiment exists outside this snapshot."
        ),
    }

"""Bounded timestamped views of a hash-bound recording; no simulation or policy."""

from __future__ import annotations

import json
from pathlib import Path
import re
from uuid import uuid4

from embodied_studio.authoring.review.critics.review_catalog import TIMESTAMP
from embodied_studio.authoring.tools.media import FFMPEG, FFPROBE, VIDEO_SUFFIXES, extract_video_frames
from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import content_hash, file_hash, safe_path

MAX_VIDEO_BYTES = 256 * 1024**2


def verify_retained_video(entry, *, output, domain, origin, origin_directory):
    """Verify an actually supplied derived view without decoding or rerunning.

    Preserve the sparse-view limit. Dependency reuse follows the original
    recording, not a claim that every video frame was examined.
    """
    parts = Path(entry["file"]).parts
    if (
        len(parts) != 4
        or parts[:2] != ("additional", "video")
        or not re.fullmatch(r"[a-f0-9]{32}", parts[2])
        or entry.get("role") not in {"decoded_video_frame", "video_frame_provenance"}
        or entry.get("qualification_binding") != "support_only_not_qualification_or_execution_proof"
    ):
        raise ValueError("Unrecognized retained video evidence")
    directory = safe_path(Path(output), f"decoded-videos/{domain}/{parts[2]}")
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source, digest = manifest["source"], manifest["source_sha256"]
    provenance = entry.get("provenance", {})
    if (
        origin["files"].get(source) != digest
        or file_hash(safe_path(origin_directory, source)) != digest
        or file_hash(directory / ("original" + Path(source).suffix.lower())) != digest
        or manifest["review_digest"] != origin["digest"]
        or any(
            provenance.get(k) != v
            for k, v in {
                "kind": "decoded_video_frames",
                "source": source,
                "source_sha256": digest,
                "review_digest": origin["digest"],
                "decoder": manifest["decoded"]["decoder"],
                "scope": manifest["semantics"],
            }.items()
        )
    ):
        raise ValueError("Retained video provenance does not match its immutable original")
    supplied = safe_path(directory, parts[3])
    if file_hash(supplied) != entry["sha256"]:
        raise ValueError("Retained video view changed")
    if entry["role"] == "video_frame_provenance":
        if supplied != manifest_path:
            raise ValueError("Video provenance must identify its retained manifest")
    else:
        frames = [f for f in manifest["decoded"]["frames"] if f["file"] == parts[3]]
        if (
            len(frames) != 1
            or frames[0]["sha256"] != entry["sha256"]
            or any(provenance.get(k) != frames[0][k] for k in ("pts_time_s", "requested_time_s"))
        ):
            raise ValueError("Retained video frame has no matching timestamped decode")
    return {"file": source, "sha256": digest}


def video_request(name):
    return Path(name.partition("#")[0]).suffix.lower() in VIDEO_SUFFIXES


def materialize_video(name, *, files, read, directory, review_digest, domain):
    """Decode three overview frames, or one explicitly requested timestamp.

    Metadata binds decoded pixels to the immutable video and source PTS. Sparse
    frames are never represented as full-video or continuous-contact evidence.
    """
    source, _, selector = name.partition("#")
    if source not in files or not video_request(name):
        raise ValueError("Video is not in the immutable evidence snapshot")
    times = None
    if selector:
        if not TIMESTAMP.fullmatch(selector):
            raise ValueError("Video selector must be #t:<nonnegative seconds>")
        times = [float(selector[2:])]
    original = read(source)
    if len(original) > MAX_VIDEO_BYTES:
        raise ValueError("Video exceeds the bounded decoder input limit")
    expected = content_hash(original)
    if expected != files[source]:
        raise ValueError("Video changed before decoding")
    identity = uuid4().hex
    directory = Path(directory) / identity
    directory.mkdir(parents=True, exist_ok=False)
    retained = directory / ("original" + Path(source).suffix.lower())
    retained.write_bytes(original)
    decoded = extract_video_frames(
        retained, directory, start=0, end=None, count=3, ffmpeg=FFMPEG, ffprobe=FFPROBE, frame_times=times
    )
    record = {
        "source": source,
        "source_sha256": expected,
        "review_digest": review_digest,
        "requested_selection": name,
        "decoded": decoded,
        "semantics": "Timestamped decoded frames from the retained original. No new physical run. "
        "Only listed frames were supplied, not the complete video. "
        "Sparse images do not prove uninterrupted support, contact or visibility.",
    }
    manifest = directory / "manifest.json"
    write_json(manifest, record)
    provenance = {
        "kind": "decoded_video_frames",
        "source": source,
        "source_sha256": expected,
        "review_digest": review_digest,
        "decoder": decoded["decoder"],
        "scope": record["semantics"],
    }
    prefix = "additional/video/" + identity + "/"
    rows = [
        {
            "source_id": prefix + "manifest.json",
            "path": str(manifest),
            "sha256": file_hash(manifest),
            "domains": [domain],
            "role": "video_frame_provenance",
            "provenance": provenance,
        }
    ]
    for frame in decoded["frames"]:
        path = directory / frame["file"]
        rows.append(
            {
                "source_id": prefix + frame["file"],
                "path": str(path),
                "sha256": frame["sha256"],
                "domains": [domain],
                "role": "decoded_video_frame",
                "provenance": {
                    **provenance,
                    "pts_time_s": frame["pts_time_s"],
                    "requested_time_s": frame["requested_time_s"],
                },
            }
        )
    return rows, record

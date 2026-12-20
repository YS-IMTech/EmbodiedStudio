"""Retained construction references shared by Studio, CLI and Scene Agent.

Video is sampled into timestamped images, not treated as a continuous observation.
Documents are read as static text; their content is never executed. Originals and
derived files stay in inputs/ and never become policy inputs by default.
FFmpeg/ffprobe are optional dependencies required only for video.
"""

from __future__ import annotations

from html.parser import HTMLParser
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from uuid import uuid4

from PIL import Image

from embodied_studio.json_files import write_json
from embodied_studio.tasks.core import file_hash, safe_path

MAX_BYTES = 6 * 1024 * 1024
# The default video decoder executables, looked up on PATH.
FFMPEG, FFPROBE = "ffmpeg", "ffprobe"
IMAGE_FORMATS = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm"}
DOCUMENT_SUFFIXES = {".txt", ".md", ".html", ".htm"}
# Named in the message for an unsupported reference file.
REFERENCE_FORMATS = ", ".join(
    [*IMAGE_FORMATS, *(suffix[1:].upper() for suffix in sorted(VIDEO_SUFFIXES | DOCUMENT_SUFFIXES))]
)
MAX_DOCUMENT_CHARACTERS = 200_000
MAX_VIDEO_FRAMES = 16
MAX_REFERENCES = 8
MAX_TURN_IMAGES = 32


class StaticText(HTMLParser):
    def __init__(self, depth=0):
        super().__init__(convert_charrefs=True)
        if depth > 8:
            raise ValueError("HTML embedded-document nesting exceeds eight levels")
        self.depth = depth
        self.parts = []
        self.ignored = []
        self.json_parts = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if not self.ignored and tag == "script" and attributes.get("type", "").lower() == "application/json":
            self.json_parts = []
        if tag in {"script", "style", "template", "noscript"}:
            self.ignored.append(tag)
        if self.ignored:
            return
        if tag in {"p", "div", "section", "article", "li", "tr", "br", "h1", "h2", "h3", "h4", "pre"}:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")
        elif tag == "img" and attributes.get("alt"):
            self.parts.append("[Image description: " + attributes["alt"] + "]")
        elif tag == "iframe":
            embedded = attributes.get("srcdoc", attributes.get("data-srcdoc"))
            if embedded:
                child = StaticText(self.depth + 1)
                child.feed(embedded)
                child.close()
                self.parts.extend(["\n[Embedded document]\n", *child.parts, "\n[End embedded document]\n"])

    def handle_endtag(self, tag):
        if self.ignored:
            if tag == self.ignored[-1]:
                self.ignored.pop()
                if tag == "script" and self.json_parts is not None:
                    try:
                        data = json.loads("".join(self.json_parts))
                        self.parts.extend(
                            ["\n[Embedded JSON data]\n", json.dumps(data, ensure_ascii=False, indent=2), "\n"]
                        )
                    except (ValueError, RecursionError):
                        self.parts.append("\n[Embedded JSON placeholder or invalid data omitted]\n")
                    self.json_parts = None
            return
        if tag in {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "pre"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.json_parts is not None:
            self.json_parts.append(data)
        elif not self.ignored:
            self.parts.append(data)


def document_text(payload, suffix):
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Task documents must use UTF-8 text") from exc
    if "\x00" in text:
        raise ValueError("Task document contains binary data")
    if suffix in {".html", ".htm"}:
        parser = StaticText()
        parser.feed(text)
        parser.close()
        text = "\n".join(line.strip() for line in "".join(parser.parts).splitlines() if line.strip())
    if not text.strip():
        raise ValueError("Document has no static readable text; export script-generated requirements as text")
    if len(text) > MAX_DOCUMENT_CHARACTERS:
        raise ValueError(
            f"Select a task excerpt under {MAX_DOCUMENT_CHARACTERS} characters; documents are never silently truncated"
        )
    return text + ("" if text.endswith("\n") else "\n")


def _run(command, timeout):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot decode this video with FFmpeg; check the file and installed codecs") from exc


def extract_video_frames(source, directory, *, start, end, count, ffmpeg, ffprobe, frame_times=None):
    ffmpeg, ffprobe = shutil.which(ffmpeg), shutil.which(ffprobe)
    if not ffmpeg or not ffprobe:
        raise ValueError("Video references require ffmpeg and ffprobe on the authoring host")
    raw = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(source),
        ],
        20,
    )
    metadata = json.loads(raw.stdout)
    streams = [s for s in metadata.get("streams", []) if s.get("codec_type") == "video"]
    if not streams:
        raise ValueError("Reference has no video stream")
    stream = streams[0]
    duration = float(stream.get("duration", metadata.get("format", {}).get("duration", "nan")))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Reference has no usable finite duration")
    end = duration if end is None else end
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (start, end)):
        raise ValueError("Video start and end must be finite seconds")
    if frame_times is None:
        if not 0 <= start < end <= duration or type(count) is not int or not 1 <= count <= MAX_VIDEO_FRAMES:
            raise ValueError(f"Select a valid video interval and between 1 and {MAX_VIDEO_FRAMES} frames")
        frame_times = [start + (end - start) * (index + 0.5) / count for index in range(count)]
    elif (
        not isinstance(frame_times, list)
        or not 1 <= len(frame_times) <= MAX_VIDEO_FRAMES
        or any(type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t < duration for t in frame_times)
    ):
        raise ValueError("Designated frame timestamps must fall inside the video duration")
    frames = []
    for index, target in enumerate(frame_times):
        frame = directory / f"frame-{index:02d}.png"
        decoded = _run(
            [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "info",
                "-protocol_whitelist",
                "file,pipe",
                "-copyts",
                "-ss",
                str(target),
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-vf",
                "scale=w='min(1280,iw)':h='min(1280,ih)':force_original_aspect_ratio=decrease,showinfo",
                "-frames:v",
                "1",
                str(frame),
            ],
            20,
        )
        timestamp = re.search(r"\bn:\s*0\s+pts:.*?pts_time:([-+\d.eE]+)", decoded.stderr)
        if not frame.is_file() or not timestamp:
            raise ValueError("Could not extract a timestamped frame; select a shorter interval")
        pts = float(timestamp.group(1))
        if not math.isfinite(pts):
            raise ValueError("Invalid frame timestamp")
        with Image.open(frame) as picture:
            picture.verify()
        frames.append({"file": frame.name, "requested_time_s": target, "pts_time_s": pts, "sha256": file_hash(frame)})
    return {
        "duration_s": duration,
        "width": stream["width"],
        "height": stream["height"],
        "interval_s": [start, end],
        "sampling": "uniform bin centers; pts_time_s is the decoded source presentation timestamp",
        "frames": frames,
        "audio_used": False,
        "limitations": (
            "Sparse frames can miss fast contact or motion; narrow the interval or supply more frames when needed."
        ),
        "decoder": {"ffmpeg": _run([ffmpeg, "-version"], 5).stdout.splitlines()[0]},
    }


def retain_reference(
    workspace,
    name,
    payload,
    *,
    start=0,
    end=None,
    count=8,
    ffmpeg=FFMPEG,
    ffprobe=FFPROBE,
    frame_times=None,
    max_bytes=MAX_BYTES,
):
    """Validate and atomically retain one local reference; do not call a model."""
    if not isinstance(name, str) or not 1 <= len(name) <= 200:
        raise ValueError("Provide a short reference name")
    if not isinstance(payload, bytes) or not 0 < len(payload) <= max_bytes:
        raise ValueError(f"Use a reference file under {max_bytes // (1024 * 1024)} MiB")
    suffix = Path(name).suffix.lower()
    video = suffix in VIDEO_SUFFIXES
    document = suffix in DOCUMENT_SUFFIXES
    readable = document_text(payload, suffix) if document else None
    if not video and not document:
        try:
            with Image.open(io.BytesIO(payload)) as picture:
                suffix = IMAGE_FORMATS.get(picture.format)
                if not suffix:
                    raise ValueError(f"Use a supported reference format: {REFERENCE_FORMATS}")
                picture.verify()
        except (OSError, SyntaxError) as exc:
            raise ValueError("Invalid reference image or unsupported video container") from exc
    identifier = "reference-" + uuid4().hex
    inputs = workspace.root / "inputs"
    with tempfile.TemporaryDirectory(prefix=".reference-", dir=inputs) as temporary:
        staging = Path(temporary) / identifier
        staging.mkdir()
        source = staging / ("source" + suffix)
        source.write_bytes(payload)
        record = {
            "name": name,
            "kind": "document" if document else "video" if video else "image",
            "file": f"{identifier}/{source.name}",
            "sha256": file_hash(source),
        }
        if video:
            record.update(
                extract_video_frames(
                    source,
                    staging,
                    start=start,
                    end=end,
                    count=count,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                    frame_times=frame_times,
                )
            )
            for frame in record["frames"]:
                frame["file"] = f"{identifier}/{frame['file']}"
        if document:
            extracted = staging / "requirements.txt"
            extracted.write_text(readable)
            record.update(
                text_file=f"{identifier}/{extracted.name}",
                text_sha256=file_hash(extracted),
                characters=len(readable),
                extraction=(
                    "UTF-8/static HTML text, inline embedded documents and valid application/json data; "
                    "no execution or network"
                ),
                limitations=(
                    "Executable scripts, layout, CSS visibility, embedded images and "
                    "script-generated content are not interpreted"
                ),
            )
        staging.rename(inputs / identifier)
        # The index is the commit marker; incomplete attempts are never listed.
        write_json(inputs / (identifier + ".json"), record)
    return record


def select_references(workspace, names):
    """Freeze source, index and derived-image hashes for queued work."""
    if (
        not isinstance(names, list)
        or len(names) > MAX_REFERENCES
        or any(not isinstance(n, str) for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"Select up to {MAX_REFERENCES} distinct retained references")
    records = (json.loads(p.read_text()) for p in sorted((workspace.root / "inputs").glob("reference-*.json")))
    available = {r["file"]: r for r in records}
    result = {"files": {}, "images": {}, "records": []}
    for name in names:
        record = available.get(name)
        if not record:
            raise ValueError("Selected reference does not belong to this project")
        source = safe_path(workspace.root / "inputs", name)
        if file_hash(source) != record["sha256"]:
            raise ValueError("Selected reference changed")
        result["files"][name] = record["sha256"]
        # The index file beside the reference folder is its commit marker.
        marker = name.split("/")[0] + ".json"
        result["files"][marker] = file_hash(safe_path(workspace.root / "inputs", marker))
        if record["kind"] == "document":
            text_path = safe_path(workspace.root / "inputs", record["text_file"])
            if file_hash(text_path) != record["text_sha256"]:
                raise ValueError("Extracted requirements changed")
            result["files"][record["text_file"]] = record["text_sha256"]
            result["records"].append(record)
            continue
        frames = record["frames"] if record["kind"] == "video" else [{"file": name, "sha256": record["sha256"]}]
        for frame in frames:
            if file_hash(safe_path(workspace.root / "inputs", frame["file"])) != frame["sha256"]:
                raise ValueError("Reference frame changed")
            result["images"][frame["file"]] = frame["sha256"]
            result["files"][frame["file"]] = frame["sha256"]
        result["records"].append(record)
    if len(result["images"]) > MAX_TURN_IMAGES:
        raise ValueError(f"Select at most {MAX_TURN_IMAGES} images/video frames per authoring turn")
    return result

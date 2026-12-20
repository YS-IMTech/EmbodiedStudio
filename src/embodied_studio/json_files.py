"""Atomic JSON files in the project's two formats: readable (indented) and canonical (hash and record input)."""

import json
import os
from pathlib import Path
import uuid


def json_text(value, *, canonical=False, ensure_ascii=True) -> str:
    if canonical:  # hash and record input: sorted keys, no spaces, no newline
        return json.dumps(value, ensure_ascii=ensure_ascii, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=2, allow_nan=False) + "\n"


def write_json(path, value, *, canonical=False, ensure_ascii=True, durable=False, private=False) -> bytes:
    """Atomically replace path; durable fsyncs file and folder; private gives mode 0600, not 0o666 & ~umask."""
    path = Path(path)
    data = json_text(value, canonical=canonical, ensure_ascii=ensure_ascii).encode("utf-8")  # NaN raises first
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600 if private else 0o666)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            if durable:
                stream.flush()
                os.fsync(stream.fileno())
        os.replace(temporary, path)
        if durable:
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
    return data

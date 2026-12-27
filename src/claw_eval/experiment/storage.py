"""Crash-safe persistence primitives for experiment artifacts."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


def _sync_directory(directory: Path) -> None:
    """Persist the rename on POSIX. Windows cannot open a directory via os.open."""
    if os.name == "nt":
        # The file itself was flushed before os.replace on both platforms.
        return
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Write JSON via fsync + atomic rename so readers never see a partial file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=indent)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        _sync_directory(target.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def append_jsonl(path: str | Path, event: dict[str, Any]) -> Path:
    """Durably append one complete JSONL event."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND
                 | getattr(os, "O_BINARY", 0), 0o644)
    try:
        view = memoryview(encoded)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    return target


def load_jsonl(path: str | Path, *, tolerate_truncated_tail: bool = True
               ) -> list[dict[str, Any]]:
    """Load an event log; optionally ignore only an incomplete final record."""
    target = Path(path)
    lines = target.read_bytes().splitlines(keepends=True)
    events: list[dict[str, Any]] = []
    for index, raw_line in enumerate(lines):
        if not raw_line.strip():
            continue
        try:
            value = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            is_tail = index == len(lines) - 1 and not raw_line.endswith(b"\n")
            if tolerate_truncated_tail and is_tail:
                break
            raise ValueError(
                f"invalid JSONL record {index + 1} in {target}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"JSONL record {index + 1} in {target} is not an object")
        events.append(value)
    return events


def rewrite_jsonl(path: str | Path, events: Iterable[dict[str, Any]]) -> Path:
    """Atomically replace a JSONL ledger, primarily for initialization and repair."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(event, ensure_ascii=False) + "\n"
                      for event in events).encode("utf-8")
    fd, name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        _sync_directory(target.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target

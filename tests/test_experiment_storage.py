import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from claw_eval.experiment import storage
from claw_eval.experiment.storage import (
    append_jsonl, atomic_write_json, load_jsonl, rewrite_jsonl,
)


def test_atomic_write_json_replaces_complete_document(tmp_path):
    path = tmp_path / "nested" / "state.json"
    atomic_write_json(path, {"generation": 1})
    atomic_write_json(path, {"generation": 2, "ready": True})
    assert json.loads(path.read_text()) == {"generation": 2, "ready": True}
    assert not list(path.parent.glob(".*.tmp"))


def test_jsonl_append_and_load(tmp_path):
    path = tmp_path / "events.jsonl"
    append_jsonl(path, {"event": "planned", "wave": 1})
    append_jsonl(path, {"event": "finished", "wave": 1})
    assert load_jsonl(path) == [
        {"event": "planned", "wave": 1},
        {"event": "finished", "wave": 1},
    ]


def test_jsonl_loader_ignores_only_truncated_tail(tmp_path):
    path = rewrite_jsonl(tmp_path / "events.jsonl", [{"wave": 1}])
    with path.open("ab") as handle:
        handle.write(b'{"wave": 2')
    assert load_jsonl(path) == [{"wave": 1}]
    with pytest.raises(ValueError, match="record 2"):
        load_jsonl(path, tolerate_truncated_tail=False)


def test_jsonl_loader_rejects_corrupt_committed_record(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_bytes(b'{"wave": 1}\nnot-json\n')
    with pytest.raises(ValueError, match="record 2"):
        load_jsonl(path)


def test_windows_rename_does_not_try_to_open_directory(tmp_path, monkeypatch):
    platform = SimpleNamespace(name="nt", open=Mock())
    monkeypatch.setattr(storage, "os", platform)
    storage._sync_directory(tmp_path)
    platform.open.assert_not_called()


def test_posix_directory_sync_propagates_failures_and_closes(tmp_path, monkeypatch):
    platform = Mock(O_RDONLY=os.O_RDONLY)
    platform.name = "posix"
    platform.open.return_value = 42
    platform.fsync.side_effect = OSError("sync failed")
    monkeypatch.setattr(storage, "os", platform)
    with pytest.raises(OSError, match="sync failed"):
        storage._sync_directory(tmp_path)
    assert platform.mock_calls == [
        call.open(tmp_path, os.O_RDONLY), call.fsync(42), call.close(42),
    ]


@pytest.mark.parametrize("writer, payload", [
    (atomic_write_json, {"step": 2}), (rewrite_jsonl, [{"event": "finished"}]),
])
def test_file_sync_failure_keeps_previous_artifact(tmp_path, monkeypatch, writer, payload):
    path = tmp_path / "current"
    path.write_bytes(b'{"step": 1}\n')
    monkeypatch.setattr(os, "fsync", Mock(side_effect=OSError("disk error")))
    with pytest.raises(OSError, match="disk error"):
        writer(path, payload)
    assert path.read_bytes() == b'{"step": 1}\n'
    assert list(tmp_path.iterdir()) == [path]


def test_event_log_append_and_rewrite_use_same_bytes(tmp_path):
    path = tmp_path / "events.jsonl"
    event = {"note": "第一行\n第二行"}
    rewrite_jsonl(path, [event])
    first = path.read_bytes()
    append_jsonl(path, event)
    assert path.read_bytes() == first * 2
    assert load_jsonl(path) == [event, event]

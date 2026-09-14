import json

import pytest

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

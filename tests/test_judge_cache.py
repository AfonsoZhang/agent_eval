"""#3 LLM judge result cache 的单测。

覆盖:
1. miss → 调 LLM 一次,落盘;第二次相同调用 → 不调 LLM,分数/理由/
   evidence_turn 相同,llm_call.cache_hit=True。
2. model / api_base / temperature / reasoning_effort / 对话 / check 任一
   变化 → key 不同 → miss。
3. api_key 不进 key / 不落盘。
4. 解析失败的原始输出不缓存。
5. LLM 异常不缓存,原样往外抛。
6. 损坏的缓存文件当 miss,并被覆盖重写。
7. cache_dir=None 从不写盘。
8. 8 线程并发评同一个 prompt 不炸,文件合法。
9. usage.summarize_calls:cache_hit 不计进 calls,计进 cache_hits。
10. execution.runtime.grade_trace 端到端:同一 trace 评两次,rubric 分数
    完全一致,第二次 judge_usage["calls"]==0、cache_hits==N。
11. CLI `--no-judge-cache` 传到 make_judge(cache_dir=None)。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from claw_eval import cli
from claw_eval.graders import llm_judge as llm_judge_mod
from claw_eval.graders.llm_judge import JudgeResult, LLMJudge
from claw_eval.models.rubric import load_rubrics
from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import TraceMessage
from claw_eval.runner.llm_client import ChatResult
from claw_eval.usage import summarize_calls

_TASK_DIR = Path(__file__).parent / "fixtures" / "meituan_rider_task"


def _install_fake_chat(monkeypatch, fn):
    monkeypatch.setattr(
        "claw_eval.graders.llm_judge.llm_client.chat_with_usage", fn)


def _counting_chat(calls: dict, text: str = '{"score": 1.0, "reasoning": "r", '
                                            '"evidence_turn_id": 1}'):
    def fake(model, messages, temperature=0.0, **kwargs):
        calls["n"] = calls.get("n", 0) + 1
        return ChatResult(text=text, usage=None, model_id=model,
                          attempts=1, latency_ms=1)
    return fake


# ============================ 1. miss → hit ============================

def test_miss_then_hit_no_second_llm_call(tmp_path, monkeypatch):
    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls))

    judge = LLMJudge("m1", cache_dir=tmp_path / "cache")
    r1 = judge.evaluate("check text", "1: 你好\n2: 好的")
    assert calls["n"] == 1
    assert r1.llm_call["cache_hit"] is False

    cache_files = list((tmp_path / "cache").rglob("*.json"))
    assert len(cache_files) == 1

    r2 = judge.evaluate("check text", "1: 你好\n2: 好的")
    assert calls["n"] == 1, "命中缓存不该再调 LLM"
    assert r2.score == r1.score
    assert r2.reasoning == r1.reasoning
    assert r2.evidence_turn == r1.evidence_turn
    assert r2.llm_call == {
        "usage": None, "model_id": "m1", "attempts": 0, "latency_ms": 0,
        "cache_hit": True,
    }


# ============================ 2. key 的每个轴 ============================

def test_cache_key_changes_with_model_api_base_temperature_reasoning_check_conversation(
        tmp_path, monkeypatch):
    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls))
    cache_dir = tmp_path / "cache"

    def evaluate(model="m1", api_base="http://a", temperature=0.0,
                reasoning_effort=None, check="check-a", conversation="1: hi"):
        judge = LLMJudge(model, temperature, reasoning_effort,
                         api_base=api_base, cache_dir=cache_dir)
        return judge.evaluate(check, conversation)

    evaluate()
    assert calls["n"] == 1
    evaluate()  # 完全相同 → 命中
    assert calls["n"] == 1

    evaluate(model="m2")
    assert calls["n"] == 2
    evaluate(api_base="http://b")
    assert calls["n"] == 3
    evaluate(temperature=0.7)
    assert calls["n"] == 4
    evaluate(reasoning_effort="high")
    assert calls["n"] == 5
    evaluate(check="check-b")
    assert calls["n"] == 6
    evaluate(conversation="1: bye")
    assert calls["n"] == 7


# ============================ 3. api_key 不进 key / 不落盘 ================

def test_api_key_never_reaches_cache_file(tmp_path, monkeypatch):
    sentinel = "SENTINEL-DO-NOT-LEAK-abc123"

    def fake(model, messages, temperature=0.0, api_base=None, api_key=None,
             **kwargs):
        assert api_key == sentinel
        return ChatResult(text='{"score": 1.0, "reasoning": "ok", '
                               '"evidence_turn_id": null}',
                          usage=None, model_id=model, attempts=1, latency_ms=1)
    _install_fake_chat(monkeypatch, fake)

    cache_dir = tmp_path / "cache"
    judge = LLMJudge("m1", api_key=sentinel, cache_dir=cache_dir)
    judge.evaluate("check", "1: hi")

    files = list(cache_dir.rglob("*.json"))
    assert files, "应该已经落盘"
    for f in files:
        assert sentinel not in f.read_text(encoding="utf-8")


# ============================ 4. 解析失败不缓存 ============================

def test_unparseable_raw_not_cached(tmp_path, monkeypatch):
    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls, text="不是 JSON 的胡言乱语"))

    cache_dir = tmp_path / "cache"
    judge = LLMJudge("m1", cache_dir=cache_dir)
    r1 = judge.evaluate("check", "1: hi")
    assert r1.score == 0.0
    assert calls["n"] == 1
    assert list(cache_dir.rglob("*.json")) == []

    judge.evaluate("check", "1: hi")
    assert calls["n"] == 2, "没缓存下来,第二次还得再调"


# ============================ 5. LLM 异常不缓存 ============================

def test_llm_exception_propagates_and_nothing_cached(tmp_path, monkeypatch):
    def fake(model, messages, temperature=0.0, **kwargs):
        raise RuntimeError("网关炸了")
    _install_fake_chat(monkeypatch, fake)

    cache_dir = tmp_path / "cache"
    judge = LLMJudge("m1", cache_dir=cache_dir)
    with pytest.raises(RuntimeError):
        judge.evaluate("check", "1: hi")

    assert list(cache_dir.rglob("*.json")) == []


# ============================ 6. 损坏缓存文件当 miss ============================

def test_corrupt_cache_file_is_miss_then_rewritten(tmp_path, monkeypatch):
    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls))

    cache_dir = tmp_path / "cache"
    judge = LLMJudge("m1", cache_dir=cache_dir)
    messages = [
        {"role": "system", "content": llm_judge_mod._JUDGE_SYSTEM},
        {"role": "user", "content": llm_judge_mod._JUDGE_USER.format(
            check="check", trigger="(无,始终评分)", conversation="1: hi")},
    ]
    key = judge._cache_key(messages)
    path = judge._cache_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{ 这不是合法 json", encoding="utf-8")

    result = judge.evaluate("check", "1: hi")
    assert calls["n"] == 1, "损坏文件当 miss,照常调 LLM"
    assert result.score == 1.0

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["raw"] == '{"score": 1.0, "reasoning": "r", "evidence_turn_id": 1}'

    judge.evaluate("check", "1: hi")
    assert calls["n"] == 1, "重写后的缓存该能命中了"


# ============================ 7. cache_dir=None 从不写盘 ============================

def test_cache_dir_none_never_writes(tmp_path, monkeypatch):
    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls))

    judge = LLMJudge("m1")
    assert judge.cache_dir is None
    judge.evaluate("check", "1: hi")
    judge.evaluate("check", "1: hi")
    assert calls["n"] == 2, "没开缓存,两次都该真调 LLM"
    assert list(tmp_path.iterdir()) == []


# ============================ 8. 并发 ============================

def test_concurrent_evaluate_same_prompt_does_not_crash(tmp_path, monkeypatch):
    def fake(model, messages, temperature=0.0, **kwargs):
        return ChatResult(text='{"score": 0.5, "reasoning": "ok", '
                               '"evidence_turn_id": 1}',
                          usage=None, model_id=model, attempts=1, latency_ms=1)
    _install_fake_chat(monkeypatch, fake)

    cache_dir = tmp_path / "cache"
    judge = LLMJudge("m1", cache_dir=cache_dir)
    errors: list[Exception] = []

    def worker():
        try:
            judge.evaluate("check", "1: hi\n2: hi")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    cache_files = list(cache_dir.rglob("*.json"))
    assert len(cache_files) == 1
    data = json.loads(cache_files[0].read_text(encoding="utf-8"))
    assert data["raw"] == '{"score": 0.5, "reasoning": "ok", "evidence_turn_id": 1}'


# ============================ 9. summarize_calls ============================

def test_summarize_calls_excludes_cache_hits_from_calls_but_counts_them():
    calls = [
        {"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
         "model_id": "m", "attempts": 1, "latency_ms": 5, "cache_hit": False},
        {"usage": None, "model_id": "m", "attempts": 0, "latency_ms": 0,
         "cache_hit": True},
        {"usage": None, "model_id": "m", "attempts": 0, "latency_ms": 0,
         "cache_hit": True},
    ]
    summary = summarize_calls(calls)
    assert summary["calls"] == 1
    assert summary["calls_with_usage"] == 1
    assert summary["cache_hits"] == 2
    assert summary["prompt_tokens"] == 10


def test_summarize_calls_cache_hits_defaults_to_zero_without_the_key():
    calls = [{"usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
              "model_id": "m", "attempts": 1, "latency_ms": 1}]
    summary = summarize_calls(calls)
    assert summary["cache_hits"] == 0
    assert summary["calls"] == 1


# ============================ 10. grade_trace 端到端 ============================

def _u(turn, text, state=None):
    return TraceMessage(turn=turn, role="user", text=text, state=state)


def _a(turn, text):
    return TraceMessage(turn=turn, role="assistant", text=text)


def _good_messages():
    return [
        _u(1, "喂你好", state="接听"),
        _a(2, "张师傅你好,我是站长,你报名飞毛腿了,午晚高峰上线哈。"),
        _u(3, "嗯知道了,那我想退出飞毛腿咋办?", state="听介绍"),
        _a(4, "退出得前一天22点前在App飞毛腿报名取消。"),
        _u(5, "行,那我今天去跑。", state="确认"),
        _a(6, "好嘞,注意安全哈!"),
    ]


def _write_grading_trace(path: Path) -> Path:
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"event": "dialogue_start", "task_id": "x"}) + "\n")
        for m in _good_messages():
            f.write(json.dumps({"event": "turn", **m.model_dump()},
                               ensure_ascii=False) + "\n")
        f.write(json.dumps({"event": "dialogue_end", "turn_count": 6}) + "\n")
    return path


def test_grade_trace_twice_is_idempotent_and_free_the_second_time(
        tmp_path, monkeypatch):
    from claw_eval.execution.runtime import grade_trace

    calls: dict = {}
    _install_fake_chat(monkeypatch, _counting_chat(calls))

    task = TaskDefinition.from_yaml(_TASK_DIR / "task.yaml")
    rubrics = load_rubrics(_TASK_DIR / "rubrics.yaml")
    judge = LLMJudge("judge-cache-test", cache_dir=tmp_path / "cache")

    trace_path = _write_grading_trace(tmp_path / "c_t1.jsonl")

    result1 = grade_trace(trace_path, task, rubrics, judge, tmp_path)
    n_triggered = sum(
        1 for rs in result1.rubric_scores
        if rs.method == "llm_judge" and rs.triggered)
    assert n_triggered >= 2, "fixture 应该有 ≥2 条触发的 llm_judge rubric"
    assert calls["n"] == n_triggered
    assert result1.judge_usage["calls"] == n_triggered
    assert result1.judge_usage.get("cache_hits", 0) == 0

    result2 = grade_trace(trace_path, task, rubrics, judge, tmp_path)
    assert calls["n"] == n_triggered, "第二次评分不该再调 LLM"
    assert result2.judge_usage["calls"] == 0
    assert result2.judge_usage["cache_hits"] == n_triggered

    assert result1.rubric_scores == result2.rubric_scores
    assert result1.dimension_scores == result2.dimension_scores
    assert result1.task_score == result2.task_score


# ============================ 11. CLI --no-judge-cache ============================

class _StubJudge:
    def evaluate(self, check, conversation, trigger=""):
        return JudgeResult(score=1.0, reasoning="stub", evidence_turn=None,
                           llm_call={"usage": None, "model_id": "stub",
                                    "attempts": 0, "latency_ms": 0,
                                    "cache_hit": False})


def _write_models_cfg(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "sut": {"model": "sut-model"},
        "simulator": {"model": "sim-model"},
        "judge": {"model": "judge-model"},
    }), encoding="utf-8")


def test_cli_grade_no_judge_cache_flag_reaches_make_judge_as_none(
        tmp_path, monkeypatch):
    captured: dict = {}

    def fake_make_judge(cfg, cache_dir=None):
        captured["cache_dir"] = cache_dir
        return _StubJudge()

    monkeypatch.setattr("claw_eval.execution.runtime.make_judge", fake_make_judge)
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    _write_models_cfg(tmp_path)
    trace_path = _write_grading_trace(tmp_path / "c_t1.jsonl")

    result = CliRunner().invoke(cli.app, [
        "grade", "--trace", str(trace_path), "--task", str(_TASK_DIR),
        "--no-judge-cache",
    ])
    if result.exception is not None:
        raise result.exception.with_traceback(result.exc_info[2])
    assert result.exit_code == 0
    assert captured["cache_dir"] is None


def test_cli_grade_default_passes_repo_cache_dir(tmp_path, monkeypatch):
    captured: dict = {}

    def fake_make_judge(cfg, cache_dir=None):
        captured["cache_dir"] = cache_dir
        return _StubJudge()

    monkeypatch.setattr("claw_eval.execution.runtime.make_judge", fake_make_judge)
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    _write_models_cfg(tmp_path)
    trace_path = _write_grading_trace(tmp_path / "c_t2.jsonl")

    result = CliRunner().invoke(cli.app, [
        "grade", "--trace", str(trace_path), "--task", str(_TASK_DIR),
    ])
    if result.exception is not None:
        raise result.exception.with_traceback(result.exc_info[2])
    assert result.exit_code == 0
    assert captured["cache_dir"] == tmp_path / ".cache" / "judge"


def _write_batch_project(root: Path) -> Path:
    task = root / "tasks" / "demo"
    (task / "personas").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "personalities").mkdir()
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "sut": {"model": "stub-sut"},
        "simulator": {"model": "stub-simulator"},
        "judge": {"model": "stub-judge"},
        "concurrency": 2,
    }), encoding="utf-8")
    (task / "task.yaml").write_text(yaml.safe_dump({
        "task_id": "demo", "prompt": "test", "max_rounds": 2,
    }), encoding="utf-8")
    (task / "rubrics.yaml").write_text("rubrics: []\n", encoding="utf-8")
    (task / "sampling.yaml").write_text(yaml.safe_dump({
        "weights": {"a": 1},
    }), encoding="utf-8")
    (task / "personas" / "a.yaml").write_text(yaml.safe_dump({
        "id": "a", "scenario": "stub", "max_rounds": 2,
    }), encoding="utf-8")
    return task


def _stub_batch_trial(root: Path):
    from claw_eval.coverage import CaseCoverage, save_case_coverage
    from claw_eval.models.trace import DimensionScores, GradingResult

    def run(task_dir, task_def, rubrics, persona_name, trial_idx,
            total_trials, cfg, judge, run_id, noise_overlay_kinds=None,
            persona_override=None, prompt_variant=None):
        stem = f"{task_def.task_id}_{persona_name}_t{trial_idx + 1}"
        run_dir = root / "traces" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        result = GradingResult(
            task_id="demo", persona_id=persona_name, script_id=persona_name,
            dimension_scores=DimensionScores(), task_score=1.0, passed=True,
            trace_path=f"traces/{run_id}/{stem}.jsonl",
        )
        (run_dir / f"{stem}.result.json").write_text(
            json.dumps(result.model_dump()), encoding="utf-8")
        save_case_coverage(CaseCoverage(trace_id=stem, atom_ids=[]),
                           run_dir / f"{stem}.coverage.json")
        return 1.0
    return run


def test_cli_batch_no_judge_cache_flag_reaches_make_judge_as_none(
        tmp_path, monkeypatch):
    from claw_eval import db

    task_dir = _write_batch_project(tmp_path)
    captured: dict = {}

    def fake_make_judge(cfg, cache_dir=None):
        captured["cache_dir"] = cache_dir
        return _StubJudge()

    monkeypatch.setattr("claw_eval.execution.runtime.make_judge", fake_make_judge)
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    monkeypatch.setattr(cli, "_run_one_trial", _stub_batch_trial(tmp_path))
    monkeypatch.setattr(db, "append_run", lambda *args, **kwargs: None)
    monkeypatch.setattr(db, "update_run", lambda *args, **kwargs: None)

    result = CliRunner().invoke(cli.app, [
        "batch", "--task", str(task_dir), "--trials", "1",
        "--label", "b1", "--no-dashboard-out", "--no-judge-cache",
    ])
    if result.exception is not None:
        raise result.exception.with_traceback(result.exc_info[2])
    assert result.exit_code == 0
    assert captured["cache_dir"] is None

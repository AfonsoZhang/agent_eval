"""#2 token usage + cost recording 的单测。

覆盖:
1. llm_client._normalize_usage:object/dict 两种 usage 形状、DeepSeek/OpenAI
   两种 cached token 字段、reasoning tokens、usage 缺失时返回 None。
2. chat_with_usage 的 attempts 统计(首次失败重试)+ chat() 返回类型不变。
3. dialogue_loop:turn.llm_call + dialogue_end.usage_summary(正常/异常路径)。
4. LLMJudge.evaluate 的 llm_call + GradingResult.judge_usage 汇总。
5. experiment.cost:usage_cost 的 complete/partial/unknown + summarize_run_cost。
6. experiment.manifest:provider/api_key_env/family/pricing,不落盘真实 key,
   schema 1 manifest 仍能 load。
7. CLI `cost` 命令。
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest
from typer.testing import CliRunner

from claw_eval import cli
from claw_eval.experiment.cost import summarize_run_cost, usage_cost
from claw_eval.experiment.manifest import (
    ExperimentManifest, build_manifest, load_manifest, save_manifest,
)
from claw_eval.graders.llm_judge import JudgeResult, LLMJudge
from claw_eval.graders.registry import get_grader
from claw_eval.models.persona import Persona
from claw_eval.models.rubric import load_rubrics
from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import TraceMessage
from claw_eval.runner import dialogue_loop, llm_client
from claw_eval.runner.llm_client import ChatResult


def _install_fake_litellm(monkeypatch, completion_fn):
    fake = types.ModuleType("litellm")
    fake.completion = completion_fn
    monkeypatch.setitem(sys.modules, "litellm", fake)
    llm_client.configure(api_base=None, api_key=None)


def _resp(text="ok", usage=None, model="stub-model"):
    message = types.SimpleNamespace(content=text, reasoning_content="")
    choice = types.SimpleNamespace(message=message)
    return types.SimpleNamespace(choices=[choice], usage=usage, model=model)


# ============================ 1. usage 归一化 ============================

def test_usage_object_style_with_reasoning_and_openai_cached(monkeypatch):
    usage = types.SimpleNamespace(
        prompt_tokens=100, completion_tokens=50, total_tokens=150,
        completion_tokens_details=types.SimpleNamespace(reasoning_tokens=20),
        prompt_tokens_details=types.SimpleNamespace(cached_tokens=30),
    )
    _install_fake_litellm(monkeypatch, lambda **kw: _resp(usage=usage))

    result = llm_client.chat_with_usage("m", [{"role": "user", "content": "hi"}])
    assert result.usage == {
        "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150,
        "reasoning_tokens": 20, "cached_prompt_tokens": 30,
    }
    assert result.model_id == "stub-model"


def test_usage_dict_style_with_deepseek_cache_hit(monkeypatch):
    usage = {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50,
             "prompt_cache_hit_tokens": 15}
    _install_fake_litellm(monkeypatch, lambda **kw: _resp(usage=usage))

    result = llm_client.chat_with_usage("m", [{"role": "user", "content": "hi"}])
    assert result.usage == {
        "prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50,
        "cached_prompt_tokens": 15,
    }


def test_usage_missing_returns_none(monkeypatch):
    _install_fake_litellm(monkeypatch, lambda **kw: _resp(usage=None))
    result = llm_client.chat_with_usage("m", [{"role": "user", "content": "hi"}])
    assert result.usage is None


def test_chat_with_usage_attempts_counts_failed_retry(monkeypatch):
    calls = {"n": 0}

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("网关抖动")
        return _resp(usage={"prompt_tokens": 5, "completion_tokens": 5,
                            "total_tokens": 10})

    _install_fake_litellm(monkeypatch, flaky)
    monkeypatch.setattr("claw_eval.runner.llm_client.time.sleep", lambda *_: None)

    result = llm_client.chat_with_usage("m", [{"role": "user", "content": "hi"}])
    assert result.attempts == 2
    assert calls["n"] == 2
    assert result.usage == {"prompt_tokens": 5, "completion_tokens": 5,
                            "total_tokens": 10}


def test_chat_return_type_unchanged(monkeypatch):
    _install_fake_litellm(monkeypatch, lambda **kw: _resp(
        text="hello", usage={"prompt_tokens": 1, "completion_tokens": 1,
                             "total_tokens": 2}))
    out = llm_client.chat("m", [{"role": "user", "content": "hi"}])
    assert out == "hello"
    assert isinstance(out, str)


# ============================ 2. dialogue trace ============================

def _persona(max_rounds=1) -> Persona:
    return Persona(
        id="p1", name="P1", personality_id="generic",
        description="测试用户", speaking_style="简短",
        scenario="接听电话", max_rounds=max_rounds,
    )


def test_dialogue_turn_llm_call_and_usage_summary(tmp_path, monkeypatch):
    def fake_chat_with_usage(model, messages, temperature=0.7, **kwargs):
        if model == "sim-model":
            return ChatResult(
                text="好的，明白了。[DONE]",
                usage={"prompt_tokens": 50, "completion_tokens": 10,
                      "total_tokens": 60},
                model_id="sim-model", attempts=1, latency_ms=3)
        return ChatResult(
            text="你好，我是站长。",
            usage={"prompt_tokens": 100, "completion_tokens": 20,
                  "total_tokens": 120},
            model_id="sut-model", attempts=1, latency_ms=5)

    monkeypatch.setattr("claw_eval.runner.llm_client.chat_with_usage",
                        fake_chat_with_usage)

    task = TaskDefinition(task_id="demo", prompt="你好")
    trace = tmp_path / "trace.jsonl"
    dialogue_loop.run_dialogue(
        task, _persona(max_rounds=1), sut_model="sut-model",
        simulator_model="sim-model", trace_path=trace)

    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    turn_events = [e for e in events if e["event"] == "turn"]
    # 开场白(SUT) + 用户一轮 + SUT 回应一轮
    assert len(turn_events) == 3
    assert turn_events[0]["llm_call"]["model_id"] == "sut-model"
    assert turn_events[1]["llm_call"]["model_id"] == "sim-model"
    assert turn_events[2]["llm_call"]["model_id"] == "sut-model"

    end = events[-1]
    assert end["event"] == "dialogue_end"
    summary = end["usage_summary"]
    # SUT 调用了两次(开场白 + 回应),用量应合计
    assert summary["sut"]["calls"] == 2
    assert summary["sut"]["calls_with_usage"] == 2
    assert summary["sut"]["prompt_tokens"] == 200
    assert summary["sut"]["completion_tokens"] == 40
    assert summary["sut"]["total_tokens"] == 240
    assert summary["sut"]["model_ids"] == ["sut-model"]
    # 用户模拟器只调用了一次(一轮就 [DONE])
    assert summary["simulator"]["calls"] == 1
    assert summary["simulator"]["prompt_tokens"] == 50
    assert summary["simulator"]["model_ids"] == ["sim-model"]

    # load_trace 应该照常工作,忽略 llm_call 这个新 key
    from claw_eval.runner.trace_io import load_trace
    _start, messages, _end = load_trace(trace)
    assert len(messages) == 3
    assert all(isinstance(m, TraceMessage) for m in messages)


def test_dialogue_error_path_still_has_usage_summary(tmp_path, monkeypatch):
    class StubSUTWithUsage:
        def __init__(self, *args, **kwargs):
            self.last_call = None

        def open_call(self):
            self.last_call = {
                "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                         "total_tokens": 15},
                "model_id": "sut-x", "attempts": 1, "latency_ms": 1,
            }
            return "你好"

        def respond(self, messages):
            return "不会执行到这里"

    class FailingSimulatorNoUsage:
        def __init__(self, *args, **kwargs):
            self.last_call = None

        def next(self, messages):
            raise RuntimeError("simulator unavailable")

    monkeypatch.setattr(dialogue_loop, "SUTAdapter", StubSUTWithUsage)
    monkeypatch.setattr(dialogue_loop, "UserSimulator", FailingSimulatorNoUsage)

    task = TaskDefinition(task_id="demo", prompt="你好")
    trace = tmp_path / "failed.jsonl"

    with pytest.raises(RuntimeError, match="simulator unavailable"):
        dialogue_loop.run_dialogue(
            task, _persona(), sut_model="stub", simulator_model="stub",
            trace_path=trace)

    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    end = events[-1]
    assert end["event"] == "dialogue_end"
    summary = end["usage_summary"]
    assert summary["sut"]["calls"] == 1
    assert summary["sut"]["calls_with_usage"] == 1
    assert summary["sut"]["prompt_tokens"] == 10
    assert summary["simulator"]["calls"] == 0
    assert summary["simulator"]["calls_with_usage"] == 0


# ============================ 3. judge llm_call / judge_usage ============================

def test_judge_result_has_llm_call(monkeypatch):
    def fake_chat_with_usage(model, messages, temperature=0.0, **kwargs):
        return ChatResult(
            text='{"score": 1.0, "reasoning": "ok", "evidence_turn_id": 2}',
            usage={"prompt_tokens": 30, "completion_tokens": 8,
                  "total_tokens": 38},
            model_id="judge-model", attempts=1, latency_ms=7)

    monkeypatch.setattr("claw_eval.graders.llm_judge.llm_client.chat_with_usage",
                        fake_chat_with_usage)

    judge = LLMJudge("judge-model")
    result = judge.evaluate("check text", "1: 你好\n2: 好的")
    assert result.llm_call == {
        "usage": {"prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38},
        "model_id": "judge-model", "attempts": 1, "latency_ms": 7,
        "cache_hit": False,
    }


_TASK_DIR = Path(__file__).parent / "fixtures" / "meituan_rider_task"


class _StubJudgeWithUsage:
    """固定用量的假评委 —— 用于验证 GradingResult.judge_usage 按调用次数汇总。"""

    PER_CALL_USAGE = {"prompt_tokens": 20, "completion_tokens": 5,
                      "total_tokens": 25}

    def __init__(self):
        self.n_calls = 0

    def evaluate(self, check: str, conversation: str, trigger: str = "") -> JudgeResult:
        self.n_calls += 1
        return JudgeResult(
            score=1.0, reasoning="stub", evidence_turn=None,
            llm_call={"usage": dict(self.PER_CALL_USAGE), "model_id": "judge-x",
                     "attempts": 1, "latency_ms": 1},
        )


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


def test_grading_result_judge_usage_summed_over_rubrics(tmp_path):
    from claw_eval.execution.runtime import grade_trace
    task = TaskDefinition.from_yaml(_TASK_DIR / "task.yaml")
    rubrics = load_rubrics(_TASK_DIR / "rubrics.yaml")
    judge = _StubJudgeWithUsage()

    result = grade_trace(_write_grading_trace(tmp_path / "c_t1.jsonl"), task, rubrics,
                         judge, tmp_path)

    n_triggered_llm_judge = sum(
        1 for rs in result.rubric_scores
        if rs.method == "llm_judge" and rs.triggered)
    assert n_triggered_llm_judge >= 2, "fixture 应该有 ≥2 条触发的 llm_judge rubric"
    assert judge.n_calls == n_triggered_llm_judge

    assert result.judge_usage is not None
    assert result.judge_usage["calls"] == n_triggered_llm_judge
    assert result.judge_usage["calls_with_usage"] == n_triggered_llm_judge
    assert result.judge_usage["prompt_tokens"] == 20 * n_triggered_llm_judge
    assert result.judge_usage["completion_tokens"] == 5 * n_triggered_llm_judge
    assert result.judge_usage["model_ids"] == ["judge-x"]


def test_judge_usage_counts_calls_without_usage_info(tmp_path):
    """评委没带回 llm_call(旧式 stub)时仍计调用数,用量记为未知。"""
    from claw_eval.execution.runtime import grade_trace

    class _Bare:
        def evaluate(self, check, conversation, trigger=""):
            return JudgeResult(score=1.0)

    task = TaskDefinition.from_yaml(_TASK_DIR / "task.yaml")
    rubrics = load_rubrics(_TASK_DIR / "rubrics.yaml")
    result = grade_trace(_write_grading_trace(tmp_path / "c_t1.jsonl"), task, rubrics,
                         _Bare(), tmp_path)
    assert result.judge_usage["calls"] >= 2
    assert result.judge_usage["calls_with_usage"] == 0


def test_grading_result_judge_usage_none_without_judge(tmp_path):
    from claw_eval.execution.runtime import grade_trace
    task = TaskDefinition.from_yaml(_TASK_DIR / "task.yaml")
    rubrics = load_rubrics(_TASK_DIR / "rubrics.yaml")
    result = grade_trace(_write_grading_trace(tmp_path / "c_t1.jsonl"), task, rubrics,
                         None, tmp_path)
    assert result.judge_usage is None


# ============================ 4. cost.usage_cost ============================

_PRICING_CNY = {"currency": "CNY", "input_per_mtok": 1.0, "output_per_mtok": 2.0,
                "cached_input_per_mtok": 0.2}


def _summary(calls=2, calls_with_usage=2, prompt=1000, completion=500, cached=200):
    return {"calls": calls, "calls_with_usage": calls_with_usage,
            "prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion, "reasoning_tokens": 0,
            "cached_prompt_tokens": cached, "attempts": calls,
            "model_ids": ["m"]}


def test_usage_cost_complete_with_cached_pricing():
    cost = usage_cost(_summary(), _PRICING_CNY)
    assert cost["status"] == "complete"
    assert cost["currency"] == "CNY"
    # (1000-200)*1.0 + 200*0.2 + 500*2.0, 每百万 token
    expected = (800 * 1.0 + 200 * 0.2 + 500 * 2.0) / 1_000_000
    assert cost["amount"] == pytest.approx(expected)


def test_usage_cost_partial_when_some_calls_missing_usage():
    cost = usage_cost(_summary(calls=3, calls_with_usage=2), _PRICING_CNY)
    assert cost["status"] == "partial"
    assert cost["amount"] is not None


def test_usage_cost_unknown_without_pricing():
    cost = usage_cost(_summary(), None)
    assert cost == {"amount": None, "currency": None, "status": "unknown"}


def test_usage_cost_unknown_without_usage():
    cost = usage_cost(_summary(calls=0, calls_with_usage=0, prompt=0,
                               completion=0, cached=0), _PRICING_CNY)
    assert cost["status"] == "unknown"
    assert cost["amount"] is None


def test_usage_cost_cached_rate_falls_back_to_input_rate():
    pricing = {"currency": "USD", "input_per_mtok": 3.0, "output_per_mtok": 6.0}
    cost = usage_cost(_summary(), pricing)
    # 没配 cached_input_per_mtok -> cached 按 input_per_mtok 算,等价于全按未缓存算
    expected = (1000 * 3.0 + 500 * 6.0) / 1_000_000
    assert cost["amount"] == pytest.approx(expected)


# ============================ 5. cost.summarize_run_cost ============================

def _write_trace(path: Path, sut_usage: dict | None, sim_usage: dict | None):
    lines = [
        {"event": "dialogue_start", "trace_id": "t", "task_id": "demo"},
        {"event": "turn", "turn": 1, "role": "assistant", "text": "hi"},
        {"event": "turn", "turn": 2, "role": "user", "text": "hi"},
        {"event": "dialogue_end", "turn_count": 2, "end_reason": "done",
         "usage_summary": {
             "sut": sut_usage or {"calls": 0, "calls_with_usage": 0,
                                  "prompt_tokens": 0, "completion_tokens": 0,
                                  "total_tokens": 0, "reasoning_tokens": 0,
                                  "cached_prompt_tokens": 0, "attempts": 0,
                                  "model_ids": []},
             "simulator": sim_usage or {"calls": 0, "calls_with_usage": 0,
                                        "prompt_tokens": 0, "completion_tokens": 0,
                                        "total_tokens": 0, "reasoning_tokens": 0,
                                        "cached_prompt_tokens": 0, "attempts": 0,
                                        "model_ids": []},
         }},
    ]
    path.write_text("\n".join(json.dumps(line, ensure_ascii=False)
                              for line in lines) + "\n", encoding="utf-8")


def test_summarize_run_cost_on_tmp_run_dir(tmp_path):
    run_dir = tmp_path / "traces" / "r1"
    run_dir.mkdir(parents=True)

    sut_usage_each = {"calls": 2, "calls_with_usage": 2, "prompt_tokens": 100,
                      "completion_tokens": 20, "total_tokens": 120,
                      "reasoning_tokens": 0, "cached_prompt_tokens": 0,
                      "attempts": 2, "model_ids": ["sut-model"]}
    sim_usage_each = {"calls": 1, "calls_with_usage": 1, "prompt_tokens": 50,
                      "completion_tokens": 10, "total_tokens": 60,
                      "reasoning_tokens": 0, "cached_prompt_tokens": 0,
                      "attempts": 1, "model_ids": ["sim-model"]}
    _write_trace(run_dir / "case1.jsonl", sut_usage_each, sim_usage_each)
    _write_trace(run_dir / "case2.jsonl", sut_usage_each, sim_usage_each)

    judge_usage_each = {"calls": 3, "calls_with_usage": 3, "prompt_tokens": 60,
                        "completion_tokens": 15, "total_tokens": 75,
                        "reasoning_tokens": 0, "cached_prompt_tokens": 0,
                        "attempts": 3, "model_ids": ["judge-model"]}
    for i in (1, 2):
        (run_dir / f"case{i}.result.json").write_text(
            json.dumps({"task_id": "demo", "judge_usage": judge_usage_each}),
            encoding="utf-8")

    cfg = {
        "sut": {"model": "sut-model", "pricing": _PRICING_CNY},
        "simulator": {"model": "sim-model", "pricing": _PRICING_CNY},
        "judge": {"model": "judge-model",
                 "pricing": {"currency": "USD", "input_per_mtok": 5.0,
                            "output_per_mtok": 10.0}},
    }
    summary = summarize_run_cost(run_dir, cfg)

    assert summary["dialogue_count"] == 2
    assert summary["case_count"] == 2
    assert summary["roles"]["sut"]["usage"]["prompt_tokens"] == 200   # 100*2 traces
    assert summary["roles"]["sut"]["usage"]["calls"] == 4             # 2*2
    assert summary["roles"]["sut"]["dialogues_missing_usage"] == 0
    assert summary["roles"]["simulator"]["usage"]["prompt_tokens"] == 100
    assert summary["roles"]["judge"]["usage"]["prompt_tokens"] == 120  # 60*2

    # sut/simulator 都是 CNY,judge 是 USD -> 不能相加,各自一个 key
    assert set(summary["total_cost_by_currency"].keys()) == {"CNY", "USD"}
    assert summary["roles"]["sut"]["cost"]["currency"] == "CNY"
    assert summary["roles"]["judge"]["cost"]["currency"] == "USD"


def test_summarize_run_cost_counts_missing_usage_dialogues(tmp_path):
    run_dir = tmp_path / "traces" / "r2"
    run_dir.mkdir(parents=True)
    # 没有 usage_summary 的 trace(比如老版本产的 / 全部调用失败)
    _write_trace(run_dir / "case1.jsonl", None, None)

    summary = summarize_run_cost(run_dir, {})
    assert summary["roles"]["sut"]["dialogues_missing_usage"] == 1
    assert summary["roles"]["sut"]["usage"]["calls"] == 0


# ============================ 6. manifest provider/api_key_env/family/pricing ============================

def _manifest_build(root: Path, cfg: dict) -> ExperimentManifest:
    task = root / "task"
    task.mkdir(exist_ok=True)
    (task / "task.yaml").write_text("task_id: demo\n", encoding="utf-8")
    source = root / "src" / "claw_eval"
    source.mkdir(parents=True, exist_ok=True)
    (source / "runtime.py").write_text("VERSION = 1\n", encoding="utf-8")
    return build_manifest(
        repo_root=root, task_dir=task, run_id="r1", task_id="demo",
        strategy="static", total=1, trials=1, concurrency=1, batch_size=1,
        coverage_target=1.0, patience=0, cfg=cfg)


def test_manifest_records_provider_family_pricing_without_leaking_key(
        tmp_path, monkeypatch):
    monkeypatch.setenv("SUT_TEST_KEY", "sentinel-secret-value")
    cfg = {
        "sut": {
            "model": "sut-model", "base_url": "https://sut.example.com",
            "api_key_env": "SUT_TEST_KEY", "family": "sut-family",
            "pricing": {"currency": "CNY", "input_per_mtok": 1.0,
                       "output_per_mtok": 2.0},
        },
        "judge": {"model": "judge-model"},
    }
    manifest = _manifest_build(tmp_path, cfg)

    sut_entry = manifest.models["sut"]
    assert sut_entry["provider"] == "https://sut.example.com"
    assert sut_entry["api_key_env"] == "SUT_TEST_KEY"
    assert sut_entry["family"] == "sut-family"
    assert sut_entry["pricing"] == {"currency": "CNY", "input_per_mtok": 1.0,
                                    "output_per_mtok": 2.0}

    path = save_manifest(manifest, tmp_path / "manifest.json")
    dumped = path.read_text(encoding="utf-8")
    assert "sentinel-secret-value" not in dumped
    assert "SUT_TEST_KEY" in dumped


def test_schema_1_manifest_still_loads(tmp_path):
    old = {
        "schema_version": 1,
        "run_id": "r1", "task_id": "demo", "created_at": "2026-01-01T00:00:00+00:00",
        "strategy": "static", "budget": {}, "execution": {},
        "models": {"sut": {"model": "sut-model", "temperature": 0.7}},
        "artifact_hashes": {}, "source_hash": "", "git_commit": None,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(old), encoding="utf-8")

    manifest = load_manifest(path)
    assert manifest.schema_version == 1
    assert manifest.models["sut"]["model"] == "sut-model"
    # 旧 schema 没有 provider/api_key_env/family/pricing,读出来就是没有这几个 key
    assert "provider" not in manifest.models["sut"]


# ============================ 7. CLI cost ============================

def _write_cli_project(root: Path) -> None:
    (root / "configs").mkdir(parents=True, exist_ok=True)
    import yaml
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "sut": {"model": "sut-model", "pricing": _PRICING_CNY},
        "simulator": {"model": "sim-model", "pricing": _PRICING_CNY},
        "judge": {"model": "judge-model", "pricing": _PRICING_CNY},
    }), encoding="utf-8")


def test_cli_cost_command_writes_json_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_ROOT", tmp_path)
    _write_cli_project(tmp_path)

    run_dir = tmp_path / "traces" / "myrun"
    run_dir.mkdir(parents=True)
    sut_usage = {"calls": 1, "calls_with_usage": 1, "prompt_tokens": 100,
                "completion_tokens": 20, "total_tokens": 120,
                "reasoning_tokens": 0, "cached_prompt_tokens": 0,
                "attempts": 1, "model_ids": ["sut-model"]}
    _write_trace(run_dir / "case1.jsonl", sut_usage, None)

    result = CliRunner().invoke(cli.app, ["cost", "--run", "myrun"])
    if result.exception is not None:
        raise result.exception.with_traceback(result.exc_info[2])
    assert result.exit_code == 0

    out_path = tmp_path / "reports" / "cost_myrun.json"
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["roles"]["sut"]["usage"]["prompt_tokens"] == 100
    assert payload["pricing_source"].startswith("config:")


def test_summarize_run_cost_skips_non_dialogue_jsonl_and_flags_partial(tmp_path):
    """planner_events.jsonl 不算对话;无 usage_summary 的旧 trace 让状态变 partial,
    平均值只按有用量的对话算。"""
    from claw_eval.experiment.cost import summarize_run_cost
    summary = {"calls": 2, "calls_with_usage": 2, "prompt_tokens": 100,
               "completion_tokens": 10, "total_tokens": 110, "attempts": 2,
               "model_ids": ["m"]}

    def trace(name, end_extra):
        (tmp_path / name).write_text(
            json.dumps({"event": "dialogue_start"}) + "\n"
            + json.dumps({"event": "dialogue_end", **end_extra}) + "\n",
            encoding="utf-8")

    trace("a_t1.jsonl", {"usage_summary": {"sut": summary, "simulator": summary}})
    trace("b_t1.jsonl", {})                      # 旧 trace:无 usage_summary
    (tmp_path / "planner_events.jsonl").write_text(
        json.dumps({"event": "wave_start"}) + "\n", encoding="utf-8")
    pricing = {"currency": "CNY", "input_per_mtok": 1.0, "output_per_mtok": 2.0}
    out = summarize_run_cost(tmp_path, {"sut": {"pricing": pricing}})

    assert out["dialogue_count"] == 2
    sut = out["roles"]["sut"]
    assert sut["dialogues_missing_usage"] == 1
    assert sut["cost"]["status"] == "partial"
    assert sut["per_dialogue_average"]["prompt_tokens"] == 100

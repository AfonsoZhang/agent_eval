"""按步骤/角色路由不同网关(base_url/api_key)的单测。

覆盖:
1. step_config 的优先级(step > fallback 角色 > 顶层 provider)+ key 解析 + family 透传。
2. run_dialogue 把 sut/simulator 各自的 endpoint 传到各自的 llm_client.chat_with_usage 调用。
3. LLMJudge 把自己的 endpoint 传到 chat_with_usage 调用。
4. llm_client.chat 在传入 per-call api_base 时仍会补 openai/ 前缀,并透传 api_key。
5. 抽取器函数(以 extract_rubrics 为例)把 api_base/api_key 转发给 llm_client.chat。
"""
from __future__ import annotations

import sys
import types

from claw_eval.execution.runtime import step_config, step_endpoint_warnings
from claw_eval.graders.llm_judge import LLMJudge
from claw_eval.models.persona import Persona
from claw_eval.models.task import TaskDefinition
from claw_eval.rubric.extractor import extract_rubrics
from claw_eval.runner import dialogue_loop
from claw_eval.runner.llm_client import ChatResult


# ============================ 1. step_config ============================

def test_step_config_precedence_step_over_fallback_over_provider(monkeypatch):
    monkeypatch.setenv("STEP_KEY", "step-secret")
    cfg = {
        "provider": {"base_url": "https://provider.example.com",
                     "api_key_env": "PROVIDER_KEY"},
        "judge": {"model": "judge-model", "base_url": "https://judge.example.com",
                 "api_key_env": "JUDGE_KEY"},
        "sut": {"model": "sut-model", "base_url": "https://step.example.com",
               "api_key_env": "STEP_KEY", "family": "step-family"},
    }
    out = step_config(cfg, "sut", fallback="judge")
    assert out["api_base"] == "https://step.example.com"
    assert out["api_key_env"] == "STEP_KEY"
    assert out["api_key"] == "step-secret"
    assert out["family"] == "step-family"


def test_step_config_falls_back_to_fallback_role_endpoint(monkeypatch):
    monkeypatch.setenv("JUDGE_KEY", "judge-secret")
    cfg = {
        "provider": {"base_url": "https://provider.example.com",
                     "api_key_env": "PROVIDER_KEY"},
        "judge": {"model": "judge-model", "base_url": "https://judge.example.com",
                 "api_key_env": "JUDGE_KEY", "family": "judge-family"},
        # recommend 没设自己的 model/base_url/api_key_env/family -> 整体沿用 judge(fallback)
        "recommend": {"temperature": 0.0},
    }
    out = step_config(cfg, "recommend", fallback="judge")
    assert out["api_base"] == "https://judge.example.com"
    assert out["api_key_env"] == "JUDGE_KEY"
    assert out["api_key"] == "judge-secret"
    assert out["family"] == "judge-family"


def test_step_config_falls_back_to_top_level_provider(monkeypatch):
    monkeypatch.setenv("PROVIDER_KEY", "provider-secret")
    cfg = {
        "provider": {"base_url": "https://provider.example.com",
                     "api_key_env": "PROVIDER_KEY"},
        "judge": {"model": "judge-model"},
        "sut": {"model": "sut-model"},
    }
    out = step_config(cfg, "sut", fallback="judge")
    assert out["api_base"] == "https://provider.example.com"
    assert out["api_key_env"] == "PROVIDER_KEY"
    assert out["api_key"] == "provider-secret"
    assert out["family"] is None


def test_step_config_missing_key_env_returns_none_key(monkeypatch):
    monkeypatch.delenv("MISSING_KEY", raising=False)
    cfg = {
        "provider": {"base_url": "https://provider.example.com",
                     "api_key_env": "PROVIDER_KEY"},
        "judge": {"model": "judge-model", "base_url": "https://judge.example.com",
                 "api_key_env": "MISSING_KEY"},
    }
    out = step_config(cfg, "judge")
    assert out["api_base"] == "https://judge.example.com"
    assert out["api_key"] is None

    warnings = step_endpoint_warnings(cfg)
    assert len(warnings) == 1
    assert "[judge]" in warnings[0]
    assert "MISSING_KEY" in warnings[0]


def test_step_config_uses_saved_api_key_when_env_missing(monkeypatch):
    monkeypatch.delenv("SAVED_KEY", raising=False)

    def fake_load_saved_api_key(key_env):
        assert key_env == "SAVED_KEY"
        return "sk-from-disk"

    monkeypatch.setattr(
        "claw_eval.execution.runtime.load_saved_api_key", fake_load_saved_api_key)

    cfg = {"judge": {"model": "judge-model", "base_url": "https://judge.example.com",
                     "api_key_env": "SAVED_KEY"}}
    out = step_config(cfg, "judge")
    assert out["api_key"] == "sk-from-disk"


def test_step_endpoint_warnings_silent_when_using_shared_provider(monkeypatch):
    monkeypatch.delenv("PROVIDER_KEY", raising=False)
    # provider 本身缺 key 由 configure_provider 自己警告,这里不重复报
    cfg = {
        "provider": {"base_url": "https://provider.example.com",
                     "api_key_env": "PROVIDER_KEY"},
        "sut": {"model": "sut-model"},
    }
    assert step_endpoint_warnings(cfg) == []


# ============================ 2. run_dialogue 路由 ============================

def test_run_dialogue_routes_sut_and_simulator_to_their_own_endpoint(
        tmp_path, monkeypatch):
    calls: list[dict] = []

    def fake_chat_with_usage(model, messages, temperature=0.7, **kwargs):
        calls.append({
            "model": model,
            "api_base": kwargs.get("api_base"),
            "api_key": kwargs.get("api_key"),
        })
        text = "好的，明白了。[DONE]" if model == "sim-model" else "你好，我是站长。"
        return ChatResult(text=text, usage=None, model_id=model,
                          attempts=1, latency_ms=0)

    monkeypatch.setattr("claw_eval.runner.llm_client.chat_with_usage",
                        fake_chat_with_usage)

    task = TaskDefinition(task_id="demo", prompt="你好")
    persona = Persona(
        id="p1", name="P1", personality_id="generic",
        description="测试用户", speaking_style="简短",
        scenario="接听电话", max_rounds=1,
    )
    trace = tmp_path / "trace.jsonl"

    dialogue_loop.run_dialogue(
        task, persona,
        sut_model="sut-model", simulator_model="sim-model",
        trace_path=trace,
        sut_api_base="https://sut.example.com", sut_api_key="sut-key",
        simulator_api_base="https://sim.example.com", simulator_api_key="sim-key",
    )

    sut_calls = [c for c in calls if c["model"] == "sut-model"]
    sim_calls = [c for c in calls if c["model"] == "sim-model"]
    assert sut_calls, "SUT 应该至少被调用一次(开场白)"
    assert sim_calls, "用户模拟器应该至少被调用一次"
    assert all(c["api_base"] == "https://sut.example.com" for c in sut_calls)
    assert all(c["api_key"] == "sut-key" for c in sut_calls)
    assert all(c["api_base"] == "https://sim.example.com" for c in sim_calls)
    assert all(c["api_key"] == "sim-key" for c in sim_calls)


def test_run_dialogue_defaults_endpoints_to_none_when_not_passed(
        tmp_path, monkeypatch):
    calls: list[dict] = []

    def fake_chat_with_usage(model, messages, temperature=0.7, **kwargs):
        calls.append({"api_base": kwargs.get("api_base"),
                      "api_key": kwargs.get("api_key")})
        text = "好的[DONE]" if model == "sim-model" else "你好"
        return ChatResult(text=text, usage=None, model_id=model,
                          attempts=1, latency_ms=0)

    monkeypatch.setattr("claw_eval.runner.llm_client.chat_with_usage",
                        fake_chat_with_usage)

    task = TaskDefinition(task_id="demo", prompt="你好")
    persona = Persona(
        id="p1", name="P1", personality_id="generic",
        description="测试用户", speaking_style="简短",
        scenario="接听电话", max_rounds=1,
    )
    dialogue_loop.run_dialogue(
        task, persona, sut_model="sut-model", simulator_model="sim-model",
        trace_path=tmp_path / "trace.jsonl",
    )
    assert all(c["api_base"] is None and c["api_key"] is None for c in calls)


# ============================ 3. LLMJudge 路由 ============================

def test_llm_judge_passes_its_own_endpoint(monkeypatch):
    captured = {}

    def fake_chat_with_usage(model, messages, temperature=0.0, **kwargs):
        captured["model"] = model
        captured["api_base"] = kwargs.get("api_base")
        captured["api_key"] = kwargs.get("api_key")
        return ChatResult(
            text='{"score": 1.0, "reasoning": "ok", "evidence_turn_id": 2}',
            usage=None, model_id=model, attempts=1, latency_ms=0)

    monkeypatch.setattr("claw_eval.graders.llm_judge.llm_client.chat_with_usage",
                        fake_chat_with_usage)

    judge = LLMJudge("judge-model", api_base="https://judge.example.com",
                     api_key="judge-key")
    result = judge.evaluate("check text", "1: 你好\n2: 好的")

    assert captured["model"] == "judge-model"
    assert captured["api_base"] == "https://judge.example.com"
    assert captured["api_key"] == "judge-key"
    assert result.score == 1.0
    assert result.evidence_turn == 2


# ============================ 4. llm_client.chat 前缀 + key 透传 ============================

def test_llm_client_chat_per_call_api_base_adds_openai_prefix_and_passes_key(
        monkeypatch):
    captured = {}

    def fake_completion(model, messages, temperature, max_tokens, **kwargs):
        captured["model"] = model
        captured["api_base"] = kwargs.get("api_base")
        captured["api_key"] = kwargs.get("api_key")

        message = types.SimpleNamespace(content="hi", reasoning_content="")
        choice = types.SimpleNamespace(message=message)
        return types.SimpleNamespace(choices=[choice])

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = fake_completion
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    from claw_eval.runner import llm_client

    # 确保没有全局默认网关干扰,per-call 值必须自己生效
    llm_client.configure(api_base=None, api_key=None)

    out = llm_client.chat(
        "some-model", [{"role": "user", "content": "hi"}],
        api_base="https://custom.example.com", api_key="custom-key")

    assert out == "hi"
    assert captured["model"] == "openai/some-model"
    assert captured["api_base"] == "https://custom.example.com"
    assert captured["api_key"] == "custom-key"


def test_llm_client_chat_without_api_base_keeps_model_as_is(monkeypatch):
    captured = {}

    def fake_completion(model, messages, temperature, max_tokens, **kwargs):
        captured["model"] = model
        captured["has_api_base"] = "api_base" in kwargs
        message = types.SimpleNamespace(content="hi", reasoning_content="")
        choice = types.SimpleNamespace(message=message)
        return types.SimpleNamespace(choices=[choice])

    fake_litellm = types.ModuleType("litellm")
    fake_litellm.completion = fake_completion
    monkeypatch.setitem(sys.modules, "litellm", fake_litellm)

    from claw_eval.runner import llm_client

    llm_client.configure(api_base=None, api_key=None)
    llm_client.chat("plain-model", [{"role": "user", "content": "hi"}])

    assert captured["model"] == "plain-model"
    assert captured["has_api_base"] is False


# ============================ 5. 抽取器转发 endpoint ============================

def test_extract_rubrics_forwards_api_base_and_key(monkeypatch):
    captured = {}

    _VALID = (
        "- id: opening.greeting\n"
        "  category: opening\n"
        "  dimension: completion\n"
        "  method: keyword\n"
        "  weight: 0.08\n"
        "  check: 开场白必含站长\n"
        "  params: {scope: first_assistant, keywords: [站长], mode: all}\n"
        "  confidence: 0.95\n"
    )

    def fake_chat(model, messages, temperature=0.0, **kwargs):
        captured["api_base"] = kwargs.get("api_base")
        captured["api_key"] = kwargs.get("api_key")
        return _VALID

    monkeypatch.setattr("claw_eval.rubric.extractor.llm_client.chat", fake_chat)

    task = TaskDefinition(task_id="t", prompt="P", variables={"X": 1})
    out = extract_rubrics(
        task, "fake-model", reasoning_effort="low",
        api_base="https://extract.example.com", api_key="extract-key")

    assert captured["api_base"] == "https://extract.example.com"
    assert captured["api_key"] == "extract-key"
    assert len(out) == 1


def test_step_with_own_model_does_not_inherit_fallback_endpoint():
    """sut 只配 model 时走顶层 provider,不能继承评委(fallback)的网关。"""
    from claw_eval.execution.runtime import step_config
    cfg = {
        "provider": {"base_url": "https://deepseek.example", "api_key_env": "DS_KEY"},
        "judge": {"model": "glm-5.2", "base_url": "https://glm.example",
                  "api_key_env": "GLM_KEY"},
        "sut": {"model": "deepseek-v4-flash"},
        "extract_rubric": {},
    }
    sut = step_config(cfg, "sut")
    assert sut["api_base"] == "https://deepseek.example"
    assert sut["api_key_env"] == "DS_KEY"
    # 没配 model 的步骤沿用评委模型,网关也须跟评委一致
    ext = step_config(cfg, "extract_rubric")
    assert ext["model"] == "glm-5.2"
    assert ext["api_base"] == "https://glm.example"

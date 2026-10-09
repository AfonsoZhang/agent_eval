"""多轮对话主循环:用户模拟器(骑手) ↔ SUT(站长),全程落 trace。"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from ..models.persona import Persona
from ..models.task import TaskDefinition
from ..models.trace import TraceMessage
from ..usage import summarize_calls
from ..user_simulator.simulator import UserSimulator
from .sut_adapter import SUTAdapter
from .trace_io import TraceWriter


def run_dialogue(task: TaskDefinition, persona: Persona,
                 sut_model: str, simulator_model: str,
                 trace_path: str | Path,
                 sut_temperature: float = 0.7,
                 simulator_temperature: float = 0.7,
                 sut_reasoning_effort: str | None = None,
                 simulator_reasoning_effort: str | None = None,
                 simulator_seed: int = 0,
                 sut_api_base: str | None = None,
                 sut_api_key: str | None = None,
                 simulator_api_base: str | None = None,
                 simulator_api_key: str | None = None,
                 prompt_variant: str | None = None) -> Path:
    """跑一通电话,trace 落盘,返回 trace 路径。

    外呼接通后由 SUT 主动说开场白；之后每轮为用户回应 → SUT 回应。
    用户走到终止状态后,SUT 仍再回应最后一句(用于捕捉「安抚后挂断」),
    然后结束。

    simulator_seed:用户模拟器掷骰(噪音命中)用的种子,保证可复现。
    sut_api_base/sut_api_key、simulator_api_base/simulator_api_key:
    SUT / 用户模拟器各自的网关覆盖(不同厂商),None 时退回全局默认网关。
    prompt_variant:本次跑的是哪个 Prompt 变体(tasks/<id>/variants/<name>.yaml
    的 name);None = 未裁剪的完整 Prompt。只落盘进 dialogue_start,不影响
    task.rendered_prompt() 实际喂给 SUT 的内容(那部分由调用方在传入 task 前
    就已经用 apply_prompt_variant 换好)。
    """
    trace_path = Path(trace_path)
    sut = SUTAdapter(sut_model, task.rendered_prompt(),
                     sut_temperature, sut_reasoning_effort,
                     api_base=sut_api_base, api_key=sut_api_key,
                     allow_conversation_end=task.conversation_policy.enabled)
    simulator = UserSimulator(simulator_model, persona,
                              simulator_temperature, simulator_reasoning_effort,
                              seed=simulator_seed,
                              api_base=simulator_api_base,
                              api_key=simulator_api_key)

    messages: list[TraceMessage] = []
    turn = 0
    end_reason = "max_rounds"
    end_action = None
    # 按角色收集每次 LLM 调用的 call_info(含 None,即「这轮没调 LLM」),
    # dialogue_end 落盘前汇总成 usage_summary;stub 适配器(单测里monkeypatch
    # 整个 SUTAdapter/UserSimulator 类)可能没有 last_call 属性,用 getattr 兜底。
    sut_calls: list[dict | None] = []
    simulator_calls: list[dict | None] = []

    def _usage_summary() -> dict:
        return {"sut": summarize_calls(sut_calls),
                "simulator": summarize_calls(simulator_calls)}

    def _unreached_probes() -> list[str]:
        observed = {m.probe_id for m in messages if m.role == "user" and m.is_probe}
        return [p.id for p in persona.probes if p.id not in observed]

    with TraceWriter(trace_path) as tw:
        tw.write({
            "event": "dialogue_start",
            "trace_id": uuid.uuid4().hex,
            "task_id": task.task_id,
            "persona_id": persona.id,
            "sut_model": sut_model,
            "simulator_model": simulator_model,
            "prompt_variant": prompt_variant,
            "conversation_policy": task.conversation_policy.model_dump(),
            "ts": datetime.now().isoformat(timespec="seconds"),
        })

        try:
            # 这是外呼场景。若让模拟用户先说，Opening Line 永远不会进入
            # trace，opening rubric 也会系统性得到 0 分。
            turn += 1
            try:
                opening_text = sut.open_call()
            finally:
                # A successful provider response can fail tool validation;
                # its billed usage must still be retained on the error path.
                sut_calls.append(getattr(sut, "last_call", None))
            opening = TraceMessage(
                turn=turn, role="assistant", text=opening_text,
                end_conversation=getattr(sut, "end_action", None),
            )
            messages.append(opening)
            tw.write({"event": "turn", **opening.model_dump(),
                      "llm_call": sut_calls[-1]})

            max_rounds = min(persona.max_rounds, task.max_rounds)
            # An erroneous tool call in the opening is still a model action
            # that must be recorded and graded, not silently repaired.
            if opening.end_conversation:
                end_action = opening.end_conversation
                end_reason = "sut_end_conversation"
            for _ in range(0 if end_action else max_rounds):
                # --- 骑手(用户模拟器)说 ---
                turn += 1
                user_text, state, done, probe_id = simulator.next(messages)
                simulator_calls.append(getattr(simulator, "last_call", None))
                um = TraceMessage(turn=turn, role="user", text=user_text,
                                  state=state, is_probe=probe_id is not None,
                                  probe_id=probe_id)
                messages.append(um)
                tw.write({"event": "turn", **um.model_dump(),
                          "llm_call": simulator_calls[-1]})

                # --- 站长(SUT)回应 ---
                turn += 1
                try:
                    sut_text = sut.respond(messages)
                finally:
                    sut_calls.append(getattr(sut, "last_call", None))
                am = TraceMessage(turn=turn, role="assistant", text=sut_text,
                                  end_conversation=getattr(sut, "end_action", None))
                messages.append(am)
                tw.write({"event": "turn", **am.model_dump(),
                          "llm_call": sut_calls[-1]})

                if am.end_conversation:
                    end_action = am.end_conversation
                    end_reason = "sut_end_conversation"
                    break
                if done:
                    end_reason = "done"
                    break
        except Exception as exc:
            # Keep failed traces structurally complete so report/migration code
            # can distinguish a failed call from a process killed mid-write.
            tw.write({
                "event": "dialogue_error",
                "error_type": type(exc).__name__,
                "message": str(exc)[:500],
            })
            tw.write({
                "event": "dialogue_end",
                "turn_count": turn,
                "end_reason": "error",
                "unreached_probe_ids": _unreached_probes(),
                "usage_summary": _usage_summary(),
            })
            raise
        else:
            tw.write({"event": "dialogue_end", "turn_count": turn,
                      "end_reason": end_reason,
                      "end_conversation": end_action.model_dump() if end_action else None,
                      "unreached_probe_ids": _unreached_probes(),
                      "usage_summary": _usage_summary()})

    return trace_path

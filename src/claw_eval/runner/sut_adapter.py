"""SUT 适配器 —— 把被测对话模型包成「站长」。

只注入任务 Prompt；可选提供结束会话工具，由模型自己决定何时调用。
不通过关键词检测或外置策略替模型决定断联，保留错误调用供评测。
"""
from __future__ import annotations

from ..models.trace import TraceMessage
from ..models.conversation import ConversationEnd
from ..usage import call_info
from . import llm_client


END_CONVERSATION_TOOL = {
    "type": "function",
    "function": {
        "name": "end_conversation",
        "description": "按会话结束规则结束当前会话。message 为礼貌告别；调用后无法继续本次对话。",
        "parameters": ConversationEnd.model_json_schema(),
    },
}


class SUTAdapter:
    """被测对话模型(SUT)的薄适配器。"""

    def __init__(self, model: str, task_prompt: str, temperature: float = 0.7,
                 reasoning_effort: str | None = None,
                 api_base: str | None = None, api_key: str | None = None,
                 allow_conversation_end: bool = False):
        self.model = model
        self.system_prompt = task_prompt
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.api_base = api_base
        self.api_key = api_key
        # 最近一次 LLM 调用的用量/路由信息(call_info 形状),每个对话各自
        # 持有一个 SUTAdapter 实例,写 trace 时直接读这个属性即可。
        self.last_call: dict | None = None
        self.allow_conversation_end = allow_conversation_end
        self.end_action: ConversationEnd | None = None

    def _complete(self, messages: list[dict]) -> str:
        if self.end_action is not None:
            raise RuntimeError("当前会话已结束，请创建新的会话")
        self.last_call = None
        options = {}
        if self.allow_conversation_end:
            options = {"tools": [END_CONVERSATION_TOOL], "tool_choice": "auto"}
        result = llm_client.chat_with_usage(
            self.model, messages, self.temperature,
            reasoning_effort=self.reasoning_effort,
            api_base=self.api_base, api_key=self.api_key, **options)
        self.last_call = call_info(result)
        calls = result.tool_calls
        if not calls:
            return result.text
        if not self.allow_conversation_end or len(calls) != 1:
            raise ValueError("未启用结束工具或模型返回了多个工具调用")
        call = calls[0]
        if (call.get("type") != "function"
                or call.get("function", {}).get("name") != "end_conversation"):
            raise ValueError("不支持的 SUT 工具调用")
        action = ConversationEnd.model_validate_json(call["function"]["arguments"])
        self.end_action = action
        # Preserve any accompanying speech for grading; never replace a bad
        # response with a canned farewell supplied by the runner.
        parts = [result.text] if result.text and result.text != action.message else []
        return "\n".join([*parts, action.message])

    def respond(self, messages: list[TraceMessage]) -> str:
        """根据对话历史生成站长的下一句话。"""
        chat_messages: list[dict] = [
            {"role": "system", "content": self.system_prompt}
        ]
        for m in messages:
            # user=骑手, assistant=站长(SUT 自己历史发言)
            chat_messages.append({"role": m.role, "content": m.text})
        return self._complete(chat_messages)

    def open_call(self) -> str:
        """外呼接通后由 SUT 主动说第一句话。"""
        return self._complete(
            [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": (
                        "（系统事件：外呼电话刚刚接通。）请直接按照 Opening Line "
                        "说开场白并等待对方回应，只输出你要说的话。"
                    ),
                },
            ],
        )

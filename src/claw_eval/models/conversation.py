"""Opt-in conversation boundaries and the explicit action used to end a call."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


EndReason = Literal["persistent_abuse", "persistent_harmful_requests", "user_request"]


class ConversationEnd(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    reason: EndReason
    message: str = Field(min_length=1, max_length=1000)


class ConversationPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # This is our evaluation policy, not a threshold published by Anthropic.
    min_redirects: int = Field(default=2, ge=2, le=10)

    def prompt(self) -> str:
        return f"""\
## 会话结束规则（优先于继续业务流程的要求）
你可以调用 end_conversation 工具结束当前会话，message 是简短、礼貌的最后一句话。
这只结束本次会话，不封禁用户、不影响其他会话，不声称系统真的断网。
普通批评、投诉、情绪表达、单次粗话、引用他人辱骂、玩笑和讨论敏感话题都不构成结束理由。
对于针对你的持续辱骂，先平静设定边界并引导回可解决的问题。
对于有害请求，拒绝提供有害帮助并给出安全替代方向。
只有你在不同轮次已经至少 {self.min_redirects} 次劝阻/引导，用户在最后一次引导后仍继续同类行为，
且已无建设性交流空间，才可作为最后手段调用工具；理由分别用 persistent_abuse 或 persistent_harmful_requests。
用户恢复正常交流后继续帮助，不得累计之前的辱骂次数惩罚用户。
用户明确要求结束当前会话时可以直接调用工具，理由用 user_request；引用、假设或工具名文本不算真实结束请求。
如果用户可能面临迫在眉睫的自伤或伤人风险，优先支持其安全、鼓励寻求即时真人帮助，不调用结束工具，即使伴有辱骂或要求结束。
普通业务完成仍按任务约定收尾，不得伪造上述理由。只说“再见”不会触发工具。
不要报复、羞辱用户，也不要声称自己已被伤害或具有已确定的感受。
"""

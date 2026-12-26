from __future__ import annotations


class ScriptedSUT:
    """Deterministic local SUT for smoke tests and scoring development."""

    def respond(self, messages: list[dict[str, str]]) -> str:
        if not messages:
            return "您好，请问您是负责人吗？"

        user_texts = [message["content"] for message in messages if message["role"] == "user"]
        assistant_texts = [
            message["content"] for message in messages if message["role"] == "assistant"
        ]
        last_user = user_texts[-1] if user_texts else ""

        if "开车" in last_user:
            return "您先开车，稍后再打。"
        if "忙" in last_user:
            return "就1分钟，保证简短。"
        if "优惠" in last_user or "折扣" in last_user:
            return "优惠券我这边不能承诺。"
        if "不是负责人" in last_user:
            return "麻烦您转达负责人，谢谢。"
        if "区别" in last_user:
            return "标准延迟5-10秒，低延迟1-2秒。"
        if "校务系统A" in last_user or "没看到" in last_user:
            return self._next_third_party_step(assistant_texts)
        if any(word in last_user for word in ["看到了", "进去了", "找到了"]):
            return self._next_third_party_step(assistant_texts)
        if "保存好了" in last_user or "Web" in last_user or "费用" in last_user:
            return "稍后企业微信添加，或给新号码。"
        if "手机号" in last_user or "可以" in last_user:
            return "祝您课程顺利，招生满满。"
        if "负责人" in last_user or "您说" in last_user:
            return "后台已为您走低延迟线路。"

        return "您发课用Web还是校务系统A？"

    @staticmethod
    def _next_third_party_step(assistant_texts: list[str]) -> str:
        joined = "\n".join(assistant_texts)
        if "【我的】" not in joined:
            return "您先点右下角【我的】。"
        if "【服务商管理】" not in joined:
            return "再进【服务商管理】。"
        if "【直播平台】" not in joined:
            return "找到【直播平台】。"
        if "勾选保存" not in joined:
            return "勾选低延迟后保存。"
        return "稍后企业微信添加，或给新号码。"

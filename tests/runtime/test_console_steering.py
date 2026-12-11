"""实时引导：执行中输入一行指令 → 步边界注入 user 消息引导智能体。"""

from __future__ import annotations

import os
from io import StringIO

import pytest
from rich.console import Console

from sn_agent.console import ConsoleHook, drain_pending_stdin_lines
from sn_agent.runtime.hook import AgentHookContext

pytestmark = pytest.mark.usefixtures("action_executor_only")


def _console() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, width=120, force_terminal=False), buf


class TestDrainStdin:
    def test_reads_all_complete_lines_at_once(self):
        r, w = os.pipe()
        try:
            os.write(w, "去扬州找铁匠\n再看看地图\n".encode())
            assert drain_pending_stdin_lines(r) == ["去扬州找铁匠", "再看看地图"]
            assert drain_pending_stdin_lines(r) == []  # 已取空
        finally:
            os.close(r)
            os.close(w)

    def test_empty_and_whitespace_lines_dropped(self):
        r, w = os.pipe()
        try:
            os.write(w, "\n   \n有效指令\n".encode())
            assert drain_pending_stdin_lines(r) == ["有效指令"]
        finally:
            os.close(r)
            os.close(w)


class TestSteeringHook:
    async def test_injects_user_message_and_echoes(self):
        console, buf = _console()
        feeds = [["先去客栈休息"], []]
        hook = ConsoleHook(console, steering_input=lambda: feeds.pop(0) if feeds else [])
        ctx = AgentHookContext(iteration=1, messages=[{"role": "system", "content": "s"}])

        await hook.before_iteration(ctx)   # 有输入 → 注入
        await hook.before_iteration(ctx)   # 无输入 → 不注入
        hook.stop()

        users = [m for m in ctx.messages if m.get("role") == "user"]
        assert len(users) == 1
        assert "先去客栈休息" in users[0]["content"]
        assert "[用户实时引导]" in users[0]["content"]
        out = buf.getvalue()
        assert "已注入引导" in out and "先去客栈休息" in out
        # 提示行只显示一次
        assert out.count("实时引导任务") == 1

    async def test_disabled_when_no_steering_source(self):
        console, buf = _console()
        # pytest 下 stdin 非 tty → 默认关闭；显式传 None 走同一路径
        hook = ConsoleHook(console)
        ctx = AgentHookContext(iteration=1, messages=[])
        await hook.before_iteration(ctx)
        hook.stop()
        assert ctx.messages == []
        assert "实时引导" not in buf.getvalue()


class TestSteeringReachesLLM:
    async def test_next_llm_call_sees_injected_guidance(self, tmp_path, monkeypatch):
        """全链路：步1执行后用户输入 → 步2的 LLM 请求里包含引导消息。"""
        import json as _json
        from unittest.mock import MagicMock

        from sn_agent.config.schema import Config
        from sn_agent.runtime.providers.base import LLMResponse, ToolCallRequest

        def _decision(wm, trailing=""):
            payload = _json.dumps({"working_memory": wm, "reasoning": ""},
                                  ensure_ascii=False)
            return f"```json\n{payload}\n```\n{trailing}"

        seen_payloads: list[list[dict]] = []
        responses = [
            LLMResponse(content=_decision("忙"), usage={}, tool_calls=[
                ToolCallRequest(id="c1", name="exec", arguments={"command": "echo hi"}),
            ]),
            LLMResponse(content=_decision("完成", trailing="收工"), tool_calls=[], usage={}),
        ]
        calls = {"n": 0}

        async def chat_with_retry(*, messages, **kwargs):
            seen_payloads.append([dict(m) for m in messages])
            resp = responses[min(calls["n"], len(responses) - 1)]
            calls["n"] += 1
            return resp

        provider = MagicMock()
        provider.chat_with_retry = chat_with_retry
        from sn_agent.runtime.providers import factory as provider_factory
        monkeypatch.setattr(provider_factory, "make_provider", lambda config: provider)

        config = Config()
        config.agents.defaults.workspace = str(tmp_path / "ws")
        config.agents.defaults.data_dir = str(tmp_path / "data")

        console, _ = _console()
        feeds = [[], ["改去北大街"]]  # 步1无输入；步2边界注入
        hook = ConsoleHook(console, steering_input=lambda: feeds.pop(0) if feeds else [])

        from sn_agent.runtime.agent import run_task
        await run_task("测试任务", config=config, session_id="steer-e2e", hook=hook)

        # 第二次 LLM 调用的消息里必须有实时引导
        assert len(seen_payloads) >= 2
        second = seen_payloads[1]
        guided = [m for m in second
                  if m.get("role") == "user" and "改去北大街" in str(m.get("content"))]
        assert guided, "第二次 LLM 请求应包含注入的实时引导消息"


class TestStdinIsParsedNotStripped:
    """终端应答与用户输入走同一个队列，必须解析、不能只做剥离。

    实证：渲染层向终端查询光标位置（ESC[6n），终端把应答 ESC[47;10R 写回 stdin，
    被原样注入为 ``[用户实时引导] \x1b[47;10R``——一次 run 里出现 14 次。
    而剥离路线有固有缺陷：序列会分多次到达（``\x1b`` / ``[47`` / ``;10R``），
    单次读到的内容上做正则接不住；``\x1bOP``（F1）还会漏出一个 ``P``。
    """

    def _feed(self, *chunks: str) -> list[str]:
        from sn_agent.console import StdinLineBuffer

        buffer = StdinLineBuffer()
        lines: list[str] = []
        for chunk in chunks:
            lines.extend(buffer.feed(chunk))
        return lines

    def test_terminal_replies_are_dropped(self):
        assert self._feed("\x1b[47;10R\n") == []          # 光标位置应答
        assert self._feed("\x1b[?1;2c\n") == []           # 设备属性应答
        assert self._feed("\x1b]0;title\x07\n") == []     # OSC 标题应答
        assert self._feed("\x1bOP\n") == []               # 功能键 F1

    def test_a_reply_split_across_reads_is_still_dropped(self):
        """序列分块到达是常态，正是剥离路线接不住的情形。"""
        assert self._feed("\x1b", "[47", ";10R\n") == []

    def test_real_input_survives(self):
        assert self._feed("先看服务器返回什么\n") == ["先看服务器返回什么"]
        assert self._feed("第一条\n第二条\n") == ["第一条", "第二条"]

    def test_input_typed_alongside_a_reply_survives(self):
        assert self._feed("\x1b[47;10R先停一下\n") == ["先停一下"]

    def test_a_bracketed_paste_becomes_one_message(self):
        """粘贴一段多行引导应注入为一条，而不是被切成三条。"""
        pasted = self._feed("\x1b[200~改用 write_stdin\n先读原始回应\n再决定\x1b[201~\n")
        assert pasted == ["改用 write_stdin\n先读原始回应\n再决定"]

    def test_a_paste_split_across_reads_is_reassembled(self):
        pasted = self._feed("\x1b[200~第一段\n", "第二段\x1b[201~\n")
        assert pasted == ["第一段\n第二段"]

    def test_an_unterminated_line_waits_for_the_rest(self):
        from sn_agent.console import StdinLineBuffer

        buffer = StdinLineBuffer()
        assert buffer.feed("半行") == []
        assert buffer.feed("续完\n") == ["半行续完"]

    def test_escape_followed_by_a_typed_character_keeps_the_character(self):
        """终端里这是 Alt+字符；对引导文本来说，取那个字符才是对的。"""
        assert self._feed("\x1b", "x\n") == ["x"]

    def test_a_truncated_reply_does_not_swallow_the_text_after_it(self):
        """被截断的应答后面紧跟真实输入时，只丢应答，不能吃掉输入的首字符。"""
        assert self._feed("\x1b[", "继续干活\n") == ["继续干活"]

    def test_a_never_completing_fragment_is_dropped_after_the_ttl(self, monkeypatch):
        """半截序列若永远等不到后续，不能一直滞留在缓冲里。"""
        import sn_agent.console as console_module

        clock = [0.0]
        monkeypatch.setattr(console_module.time, "monotonic", lambda: clock[0])
        buffer = console_module.StdinLineBuffer()
        assert buffer.feed("\x1b") == []
        assert buffer._pending == "\x1b"
        clock[0] = console_module._INCOMPLETE_ESCAPE_TTL + 1
        buffer.feed("")
        assert buffer._pending == ""


class TestStatusBarShowsCriteriaState:
    """底栏要显示判据观测情况，而不只是步数。

    实证：一次 885 步、5 小时的 run 跑完才发现 ``exp`` 的 observation_count 全程
    为 0——而那是任务能否完成的唯一前提。这些数此前只存在于 transitions.jsonl。
    """

    def _hook_with(self, contract):
        from sn_agent.console import ConsoleHook
        from sn_agent.runtime.agent import AgentSession

        holder = type("S", (), {"contract_status_line": AgentSession.contract_status_line})()
        holder._completion_contract = contract
        hook = ConsoleHook()
        hook.runtime_status = holder.contract_status_line
        return hook

    def _contract(self):
        from sn_agent.runtime.completion_contract import CompletionContract

        return CompletionContract.from_task_text(
            # 198.51.100.10 为 RFC 5737 测试占位 IP
            "mud游戏服务 198.51.100.10  6666 创建一个账号，经验增长到10000"
        )

    def _observe(self, contract, raw):
        from sn_agent.runtime.observation import GENERIC_EXEC, observation_envelope

        contract.observe(
            observation_envelope(raw + "\n\nExit code: 0", source=GENERIC_EXEC), step=1,
        )

    def test_never_measured_criteria_are_called_out(self):
        assert "exp 未测" in self._hook_with(self._contract()).status_summary()

    def test_a_stagnant_reading_shows_its_repeat_count(self):
        contract = self._contract()
        hook = self._hook_with(contract)
        for raw in ('{"exp": 0}', '{"exp": 0.0}', '{"exp": 0}'):
            self._observe(contract, raw)
        assert "exp 0(×3未变)" in hook.status_summary()

    def test_a_satisfied_criterion_is_ticked(self):
        contract = self._contract()
        hook = self._hook_with(contract)
        self._observe(contract, '{"exp": 12000, "account_created": true}')
        summary = hook.status_summary()
        assert "exp ✓" in summary and "account_created ✓" in summary

    def test_the_bar_survives_a_missing_or_broken_status_source(self):
        from sn_agent.console import ConsoleHook

        assert "step 0" in ConsoleHook().status_summary()
        broken = ConsoleHook()
        broken.runtime_status = lambda: 1 / 0
        assert "step 0" in broken.status_summary()

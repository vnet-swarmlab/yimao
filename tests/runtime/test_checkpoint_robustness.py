"""执行内核鲁棒性：二进制/畸形工具输出不得掀翻整轮任务（真实事故修复）。

真实事故：`nc` 拿到 telnet 二进制协商字节，checkpoint 落盘时旧 `_redact`
（序列化 JSON→正则替换→重解析）被贪婪凭据值组吃掉结构性引号 → json.loads
崩溃 → 整个任务中断。修复：redact_tree 逐字符串值脱敏（结构安全）+ checkpoint
回调守卫（非致命）。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from sn_agent.runtime.checkpoint import CheckpointStore
from sn_agent.runtime.runner import AgentRunner


class TestRedactRobustness:
    def test_structure_breaking_content_does_not_crash(self):
        # 贪婪 KV 值组曾吃掉收尾 "}" → 旧实现 json.loads 崩溃
        out = CheckpointStore._redact({"a": "token=abc"})
        assert out == {"a": "token=[REDACTED]"}

    def test_binary_control_chars_pass_through_and_redact(self):
        payload = {"output": "\x18\x1f'V pwd:123456", "n": {"k": 'password=x"}'}}
        out = CheckpointStore._redact(payload)
        assert "123456" not in str(out) and "[REDACTED]" in out["output"]
        assert out["n"]["k"] == "password=[REDACTED]"  # 嵌套也脱敏、结构不坏

    def test_append_with_binary_payload_roundtrips(self, tmp_path):
        store = CheckpointStore(tmp_path)
        rec = store.append(
            {"phase": "exec", "iteration": 1, "output": "\x18\x1f telnet token=abc\"}"},
            working_memory="wm pwd:123456", goal_state={"g": "user/123456"}, segment_id="s1",
        )
        assert rec.sequence == 1
        assert len(store.all()) == 1  # 回读成功，未崩


class TestCheckpointCallbackGuard:
    async def test_emit_checkpoint_survives_callback_error(self):
        runner = AgentRunner(MagicMock())

        async def boom(_payload):
            raise ValueError("持久化炸了")

        spec = SimpleNamespace(checkpoint_callback=boom, session_key="t")
        # 非致命：不应抛出，react 循环照常推进
        await runner._emit_checkpoint(spec, {"phase": "x"})

    async def test_emit_checkpoint_noop_without_callback(self):
        runner = AgentRunner(MagicMock())
        spec = SimpleNamespace(checkpoint_callback=None, session_key="t")
        await runner._emit_checkpoint(spec, {"phase": "x"})

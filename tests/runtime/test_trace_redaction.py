"""S0.1 落盘脱敏集成测试：history.jsonl / transcript / memory.md 三个 chokepoint。

验证：落盘副本被脱敏，但调用方内存中的对象/实时 run 状态不受影响。
"""

from sn_agent.runtime.trace import AgentStep, TraceRecorder, TranscriptWriter
from sn_agent.runtime.working_memory import WorkingMemoryStore
from sn_agent.utils.redaction import REDACTED


def test_append_step_redacts_history_but_not_input_object(tmp_path):
    recorder = TraceRecorder(tmp_path)
    step = AgentStep(
        step=1,
        timestamp="t",
        action="connect user password=hunter2",
        reasoning="用密码登录",
        working_memory="记住 password=hunter2 以便重连",
        environment_response="欢迎回来",
    )
    recorder.append_step(step)

    on_disk = (tmp_path / "history.jsonl").read_text(encoding="utf-8")
    assert "hunter2" not in on_disk
    assert REDACTED in on_disk
    # 调用方内存中的 AgentStep 不被改动（实时 run 仍持有真实凭据）
    assert step.action == "connect user password=hunter2"
    assert step.working_memory == "记住 password=hunter2 以便重连"


def test_transcript_write_redacts(tmp_path):
    writer = TranscriptWriter(tmp_path, "sess1")
    writer.write("user", "登录信息 token=abcDEF123456 请保密")
    on_disk = writer.path.read_text(encoding="utf-8")
    assert "abcDEF123456" not in on_disk
    assert REDACTED in on_disk


def test_working_memory_persist_redacts_file_but_keeps_live_state(tmp_path):
    store = WorkingMemoryStore(tmp_path)
    store.update("当前进度：已连服。password=hunter2 用于重连。", step=1)

    memory_md = (tmp_path / "memory.md").read_text(encoding="utf-8")
    assert "hunter2" not in memory_md
    assert REDACTED in memory_md
    # 内存实时状态保留完整凭据
    assert "hunter2" in store.current


def test_recover_returns_redacted_working_memory(tmp_path):
    recorder = TraceRecorder(tmp_path)
    recorder.append_step(AgentStep(
        step=3, timestamp="t", action="look", reasoning="",
        working_memory="进度正常；api_key=sk-abcdef0123456789XY",
        environment_response="你在广场上。",
    ))
    recovered, max_step = WorkingMemoryStore.recover(tmp_path)
    assert max_step == 3
    # 恢复得到的是脱敏后的 working memory：非敏感内容保留，密钥被替换
    assert "进度正常" in recovered
    assert "sk-abcdef0123456789XY" not in recovered
    assert REDACTED in recovered

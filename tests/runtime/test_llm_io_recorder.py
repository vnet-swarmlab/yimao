"""LLM I/O 记录器与重试链测试（设计 §10）。

覆盖：完整保留 / 截断 / 脱敏 / 隔离目录 / tools 指纹 / 无侵入 / attempts 重试链。
"""

from __future__ import annotations

import types

import pytest

import sn_agent.runtime.llm_io_recorder as mod
from sn_agent.runtime.llm_io_recorder import LLMIORecorder
from sn_agent.runtime.providers.base import LLMProvider, LLMResponse, ToolCallRequest


@pytest.fixture
def recorder_factory(tmp_path, monkeypatch):
    """把 get_runtime_subdir 指向临时目录，返回构造 recorder 的工厂。"""

    def _fake_subdir(name: str):
        p = tmp_path / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    monkeypatch.setattr(mod, "get_runtime_subdir", _fake_subdir)

    created: list[LLMIORecorder] = []

    def _make(session_id="sess1", **kw):
        rec = LLMIORecorder(session_id, **kw)
        created.append(rec)
        return rec

    yield _make, tmp_path
    for rec in created:
        rec.close()


def _sample_response(**over):
    base = dict(
        content="hello world",
        reasoning_content="思考过程...",
        finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 5},
    )
    base.update(over)
    return LLMResponse(**base)


def _submit_one(rec, **over):
    payload = dict(
        iteration=3,
        label="turn",
        model="kimi-k2",
        streaming=False,
        endpoint="api.host/v1/chat/completions",
        ts_start="2026-07-22T06:12:00Z",
        ts_end="2026-07-22T06:12:02Z",
        duration_ms=1830,
        messages=[
            {"role": "system", "content": "你是助手。api_key=SECRETVALUE1234567"},
            {"role": "user", "content": "帮我看下"},
        ],
        tools=[{"type": "function", "function": {"name": "bash", "description": "执行 shell"}}],
        params={"temperature": 0.6, "max_tokens": 4096, "reasoning_effort": "medium"},
        response=_sample_response(),
    )
    payload.update(over)
    rec.submit(**payload)


def test_writes_readable_full_content(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    _submit_one(rec)
    rec.close()
    text = rec.path.read_text(encoding="utf-8")
    # 可读结构
    assert "CALL" in text and "REQUEST" in text and "RESPONSE" in text
    assert "AGENT iter=3  action=final_answer" in text
    # 完整保留交互内容
    assert "hello world" in text
    assert "思考过程..." in text
    assert "帮我看下" in text
    assert "bash" in text
    assert "temperature=0.6" in text
    assert "protocol  │ reasoning_content=present chars=7 thinking_blocks=0" in text


def test_records_replay_state_shape_without_request_reasoning_body(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    _submit_one(rec, messages=[{
        "role": "assistant",
        "content": None,
        "reasoning_content": "opaque-request-secret",
        "thinking_blocks": [{"type": "thinking", "signature": "sig"}],
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "probe", "arguments": "{}"},
        }],
    }])
    rec.close()
    text = rec.path.read_text(encoding="utf-8")

    assert (
        "replay_state reasoning_content=present chars=21 thinking_blocks=1"
        in text
    )
    assert "opaque-request-secret" not in text


def test_records_missing_reasoning_on_tool_response(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    _submit_one(rec, response=LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id="call-1", name="probe", arguments={})],
        finish_reason="tool_calls",
        reasoning_content=None,
    ))
    rec.close()
    text = rec.path.read_text(encoding="utf-8")

    assert "protocol  │ reasoning_content=absent thinking_blocks=0" in text


def test_redacts_secrets(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    _submit_one(rec)
    rec.close()
    text = rec.path.read_text(encoding="utf-8")
    assert "SECRETVALUE1234567" not in text
    assert "[REDACTED]" in text


def test_truncates_pathological_field(recorder_factory):
    make, _ = recorder_factory
    rec = make(max_field_bytes=1024)  # 构造器下限即 1024
    huge = "x" * 5000
    _submit_one(rec, messages=[{"role": "user", "content": huge}])
    rec.close()
    text = rec.path.read_text(encoding="utf-8")
    assert "TRUNCATED 5000→1024 bytes" in text
    assert "x" * 5000 not in text  # 原始巨块未整体落盘


def test_isolated_directory(recorder_factory):
    make, tmp_path = recorder_factory
    rec = make("mysession")
    _submit_one(rec)
    rec.close()
    # 落在独立 llm_io/ 子目录，绝不进 runs/
    assert rec.path == tmp_path / "llm_io" / "mysession.log"
    assert rec.path.exists()
    assert not (tmp_path / "runs").exists()


def test_tools_ref_after_first(recorder_factory):
    make, _ = recorder_factory
    rec = make(record_tools="ref-after-first")
    _submit_one(rec)
    _submit_one(rec)  # 同样的 tools
    rec.close()
    text = rec.path.read_text(encoding="utf-8")
    assert "tools: full(1)" in text          # 首轮完整
    assert "tools: ref sha1:" in text         # 次轮仅指纹引用


def test_write_failure_does_not_raise(recorder_factory, monkeypatch):
    """无侵入关键守卫：渲染/写盘抛异常必须被吞，close 正常返回。"""
    make, _ = recorder_factory
    rec = make()

    def _boom(_item):
        raise RuntimeError("boom")

    monkeypatch.setattr(rec, "_format", _boom)
    _submit_one(rec)  # 不应抛
    rec.close()       # 不应抛
    # 渲染失败 → 未写文件
    assert not rec.path.exists()


# ---------------------------------------------------------------- 重试链 attempts
class _ScriptedProvider(LLMProvider):
    def __init__(self, responses):
        super().__init__()
        self._responses = list(responses)
        self.calls = 0

    async def chat(self, *args, **kwargs) -> LLMResponse:
        self.calls += 1
        return self._responses.pop(0)

    def get_default_model(self) -> str:
        return "test-model"


@pytest.mark.asyncio
async def test_llmresponse_attempts_records_retry_chain(monkeypatch):
    async def _fake_sleep(*_a, **_k):
        return None

    monkeypatch.setattr("sn_agent.runtime.providers.base.asyncio.sleep", _fake_sleep)

    provider = _ScriptedProvider([
        LLMResponse(content="429 rate limit", finish_reason="error"),
        LLMResponse(content="ok"),
    ])
    resp = await provider.chat_with_retry(messages=[{"role": "user", "content": "hi"}])
    assert resp.finish_reason == "stop"
    assert len(resp.attempts) == 2
    assert resp.attempts[0]["finish_reason"] == "error"
    assert "429" in (resp.attempts[0]["content_head"] or "")
    assert resp.attempts[1]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_llmresponse_attempts_empty_on_single_success():
    provider = _ScriptedProvider([LLMResponse(content="ok")])
    resp = await provider.chat_with_retry(messages=[{"role": "user", "content": "hi"}])
    assert len(resp.attempts) == 1
    assert resp.attempts[0]["finish_reason"] == "stop"


# ------------------------------------------------------------- runner 装配契约
class _Capture:
    def __init__(self):
        self.submitted: list[dict] = []

    def submit(self, **payload):
        self.submitted.append(payload)


def test_runner_record_submits_expected_fields():
    import time as _t

    from sn_agent.runtime.runner import AgentRunner

    cap = _Capture()
    runner = AgentRunner(provider=object(), io_recorder=cap)
    spec = types.SimpleNamespace(model="kimi-k2")
    kwargs = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "temperature": 0.6, "max_tokens": 4096, "reasoning_effort": "medium",
    }
    resp = _sample_response()
    runner._record_llm_io(
        spec, kwargs, resp, False,
        iteration=7, label="turn", t0=_t.monotonic(), ts_start="t0",
    )
    assert len(cap.submitted) == 1
    p = cap.submitted[0]
    assert p["model"] == "kimi-k2" and p["iteration"] == 7 and p["label"] == "turn"
    assert p["params"] == {"temperature": 0.6, "max_tokens": 4096, "reasoning_effort": "medium"}
    assert p["response"] is resp


def test_runner_record_noop_when_disabled():
    import time as _t

    from sn_agent.runtime.runner import AgentRunner

    runner = AgentRunner(provider=object(), io_recorder=None)
    # io_recorder=None → 直接短路，不抛异常
    runner._record_llm_io(
        types.SimpleNamespace(model="m"), {}, _sample_response(), False,
        iteration=0, label="turn", t0=_t.monotonic(), ts_start="t0",
    )


class TestIncrementalMessages:
    """messages 前缀去重:防 O(N²) 历史复读(实测 445MB/晚的根源)。"""

    def _msgs(self, n):
        return [{"role": "user", "content": f"历史消息内容第{i}号"} for i in range(1, n + 1)]

    def test_prefix_unchanged_renders_only_new(self, recorder_factory):
        make, _ = recorder_factory
        rec = make()
        _submit_one(rec, messages=self._msgs(3))
        _submit_one(rec, messages=self._msgs(5))  # 前缀相同 + 2 条新增
        rec.close()
        text = rec.path.read_text(encoding="utf-8")
        blocks = text.split("CALL  seq=")
        # 第 2 块:引用行 + 只含新增消息,不复读历史
        assert "prefix sha1:" in blocks[2] and "+ 2 new" in blocks[2]
        assert "历史消息内容第2号" not in blocks[2]
        assert "历史消息内容第4号" in blocks[2] and "历史消息内容第5号" in blocks[2]
        # 新增消息保留原始序号(可重建)
        assert "--- [4] user ---" in blocks[2]

    def test_rewritten_history_full_rerecord(self, recorder_factory):
        make, _ = recorder_factory
        rec = make()
        _submit_one(rec, messages=self._msgs(3))
        rewritten = self._msgs(3)
        rewritten[1]["content"] = "被上下文治理压缩改写过"
        rewritten.append({"role": "user", "content": "新一轮请求"})
        _submit_one(rec, messages=rewritten)  # 前缀指纹不匹配 → 全量重记
        rec.close()
        text = rec.path.read_text(encoding="utf-8")
        blocks = text.split("CALL  seq=")
        assert "prefix sha1:" not in blocks[2]
        assert "messages (n=4)" in blocks[2]
        assert "被上下文治理压缩改写过" in blocks[2]

    def test_first_call_always_full(self, recorder_factory):
        make, _ = recorder_factory
        rec = make()
        _submit_one(rec, messages=self._msgs(2))
        rec.close()
        text = rec.path.read_text(encoding="utf-8")
        assert "messages (n=2)" in text and "prefix sha1:" not in text


def test_exhausted_request_is_saved_redacted_and_attempts_show_affinity(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    body = {"model": "m", "messages": [{"role": "user", "content": "登录 api_key=SECRETVALUE1234567"}]}
    response = _sample_response(
        content="Error: request processing failed", finish_reason="error",
        retry_exhausted=True, failed_request=body,
        attempts=[
            {"attempt": 1, "finish_reason": "error", "error_status_code": 500,
             "content_head": "request processing failed", "routing_affinity": "a1b2c3d4"},
            {"attempt": 2, "finish_reason": "error", "error_status_code": 500,
             "content_head": "request processing failed", "routing_affinity": "e5f6a7b8"},
        ],
    )
    _submit_one(rec, response=response)
    rec.close()
    text = rec.path.read_text(encoding="utf-8")
    assert "status=500  affinity=a1b2c3d4" in text and "affinity=e5f6a7b8" in text
    saved = rec.path.with_name(f"{rec.path.stem}.failed-seq1.json")
    assert f"failed_request saved: {saved.name}" in text
    dumped = saved.read_text(encoding="utf-8")
    assert '"model": "m"' in dumped and "登录" in dumped
    assert "SECRETVALUE1234567" not in dumped


def test_successful_call_saves_no_failed_request(recorder_factory):
    make, _ = recorder_factory
    rec = make()
    _submit_one(rec)
    rec.close()
    assert not list(rec.path.parent.glob("*.failed-seq*.json"))

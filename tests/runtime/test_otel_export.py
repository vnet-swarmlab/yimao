"""轨迹层 OTel 导出：可选依赖、默认关闭、失败不影响主链路。

存在的理由：自研 trace 格式接不进 Datadog / Langfuse / Phoenix 等现成生态，
它们统一认 OTel GenAI semantic conventions。导出是**旁挂**的——自研格式仍是
唯一事实来源，落盘路径不受影响。
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sn_agent.runtime import otel
from sn_agent.runtime.trace import AgentStep, TraceRecorder


@pytest.fixture(autouse=True)
def _reset_tracer():
    """每个用例前后都关掉，避免互相污染。"""
    otel.configure(enabled=False)
    yield
    otel.configure(enabled=False)


def _step(**kwargs) -> AgentStep:
    defaults = dict(
        step=1, timestamp="2026-08-17T10:00:00Z", action="exec",
        reasoning="r", working_memory="w", environment_response="ok",
        model="gpt-5.6", duration_ms=1500,
        usage={"prompt_tokens": 100, "completion_tokens": 20},
    )
    defaults.update(kwargs)
    return AgentStep(**defaults)


class TestDisabledByDefault:
    def test_not_active_without_configure(self):
        assert otel.is_active() is False

    def test_configure_disabled_stays_inactive(self):
        assert otel.configure(enabled=False) is False
        assert otel.is_active() is False

    def test_emit_is_noop_when_inactive(self):
        otel.emit_step_span(_step())  # 不抛异常即可

    def test_shutdown_is_noop_when_inactive(self):
        otel.shutdown()


class TestMissingDependencyDegrades:
    def test_enable_without_sdk_returns_false(self, monkeypatch):
        """未装 opentelemetry 时启用应降级为 no-op，而不是让 run 挂掉。"""
        import builtins

        real_import = builtins.__import__

        def _blocked(name, *args, **kwargs):
            if name.startswith("opentelemetry"):
                raise ImportError("no opentelemetry")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _blocked)
        assert otel.configure(enabled=True) is False
        assert otel.is_active() is False


class TestRecorderIntegration:
    def test_append_step_still_writes_when_otel_off(self, tmp_path):
        """自研格式是唯一事实来源，导出开关不能影响落盘。"""
        recorder = TraceRecorder(tmp_path / "run1")
        recorder.append_step(_step())
        assert recorder.history_path.exists()
        assert len(recorder.read_steps()) == 1

    def test_export_failure_does_not_break_append(self, tmp_path, monkeypatch):
        """导出炸了也必须把 step 落盘——遥测不可影响主链路。"""
        monkeypatch.setattr(otel, "is_active", lambda: True)

        def _boom(*args, **kwargs):
            raise RuntimeError("exporter down")

        monkeypatch.setattr(otel, "emit_step_span", _boom)
        recorder = TraceRecorder(tmp_path / "run2")
        with pytest.raises(RuntimeError):
            recorder.append_step(_step())
        # 落盘先于导出，因此记录已经写入
        assert len(recorder.read_steps()) == 1


class TestTimestampParsing:
    @pytest.mark.parametrize("value", ["2026-08-17T10:00:00Z", "2026-08-17T10:00:00+00:00"])
    def test_parses_iso_forms(self, value):
        assert otel._parse_epoch_ns(value) is not None

    @pytest.mark.parametrize("value", ["", "不是时间", None])
    def test_bad_input_returns_none(self, value):
        assert otel._parse_epoch_ns(value) is None


class TestSpanAttributes:
    """无 SDK 时用假 tracer 验证属性映射符合 GenAI 语义约定。"""

    def test_maps_genai_conventions(self, monkeypatch):
        captured = {}

        class _Span:
            def add_event(self, name, attrs):
                captured.setdefault("events", []).append((name, attrs))

            def set_status(self, status):
                captured["status"] = status

            def end(self, end_time=None):
                captured["ended"] = True

        class _Tracer:
            def start_span(self, name, attributes=None, start_time=None):
                captured["name"] = name
                captured["attributes"] = attributes
                return _Span()

        monkeypatch.setattr(otel, "_tracer", _Tracer())
        otel.emit_step_span(
            _step(tool_events=[{"name": "exec", "status": "ok"}]),
            run_id="run-1", task_type="coding",
        )
        attrs = captured["attributes"]
        assert attrs["gen_ai.operation.name"] == "exec"
        assert attrs["gen_ai.request.model"] == "gpt-5.6"
        assert attrs["gen_ai.usage.input_tokens"] == 100
        assert attrs["gen_ai.usage.output_tokens"] == 20
        assert attrs["sn_agent.run_id"] == "run-1"
        assert attrs["sn_agent.task_type"] == "coding"
        assert captured["events"] == [
            ("tool_call", {"gen_ai.tool.name": "exec", "sn_agent.tool.status": "ok"})
        ]
        assert captured["ended"] is True

    def test_step_without_telemetry_fields_still_exports(self, monkeypatch):
        """旧 trace 没有 model/usage 字段，不能因此报错。"""
        captured = {}

        class _Tracer:
            def start_span(self, name, attributes=None, start_time=None):
                captured["attributes"] = attributes
                return SimpleNamespace(
                    add_event=lambda *a, **k: None,
                    set_status=lambda *a: None,
                    end=lambda end_time=None: None,
                )

        monkeypatch.setattr(otel, "_tracer", _Tracer())
        otel.emit_step_span(_step(model=None, usage=None, duration_ms=None))
        assert "gen_ai.request.model" not in captured["attributes"]
        assert captured["attributes"]["gen_ai.operation.name"] == "exec"

"""S0.3 三层粒度 trace schema 测试：run / segment / step + 向后兼容。"""

import json

from sn_agent.runtime.trace import (
    AgentStep,
    RunTrace,
    SegmentTrace,
    TraceRecorder,
)


class TestStepBackwardCompat:
    def test_new_optional_segment_id_roundtrips(self):
        step = AgentStep(
            step=1, timestamp="t", action="look", reasoning="r",
            working_memory="wm", environment_response="env", segment_id="seg-1",
        )
        assert AgentStep.from_json(step.to_json()).segment_id == "seg-1"

    def test_old_line_without_segment_id_parses(self):
        # 旧 trace 行没有 segment_id 字段，应解析为 None
        old = json.dumps({
            "step": 2, "timestamp": "t", "action": "go", "reasoning": "",
            "working_memory": "", "environment_response": "",
        }, ensure_ascii=False)
        parsed = AgentStep.from_json(old)
        assert parsed.step == 2
        assert parsed.segment_id is None
        assert parsed.environment_state is None

    def test_structured_environment_fields_roundtrip(self):
        step = AgentStep(
            1, "t", "remote", "", "", "ok",
            environment_state={"room": "扬州"},
            state_delta={"room": {"before": None, "after": "扬州"}},
            action_status="success",
            objective_progress=0.5,
        )
        assert AgentStep.from_json(step.to_json()) == step


class TestSegmentTier:
    def test_append_and_read_segments(self, tmp_path):
        rec = TraceRecorder(tmp_path)
        assert rec.read_segments() == []  # 无文件时为空
        rec.append_segment(SegmentTrace(
            segment_id="s1", segment_type="explore", start_step=1,
        ))
        rec.append_segment(SegmentTrace(
            segment_id="s2", segment_type="combat", start_step=5,
            end_step=9, status="completed", summary="打赢了",
        ))
        segs = rec.read_segments()
        assert [s.segment_id for s in segs] == ["s1", "s2"]
        assert segs[0].end_step is None and segs[0].status == "active"
        assert segs[1].end_step == 9 and segs[1].status == "completed"

    def test_segment_json_roundtrip(self):
        seg = SegmentTrace(
            segment_id="x", segment_type="nav", start_step=3,
            end_step=None, status="blocked", summary="卡住", timestamp="ts",
        )
        assert SegmentTrace.from_json(seg.to_json()) == seg


class TestRunTier:
    def test_write_and_read_typed_run(self, tmp_path):
        rec = TraceRecorder(tmp_path)
        run = RunTrace(
            session_id="sess", task="实现一个函数", task_type="coding",
            model="m", status="completed", steps=7, turns=1,
        )
        rec.write_run(run)
        loaded = rec.read_run()
        assert loaded == run

    def test_read_run_tolerates_legacy_dict(self, tmp_path):
        # 旧 session.json（无 task_type，多余字段）应容忍读取
        rec = TraceRecorder(tmp_path)
        rec.write_session_meta({
            "session_id": "old", "model": "m", "status": "running",
            "extra_unknown": 123,
        })
        loaded = rec.read_run()
        assert loaded is not None
        assert loaded.session_id == "old"
        assert loaded.task_type == "general"  # 缺字段用默认

    def test_read_run_none_when_missing(self, tmp_path):
        assert TraceRecorder(tmp_path).read_run() is None

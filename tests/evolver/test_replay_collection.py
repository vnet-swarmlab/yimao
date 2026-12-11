"""P2⑧：从真实 run 轨迹采集 segment replay，让 stateful gate L1 从「永远弃权」变离线可比。"""

from __future__ import annotations

from types import SimpleNamespace

from sn_agent.evolver.replay_library import collect_replays
from sn_agent.runtime.trace import AgentStep, RunTrace, SegmentTrace, TraceRecorder, utc_now_iso


def _write_run(data_dir, run_id, *, task_type="interactive_env", steps=(), segments=()):
    recorder = TraceRecorder(data_dir / "runs" / run_id)
    recorder.write_run(RunTrace(
        session_id=run_id, task="任务", task_type=task_type, status="completed",
        task_outcome="succeeded",
    ))
    for step in steps:
        recorder.append_step(step)
    for segment in segments:
        recorder.upsert_segment(segment)
    return recorder


def _step(n: int, segment_id: str | None = None, action: str = "act") -> AgentStep:
    return AgentStep(
        step=n, timestamp=utc_now_iso(), action=f"{action}-{n}", reasoning="",
        working_memory=f"wm-{n}", environment_response=f"env-{n}", segment_id=segment_id,
        decision_context=[{"role": "user", "content": f"{action}-{n}"}],
    )


class TestCollect:
    def test_groups_steps_by_segment_and_namespaces_ids(self, tmp_path):
        _write_run(
            tmp_path, "r1",
            steps=[_step(1, "seg-g0-1"), _step(2, "seg-g0-1"), _step(3, "seg-g0-3")],
            segments=[
                SegmentTrace("seg-g0-1", "goal_focus", 1, end_step=2, status="completed"),
                SegmentTrace("seg-g0-3", "goal_focus", 3, end_step=3, status="completed"),
            ],
        )
        library = collect_replays(tmp_path)
        assert library.segment_ids() == ["r1/seg-g0-1", "r1/seg-g0-3"]
        assert [s.step for s in library.get("r1/seg-g0-1").steps] == [1, 2]
        assert [s.step for s in library.get("r1/seg-g0-3").steps] == [3]

    def test_replay_on_collected_segments(self, tmp_path):
        _write_run(
            tmp_path, "r1",
            steps=[_step(1, "seg-g0-1"), _step(2, "seg-g0-1")],
            segments=[SegmentTrace("seg-g0-1", "goal_focus", 1, end_step=2)],
        )
        library = collect_replays(tmp_path)
        result = library.replay("r1/seg-g0-1", lambda step: step.decision_context[0]["content"])  # 全对
        assert result.total == 2 and result.match_rate == 1.0

    def test_old_trace_without_step_segment_id_uses_range_fallback(self, tmp_path):
        _write_run(
            tmp_path, "r1",
            steps=[_step(1), _step(2), _step(3)],
            segments=[SegmentTrace("seg-g0-1", "goal_focus", 1, end_step=2)],
        )
        library = collect_replays(tmp_path)
        assert [s.step for s in library.get("r1/seg-g0-1").steps] == [1, 2]

    def test_task_type_filter(self, tmp_path):
        _write_run(tmp_path, "r-interactive", task_type="interactive_env",
                   steps=[_step(1, "s")], segments=[SegmentTrace("s", "goal_focus", 1)])
        _write_run(tmp_path, "r-code", task_type="coding",
                   steps=[_step(1, "s")], segments=[SegmentTrace("s", "goal_focus", 1)])
        library = collect_replays(tmp_path, task_type="interactive_env")
        assert library.segment_ids() == ["r-interactive/s"]

    def test_limit_and_step_truncation(self, tmp_path):
        for i in range(3):
            _write_run(tmp_path, f"r{i}",
                       steps=[_step(n, "s") for n in range(1, 6)],
                       segments=[SegmentTrace("s", "goal_focus", 1, end_step=5)])
        library = collect_replays(tmp_path, limit=2, max_steps_per_segment=3)
        ids = library.segment_ids()
        assert len(ids) == 2
        # 新 run 优先（run id 倒序）
        assert ids == ["r1/s", "r2/s"]
        assert all(len(library.get(sid).steps) == 3 for sid in ids)

    def test_empty_or_missing_runs_dir(self, tmp_path):
        assert collect_replays(tmp_path).segment_ids() == []
        _write_run(tmp_path, "r1", steps=[], segments=[SegmentTrace("s", "goal_focus", 1)])
        assert collect_replays(tmp_path).segment_ids() == []  # 无步骤的 run 跳过


class TestStatefulGateWiring:
    def test_no_recordings_still_abstains(self, tmp_path):
        from sn_agent.cli import _stateful_replay_gate

        cand = SimpleNamespace(target_hint="interactive_env", content="补丁")
        result = _stateful_replay_gate(
            cand, config=None, data_dir=tmp_path, scorer=lambda r: 0.0, min_effect=0.05,
        )
        assert result.accepted is False
        assert result.method == "abstain_stateful_no_replay"

    def test_with_recordings_replay_is_final(self, tmp_path, monkeypatch):
        from sn_agent import cli as cli_mod
        from sn_agent.evolver import llm_backends
        from sn_agent.runtime.providers import factory as provider_factory

        for i in range(6):
            _write_run(tmp_path, f"r{i}",
                       steps=[_step(1, "s", action="right")],
                       segments=[SegmentTrace("s", "goal_focus", 1, end_step=1)])

        monkeypatch.setattr(provider_factory, "make_provider", lambda config: object())

        def fake_decider(provider, model, **_kw):  # 忽略 concurrency 等调优参数
            # baseline 全错、candidate 全对 → replay 终审放行
            def factory(candidate):
                return (lambda s: "wrong") if candidate is None else (lambda s: s.action)
            return factory

        monkeypatch.setattr(llm_backends, "make_llm_step_decider", fake_decider)

        cand = SimpleNamespace(target_hint="interactive_env", content="好补丁")
        from sn_agent.config.schema import ReplayGateConfig

        config = SimpleNamespace(
            agents=SimpleNamespace(defaults=SimpleNamespace(model="m")),
            evolution=SimpleNamespace(llm=SimpleNamespace(model=None),
                                      replay_gate=ReplayGateConfig()),
        )
        result = cli_mod._stateful_replay_gate(
            cand, config=config, data_dir=tmp_path, scorer=lambda r: 0.0, min_effect=0.05,
        )
        assert result.method == "abstain_stateful_diagnostic_only"
        assert result.accepted is False

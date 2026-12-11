"""方案D：进化状态层——游标/候选去重/持久化测试。"""

import json

from sn_agent.evolver.pipeline import run_evolution
from sn_agent.evolver.state import EvolverState, discover_new_runs
from sn_agent.runtime.feasibility_ledger import Clause, FeasibilityLedger, TriggerCondition
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.trace import RunTrace, TraceRecorder


def _write_run(data_dir, run_id, status="error"):
    TraceRecorder(data_dir / "runs" / run_id).write_run(RunTrace(
        session_id=run_id, task=f"任务-{run_id}", task_type="qa", status=status,
    ))


class TestEvolverState:
    def test_roundtrip(self, tmp_path):
        s = EvolverState()
        s.mark_processed(["r1", "r2"])
        s.mark_candidates([s.candidate_key("w1", "内容")])
        s.save(tmp_path)
        loaded = EvolverState.load(tmp_path)
        assert loaded.is_processed("r1")
        assert loaded.is_duplicate_candidate("w1", "内容")
        assert not loaded.is_duplicate_candidate("w1", "别的内容")

    def test_load_missing_returns_empty(self, tmp_path):
        s = EvolverState.load(tmp_path)
        assert s.processed_run_ids == []

    def test_discover_new_runs_skips_processed(self, tmp_path):
        _write_run(tmp_path, "r1")
        _write_run(tmp_path, "r2")
        s = EvolverState(processed_run_ids=["r1"])
        assert discover_new_runs(tmp_path, s) == ["r2"]


def _write_session_json(data_dir, run_id, steps):
    run_dir = data_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "session.json").write_text(
        json.dumps({"session_id": run_id, "task": "t", "steps": steps}),
        encoding="utf-8",
    )


class TestStepAwareCursor:
    def test_steps_recorded_and_persisted(self, tmp_path):
        s = EvolverState()
        s.mark_processed(["r1"], steps={"r1": 87})
        s.save(tmp_path)
        assert EvolverState.load(tmp_path).processed_steps == {"r1": 87}

    def test_grown_run_reemitted(self, tmp_path):
        # 消费时 87 步，续跑后 158 步 → 重新入选
        _write_session_json(tmp_path, "r1", 158)
        s = EvolverState(processed_run_ids=["r1"], processed_steps={"r1": 87})
        assert discover_new_runs(tmp_path, s) == ["r1"]

    def test_unchanged_run_not_reemitted(self, tmp_path):
        _write_session_json(tmp_path, "r1", 87)
        s = EvolverState(processed_run_ids=["r1"], processed_steps={"r1": 87})
        assert discover_new_runs(tmp_path, s) == []

    def test_legacy_state_without_steps_not_reemitted(self, tmp_path):
        # 旧格式 state 无 processed_steps 记录 → 视为已完整消费
        _write_session_json(tmp_path, "r1", 158)
        s = EvolverState(processed_run_ids=["r1"])
        assert discover_new_runs(tmp_path, s) == []

    def test_pipeline_records_steps_on_consume(self, tmp_path):
        _write_run(tmp_path, "r1")
        run_evolution(None, tmp_path, min_samples=1)
        assert "r1" in EvolverState.load(tmp_path).processed_steps


class TestIncrementalEvolution:
    def test_auto_discovery_and_cursor(self, tmp_path):
        _write_run(tmp_path, "r1")
        summary = run_evolution(None, tmp_path, min_samples=1)
        assert summary["run_ids"] == ["r1"]
        assert summary["candidates"]  # 失败 run 产出候选
        # 第二次：无新 run → 不重复消费、候选去重
        summary2 = run_evolution(None, tmp_path, min_samples=1)
        assert summary2["run_ids"] == []
        assert summary2["candidates"] == []

    def test_duplicate_candidates_deduped_across_calls(self, tmp_path):
        _write_run(tmp_path, "r1")
        run_evolution(["r1"], tmp_path, min_samples=1)
        # 显式重跑同一 run：弱点相同、内容相同 → 去重
        summary = run_evolution(["r1"], tmp_path, min_samples=1)
        assert summary["candidates"] == []
        assert summary["deduped_candidates"] >= 1


class TestGoalStatePersistence:
    def test_goal_tree_save_load(self, tmp_path):
        tree = GoalEvolutionTree("通关")
        g = tree.add_goal("拿钥匙", parent_id=tree.root_id)
        tree.complete(g, evidence="拿到了")
        path = tmp_path / "goal_tree.json"
        tree.save(path)
        loaded = GoalEvolutionTree.load(path)
        assert loaded is not None
        assert loaded.get(g).status == "completed"
        assert GoalEvolutionTree.load(tmp_path / "nope.json") is None

    def test_ledger_save_load(self, tmp_path):
        led = FeasibilityLedger()
        led.record("g1", "retry_conditioned", trigger=TriggerCondition([Clause("m", ">=", 5)]))
        path = tmp_path / "ledger.json"
        led.save(path)
        loaded = FeasibilityLedger.load(path)
        assert loaded is not None
        assert loaded.get("g1").state == "retry_conditioned"
        assert FeasibilityLedger.load(tmp_path / "nope.json") is None

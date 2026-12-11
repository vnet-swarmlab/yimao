from sn_agent.runtime import goal_evolution_tree
from sn_agent.runtime.goal.model_context import goal_costs
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree


def test_goal_costs_show_steps_minutes_and_last_progress(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("成为宗师")
    work = tree.add_goal("打铁赚经验", tree.root_id)
    search = tree.add_goal("找四大宗师", tree.root_id)
    ask = tree.add_goal("问周不通宗师在哪", search)
    tree.focused_goal_id = work
    tree.mark_steps(10)
    clock[0] += 18 * 60
    tree.complete(work, "step:24 经验到账")
    tree.focused_goal_id = ask
    tree.mark_steps(24)
    clock[0] += 60 * 60
    tree.mark_steps(100)
    ledger = {"facts": [
        {"kind": "progress", "status": "verified", "scope": work, "text": "经验 1145→1421"},
        {"kind": "progress", "status": "invalid", "scope": ask, "text": "旧的"},
    ]}
    rows = {row.split("（")[0]: row for row in goal_costs(tree, ledger)}
    assert "自身 14 步 18 分钟" in rows[work] and "经验 1145→1421" in rows[work]
    assert "自身 76 步 60 分钟" in rows[ask] and "最后进度：无" in rows[ask]
    assert "自身 0 步 0 分钟，含子目标 76 步 60 分钟" in rows[search]


def test_focus_seconds_survive_save_and_resume_without_the_gap(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("根")
    goal = tree.add_goal("子", tree.root_id)
    tree.focused_goal_id = goal
    tree.mark_steps(1)
    clock[0] += 600
    tree.focused_goal_id = tree.root_id
    tree.mark_steps(5)
    restored = GoalEvolutionTree.from_dict(tree.to_dict())
    assert restored.get(goal).focus_seconds == 600
    clock[0] += 3600  # guard downtime between segments
    restored.focused_goal_id = goal
    restored.mark_steps(6)
    clock[0] += 60
    restored.mark_steps(7)
    assert restored.spent_seconds(restored.get(goal)) == 660


def test_running_focus_steps_and_seconds_survive_mid_goal_resume_without_focus_switch(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("成为宗师")
    goal = tree.add_goal("打铁赚经验", tree.root_id)
    tree.focused_goal_id = goal
    tree.mark_steps(0)
    clock[0] += 30 * 60
    tree.mark_steps(50)

    # Mid-goal save & resume without changing focus.
    restored = GoalEvolutionTree.from_dict(tree.to_dict())
    clock[0] += 2 * 3600  # downtime gap must not be added
    # Even before the next step runs (e.g. retry_review on resume), accumulated steps/time stay intact.
    assert restored.spent_steps(restored.get(goal)) == 50
    assert restored.spent_seconds(restored.get(goal)) == 30 * 60

    clock[0] += 10
    restored.mark_steps(51)
    clock[0] += 60
    restored.mark_steps(52)
    assert restored.spent_steps(restored.get(goal)) == 52
    assert restored.spent_seconds(restored.get(goal)) == 31 * 60


def test_dispatch_boundary_sync_credits_first_step_to_new_goal_and_persists(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from sn_agent.runtime.goal_decomposition_loop import GoalDecompositionLoop
    from sn_agent.runtime.goal_runtime import GoalRuntime
    from sn_agent.runtime.ledger.hook import LedgerHook
    from sn_agent.runtime.trace import AgentStep

    clock = [500.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("根目标")
    g1 = tree.add_goal("第一步子目标", tree.root_id)
    g2 = tree.add_goal("单步子目标", tree.root_id)
    runtime = GoalRuntime(GoalDecompositionLoop(tree))
    goal_path = tmp_path / "goal_state.json"
    runtime.save(goal_path)
    stack = SimpleNamespace(
        updater=SimpleNamespace(on_step=lambda _step: None),
        scheduler=SimpleNamespace(observe=lambda _step: None, _background=None, curator=None),
        store=SimpleNamespace(state={}),
        history=SimpleNamespace(summaries=lambda _step: {}, reports=lambda _step: {}),
    )
    session = SimpleNamespace(_goal_runtime=runtime, _world_memory=None, run_dir=tmp_path)
    hook = LedgerHook(session, stack)

    # Dispatch g1 at step 0, run step 1 (2 min), complete g1 and dispatch g2 at step 1.
    tree.set_focus(g1)
    hook.sync_goals(0)
    clock[0] += 120
    hook.on_step(AgentStep(step=1, timestamp="t1", task_epoch=1, action="exec",
                           reasoning="", working_memory="", environment_response="ok", action_status="success"))
    tree.complete(g1, "step:1")
    tree.set_focus(g2)
    hook.sync_goals(1)

    # Run 1 step (3 min) under g2, complete g2 and finish at step 2.
    clock[0] += 180
    hook.on_step(AgentStep(step=2, timestamp="t2", task_epoch=1, action="exec",
                           reasoning="", working_memory="", environment_response="ok", action_status="success"))
    tree.complete(g2, "step:2")
    hook.sync_goals(2)

    reloaded = GoalRuntime.load(goal_path).tree
    assert reloaded.get(tree.root_id).focus_steps == 0
    assert (reloaded.get(g1).started_step, reloaded.get(g1).ended_step) == (0, 1)
    assert reloaded.get(g1).focus_steps == 1
    assert reloaded.get(g1).focus_seconds == 120
    assert (reloaded.get(g2).started_step, reloaded.get(g2).ended_step) == (1, 2)
    assert reloaded.get(g2).focus_steps == 1
    assert reloaded.get(g2).focus_seconds == 180
    assert reloaded.last_step == 2


def test_legacy_tree_without_last_step_or_started_step_resumes_cleanly(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("根")
    g1 = tree.add_goal("旧子目标", tree.root_id)
    tree.set_focus(g1)
    data = tree.to_dict()
    data.pop("last_step", None)
    for node in data["nodes"]:
        if node["goal_id"] == g1:
            node["started_step"] = None
    restored = GoalEvolutionTree.from_dict(data)
    restored.mark_steps(10)
    clock[0] += 60
    restored.mark_steps(13)
    assert restored.get(g1).started_step == 10
    assert restored.spent_steps(restored.get(g1)) == 3
    assert restored.spent_seconds(restored.get(g1)) == 60


def test_goal_costs_preserves_early_high_yield_routes_and_phase_descendant_progress(monkeypatch):
    from sn_agent.runtime.goal.model_context import GOAL_COSTS_SHOWN

    clock = [100.0]
    monkeypatch.setattr(goal_evolution_tree.time, "time", lambda: clock[0])
    tree = GoalEvolutionTree("成为宗师")
    iron = tree.add_goal("打铁赚经验", tree.root_id)
    phase = tree.add_goal("门派拜师阶段", tree.root_id)
    leaf = tree.add_goal("加入武当派", phase)

    tree.set_focus(iron)
    tree.mark_steps(0)
    clock[0] += 12 * 60
    tree.mark_steps(14)
    tree.complete(iron, "step:14")

    tree.set_focus(leaf)
    tree.mark_steps(14)
    clock[0] += 6 * 60
    tree.mark_steps(20)
    tree.complete(leaf, "step:20")
    tree.complete(phase, "step:20")

    later_ids = []
    step = 20
    for i in range(14):
        gid = tree.add_goal(f"后期探索目标 {i}", tree.root_id)
        later_ids.append(gid)
        tree.set_focus(gid)
        tree.mark_steps(step)
        step += 1
        tree.mark_steps(step)
        tree.complete(gid, f"step:{step}")

    ledger = {"facts": [
        {"kind": "progress", "status": "verified", "scope": iron, "text": "经验 1145→1421"},
        {"kind": "progress", "status": "verified", "scope": leaf, "text": "已拜入武当派"},
    ]}
    rows = goal_costs(tree, ledger)
    assert len(rows) == GOAL_COSTS_SHOWN
    by_id = {row.split("（")[0]: row for row in rows}
    # Early high-yield routes survive beyond 12 subgoals, and phase inherits descendant progress.
    assert iron in by_id and "经验 1145→1421" in by_id[iron]
    assert phase in by_id and "已拜入武当派" in by_id[phase]
    assert later_ids[-1] in by_id

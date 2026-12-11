"""End-to-end boundaries from the evolution architecture review."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from sn_agent.eval.context import EvaluationContext
from sn_agent.eval.progress import objective_progress_delta, verified_subgoals
from sn_agent.evolver import deployer, gate_runner
from sn_agent.evolver.control_store import read_document, transaction, write_document
from sn_agent.evolver.cycle import _gate_blocks
from sn_agent.evolver.exam_set import build_exam_set, training_run_ids
from sn_agent.evolver.governance import refresh_policy
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.replay_library import ReplayLibrary, SegmentReplay, collect_replays
from sn_agent.evolver.sentinel import record_run_metrics
from sn_agent.evolver.validation_gate import run_paired_validation
from sn_agent.runtime.fragment_store import FragmentStore
from sn_agent.runtime.trace import AgentStep, RunTrace, SegmentTrace, TraceRecorder


def candidate(cid, text=None):
    return PatchCandidate(cid, "prompt_rule", "general", "add",
                          text or f"{cid} 执行前检查前置条件，执行后保存可核验的输出并对照验收条件。",
                          "test", cid, content_source="generated")


def accepted():
    return run_paired_validation([0] * 6, [1] * 6)


def stage(data, cid):
    return deployer.apply_candidate(data, candidate(cid), accepted()).version


def test_rollback_uses_previous_stable_not_previous_shadow(tmp_path):
    stable = stage(tmp_path, "a")
    deployer.promote_to_live(tmp_path, stable)
    unpublished = stage(tmp_path, "b")
    latest = stage(tmp_path, "c")
    deployer.promote_to_live(tmp_path, latest)
    deployer.rollback(tmp_path)
    assert deployer.channel_version(tmp_path, "stable") == stable
    assert deployer.channel_version(tmp_path, "shadow") == unpublished


def test_regression_rollback_preserves_newer_shadow(tmp_path):
    baseline = stage(tmp_path, "a")
    deployer.promote_to_live(tmp_path, baseline)
    trial = stage(tmp_path, "b")
    deployer.promote_to_live(tmp_path, trial)
    draft = stage(tmp_path, "c")
    deployer.rollback_channel(tmp_path, "stable", expected_version=trial)
    assert deployer.channel_version(tmp_path, "stable") == baseline
    assert deployer.channel_version(tmp_path, "shadow") == draft


def test_publish_retry_is_idempotent(tmp_path):
    first = deployer.apply_candidate(tmp_path, candidate("a"), accepted(), operation_id="cycle:0")
    second = deployer.apply_candidate(tmp_path, candidate("a"), accepted(), operation_id="cycle:0")
    assert first.version == second.version
    assert len(deployer._read_state(tmp_path)[1]) == 1


def test_rejected_candidate_cannot_bypass_cycle(tmp_path):
    gate = run_paired_validation([1] * 6, [0] * 6)
    with pytest.raises(ValueError, match="Rejected"):
        deployer.apply_candidate(tmp_path, candidate("bad"), gate)
    assert deployer.channel_version(tmp_path, "shadow") is None


def test_two_level_wrapper_preserves_wilcoxon_reverse_probability(tmp_path, monkeypatch):
    l1 = run_paired_validation([.5] * 6, [.51, .4, .3, .2, .1, 0], test="wilcoxon")
    monkeypatch.setattr(gate_runner, "run_replay_gate", lambda *a, **k: l1)
    final, _ = gate_runner.run_two_level_gate("rule", [], config=None, data_dir=tmp_path,
        scorer=lambda r: 0, replay_library=object(), replay_segment_ids=["s"],
        decider_factory=lambda _: None, stateful=True)
    assert final.p_value_reversed() == l1.p_value_reversed() == .03125
    assert _gate_blocks(final)


def test_retirement_does_not_smuggle_refinements(tmp_path):
    stage(tmp_path, "remove")
    version = stage(tmp_path, "keep")
    deployer.promote_to_live(tmp_path, version)
    stable_store = FragmentStore.load(deployer.recipes_store_path(tmp_path))
    original = {r.chunk.chunk_id: r.chunk.fix_text for r in stable_store.all_recipes()}
    for recipe in stable_store.all_recipes():
        recipe.chunk.fix_text = "UNREVIEWED REWRITE"
    retired = deployer.stage_rule_retirement(tmp_path, ["remove"], stable_store)
    after = FragmentStore.load(deployer.recipes_store_path(tmp_path, retired.version))
    assert {r.chunk.chunk_id: r.chunk.fix_text for r in after.all_recipes()} == {"keep": original["keep"]}


def test_promotion_rejects_pointer_race(tmp_path, monkeypatch):
    old = stage(tmp_path, "a")
    deployer.promote_to_live(tmp_path, old)
    tested = stage(tmp_path, "b")
    def gate(*args, **kwargs):
        assert kwargs["candidate_release_stage"] == tested
        assert kwargs["baseline_release_stage"] == old
        stage(tmp_path, "concurrent")
        return accepted()
    monkeypatch.setattr(gate_runner, "run_gate", gate)
    with pytest.raises(ValueError, match="changed"):
        deployer.promote(tmp_path, "stable", frozen_exam_tasks=[str(i) for i in range(6)],
                         config=object(), scorer=lambda _: 1)
    assert deployer.channel_version(tmp_path, "stable") == old


def test_control_transaction_does_not_export_uncommitted_state(tmp_path):
    exported = tmp_path / "state.json"
    write_document(tmp_path, "state", {"v": 1}, export=exported)
    with pytest.raises(RuntimeError):
        with transaction(tmp_path):
            write_document(tmp_path, "state", {"v": 2}, export=exported)
            raise RuntimeError("crash")
    assert read_document(tmp_path, "state") == {"v": 1}
    assert json.loads(exported.read_text()) == {"v": 1}


def test_control_export_failure_recovers_from_committed_outbox(tmp_path, monkeypatch):
    from sn_agent.evolver import control_store
    exported = tmp_path / "state.json"
    original = control_store.atomic_json
    monkeypatch.setattr(control_store, "atomic_json", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        write_document(tmp_path, "state", {"v": 2}, export=exported)
    monkeypatch.setattr(control_store, "atomic_json", original)
    assert read_document(tmp_path, "state") == {"v": 2}
    assert json.loads(exported.read_text()) == {"v": 2}


def progress_step(n, goal="g", **kw):
    return AgentStep(n, "t", "action", "", "", "verified output",
        objective_progress_source="verified_goal_completion", objective_progress=float(n),
        objective_event_ids=(goal,), objective_evidence_refs=(f"step:{n - 1}",),
        reward_signal_confidence=1, task_epoch=1, **kw)


def test_verified_progress_has_gradient_and_deduplicates():
    one = verified_subgoals([progress_step(2)], 1)
    three = verified_subgoals([progress_step(i, f"g{i}") for i in range(2, 5)], 1)
    repeated = verified_subgoals([progress_step(2), progress_step(3)], 1)
    assert 0 < one.normalized < three.normalized < 1
    assert repeated.value == 1
    assert one.evidence_level == "reference_verified"


def test_declarations_and_missing_references_do_not_count():
    declared = AgentStep(1, "t", 'task_plan completed', "", "", "")
    assert verified_subgoals([declared], 1) is None
    no_ref = replace(progress_step(2), objective_evidence_refs=())
    assert verified_subgoals([no_ref], 1).value == 0


def test_progress_sources_never_cross_and_negative_delta_survives():
    a = replace(progress_step(1), objective_progress=5)
    b = replace(progress_step(2), objective_progress=3)
    assert objective_progress_delta([a, b], 10).value == -2
    assert objective_progress_delta([a, replace(b, objective_progress_source="action_outcome")], 10) is None
    assert objective_progress_delta([a, replace(b, task_epoch=2)], 10) is None


def test_context_selects_current_turn_and_epoch():
    steps = [progress_step(1), progress_step(2), replace(progress_step(3), task_epoch=2)]
    context = EvaluationContext(start_step=1, end_step=3, task_epoch=2)
    assert [s.step for s in context.select(steps)] == [3]


def test_run_metrics_use_loaded_version_not_current_pointer(tmp_path):
    pinned = stage(tmp_path, "a")
    deployer.promote_to_live(tmp_path, pinned)
    recorder = TraceRecorder(tmp_path / "runs" / "r")
    recorder.write_run(RunTrace("r", release_version=pinned, finished_at="t", turns=1))
    stage(tmp_path, "b")
    deployer.promote_to_live(tmp_path)
    assert record_run_metrics("r", tmp_path)["stable_version"] == pinned


def test_replay_decider_cannot_see_target_or_future_output():
    library = ReplayLibrary()
    step = AgentStep(1, "t", "secret target", "future reasoning", "future memory", "future observation",
                     decision_context=[{"role": "user", "content": "before"}])
    library.add(SegmentReplay(SegmentTrace("s", "default", 1), [step]))
    def decide(visible):
        assert visible.action == visible.reasoning == visible.working_memory == visible.environment_response == ""
        assert visible.decision_context == step.decision_context
        return "secret target"
    assert library.replay("s", decide).matched == 1


def test_pre_action_context_round_trip_and_content_dedup(tmp_path):
    rec = TraceRecorder(tmp_path / "runs" / "r")
    rec.write_run(RunTrace("r", task_outcome="succeeded"))
    for n in (1, 2):
        rec.append_step(AgentStep(n, "t", "look", "", "", "AFTER", segment_id="s",
                                  decision_context=[{"role": "user", "content": "BEFORE"}]))
    rec.upsert_segment(SegmentTrace("s", "default", 1, 2))
    assert len(list((rec.run_dir / "replay_messages").iterdir())) == 1
    replay = collect_replays(tmp_path).get("r/s")
    assert replay.steps[0].decision_context == [{"role": "user", "content": "BEFORE"}]


def test_frozen_set_stays_fixed_and_excludes_duplicate_and_child(tmp_path):
    for rid, task in (("a", "A"), ("b", "B"), ("c", "C"), ("d", "D")):
        TraceRecorder(tmp_path / "runs" / rid).write_run(RunTrace(rid, task=task, task_outcome="succeeded"))
    train, frozen = build_exam_set(tmp_path, 2, 2)
    task = frozen[0].task
    TraceRecorder(tmp_path / "runs" / "duplicate").write_run(RunTrace("duplicate", task=task))
    TraceRecorder(tmp_path / "runs" / "child").write_run(RunTrace("child", parent_id=frozen[0].source_run))
    assert build_exam_set(tmp_path, 20, 20) == (train, frozen)
    assert training_run_ids(tmp_path, ["duplicate", "child", train[0].source_run]) == [train[0].source_run]


def test_generation_failure_keeps_run_retryable(tmp_path, monkeypatch):
    from sn_agent.evolver.pipeline import run_evolution
    from sn_agent.evolver.state import EvolverState
    from tests.evolver.test_cycle import _thrash_run
    _thrash_run(tmp_path)
    result = run_evolution(["r1"], tmp_path, content_fn=lambda *a: (_ for _ in ()).throw(RuntimeError("provider")), min_samples=1)
    assert result["generation_failures"]
    assert not EvolverState.load(tmp_path).is_processed("r1")


def test_no_exposure_cannot_retire_a_rule(tmp_path):
    version = stage(tmp_path, "rule")
    deployer.promote_to_live(tmp_path, version)
    rec = TraceRecorder(tmp_path / "runs" / "r")
    rec.write_run(RunTrace("r", release_version=version))
    rec.append_step(AgentStep(1, "t", "act", "unrelated", "", "ok"))
    from sn_agent.evolver.rule_metrics import measure_deployed_rules
    report = measure_deployed_rules(tmp_path, allow_transitions=True, allow_retirement=True)
    assert report.measured["rule"]["exposure_count"] == 0
    assert report.removed_chunk_ids == []


def test_no_evidence_persists_collect_policy(tmp_path):
    policy = refresh_policy(tmp_path)
    assert policy["general"]["state"] == "collect"
    assert not policy["general"]["allow_promotion"]
    assert read_document(tmp_path, "governance") == policy


def test_gate_runs_in_independent_workspaces(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "state.txt").write_text("original")
    seen = []
    async def fake_run(task, **kwargs):
        case = kwargs["workspace"]
        assert (case / "state.txt").read_text() == "original"
        (case / "state.txt").write_text("mutated")
        seen.append(case)
        return SimpleNamespace(error=None, points=1 if kwargs["extra_system_rules"] else 0)
    monkeypatch.setattr(gate_runner, "run_task", fake_run)
    config = SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(workspace=workspace)))
    result = gate_runner.run_gate("candidate", ["task"], config=config, data_dir=tmp_path / "data", scorer=lambda r: r.points)
    assert len(set(seen)) == 2
    assert (workspace / "state.txt").read_text() == "original"
    assert not result.permits_promotion  # content-only diagnostics cannot promote a bundle


def test_canary_admission_is_bounded_and_detects_pointer_change(tmp_path):
    from sn_agent.evolver import canary
    baseline = stage(tmp_path, "baseline")
    deployer.promote_to_live(tmp_path, baseline)
    trial = stage(tmp_path, "trial")
    config = SimpleNamespace(evolution=SimpleNamespace(sentinel=SimpleNamespace(canary_max_runs=1)))
    deployer.promote(tmp_path, "canary", config=config)
    assert canary.admit(tmp_path, "r1") == trial
    assert canary.admit(tmp_path, "r1") == trial
    with pytest.raises(ValueError, match="budget"):
        canary.admit(tmp_path, "r2")
    stage(tmp_path, "another")
    with pytest.raises(ValueError, match="active canary"):
        deployer.promote(tmp_path, "canary")
    deployer.rollback_channel(tmp_path, "canary", expected_version=trial)
    with pytest.raises(ValueError, match="channel changed"):
        canary.admit(tmp_path, "r1")
    assert deployer.channel_version(tmp_path, "stable") == baseline


def test_canary_failure_budget_rolls_back_only_canary(tmp_path):
    from sn_agent.evolver import canary
    baseline = stage(tmp_path, "baseline")
    deployer.promote_to_live(tmp_path, baseline)
    trial = stage(tmp_path, "trial")
    deployer.promote(tmp_path, "canary")
    for rid in ("r1", "r2"):
        canary.admit(tmp_path, rid)
        TraceRecorder(tmp_path / "runs" / rid).write_run(
            RunTrace(rid, release_version=trial, task_outcome="failed", finished_at="t", turns=1))
        record_run_metrics(rid, tmp_path)
    result = canary.assess(tmp_path)
    assert result["state"] == "rollback"
    assert deployer.channel_version(tmp_path, "canary") is None
    assert deployer.channel_version(tmp_path, "stable") == baseline
    assert canary.assess(tmp_path) is None


def test_canary_expiry_holds_without_promoting(tmp_path, monkeypatch):
    from sn_agent.evolver import canary
    stage(tmp_path, "trial")
    monkeypatch.setattr(canary.time, "time", lambda: 10)
    deployer.promote(tmp_path, "canary")
    monkeypatch.setattr(canary.time, "time", lambda: 4000)
    with pytest.raises(ValueError, match="expired"):
        canary.admit(tmp_path, "late")
    assert canary.assess(tmp_path)["reason_code"] == "insufficient_outcomes"
    assert deployer.channel_version(tmp_path, "stable") is None


def test_task_metric_configuration_never_falls_back_to_declarations():
    from sn_agent.eval.judge import ProgressJudge
    judge = ProgressJudge(None, "test", extractors=["verified_subgoals"],
                          primary_by_task={"coding": "objective_progress_delta"},
                          reference_by_task={"general": 4}, process_llm=False)
    steps = [progress_step(1)]
    assert judge._extract(steps).normalized == pytest.approx(1 / 5)
    assert judge._extract(steps, task_type="coding") is None
    with pytest.raises(ValueError):
        ProgressJudge(None, "test", extractors=[], reference_by_task={"coding": float("nan")})


def test_generation_budget_retries_only_uncached_candidates(tmp_path, monkeypatch):
    from sn_agent.evolver import pipeline
    from sn_agent.evolver.attribution_engine import Attribution
    attrs = [Attribution(str(i), "prompt_rule", "general", .7, "test") for i in range(2)]
    monkeypatch.setattr(pipeline, "attribute", lambda _: attrs)
    calls = []
    def generate(attr, evidence):
        calls.append(attr.weakness_id)
        return f"规则 {attr.weakness_id}：执行前检查前置条件，执行后保存可核验的输出。"
    generate.cache_version = "fixture-v1"
    generate.max_calls = 1
    first = pipeline.run_evolution([], tmp_path, content_fn=generate)
    second = pipeline.run_evolution([], tmp_path, content_fn=generate)
    assert calls == ["0", "1"]
    assert len(first["generation_failures"]) == 1
    assert not second["generation_failures"]
    assert second["deduped_candidates"] == 1
    assert second["generation_calls"] == 1


def test_frozen_refresh_keeps_membership_and_commits_partition_before_exports(tmp_path, monkeypatch):
    from sn_agent.evolver import exam_set
    for rid in ("a", "b", "c", "d"):
        TraceRecorder(tmp_path / "runs" / rid).write_run(
            RunTrace(rid, task=rid, task_outcome="succeeded"))
    train, frozen = build_exam_set(tmp_path, 1, 1)
    def fail_export(*args):
        raise OSError("interrupted export")
    monkeypatch.setattr(exam_set, "_write_items", fail_export)
    with pytest.raises(OSError):
        build_exam_set(tmp_path, 2, 2, refresh=True)
    updated_train = exam_set.load_exam_items(exam_set.exam_train_path(tmp_path))
    updated_frozen = exam_set.load_exam_items(exam_set.exam_frozen_path(tmp_path))
    assert len(updated_train) == len(updated_frozen) == 2
    assert updated_train[0] == train[0]
    assert updated_frozen[0] == frozen[0]
    assert not {i.source_run for i in updated_train} & {i.source_run for i in updated_frozen}


def test_tampered_replay_context_is_unavailable(tmp_path):
    rec = TraceRecorder(tmp_path / "runs" / "r")
    rec.write_run(RunTrace("r", task_outcome="succeeded"))
    rec.append_step(AgentStep(1, "t", "look", "", "", "after", segment_id="s",
                              decision_context=[{"role": "user", "content": "before"}]))
    rec.upsert_segment(SegmentTrace("s", "default", 1, 1))
    path = next((rec.run_dir / "replay_messages").iterdir())
    path.write_text('{"role": "user", "content": "changed"}')
    assert collect_replays(tmp_path).get("r/s").steps[0].decision_context is None


def test_completion_judge_can_validate_bundle_with_proxy_fallback_unused(tmp_path, monkeypatch):
    from sn_agent.evolver.scoring import completion_score
    baseline = stage(tmp_path, "baseline")
    trial = stage(tmp_path, "trial")
    async def run(task, **kwargs):
        return SimpleNamespace(error=None, points=int(kwargs["release_stage"] == trial))
    async def judge_score(judge, task, result):
        return result.points
    monkeypatch.setattr(gate_runner, "run_task", run)
    monkeypatch.setattr(gate_runner, "_judge_task_score_async", judge_score)
    config = SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(workspace=tmp_path / "workspace")))
    result = gate_runner.run_gate("", [str(i) for i in range(6)], config=config, data_dir=tmp_path,
                                  scorer=completion_score, judge=SimpleNamespace(scope="completion"),
                                  baseline_release_stage=baseline, candidate_release_stage=trial)
    assert result.permits_promotion


def test_unknown_task_outcome_abstains_instead_of_scoring_partial_success(tmp_path, monkeypatch):
    from sn_agent.evolver.scoring import task_outcome_score
    async def run(task, **kwargs):
        return SimpleNamespace(error=None, task_outcome="unverified", stop_reason="completed")
    monkeypatch.setattr(gate_runner, "run_task", run)
    config = SimpleNamespace(agents=SimpleNamespace(defaults=SimpleNamespace(workspace=tmp_path / "workspace")))
    result = gate_runner.run_gate("", ["task"], config=config, data_dir=tmp_path, scorer=task_outcome_score)
    assert result.decision == "abstain"
    assert not result.permits_promotion


def test_pipeline_preserves_configured_stateful_partition(tmp_path):
    from sn_agent.evolver import exam_set, pipeline
    for rid in ("a", "b"):
        TraceRecorder(tmp_path / "runs" / rid).write_run(
            RunTrace(rid, task=rid, task_type="custom_world", task_outcome="succeeded"))
    pipeline.run_evolution([], tmp_path, stateful_task_types=("custom_world",))
    items = exam_set.load_exam_items(exam_set.exam_train_path(tmp_path)) + exam_set.load_exam_items(exam_set.exam_frozen_path(tmp_path))
    assert items and all(item.stateful for item in items)


def test_rule_exposure_cursor_is_not_consumed_when_metrics_commit_fails(tmp_path, monkeypatch):
    from sn_agent.evolver import rule_metrics
    version = stage(tmp_path, "rule")
    deployer.promote_to_live(tmp_path, version)
    rec = TraceRecorder(tmp_path / "runs" / "r")
    rec.write_run(RunTrace("r", release_version=version))
    rec.append_step(AgentStep(1, "t", "act", "unrelated", "", "ok", exposed_rule_ids=["rule"]))
    original = rule_metrics.write_document
    def fail_metrics(data, key, *args, **kwargs):
        if key.startswith("rule_metrics:"):
            raise OSError("metrics commit failed")
        return original(data, key, *args, **kwargs)
    monkeypatch.setattr(rule_metrics, "write_document", fail_metrics)
    with pytest.raises(OSError):
        rule_metrics.measure_deployed_rules(tmp_path, ["r"], allow_transitions=True)
    assert read_document(tmp_path, f"exposures:{version}:rule") is None

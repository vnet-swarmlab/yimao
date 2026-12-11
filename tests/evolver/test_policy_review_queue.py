import json

from sn_agent.evolver.graph_analyzer import StepSample
from sn_agent.evolver.rule_metrics import measure_deployed_rules
from sn_agent.runtime.fragment_store import Chunk, FragmentStore


def test_low_rate_required_rule_is_reviewed_not_removed(tmp_path, monkeypatch):
    recipes_path = tmp_path / "stable-recipes.json"
    store = FragmentStore()
    coord = ("phase", "default")
    recipe = store.add_chunk(
        coord,
        Chunk(
            chunk_id="must-keep",
            text="required",
            fix_text="always verify the result",
            policy_required=True,
        ),
    )
    recipe.state = "promoted"
    store.save(recipes_path)

    monkeypatch.setattr(
        "sn_agent.evolver.rule_metrics.channel_version",
        lambda data_dir, stage: "v1",
    )
    monkeypatch.setattr(
        "sn_agent.evolver.rule_metrics.recipes_store_path",
        lambda data_dir, stage: recipes_path,
    )
    monkeypatch.setattr(
        "sn_agent.evolver.rule_metrics._collect_samples",
        lambda data_dir, run_ids: [StepSample(thought="unrelated thought", exposed_rule_ids=("must-keep",), sample_id="r:1")],
    )

    report = measure_deployed_rules(
        tmp_path,
        allow_transitions=False,
        allow_retirement=False,
    )

    assert report.review_rule_ids == ["must-keep"]
    assert report.removed_chunk_ids == []
    queued = json.loads(
        (tmp_path / "evolver" / "policy_review_queue.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert queued["decision"] == "external_review_required"

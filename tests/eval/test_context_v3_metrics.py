import json

from sn_agent.eval.context_v3_metrics import main, run_metrics


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_metrics_for_v2_and_v3_runs(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    for run in (old, new):
        run.mkdir()
        fail = {"action": '[{"tool": "send", "arguments": {"text": "open"}}]', "environment_response": "locked 1",
                "action_status": "failed", "reasoning": "", "working_memory": "", "timestamp": "t",
                "usage": {"prompt_tokens": 100}}
        _write(run / "history.jsonl", [dict(fail, step=1), dict(fail, step=2, environment_response="locked 2"),
                                       dict(fail, step=3, action_status="ok", usage={"prompt_tokens": 300})])
        _write(run / "llm_usage.jsonl", [{"category": "action", "usage": {"total_tokens": 50}},
                                         {"category": "curator", "usage": {"total_tokens": 7}}])
        (run / "goal_state.json").write_text(json.dumps({"tree": {"nodes": [{"status": "completed"}]}}))
    (new / "ledger.json").write_text("{}")
    _write(new / "ledger_rejections.jsonl", [{"type": "curation_failed"}, {"rule": "V-4"}])
    _write(new / "context_manifests.jsonl", [{"uncurated_eviction": True}, {}])

    v2, v3 = run_metrics(old), run_metrics(new)
    assert v2["format"] == "v2" and v2["curator_tokens"] is None
    assert v2["repeated_failures"] == 1  # digits are normalized: step 2 repeats step 1
    assert v2["median_step_input_tokens"] == 100 and v2["steps_per_completed_goal"] == 3
    assert v3["curator_tokens"] == 7 and v3["total_tokens"] == 57
    assert (v3["curation_failures"], v3["rejected_ops"], v3["uncurated_evictions"]) == (1, 1, 1)
    assert main([str(old), str(new), "--out", str(tmp_path / "r")]) == 0
    assert "| old | v2 |" in (tmp_path / "r.md").read_text()

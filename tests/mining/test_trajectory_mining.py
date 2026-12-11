import json
import types

from sn_agent.mining.trajectory_mining import (
    _select_llm_evidence,
    mine_data,
    mine_traces,
    synthesize_with_llm,
)
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


def _step(number, action, response, status="ok", failure=None):
    arguments = {"command": "invalid-command"} if action == "exec" else {}
    return AgentStep(
        step=number,
        timestamp="2026-01-01T00:00:00Z",
        action=json.dumps([{"tool": action, "arguments": arguments}]),
        reasoning="reason",
        working_memory="state",
        environment_response=response,
        action_status=status,
        failure_category=failure,
    )


def _write_run(data_dir, name="20260101-000000-a1b2c3"):
    recorder = TraceRecorder(data_dir / "runs" / name)
    recorder.write_run(RunTrace(session_id=name, task="task", task_type="coding", status="completed"))
    recorder.append_step(_step(1, "read_file", "found configuration"))
    recorder.append_step(_step(2, "exec", "Error: upstream service timed out", "error", "nonzero_exit"))
    recorder.append_step(_step(3, "exec", "Error: upstream service timed out", "error", "nonzero_exit"))
    recorder.append_step(_step(4, "exec", "Error: upstream service timed out", "error", "nonzero_exit"))
    recorder.append_step(_step(5, "exec", "Error: upstream service timed out", "error", "nonzero_exit"))
    return name


def test_mine_traces_finds_failures_and_sequences(tmp_path):
    run_id = _write_run(tmp_path)
    mined = mine_traces(tmp_path, [run_id])

    assert mined["summary"]["runs"] == 1
    assert mined["summary"]["steps"] == 5
    assert mined["failure_clusters"]
    assert mined["repeated_action_observation_loops"]
    assert mined["frequent_action_sequences"]
    assert mined["root_cause_clusters"]
    assert mined["run_outcomes"]["status_counts"] == {"completed": 1}
    assert mined["tool_statistics"][0]["affected_run_count"] == 1


def test_mine_data_writes_auditable_separate_batch(tmp_path):
    _write_run(tmp_path)
    result = mine_data(tmp_path, output_root=tmp_path / "mined")

    assert result.output_dir.is_dir()
    assert (result.output_dir / "manifest.json").exists()
    assert (result.output_dir / "traditional_patterns.json").exists()
    assert (result.output_dir / "root_causes.json").exists()
    assert (result.output_dir / "run_outcomes.json").exists()
    assert (result.output_dir / "evidence.jsonl").exists()
    assert (result.output_dir / "report.md").exists()
    assert result.llm_status == "skipped"


class _Provider:
    async def chat_with_retry(self, **_kwargs):
        return types.SimpleNamespace(content=json.dumps({
            "insights": [{
                "title": "Avoid retry loop",
                "kind": "failure_pattern",
                "claim": "Repeated command fails.",
                "why_valuable": "It wastes steps.",
                "recommended_use": "Switch mechanism.",
                "confidence": 0.8,
                "evidence_refs": ["ev-0001"],
            }],
            "unknowns": ["Need task-level verifier"],
        }))


async def test_llm_synthesis_keeps_only_known_evidence_references():
    traditional = {
        "summary": {},
        "tool_statistics": [],
        "failure_clusters": [],
        "repeated_action_observation_loops": [],
        "frequent_action_sequences": [],
        "runtime_log_patterns": [],
        "evidence": [{"evidence_id": "ev-0001", "excerpt": "error"}],
    }
    result = await synthesize_with_llm(_Provider(), "test", traditional)

    assert result["status"] == "ok"
    assert result["insights"][0]["evidence_refs"] == ["ev-0001"]


def test_llm_evidence_selection_prefers_finding_references():
    traditional = {
        "root_cause_clusters": [{"evidence_refs": ["ev-0003"]}],
        "failure_clusters": [],
        "repeated_action_observation_loops": [],
        "frequent_action_sequences": [],
        "runtime_log_patterns": [],
        "transcript_error_patterns": [],
        "evidence": [
            {"evidence_id": "ev-0001", "kind": "trace_step", "run_id": "r1"},
            {"evidence_id": "ev-0002", "kind": "trace_step", "run_id": "r1"},
            {"evidence_id": "ev-0003", "kind": "runtime_log", "run_id": ""},
        ],
    }

    selected = _select_llm_evidence(traditional)

    assert selected[0]["evidence_id"] == "ev-0003"


def test_transcript_mining_ignores_displayed_source_code(tmp_path):
    _write_run(tmp_path)
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    (transcripts / "sample.log").write_text(
        "[2026-01-01] environment:\n"
        "12| except Exception: timeout = 3\n"
        "指令错误，请输入 help 查看游戏帮助。\n"
        "指令错误，请输入 help 查看游戏帮助。\n",
        encoding="utf-8",
    )

    mined = mine_traces(tmp_path)
    patterns = [row["pattern"] for row in mined["transcript_error_patterns"]]

    assert "指令错误，请输入 help 查看游戏帮助。" in patterns
    assert not any("except exception" in pattern for pattern in patterns)

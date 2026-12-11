import json

from sn_agent.eval.baseline import collect, main, summarize

SUITE = {"name": "t", "milestones": {"出生": "牛头飞起一脚"},
         "tasks": [{"id": "fish", "task": "钓 一条鱼", "milestones": {"找到店主": "刘老实\\("}},
                   {"id": "sew", "task": "缝衣"}]}


def _run(root, name, task, *, done, steps, tokens):
    run = root / name
    (run / "task_memory_runtime").mkdir(parents=True)
    (run / "session.json").write_text(json.dumps({
        "task": task, "task_outcome": "incomplete", "started_at": "2026-11-04T01:00:00Z",
        "finished_at": "2026-11-04T02:00:00Z", "build_identity": {"code_fingerprint": "abcdef123"}}))
    nodes = [{"goal_id": "g0", "status": "completed" if done else "open"}, {"goal_id": "g1", "status": "completed"}]
    (run / "goal_state.json").write_text(json.dumps({"tree": {"root_id": "g0", "nodes": nodes}}))
    history = [{"step": n, "timestamp": "2026-11-04T01:30:00Z",
                "environment_response": {1: "你的眼前一黑 你的眼前一黑", 2: "牛头飞起一脚",
                                         3: "事实：- 长安杂货铺老板 刘老实(liu laoshi) 卖钓竿",
                                         4: "杂货铺老板 刘老实(liu laoshi)"}.get(n, "ok")}
               for n in range(1, steps + 1)]
    history[min(2, steps - 1)]["action"] = json.dumps([{"tool": "mem_query", "arguments": {"q": "刘老实"}}])
    (run / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in history))
    (run / "llm_usage.jsonl").write_text(json.dumps({"usage": {"total_tokens": tokens}}) + "\n")
    memory = [{"memory_run_id": "a", "operation": "query"}, {"memory_run_id": "b", "operation": "curate", "error": "x"}]
    (run / "task_memory_runtime" / "task_memory_agent_runs.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in memory))


def test_baseline_groups_runs_by_task_and_measures_successes(tmp_path):
    _run(tmp_path, "20261104-010000-aaaaaa", "钓一条鱼", done=True, steps=4, tokens=2_000_000)
    _run(tmp_path, "20261104-020000-bbbbbb", "钓 一条 鱼", done=False, steps=9, tokens=5_000_000)
    _run(tmp_path, "20261103-020000-cccccc", "钓一条鱼", done=True, steps=1, tokens=1)  # before --since
    _run(tmp_path, "20261104-030000-dddddd", "别的任务", done=True, steps=1, tokens=1)

    rows = collect(tmp_path, SUITE, since="2026-11-04")
    assert [r["run"][-6:] for r in rows] == ["aaaaaa", "bbbbbb"]  # whitespace in task text is ignored
    won = rows[0]
    assert (won["outcome"], won["minutes"], won["steps"], won["deaths"]) == ("succeeded", 60.0, 4, 1)
    assert (won["goals_done"], won["goals_total"], won["memory_ok"], won["memory_total"]) == (1, 1, 1, 2)
    assert rows[1]["outcome"] == "incomplete" and rows[1]["minutes"] == 30.0  # last step, not finished_at
    assert won["milestones"] == {"出生": 2, "找到店主": 4}  # step 3 is a memory query naming him, not a visit

    fish, sew = summarize(rows, SUITE)
    assert (fish["runs"], fish["succeeded"], fish["success_rate"]) == (2, 1, "50%")
    assert (fish["median_steps"], fish["median_tokens_m"]) == (4, 2.0)  # successes only
    assert sew["runs"] == 0 and sew["success_rate"] == ""
    assert fish["milestones"] == "出生 2（2/2） · 找到店主 4（2/2）"
    assert collect(tmp_path, SUITE, since="2026-11-04", code="zzz") == []

    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps(SUITE, ensure_ascii=False))
    out = tmp_path / "r" / "base"
    assert main(["--suite", str(suite), "--runs-dir", str(tmp_path), "--since", "2026-11-04", "--out", str(out)]) == 0
    report = out.with_suffix(".md").read_text()
    assert "| fish | 2 | 1 | 50% |" in report and "出生@2 找到店主@4" in report

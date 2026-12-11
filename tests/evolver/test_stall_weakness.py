"""方案②：白忙/重复动作停滞 → 弱点 → 归因 → 证据 端到端测试。"""

import json

from sn_agent.evolver.attribution_engine import attribute
from sn_agent.evolver.evidence import build_weakness_evidence
from sn_agent.evolver.observation_builder import build_batch_from_runs
from sn_agent.evolver.pipeline import run_evolution
from sn_agent.evolver.stall_detector import action_kind, analyze_steps
from sn_agent.evolver.weakness_miner import Weakness, mine
from sn_agent.runtime.trace import AgentStep, RunTrace, TraceRecorder


def _act(tool, **args):
    return json.dumps([{"tool": tool, "arguments": args}], ensure_ascii=False)


def _thrash_run(data_dir, run_id="r1", status="completed"):
    """模拟 write probeN.py → exec 反复重建的刷屏 run。"""
    rec = TraceRecorder(data_dir / "runs" / run_id)
    rec.write_run(RunTrace(session_id=run_id, task="登录成长为顶级高手",
                           task_type="interactive_env", status=status))
    step = 0
    for i in range(1, 7):  # map1..map6：写脚本→跑脚本
        step += 1
        rec.append_step(AgentStep(step, "t", _act("write_file", path=f"scripts/probe{i}.py"),
                                  "再写个探路脚本", "wm", "Successfully wrote"))
        step += 1
        rec.append_step(AgentStep(step, "t", _act("exec", command=f"python3 probe{i}.py"),
                                  "跑一下", "wm", "你在扬州"))
    return rec


class TestActionKind:
    def test_digits_normalized_to_same_kind(self):
        k5 = action_kind(_act("write_file", path="scripts/probe5.py"))
        k6 = action_kind(_act("write_file", path="scripts/probe6.py"))
        assert k5 == k6 == "write_file:probe#.py"

    def test_final_answer_ignored(self):
        assert action_kind("final_answer") == ""

    def test_unhandled_tool_distinguished_by_args(self):
        # 各异的 task_plan 调用 → 不同 kind（不再塌成 "task_plan:" 误判 71% 重复）
        a = action_kind(_act("task_plan", steps=[{"step": "探路", "status": "pending"}]))
        b = action_kind(_act("task_plan", steps=[{"step": "打铁", "status": "done"}]))
        assert a != b
        # 完全相同参数 → 同 kind
        assert action_kind(_act("task_plan", steps=[{"step": "x"}])) == \
            action_kind(_act("task_plan", steps=[{"step": "x"}]))


class TestAnalyzeSteps:
    def test_detects_repetition(self):
        steps = [
            AgentStep(i, "t", _act("exec", command=f"python3 probe{i}.py"), "", "", "")
            for i in range(1, 8)
        ]
        sig = analyze_steps(steps)
        assert sig.n_steps == 7
        assert sig.is_stalled() is True
        assert sig.top_kind == "exec:python# probe#.py" and sig.top_count == 7

    def test_diverse_actions_not_stalled(self):
        steps = [
            AgentStep(1, "t", _act("read_file", path="a.py"), "", "", ""),
            AgentStep(2, "t", _act("write_file", path="b.py"), "", "", ""),
            AgentStep(3, "t", _act("grep", pattern="x"), "", "", ""),
        ]
        assert analyze_steps(steps).is_stalled() is False

    def test_semantic_failures_stall_even_with_diverse_actions(self):
        feedback = [
            "对不起，无可奉告。",
            "我从没听说过这事，你去问别人吧。",
            "指令错误，请输入 help 查看游戏帮助。",
            "没有针对这项主题的说明文件。",
            "没听说过，没听说过。",
            "看清楚牌子，上面哪里有这个地方？",
        ]
        steps = [
            AgentStep(
                index,
                "t",
                _act("exec", command=f"probe-{index}"),
                "换个说法试试",
                "wm",
                result,
            )
            for index, result in enumerate(feedback, 1)
        ]
        signal = analyze_steps(steps)
        assert signal.is_stalled() is True
        assert signal.reason == "semantic_no_progress"
        assert signal.semantic_no_progress_ratio >= 0.8

    def test_semantic_stall_is_attributed_to_goal_policy(self):
        weakness = Weakness(
            "wk-semantic",
            "intra_run_stall",
            "interactive_env",
            "stall:semantic_no_progress:exec:probe",
            1.0,
            1,
        )
        assert attribute([weakness])[0].asset_type == "goal_policy"


class TestObservationStall:
    def test_stall_signature_and_flag(self, tmp_path):
        _thrash_run(tmp_path, "r1", status="error")  # fail
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        obs = batch.observations[0]
        assert obs.stalled is True
        assert obs.stall_ratio > 0.5
        # fail 的 stall run 错误签名归到 stall:kind（比 status 更可归因）
        assert obs.error_signature.startswith("stall:")


class TestSingleRunStallWeakness:
    def test_single_thrash_run_becomes_weakness(self, tmp_path):
        # 关键：单个刷屏 run 即成弱点，不需要跨 run 攒够 min_samples
        _thrash_run(tmp_path, "r1", status="completed")  # 即使自称完成，白忙仍是弱点
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        weaknesses = mine(batch, min_samples=3)  # min_samples=3 也不挡 intra_run_stall
        stall = [w for w in weaknesses if w.category == "intra_run_stall"]
        assert len(stall) == 1
        assert stall[0].task_type == "interactive_env"
        assert "r1" in stall[0].evidence

    def test_stall_attributed_to_skill(self):
        wk = Weakness("wk-stall-x", "intra_run_stall", "interactive_env",
                      "stall:write_file:probe#.py", 1.0, 1, evidence=["r1"])
        attrs = attribute([wk])
        assert attrs[0].asset_type == "skill"

    def test_evidence_header_points_out_repetition(self, tmp_path):
        _thrash_run(tmp_path, "r1", status="error")
        wk = Weakness("wk-stall-x", "intra_run_stall", "interactive_env",
                      "stall:write_file:probe#.py", 1.0, 1, evidence=["r1"])
        text = build_weakness_evidence(wk, tmp_path)
        assert "反复重建" in text and "可复用" in text
        assert "probe" in text  # 轨迹里能看到重复的写脚本动作


class TestStallOverridesLenientPass:
    def test_stalled_uncompleted_run_is_fail_despite_pass_verdict(self, tmp_path):
        # judge 宽松放行（verdict=pass）+ 中断未收尾 + 客观停滞 → outcome 应为 fail
        _thrash_run(tmp_path, "r1", status="running")  # 中断/未收尾
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"], verdicts={"r1": "pass"})
        assert batch.observations[0].outcome == "fail"

    def test_completed_run_still_trusts_pass_verdict(self, tmp_path):
        # 正常收尾的 run 即便有重复动作，也尊重 judge 的 pass（不误伤）
        _thrash_run(tmp_path, "r1", status="completed")
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"], verdicts={"r1": "pass"})
        assert batch.observations[0].outcome == "pass"


class TestPlanStagnation:
    def _varied_plan_run(self, data_dir, run_id="r1"):
        """动作各异（不触发动作级停滞），但声明子目标长期不完成 → 仅计划级停滞。"""
        rec = TraceRecorder(data_dir / "runs" / run_id)
        rec.write_run(RunTrace(session_id=run_id, task="调研任务",
                               task_type="research", status="error"))
        # 首步：task_plan 完成 1 个子目标
        rec.append_step(AgentStep(1, "t", _act("task_plan", steps=[
            {"step": "读文档", "status": "completed"},
            {"step": "汇总结论", "status": "in_progress"}]), "", "", ""))
        # 之后 60 步各异 read（文件名互不相同 → 动作 kind 不重复），无新子目标完成
        names = [f"{a}{b}.md" for a in "abcdefgh" for b in "abcdefgh"]
        for i, name in enumerate(names[:60], start=2):
            rec.append_step(AgentStep(i, "t", _act("read_file", path=name),
                                      "换个资料看", "wm", "内容"))
        return rec

    def test_plan_stall_fires_when_actions_varied(self, tmp_path):
        self._varied_plan_run(tmp_path)
        steps = TraceRecorder(tmp_path / "runs" / "r1").read_steps()
        # 动作各异 → 动作级停滞不触发；但计划级停滞触发
        assert analyze_steps(steps).is_stalled() is False
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        obs = batch.observations[0]
        assert obs.plan_stalled is True and obs.plan_completed == 1
        weaknesses = mine(batch, min_samples=3)
        plan = [w for w in weaknesses if "plan_no_progress" in w.signature]
        assert len(plan) == 1 and plan[0].task_type == "research"
        # 计划级停滞 → 沉淀 skill（先拆最小可验证子目标）
        assert attribute(plan)[0].asset_type == "skill"

    def test_plan_stall_evidence_points_to_subgoals(self, tmp_path):
        self._varied_plan_run(tmp_path)
        weaknesses = mine(build_batch_from_runs([tmp_path / "runs" / "r1"]), min_samples=3)
        plan = next(w for w in weaknesses if "plan_no_progress" in w.signature)
        text = build_weakness_evidence(plan, tmp_path)
        assert "子目标" in text and "最小" in text


class TestEndToEndPipeline:
    def test_thrash_run_produces_skill_candidate_with_evidence(self, tmp_path):
        _thrash_run(tmp_path, "r1", status="error")
        seen = {}

        def content_fn(attr, evidence):
            seen[attr.weakness_id] = (attr.asset_type, evidence)
            return "沉淀的可复用流程规则"

        summary = run_evolution(["r1"], tmp_path, content_fn=content_fn, min_samples=3)
        # 单刷屏 run 也产出候选（intra_run_stall 不受 min_samples 限制）
        stall_cands = [c for c in summary["candidates"]
                       if c["source_weakness_id"].startswith("wk-stall")]
        assert stall_cands, "刷屏 run 应产出 stall 候选补丁"
        # 该候选归到 skill，且证据里带上了'反复重建'的诊断与真实轨迹
        wid = stall_cands[0]["source_weakness_id"]
        asset_type, evidence = seen[wid]
        assert asset_type == "skill"
        assert "反复重建" in evidence and "probe" in evidence


class TestNonCapabilityWhitelist:
    """P0-2 归因白名单：人工中断/进程被杀等环境事件不产生弱点候选。"""

    def _run(self, data_dir, run_id, status="interrupted", error=None, failed_tools=None):
        rec = TraceRecorder(data_dir / "runs" / run_id)
        rec.write_run(RunTrace(
            session_id=run_id, task="做任务", task_type="interactive_env",
            status=status, error=error, failed_tools=failed_tools or [],
        ))
        # 少量不停滞的正常步（避免触发停滞 fail 分支）
        rec.append_step(AgentStep(1, "t", _act("exec", command="ls"), "看", "wm", "ok"))
        return rec

    def test_interrupted_is_unknown_not_fail(self, tmp_path):
        # 人工 /stop 无评测 → unknown，不推高 task_type 失败率
        self._run(tmp_path, "r1", status="interrupted")
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        assert batch.observations[0].outcome == "unknown"
        assert batch.observations[0].error_signature == ""

    def test_cancelled_error_not_a_weakness(self, tmp_path):
        for i, err in enumerate(["CancelledError: ", "KeyboardInterrupt"]):
            self._run(tmp_path, f"rc{i}", status="error", error=err)
        batch = build_batch_from_runs(
            [tmp_path / "runs" / f"rc{i}" for i in range(2)])
        weaknesses = mine(batch, min_samples=1)
        assert not [w for w in weaknesses if "wk-error" in w.weakness_id]

    def test_kill9_tool_detail_skipped(self, tmp_path):
        ft = [{"name": "write_stdin", "detail": "process exited with code -9", "count": 3}]
        self._run(tmp_path, "r1", status="error", failed_tools=ft)
        batch = build_batch_from_runs([tmp_path / "runs" / "r1"])
        # kill -9 被跳过 → 落到 status 兜底签名，而非 tool:write_stdin:-9
        assert "exited with code -9" not in batch.observations[0].error_signature

    def test_real_tool_error_still_attributed(self, tmp_path):
        # 白名单不误伤：真实工具错误仍产出 recurring_error 弱点
        ft = [{"name": "exec", "detail": "No such file or directory", "count": 5}]
        for i in range(2):
            self._run(tmp_path, f"rr{i}", status="error", failed_tools=ft)
        batch = build_batch_from_runs(
            [tmp_path / "runs" / f"rr{i}" for i in range(2)])
        weaknesses = mine(batch, min_samples=1)
        assert [w for w in weaknesses
                if w.category == "recurring_error" and "exec" in w.signature]

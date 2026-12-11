"""静态质量筛（进化①）：零成本预筛，补上自动路径的 gate 空白。"""

from __future__ import annotations

from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.static_gate import static_reject_reason


def _cand(content: str, asset: str = "prompt_rule") -> PatchCandidate:
    return PatchCandidate(
        candidate_id="c1", target_asset_type=asset, target_hint="general",
        patch_kind="add", content=content, rationale="r", source_weakness_id="w",
    )


class TestStaticGate:
    def test_good_content_passes(self):
        good = "交互式环境必须先建立持久会话并全程复用，避免每步重连导致吞吐锁死。"
        assert static_reject_reason(_cand(good)) is None

    def test_too_short_rejected(self):
        assert "过短" in static_reject_reason(_cand("用会话"))

    def test_too_long_rejected(self):
        assert "过长" in static_reject_reason(_cand("规则内容说明" * 300))

    def test_placeholder_marker_rejected(self):
        content = "会话复用策略的具体步骤如下所示 TODO 待补充完整内容后再启用"
        assert "占位标记" in static_reject_reason(_cand(content))

    def test_meta_prefix_rejected(self):
        content = "抱歉，我无法根据你提供的证据生成合适的规则内容，请补充更多信息"
        assert "元话语" in static_reject_reason(_cand(content))

    def test_repeated_lines_rejected(self):
        content = "\n".join(["必须复用持久会话避免重复连接"] * 6)
        assert "高度重复" in static_reject_reason(_cand(content))

    def test_trajectory_copy_rejected(self):
        content = ("step 1 执行连接命令\nstep 2 查看返回结果\n"
                   "step 3 再次执行命令\n最终观察到输出恢复正常")
        assert "照抄轨迹" in static_reject_reason(_cand(content))

    def test_normal_multiline_rule_passes(self):
        content = ("交互式环境的会话管理：\n"
                   "1. 首次连接后保留 process_id 全程复用\n"
                   "2. 用 write_stdin 续写指令，避免重复登录\n"
                   "3. 沉淀脚本须支持一次连接内批量执行")
        assert static_reject_reason(_cand(content)) is None


class TestInstanceLevelRejected:
    """原则级 > 实例级：写死单次轨迹路径的规则换台机器就失效，却仍占 prompt 预算。

    取自真实候选数据（data/evolver/candidates.jsonl，20 条中命中 1 条）。
    """

    def test_hardcoded_script_path_rejected(self):
        content = ("新增防停滞规则：同一 `exec:python# "
                   "/Users/demo/.agent/workspace/scripts/job_worker.py` "
                   "连续两次无进展后，必须改换策略而非原样重试。")
        assert "实例级" in static_reject_reason(_cand(content))

    def test_globbed_path_pattern_passes(self):
        """``/Users/*`` 是路径模式而非某次轨迹的具体文件——正当的原则级表述。

        真实候选里就有这一条；按「含绝对路径即拒」的粗判会误杀它。
        """
        content = ("修改 `exec`：执行前规范化路径并校验其是否位于工作目录内；"
                   "对 `/Users/*`、`/opt/homebrew/*` 等越界路径禁止执行，"
                   "同时返回允许的工作目录。")
        assert static_reject_reason(_cand(content)) is None

    def test_shallow_home_reference_passes(self):
        """只提到主目录层级、未下钻到具体文件的，不算实例级。"""
        content = "禁止在用户主目录 /Users/ 之外创建临时文件，统一使用工作目录下的 tmp。"
        assert static_reject_reason(_cand(content)) is None

    def test_tool_flag_mention_passes(self):
        content = ("调用 grep 前先校验并正确转义正则；不确定输入是否为合法正则时，"
                   "使用固定字符串模式（`grep -F`）避免解析失败。")
        assert static_reject_reason(_cand(content)) is None


class TestCycleIntegration:
    """静态筛必须真正拦在部署之前，且不影响正常候选。"""

    def test_cycle_rejects_low_quality_candidate(self, tmp_path, monkeypatch):
        from sn_agent.evolver import cycle as cyc

        bad = {"candidate_id": "c-bad", "target_asset_type": "prompt_rule",
               "target_hint": "general", "patch_kind": "add", "content": "短",
               "rationale": "r", "source_weakness_id": "w",
               "content_source": "generated"}
        monkeypatch.setattr(cyc, "run_evolution", lambda *a, **k: {
            "weaknesses": [], "candidates": [bad], "deduped_candidates": 0})
        result = cyc.run_evolution_cycle(tmp_path, run_ids=["r1"])
        assert len(result.outcomes) == 1
        outcome = result.outcomes[0]
        assert outcome.decision == "rejected"
        assert "静态筛拒绝" in outcome.note
        assert not result.deployed  # 未部署

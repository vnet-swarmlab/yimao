"""工具结果游程折叠（上下文优化①）：压体量但不丢信息。"""

from __future__ import annotations

import re

from sn_agent.utils.helpers import collapse_repeated_lines


class TestCollapse:
    def test_contiguous_run_folded_with_count(self):
        text = "\n".join(["你走进了一间昏暗的房间"] * 5)
        out = collapse_repeated_lines(text)
        assert out.splitlines()[0] == "你走进了一间昏暗的房间  ×5"

    def test_non_contiguous_repeats_become_references(self):
        # 真实轨迹常态：同一失败提示被别的输出隔开
        text = "\n".join([
            "You can't see any troll here!", "北边是一条通道",
            "You can't see any troll here!", "南边是石壁",
            "You can't see any troll here!",
        ])
        out = collapse_repeated_lines(text)
        assert "You can't see any troll here!" in out          # 首现保留原文
        assert out.count("You can't see any troll here!") == 1  # 后续不再重复全文
        assert "↺" in out                                       # 用短引用替代
        assert "北边是一条通道" in out and "南边是石壁" in out   # 非重复内容不动

    def test_reference_line_numbers_point_at_first_occurrence(self):
        text = "\n".join([
            "第一行内容占位", "重复出现的提示语句",
            "夹在中间的其它输出", "重复出现的提示语句",
            "又一段其它输出", "重复出现的提示语句",
        ])
        out = collapse_repeated_lines(text)
        lines = out.splitlines()
        stat = [line for line in lines if line.startswith("[重复行统计]")]
        assert stat, "应输出重复行统计"
        no = int(re.search(r"第(\d+)行", stat[0]).group(1))
        assert "重复出现的提示语句" in lines[no - 1]  # 行号指向首现位置

    def test_total_count_preserved(self):
        """折叠后仍能读出总次数——信息不丢，只是不再逐字重复。"""
        text = "\n".join(["失败的重复提示"] * 3 + ["其它"] + ["失败的重复提示"] * 4)
        out = collapse_repeated_lines(text)
        counts = [int(m) for m in re.findall(r"×(\d+)", out)]
        assert sum(counts) >= 7  # 3 + 4 全部可还原

    def test_short_and_rare_lines_untouched(self):
        text = "\n".join([">", ">", ">", "唯一的一行内容"])
        assert collapse_repeated_lines(text) == text  # 过短/低频不折叠

    def test_empty_and_small_input(self):
        assert collapse_repeated_lines("") == ""
        assert collapse_repeated_lines("单行") == "单行"

    def test_idempotent(self):
        text = "\n".join(["重复的一行提示内容"] * 6 + ["别的"])
        once = collapse_repeated_lines(text)
        assert collapse_repeated_lines(once) == once  # 幂等，重复折叠不劣化


class TestSummarize:
    """结构化摘要（上下文优化③）：替代整条丢弃，同等体量下保留可决策事实。"""

    def test_keeps_head_tail_and_metrics(self):
        from sn_agent.utils.helpers import summarize_tool_result
        lines = ["$ run game"] + [f"[mv {i} score {i*2}] 行动中" for i in range(60)] + ["Exit code: 0"]
        out = summarize_tool_result("\n".join(lines), name="exec")
        assert len(out) < len("\n".join(lines))
        assert "$ run game" in out          # 头部锚点
        assert "Exit code: 0" in out        # 尾部状态
        assert "score" in out and "→" in out  # 指标首→末变化
        assert "原 62 行" in out             # 规模可见

    def test_counts_failure_signals(self):
        from sn_agent.utils.helpers import summarize_tool_result
        lines = ["开始执行任务"] + ["Error: 无法打开文件" for _ in range(40)] + ["done"]
        out = summarize_tool_result("\n".join(lines), name="exec")
        assert "失败/错误信号" in out

    def test_short_text_not_inflated(self):
        from sn_agent.utils.helpers import summarize_tool_result
        text = "ok"
        assert len(summarize_tool_result(text, name="exec")) <= len(text)

    def test_empty_input(self):
        from sn_agent.utils.helpers import summarize_tool_result
        assert summarize_tool_result("", name="exec") == ""

"""弱点证据包（方案A：给补丁生成喂真实失败轨迹，设计文档 §11）。

补丁内容若只基于一句 rationale，LLM 是在盲写。本模块把弱点关联的失败 run 的
**末尾轨迹摘录 + 工具错误摘要** 组装成证据文本，作为 content_fn 的第二输入。
"""

from __future__ import annotations

from pathlib import Path

from sn_agent.evolver.weakness_miner import Weakness
from sn_agent.runtime.trace import TraceRecorder

_TAIL_STEPS = 4          # 每个失败 run 取末尾几步
_MAX_RUNS = 2            # 每个弱点最多取几个失败 run
_STEP_CHARS = 220        # 每步 action/env 截断长度
_MAX_CHARS = 2400        # 证据包总长上限


def _weakness_header(weakness: Weakness) -> str:
    """证据包抬头：把弱点性质摆到 LLM 眼前，尤其把'反复重建'点破。"""
    # 正向经验（进化②）：轨迹是**成功范例**而非失败样本，框架必须相反——
    # 否则 LLM 会把高效做法当问题去"修复"，生成方向完全错误的内容。
    if weakness.category.startswith("strength"):
        return (
            f"# 成功模式：{weakness.signature}（{weakness.sample_count} 个高效样本）\n"
            "以下轨迹是**单位步数子目标产出排名靠前**的成功范例，不是问题案例。\n"
            "请从中提炼一条**可复用的做法**（何时用、按什么顺序做、如何验证），"
            "写成简洁可操作的指导；只保留在同类任务中可迁移的部分，"
            "不要照抄具体命令参数或一次性的环境细节。"
        )
    line = f"# 弱点：{weakness.category} · {weakness.signature}（{weakness.sample_count} 例）"
    if weakness.category == "intra_run_stall":
        if "plan_no_progress" in weakness.signature:
            line += (
                "\n注意：该 run 长期不推进**自己在 task_plan 里声明的子目标**（完成的不同"
                "子目标长期不再新增），忙而不达。修复方向应是**先拆出一个最小、可在几步内"
                "验证完成的子目标，集中做完并给出完成证据**，再推进下一个；避免并行铺开、"
                "反复改写计划或重标旧步骤充数。"
            )
        elif "semantic_no_progress" in weakness.signature:
            line += (
                "\n注意：工具调用本身成功，但环境连续给出拒绝/不存在/未知等反馈。"
                "多次同义命令属于同一失败假设。修复方向应是记录已排除路线、切换信息层级，"
                "选择能区分新假设的高信息探针，而不是继续猜参数或措辞。"
            )
        else:
            line += (
                "\n注意：该 run 在**反复重建同一件事**（下方轨迹里同类动作多次出现），"
                "工具都成功但零进展。修复方向应是**沉淀一条可复用流程**——先复用已有产物、"
                "把重复动作抽成单一持久工具后只调用它，而不是每步新建脚本。"
            )
    return line


def build_weakness_evidence(
    weakness: Weakness,
    data_dir: str | Path,
    tail_steps: int = _TAIL_STEPS,
    max_runs: int = _MAX_RUNS,
) -> str:
    """组装一个弱点的证据包文本。无可读 trace 时返回空串。"""
    # 工具冗余类弱点的 evidence 是工具名清单（非 run_id），直接渲染静态证据，
    # 不走 run 目录读取（否则每项被当 run_id 读失败 → 证据包为空）（审查修复）。
    if weakness.category == "tool_redundancy":
        body = "\n".join(f"- {item}" for item in weakness.evidence)
        header = _weakness_header(weakness)
        return ((header + "\n\n" + body) if body else header)[:_MAX_CHARS]
    data_dir = Path(data_dir)
    parts: list[str] = []
    for task_id in weakness.evidence[:max_runs]:
        run_dir = data_dir / "runs" / task_id
        recorder = TraceRecorder(run_dir)
        run = recorder.read_run()
        if run is None:
            continue
        label = "成功" if weakness.category.startswith("strength") else "失败"
        header = f"## {label} run {task_id}（status={run.status}）"
        if run.error:
            header += f"\n终态错误：{str(run.error)[:200]}"
        failed = getattr(run, "failed_tools", None) or []
        if failed:
            tools = "; ".join(
                f"{t.get('name')}×{t.get('count', 1)}: {str(t.get('detail', ''))[:80]}"
                for t in failed[:3]
            )
            header += f"\n工具错误：{tools}"
        all_steps = recorder.read_steps()
        matches = [i for i, step in enumerate(all_steps)
                   if step.action_status == "error" or (weakness.signature and weakness.signature in step.environment_response)]
        end = min(len(all_steps), matches[0] + 2) if matches else len(all_steps)
        steps = all_steps[max(0, end - tail_steps):end]
        lines = [
            f"[step {s.step}] action: {s.action[:_STEP_CHARS]}\n"
            f"  env: {s.environment_response[:_STEP_CHARS]}"
            for s in steps
        ]
        parts.append(header + ("\n" + "\n".join(lines) if lines else ""))
    if not parts:
        return ""  # 无可读 trace：保持空串契约
    return (_weakness_header(weakness) + "\n\n" + "\n\n".join(parts))[:_MAX_CHARS]


def build_evidence_map(
    weaknesses: list[Weakness],
    data_dir: str | Path,
) -> dict[str, str]:
    """{weakness_id: 证据包文本}。"""
    return {w.weakness_id: build_weakness_evidence(w, data_dir) for w in weaknesses}

"""judge 人类校准脚手架（Phase 0：设计文档 §11「核心 task_type 一致率 ≥ 0.85」）。

按 **task_type 分层**计算 judge 判定与人工标注的一致率，并判断是否达标。

阻塞点（设计已知）：一致率**达标**需要真实人工标注样本（``human_labels``）。本模块提供
框架与计算，可用合成数据验证；真实达标依赖标注数据。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from sn_agent.eval.judge import Judge, JudgeVerdict, evaluate_all

DEFAULT_AGREEMENT_THRESHOLD = 0.85

# 人工标注归一化：与 judge 的 pass/fail 对齐
_PASS_TOKENS = {"pass", "true", "yes", "correct", "1"}
_FAIL_TOKENS = {"fail", "false", "no", "incorrect", "0"}


def normalize_label(label: str) -> str:
    """把人工标注归一为 pass/fail；无法识别归 'error'（视为不可比）。"""
    key = str(label).strip().lower()
    if key in _PASS_TOKENS:
        return "pass"
    if key in _FAIL_TOKENS:
        return "fail"
    return "error"


@dataclass
class AgreementStat:
    """单个 task_type（或整体）的一致率统计。"""

    task_type: str
    n: int = 0
    agree: int = 0

    @property
    def rate(self) -> float:
        return self.agree / self.n if self.n else 0.0


@dataclass
class AgreementReport:
    """一致率报告：分 task_type + 整体。"""

    by_task_type: dict[str, AgreementStat] = field(default_factory=dict)
    overall: AgreementStat = field(default_factory=lambda: AgreementStat("__overall__"))


def agreement_by_task_type(
    verdicts: list[JudgeVerdict],
    human_labels: dict[str, str],
) -> AgreementReport:
    """对 task_id 同时出现在 judge 判定与人工标注中的样本，按 task_type 计一致率。

    judge 的 "error" verdict 视为与人工不一致（计入 n，不计 agree）。
    """
    report = AgreementReport()
    for v in verdicts:
        if v.task_id not in human_labels:
            continue
        human = normalize_label(human_labels[v.task_id])
        agree = v.verdict == human and v.verdict in ("pass", "fail")
        stat = report.by_task_type.setdefault(v.task_type, AgreementStat(v.task_type))
        stat.n += 1
        report.overall.n += 1
        if agree:
            stat.agree += 1
            report.overall.agree += 1
    return report


def meets_threshold(
    report: AgreementReport,
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    core_task_types: list[str] | None = None,
    min_samples: int = 1,
) -> bool:
    """核心 task_type（样本数 ≥ min_samples）的一致率是否都达标。

    ``core_task_types=None`` 时对报告中出现的所有 task_type 判定。
    没有任何达到 min_samples 的核心类型时返回 False（无证据不算达标）。
    """
    types = core_task_types if core_task_types is not None else list(report.by_task_type)
    evaluated = [
        report.by_task_type[t]
        for t in types
        if t in report.by_task_type and report.by_task_type[t].n >= min_samples
    ]
    if not evaluated:
        return False
    return all(stat.rate >= threshold for stat in evaluated)


def status_path(data_dir: str | Path) -> Path:
    return Path(data_dir) / "eval" / "calibration_status.json"


def save_status(
    data_dir: str | Path,
    report: AgreementReport,
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
) -> dict:
    """把最近一次校准结果落盘，供 evolve-cycle 的 judge 闸门查询。"""
    from sn_agent.runtime.trace import utc_now_iso

    status = {
        "overall_rate": report.overall.rate,
        "n": report.overall.n,
        "threshold": threshold,
        "ok": meets_threshold(report, threshold=threshold),
        "by_task_type": {
            t: {"rate": s.rate, "n": s.n} for t, s in report.by_task_type.items()
        },
        "checked_at": utc_now_iso(),
    }
    path = status_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return status


def judge_verdicts_usable(
    data_dir: str | Path,
    threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
) -> tuple[bool, str]:
    """judge verdict 是否可参与进化 outcome：校准达标才可用（无记录/未达标均不可用）。

    返回 (可用, 原因)。校准会随 judge/模型演进过期——状态文件只反映最近一次
    ``sn-agent calibrate`` 的结果，换模型后应重跑校准。
    """
    path = status_path(data_dir)
    if not path.exists():
        return False, "无校准记录（先 sn-agent label 标注，再 sn-agent calibrate）"
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False, "校准状态文件损坏，请重跑 sn-agent calibrate"
    if not status.get("ok"):
        return False, (
            f"一致率 {status.get('overall_rate', 0.0):.0%}"
            f"（{status.get('n', 0)} 样本）未达阈值 {status.get('threshold', threshold):.0%}"
        )
    return True, f"一致率 {status['overall_rate']:.0%}（{status['n']} 样本）达标"


async def run_calibration(
    judge: Judge,
    samples: list,
    human_labels: dict[str, str],
) -> tuple[list[JudgeVerdict], AgreementReport]:
    """跑一遍 judge 并对照人工标注产出一致率报告。"""
    verdicts = await evaluate_all(judge, samples)
    report = agreement_by_task_type(verdicts, human_labels)
    return verdicts, report

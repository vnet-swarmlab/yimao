"""版本管理器（Phase 1 进化层 · P1.E6，设计文档 §7 / C-6）。

职责：串行合入、组合发布、组合验证失败时**二分定位冲突**、部署（含 C-6 事件隔离钩子）、
回滚触发判定。进化事件隔离是 Version Manager 的职责——``deploy`` 内部显式调用
``on_version_change(new_version, stage)``（Phase 3 由 graph_analyzer 承接），不引入
游离的事件系统。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEPLOY_STAGES = ("shadow", "canary", "stable")

# 回滚触发指标 → 恶化方向（"down"=下降即恶化，"up"=上升即恶化）
_ROLLBACK_METRICS = {
    # 客观判分通过率：闭环的效果信号。success_rate 只反映「跑完没」，
    # agent 可以什么都没做成却正常收尾；pass_rate 反映「做成没」。
    "pass_rate": "down",
    "success_rate": "down",
    "stall_rate": "up",
    "replay_pass_rate": "down",
    "verifier_fail_rate": "up",
    "cost_per_success": "up",
    "latency": "up",
    "human_override_rate": "up",
    "safety_violation_rate": "up",
    "milestone_completion_rate": "down",
}


@dataclass
class Release:
    """一个（组合）发布。"""

    version: str
    base_version: str
    candidate_ids: list[str] = field(default_factory=list)
    stage: str | None = None


def _bump(version: str, part: str) -> str:
    major, minor, patch = (int(x) for x in version.split("."))
    if part == "minor":
        minor, patch = minor + 1, 0
    else:
        patch += 1
    return f"{major}.{minor}.{patch}"


class VersionManager:
    """harness 版本管理。"""

    def __init__(
        self,
        initial_version: str = "0.1.0",
        on_version_change: Callable[[str, str], None] | None = None,
    ) -> None:
        self.current_version = initial_version
        self.accepted: list[str] = []
        self._on_version_change = on_version_change
        self.deployments: list[Release] = []

    def merge_and_rebaseline(self, candidate_id: str) -> str:
        """串行合入一个已过 gate 的候选，patch 版本 +1，rebaseline。"""
        self.accepted.append(candidate_id)
        self.current_version = _bump(self.current_version, "patch")
        return self.current_version

    def compose_release(self, candidate_ids: list[str]) -> Release:
        """把一批候选组合成一个发布（minor +1）。"""
        version = _bump(self.current_version, "minor")
        return Release(
            version=version,
            base_version=self.current_version,
            candidate_ids=list(candidate_ids),
        )

    def bisect_conflicts(
        self,
        candidate_ids: list[str],
        validate_fn: Callable[[list[str]], bool],
    ) -> str | None:
        """组合验证失败时二分定位第一个使前缀由通过转失败的冲突候选。

        约定 ``validate_fn(subset) -> bool``（True=通过）。假设空集通过、全集失败，
        且加入候选只会让结果单调变差。返回冲突候选 id；无法定位返回 None。
        """
        if not candidate_ids or validate_fn(candidate_ids):
            return None
        # 不变式：candidate_ids[:lo] 通过，candidate_ids[:hi] 失败
        lo, hi = 0, len(candidate_ids)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if validate_fn(candidate_ids[:mid]):
                lo = mid
            else:
                hi = mid
        return candidate_ids[hi - 1]

    def deploy(self, release: Release, mode: str = "shadow") -> Release:
        """部署到某阶段。**必须**触发 C-6 事件隔离钩子。"""
        if mode not in DEPLOY_STAGES:
            raise ValueError(f"非法部署阶段：{mode}")
        release.stage = mode
        self.current_version = release.version
        self.deployments.append(release)
        # C-6：进化事件隔离——显式通知版本变更（Phase 3 由 graph_analyzer 承接）
        if self._on_version_change is not None:
            self._on_version_change(release.version, mode)
        return release

    def to_dict(self) -> dict:
        """序列化版本状态（current_version / accepted / deployments）。"""
        return {
            "current_version": self.current_version,
            "accepted": list(self.accepted),
            "deployments": [asdict(r) for r in self.deployments],
        }

    @classmethod
    def from_dict(
        cls,
        data: dict,
        on_version_change: Callable[[str, str], None] | None = None,
    ) -> VersionManager:
        """从 ``to_dict`` 的结果重建（容忍缺字段）。"""
        vm = cls(
            initial_version=data.get("current_version", "0.1.0"),
            on_version_change=on_version_change,
        )
        vm.accepted = list(data.get("accepted", []))
        vm.deployments = [Release(**r) for r in data.get("deployments", [])]
        return vm

    def save(self, path: str | Path) -> None:
        """落盘版本状态为 JSON。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        on_version_change: Callable[[str, str], None] | None = None,
    ) -> VersionManager:
        """从 JSON 载入；文件不存在则返回起始版本的新实例。"""
        path = Path(path)
        if not path.exists():
            return cls(on_version_change=on_version_change)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data, on_version_change=on_version_change)

    def should_rollback(
        self,
        before: dict[str, float],
        after: dict[str, float],
        tolerance: float = 0.0,
    ) -> tuple[bool, list[str]]:
        """按回滚触发指标比较新旧版本，返回 (是否回滚, 触发原因列表)。"""
        reasons: list[str] = []
        for metric, direction in _ROLLBACK_METRICS.items():
            if metric not in before or metric not in after:
                continue
            b, a = before[metric], after[metric]
            if direction == "down" and a < b - tolerance:
                reasons.append(f"{metric} 下降 {b:.4f}→{a:.4f}")
            elif direction == "up" and a > b + tolerance:
                reasons.append(f"{metric} 上升 {b:.4f}→{a:.4f}")
        return (bool(reasons), reasons)

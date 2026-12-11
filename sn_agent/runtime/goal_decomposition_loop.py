"""目标分解循环（Phase 1 · P1.G4，设计文档 §4.1 / 第13章）。

保留生产计划投影使用的树、单焦点选择、账本和持久化。完成证据由 PlanGoalBridge /
CompletionContract 处理，不再维护独立的观察判定或自动重激活循环。
conditions 仅为历史快照与只读展示保留，不驱动执行。

【兼容适配 C-7】创建从未出现过的 Coord=(阶段子目标, segment_type) 时，同步调用
``coord_initializer(coord)``。Phase 0/1 该回调可为空；Phase 3 由 FragmentStore 的
``ensure_coord_initialized`` 接入（此处只依赖注入，不耦合 Phase 3 桩）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

from sn_agent.runtime.completion_matcher import CompletionCondition
from sn_agent.runtime.feasibility_ledger import FeasibilityLedger, TriggerCondition
from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree, GoalNode
from sn_agent.runtime.goal_structure import GoalStructure, build_goal_structure


@dataclass
class SubGoalSpec:
    """一次分解中新增的子目标规格。"""

    description: str
    relation: str = "requires"
    condition: CompletionCondition | None = None
    coord: tuple[str, str] | None = None  # (阶段子目标, segment_type)，用于 C-7


class GoalDecompositionLoop:
    """目标投影的存储与焦点选择；不包含第二套任务执行循环。"""

    def __init__(
        self,
        tree: GoalEvolutionTree,
        ledger: FeasibilityLedger | None = None,
        coord_initializer: Callable[[tuple[str, str]], None] | None = None,
    ) -> None:
        self.tree = tree
        self.ledger = ledger or FeasibilityLedger()
        self._conditions: dict[str, CompletionCondition] = {}
        self._coord_initializer = coord_initializer
        self._seen_coords: set[tuple[str, str]] = set()

    # ---- 分解（按需生长）----

    def decompose(self, parent_id: str, subgoals: list[SubGoalSpec]) -> list[str]:
        """在 parent 下新增一批子目标，绑定完成条件，处理新 Coord 初始化（C-7）。"""
        ids: list[str] = []
        for spec in subgoals:
            gid = self.tree.add_goal(spec.description, parent_id, spec.relation)
            if spec.condition is not None:
                self._conditions[gid] = spec.condition
            if spec.coord is not None and spec.coord not in self._seen_coords:
                self._seen_coords.add(spec.coord)
                if self._coord_initializer is not None:
                    self._coord_initializer(spec.coord)
            ids.append(gid)
        return ids


    # ---- 单焦点选择 ----

    def _open_leaves(self) -> list[GoalNode]:
        """DFS 前序收集「开放且无开放子目标」的前沿叶子（稳定顺序）。"""
        result: list[GoalNode] = []

        def dfs(gid: str) -> None:
            node = self.tree.get(gid)
            children = self.tree.children(gid)
            has_open_child = any(c.status == "open" for c in children)
            if node.status == "open" and not has_open_child:
                result.append(node)
            for c in children:
                dfs(c.goal_id)

        dfs(self.tree.root_id)
        return result

    def select_focus(self, *, executable_only: bool = False) -> str | None:
        """选唯一焦点：第一个开放前沿叶子。无开放叶子则清空焦点并返回 None。"""
        leaves = self._open_leaves()
        if executable_only:
            leaves = [node for node in leaves if node.goal_type != "phase"]
        if not leaves:
            self.tree.focused_goal_id = None
            return None
        focus_id = leaves[0].goal_id
        self.tree.set_focus(focus_id)
        return focus_id


    # ---- 阻塞与重激活 ----

    def block_focus(
        self,
        state: str = "retry_conditioned",
        reason: str = "",
        trigger: TriggerCondition | None = None,
    ) -> str | None:
        """把当前焦点标记为 blocked 入账本，并把焦点移到别处。返回被阻塞的 goal_id。"""
        focus = self.tree.focus()
        if focus is None:
            return None
        self.tree.set_status(focus.goal_id, "blocked")
        self.ledger.record(focus.goal_id, state, reason, trigger)
        self.select_focus()
        return focus.goal_id


    # ---- 投影 ----

    def structure(self) -> GoalStructure:
        return build_goal_structure(self.tree, self._conditions, self.ledger)

    def to_dict(self) -> dict:
        return {
            "tree": self.tree.to_dict(),
            "ledger": self.ledger.to_dict(),
            "conditions": {goal_id: asdict(cond) for goal_id, cond in self._conditions.items()},
            "seen_coords": [list(coord) for coord in sorted(self._seen_coords)],
        }

    def save(self, path) -> None:
        import json
        from pathlib import Path

        from sn_agent.utils.redaction import redact_tree

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # 落盘前脱敏（§536）：目标描述常含任务原文（可能带凭据）。只脱敏落盘副本，
        # 内存态不动——与 trace.append_step 同模式。
        target.write_text(
            json.dumps(redact_tree(self.to_dict()), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(
        cls,
        data: dict,
        coord_initializer: Callable[[tuple[str, str]], None] | None = None,
    ) -> "GoalDecompositionLoop":
        loop = cls(
            GoalEvolutionTree.from_dict(data["tree"]),
            ledger=FeasibilityLedger.from_dict(data.get("ledger", {})),
            coord_initializer=coord_initializer,
        )
        loop._conditions = {
            str(goal_id): CompletionCondition(**raw)
            for goal_id, raw in data.get("conditions", {}).items()
        }
        loop._seen_coords = {tuple(coord) for coord in data.get("seen_coords", [])}
        return loop

    @classmethod
    def load(cls, path) -> "GoalDecompositionLoop | None":
        import json
        from pathlib import Path

        target = Path(path)
        if not target.exists():
            return None
        try:
            return cls.from_dict(json.loads(target.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None


# 占位：Phase 3 用真实 fragment_store.ensure_coord_initialized 替换此默认回调。
def noop_coord_initializer(coord: tuple[str, str]) -> None:  # pragma: no cover
    """默认 Coord 初始化回调（Phase 0/1 无操作）。"""
    return None

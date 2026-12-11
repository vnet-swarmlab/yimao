"""目标演化树（Phase 1 · P1.G1，设计文档 §4.1）。

面向演化的长期目标结构：任意深度节点、父子关系、状态迁移、完成证据、旧分支保留。

三条设计底线（§4.1）在此结构上的落地：
1. **目标是结果不是动作**——``GoalNode.description`` 描述世界要变成什么样（不校验措辞，
   由调用方遵守）。
2. **完成必须由证据声明**——``complete()`` / ``set_status("completed")`` 强制要求非空
   evidence，否则报错。
3. **重规划是修订未来不是改写过去**——状态迁移只改 status、不删节点；旧分支以
   superseded/blocked/abandoned 保留。

单焦点，多可能性：树可有多分支，但同一时刻只有一个 ``focused_goal_id``；根到焦点叶子
的路径 = active chain。父目标被前置条件阻塞时，在其下建辅助目标并记 ``resume_goal_id``，
辅助目标完成后自动把焦点返回原目标。

目标关系语义（子→父）：requires / alternative / verifies / explores / recovers /
unlocks / resumes / follows。
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from sn_agent.runtime.trace import utc_now_iso

# 目标状态：open 可推进；其余为迁移后的终局/阻塞态
GOAL_STATUSES = ("open", "completed", "blocked", "superseded", "abandoned")
# 终局态：不再是「开放目标」，重拆时保留不删
TERMINAL_STATUSES = ("completed", "superseded", "abandoned")
# 目标关系语义（子相对父）
GOAL_RELATIONS = (
    "requires", "alternative", "verifies", "explores",
    "recovers", "unlocks", "resumes", "follows",
)
GOAL_RELATION_ALIASES = {
    "continue": "follows",
    "continues": "follows",
    "continuation": "follows",
    "next": "follows",
    "sequel": "follows",
}


def normalize_goal_relation(relation: str, *, default: str = "follows") -> str:
    """Normalize common model aliases while keeping the tree schema strict."""
    value = str(relation or default).strip().lower() or default
    value = GOAL_RELATION_ALIASES.get(value, value)
    if value not in GOAL_RELATIONS:
        raise GoalTreeError(f"非法目标关系：{relation}")
    return value


@dataclass
class GoalNode:
    """目标树的一个节点。"""

    goal_id: str
    description: str
    parent_id: str | None = None
    relation: str | None = None  # 与父目标的关系（GOAL_RELATIONS 之一）；根为 None
    status: str = "open"
    evidence: list[str] = field(default_factory=list)  # 状态/完成证据（可追溯）
    resume_goal_id: str | None = None  # 辅助目标完成后返回的目标
    created_at: str = ""
    updated_at: str = ""
    verification_status: str = "unverified"
    # Old persisted nodes remain executable until Goal explicitly refines them.
    goal_type: str = "current"
    # 步段（长期记忆 PRD §12-1）：最近一次成为焦点的步号、进入终局态的步号；由 mark_steps 写入
    started_step: int | None = None
    ended_step: int | None = None
    # 自己当焦点的累计步数：learn7 种花「下种」挂起等刷经验，跨度 751 步、实际只做了 6 步
    focus_steps: int = 0
    # 同一口径的墙钟秒数（宗师长程：Goal 要能算出“打铁 0.3 小时经验 +1200”这种收益率）
    focus_seconds: float = 0.0

    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES


class GoalTreeError(Exception):
    """目标树非法操作。"""


class GoalEvolutionTree:
    """目标演化树：单根、单焦点、按需生长、旧分支保留。"""

    def __init__(self, root_description: str):
        self._nodes: dict[str, GoalNode] = {}
        self._live: set[str] = set()  # 本进程里见过非终局态的节点；只有它们的结束会被记步号
        self._counter = 0
        self.root_revisions: list[dict[str, str]] = []
        self.root_id = self._new_goal(root_description, parent_id=None, relation=None)
        self._nodes[self.root_id].started_step = 0
        self.focused_goal_id: str | None = self.root_id
        self._stamped_focus: str | None = self.root_id
        self.last_step: int = 0
        self._focus_step: int = 0

    # ---- 内部 ----

    def _new_goal(self, description: str, parent_id: str | None, relation: str | None) -> str:
        goal_id = f"g{self._counter}"
        self._counter += 1
        self._live.add(goal_id)
        now = utc_now_iso()
        self._nodes[goal_id] = GoalNode(
            goal_id=goal_id,
            description=description,
            parent_id=parent_id,
            relation=relation,
            created_at=now,
            updated_at=now,
        )
        return goal_id

    def _require(self, goal_id: str) -> GoalNode:
        node = self._nodes.get(goal_id)
        if node is None:
            raise GoalTreeError(f"目标不存在：{goal_id}")
        return node

    # ---- 生长 ----

    def add_goal(
        self,
        description: str,
        parent_id: str,
        relation: str = "requires",
    ) -> str:
        """在 ``parent_id`` 下新增一个目标（按需生长）。不改变焦点。"""
        self._require(parent_id)
        if relation not in GOAL_RELATIONS:
            raise GoalTreeError(f"非法目标关系：{relation}")
        return self._new_goal(description, parent_id=parent_id, relation=relation)

    def add_auxiliary_goal(
        self,
        description: str,
        for_goal_id: str,
        relation: str = "requires",
    ) -> str:
        """父目标被前置条件阻塞：在其下建辅助目标，父目标转 blocked，焦点切到辅助目标。

        辅助目标记录 ``resume_goal_id = for_goal_id``，其完成后焦点自动返回父目标。
        """
        parent = self._require(for_goal_id)
        aux_id = self.add_goal(description, parent_id=for_goal_id, relation=relation)
        self._nodes[aux_id].resume_goal_id = for_goal_id
        parent.status = "blocked"
        parent.updated_at = utc_now_iso()
        self.focused_goal_id = aux_id
        return aux_id

    def revise_root(self, description: str, reason: str) -> None:
        """Revise the user's ultimate goal while preserving an audit trail."""
        description = str(description).strip()
        if not description:
            raise GoalTreeError("修订后的根目标不能为空")
        root = self._require(self.root_id)
        if description == root.description:
            return
        now = utc_now_iso()
        self.root_revisions.append({
            "before": root.description,
            "after": description,
            "reason": str(reason).strip(),
            "timestamp": now,
        })
        root.description = description
        root.updated_at = now

    # ---- 状态迁移（只改状态，不删节点）----

    def set_status(self, goal_id: str, status: str, evidence: str | list[str] | None = None) -> None:
        """迁移目标状态。完成（completed）强制要求非空证据（底线2）。"""
        node = self._require(goal_id)
        if status not in GOAL_STATUSES:
            raise GoalTreeError(f"非法目标状态：{status}")
        ev = [evidence] if isinstance(evidence, str) else list(evidence or [])
        if status == "completed" and not any(e and e.strip() for e in ev):
            raise GoalTreeError("完成必须由证据声明（底线2）：evidence 不能为空")
        node.evidence.extend(e for e in ev if e and e.strip())
        node.status = status
        node.updated_at = utc_now_iso()

    def complete(self, goal_id: str, evidence: str | list[str]) -> None:
        """标记完成（需证据）；若是辅助目标，焦点自动返回 resume 目标并解除其阻塞。"""
        node = self._require(goal_id)
        self.set_status(goal_id, "completed", evidence)
        resume_id = node.resume_goal_id
        if resume_id and resume_id in self._nodes:
            resume_node = self._nodes[resume_id]
            pending = any(child.resume_goal_id == resume_id and not child.is_terminal()
                          for child in self.children(resume_id))
            if resume_node.status == "blocked" and not pending:
                resume_node.status = "open"
                resume_node.updated_at = utc_now_iso()
            if resume_node.status == "open":
                self.focused_goal_id = resume_id

    # ---- 焦点与查询 ----

    def set_focus(self, goal_id: str) -> None:
        """设置唯一焦点目标（单焦点不变式）。终局态目标不可作为焦点。"""
        node = self._require(goal_id)
        if node.is_terminal():
            raise GoalTreeError(f"终局态目标不可作为焦点：{goal_id}({node.status})")
        self.focused_goal_id = goal_id

    def focus(self) -> GoalNode | None:
        """当前焦点节点。"""
        return self._nodes.get(self.focused_goal_id) if self.focused_goal_id else None

    def get(self, goal_id: str) -> GoalNode:
        return self._require(goal_id)

    def children(self, goal_id: str) -> list[GoalNode]:
        return [n for n in self._nodes.values() if n.parent_id == goal_id]

    def all_goals(self) -> list[GoalNode]:
        return list(self._nodes.values())

    def open_goals(self) -> list[GoalNode]:
        return [n for n in self._nodes.values() if n.status == "open"]

    def active_chain(self, goal_id: str | None = None) -> list[GoalNode]:
        """根 → 指定目标（默认当前焦点）的唯一路径；不包含其他分支。"""
        target_id = goal_id if goal_id is not None else self.focused_goal_id
        if not target_id:
            return []
        self._require(target_id)
        chain: list[GoalNode] = []
        cur: str | None = target_id
        seen: set[str] = set()
        while cur and cur in self._nodes and cur not in seen:
            seen.add(cur)
            node = self._nodes[cur]
            chain.append(node)
            cur = node.parent_id
        chain.reverse()
        return chain

    def mark_steps(self, step: int) -> list[GoalNode]:
        """按观察到的焦点与状态记步段，返回本次新进入终局态的节点。

        每次调用都把当前焦点的增量步数与墙钟秒数结清，避免长程中途续跑丢失耗时；
        焦点换成谁，谁的 ``started_step`` 就记为本步（重新派发、恢复挂起目标时覆盖）；
        终局态节点首次被看到时记 ``ended_step``。从未成为焦点的阶段节点，起点取其后代最早的起点。
        """
        self.last_step = max(getattr(self, "last_step", 0), step)
        now = time.time()
        if getattr(self, "_focus_since", None) is None:  # new or resumed: the gap before is not anyone's
            self._focus_since = now
        focus = self.focused_goal_id
        stamped = self._nodes.get(self._stamped_focus)
        if stamped is not None:
            self._settle_focus(stamped, step, now)
        if focus != self._stamped_focus:
            if focus in self._nodes:
                self._nodes[focus].started_step = step
        elif focus in self._nodes and self._nodes[focus].started_step is None:
            self._nodes[focus].started_step = step
        self._stamped_focus = focus
        self._focus_step = step
        self._focus_since = now
        for node in self._nodes.values():
            if not node.is_terminal():
                self._live.add(node.goal_id)
                node.ended_step = None  # 重新打开的目标再结束时重记
        ended = [n for n in self._nodes.values()
                 if n.is_terminal() and n.ended_step is None and n.goal_id in self._live]
        for node in ended:
            node.ended_step = step
            if node.started_step is None:
                starts = [d.started_step for d in self._descendants(node.goal_id) if d.started_step is not None]
                node.started_step = min(starts) if starts else None
        return ended

    def _settle_focus(self, node: GoalNode, step: int, now: float) -> None:
        if node.ended_step is None and node.started_step is not None:
            base = getattr(self, "_focus_step", None)
            if base is None:
                base = node.started_step
            node.focus_steps += max(0, step - base)
            since = getattr(self, "_focus_since", None)
            if since is not None:
                node.focus_seconds += max(0.0, now - since)

    def _running_seconds(self) -> float:
        since = getattr(self, "_focus_since", None)
        return max(0.0, time.time() - since) if since is not None else 0.0

    def spent_steps(self, node: GoalNode) -> int:
        """Steps this goal had the focus, the running stretch included."""
        running = (node.goal_id == self.focused_goal_id and node.ended_step is None
                   and node.started_step is not None)
        if not running:
            return node.focus_steps
        base = getattr(self, "_focus_step", None)
        if base is None:
            base = node.started_step
        return node.focus_steps + max(0, getattr(self, "last_step", 0) - base)

    def spent_seconds(self, node: GoalNode) -> float:
        """Wall-clock seconds this goal had the focus, the running stretch included."""
        running = (node.goal_id == self.focused_goal_id and node.ended_step is None
                   and node.started_step is not None)
        return node.focus_seconds + (self._running_seconds() if running else 0.0)

    def _descendants(self, goal_id: str) -> list[GoalNode]:
        out, todo = [], [goal_id]
        while todo:
            kids = self.children(todo.pop())
            out.extend(kids)
            todo.extend(k.goal_id for k in kids)
        return out

    # ---- 序列化（面向演化的长期记忆持久化）----

    def save(self, path) -> None:
        """落盘为 JSON（方案D：目标树跨 run 持久化）。"""
        import json
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")

    @classmethod
    def load(cls, path) -> "GoalEvolutionTree | None":
        """从 JSON 加载；文件不存在/损坏返回 None（由调用方决定新建）。"""
        import json
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            return None
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError, KeyError):
            return None

    def to_dict(self) -> dict:
        return {
            "root_id": self.root_id,
            "focused_goal_id": self.focused_goal_id,
            "counter": self._counter,
            "last_step": getattr(self, "last_step", 0),
            "root_revisions": list(self.root_revisions),
            "nodes": [asdict(n) for n in self._nodes.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GoalEvolutionTree":
        tree = cls.__new__(cls)
        tree._nodes = {}
        tree.root_revisions = [
            dict(item) for item in data.get("root_revisions", []) if isinstance(item, dict)
        ]
        for raw in data.get("nodes", []):
            node = GoalNode(
                goal_id=str(raw["goal_id"]),
                description=str(raw.get("description", "")),
                parent_id=raw.get("parent_id"),
                relation=raw.get("relation"),
                status=str(raw.get("status", "open")),
                goal_type=str(raw.get("goal_type", "current")),
                evidence=list(raw.get("evidence", [])),
                resume_goal_id=raw.get("resume_goal_id"),
                created_at=str(raw.get("created_at", "")),
                updated_at=str(raw.get("updated_at", "")),
                verification_status=str(raw.get("verification_status", "unverified")),
                started_step=raw.get("started_step"),
                ended_step=raw.get("ended_step"),
                focus_steps=int(raw.get("focus_steps") or 0),
                focus_seconds=float(raw.get("focus_seconds") or 0.0),
            )
            tree._nodes[node.goal_id] = node
        tree.root_id = str(data["root_id"])
        tree.focused_goal_id = data.get("focused_goal_id")
        tree._stamped_focus = tree.focused_goal_id  # 恢复运行不算重新派发
        tree._live = {gid for gid, node in tree._nodes.items() if not node.is_terminal()}
        if "last_step" in data and data["last_step"] is not None:
            tree.last_step = int(data["last_step"])
            tree._focus_step = tree.last_step
        else:
            steps = [s for n in tree._nodes.values() for s in (n.started_step, n.ended_step) if s is not None]
            tree.last_step = max(steps) if steps else 0
            focused = tree._nodes.get(tree.focused_goal_id)
            tree._focus_step = (
                focused.started_step if focused is not None and focused.started_step is not None else tree.last_step
            )
        # 恢复计数器，避免续增时 id 冲突
        max_suffix = -1
        for gid in tree._nodes:
            if gid.startswith("g") and gid[1:].isdigit():
                max_suffix = max(max_suffix, int(gid[1:]))
        tree._counter = int(data.get("counter", max_suffix + 1))
        return tree

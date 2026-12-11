"""决策片段库 FragmentStore + Recipe 状态机（Phase 3 · P3.1/P3.2，设计文档 §4.3）。

管理 ``(Coord, Chunk)`` 的 Recipe 状态。Coord=(阶段子目标, segment_type) 二维坐标；
同一规则在不同 Coord 的有效性完全独立。只有 validated（含 pending_revalidation）/
promoted 的规则注入对应 Coord 的 Prompt。

Recipe 状态机是**三路分流判定，不是线性升级链**（《Decision Prompt 自动优化方法论》§5）。
驱动变量是 binary Rate₁ 与 soft Rate₁，**与 Rate₂ 无关**（Rate₂ 是独立优化路径）。
每轮对 draft/promoted/pending 重判：
  binary Rate₁ ≥ 0.10             → validated（有效性确认，注入 + 持续精炼）
  binary Rate₁ < 0.10 且 soft≥0.15 → promoted（精炼中间态：相关但激活不足）
  binary Rate₁ < 0.10 且 soft<0.15 → removed（与该 Coord 低相关且低激活）
  validated 连续 3 轮 binary<0.10  → relapse 回 promoted（触发重新精炼）
**promoted 是精炼态，不是晋升台阶。** 纠正型规则（policy_required）即使 soft<0.15 也不
removed，而是强制留存精炼（TRUE_FAILURE 通道）。
版本切换（进入 shadow）：validated → pending_revalidation（仍注入，等新版本样本重验证，C-5）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

Coord = tuple[str, str]

# 状态机阈值（《Decision Prompt 自动优化方法论》§5）
SOFT_PROMOTE_THRESHOLD = 0.15   # binary=0 时，soft≥此值 → promoted 精炼，否则 removed
RELAPSE_BINARY = 0.10           # validated relapse：binary Rate₁ 低于此值
RELAPSE_ROUNDS = 3              # 连续该轮数触发 relapse
TRUE_FAILURE_R1_THRESHOLD = 0.30  # policy_required 规则 Rate₁ 低于此值 → TRUE_FAILURE 告警
# promoted 停留预算：连续该轮数零激活即淘汰，不再看 soft。
# soft 衡量的是**语义相关度**不是效果，一条「永远沾边、永远不激活」的规则可以靠它
# 无限期赖着——实证：23 条已部署规则 0 淘汰、3 条连续三轮零激活仍存活，平均 Rate₁
# 只有 3.3%。promoted 每轮都会触发一次精炼，连续 N 轮仍无起色即判定精炼无望。
PROMOTED_MAX_ROUNDS = 3

RECIPE_STATES = (
    "deductive_draft", "promoted", "validated", "pending_revalidation", "removed",
)
# 注入对应 Coord Prompt 的状态
INJECTABLE_STATES = ("validated", "pending_revalidation", "promoted")
# 每轮三路重判的状态（validated 只做 relapse 检查、removed 终局）
_REJUDGED_STATES = ("deductive_draft", "promoted", "pending_revalidation")


@dataclass
class Chunk:
    """规则单元。"""

    chunk_id: str
    text: str
    fix_text: str  # 实际注入 Prompt 的文本（随 TextGrad 精炼替换）
    keyword_anchors: list[str] = field(default_factory=list)
    trigger_condition: dict | None = None  # oracle 谓词（见 trigger_oracle）
    policy_required: bool = False  # 该 Coord 必须遵守（纠正型规则的 TRUE_FAILURE 通道）


@dataclass
class Recipe:
    """一个 (Coord, Chunk) 的状态记录。空 Recipe（无 chunk）用于 C-7 初始化。"""

    coord: Coord
    chunk: Chunk | None = None
    state: str = "deductive_draft"
    # 当前 harness 版本下的逐轮 binary Rate₁（跨版本切换时清空，视为 stale）
    rate1_rounds: list[float] = field(default_factory=list)
    # 连续停留在 promoted 且零激活的轮数（一旦激活成功即清零）
    promoted_rounds: int = 0

    def is_injectable(self) -> bool:
        return self.chunk is not None and self.state in INJECTABLE_STATES

    def record_round(
        self,
        binary_rate1: float,
        soft_rate1: float = 0.0,
        advance: bool = True,
    ) -> str:
        """记录一轮测量并按三路分流推进状态机。返回新状态。

        ``advance=False``：只积累样本、不触发状态迁移（部署 shadow/canary<25% 冷启动
        保护期，见 graph_analyzer.on_harness_version_change）。
        """
        if self.chunk is None or self.state == "removed":
            return self.state
        self.rate1_rounds.append(binary_rate1)
        if not advance:
            return self.state

        if self.state == "validated":
            if self._relapsing():
                self.state = "promoted"  # relapse → 触发精炼
            return self.state

        if self.state in _REJUDGED_STATES:
            # 重验证通过必须使用与 relapse 相同的阈值。旧逻辑用 ``> 0``，
            # 导致 binary=0.01 的失活规则刚降级就立即弹回 validated，永远无法淘汰。
            if binary_rate1 >= RELAPSE_BINARY:
                self.state = "validated"
                self.promoted_rounds = 0
            elif self.chunk.policy_required:
                # 纠正型规则豁免停留预算：它「必须被遵守」，低 Rate₁ 走 TRUE_FAILURE
                # 告警交人工复核，绝不自动摘除。
                self.state = "promoted"
            elif soft_rate1 >= SOFT_PROMOTE_THRESHOLD:
                self.promoted_rounds += 1
                # 停留预算耗尽：语义再相关也不再留。promoted 是精炼**中间态**，
                # 没有出口就成了停车场。
                self.state = (
                    "removed" if self.promoted_rounds > PROMOTED_MAX_ROUNDS
                    else "promoted"
                )
            else:
                self.state = "removed"
        return self.state

    def _relapsing(self) -> bool:
        """最近连续 RELAPSE_ROUNDS 轮 binary Rate₁ 均 < RELAPSE_BINARY。"""
        if len(self.rate1_rounds) < RELAPSE_ROUNDS:
            return False
        return all(r < RELAPSE_BINARY for r in self.rate1_rounds[-RELAPSE_ROUNDS:])

    def is_true_failure(self, binary_rate1: float) -> bool:
        """policy_required 规则的 Rate₁ 低于阈值 → TRUE_FAILURE_R1 告警（驱动归因+强制精炼）。"""
        return bool(
            self.chunk
            and self.chunk.policy_required
            and binary_rate1 < TRUE_FAILURE_R1_THRESHOLD
        )

    def on_version_change(self) -> None:
        """版本切换：validated → pending_revalidation；清空本版本样本（跨版本 stale）。"""
        if self.state == "validated":
            self.state = "pending_revalidation"
        self.rate1_rounds.clear()
        # 停留预算同样按版本重置：换了 harness 版本，旧版的零激活不该算在新版头上
        self.promoted_rounds = 0


class FragmentStore:
    """决策片段库：管理各 Coord 的 Recipe，构建按 Coord 的注入片段。"""

    def __init__(self) -> None:
        # key = (coord, chunk_id)；空 Recipe 的 chunk_id = ""
        self._recipes: dict[tuple[Coord, str], Recipe] = {}

    def ensure_coord_initialized(self, coord: Coord) -> Recipe:
        """C-7：Coord 无任何 Recipe 时创建空 Recipe（deductive_draft，无 Chunk）。"""
        if not self.recipes_for_coord(coord):
            key = (coord, "")
            self._recipes[key] = Recipe(coord=coord)
        return next(iter(self.recipes_for_coord(coord)))

    def add_chunk(self, coord: Coord, chunk: Chunk) -> Recipe:
        """为 Coord 注入候选规则（Patch Generator 下游）。替换同 Coord 的空占位 Recipe。"""
        self._recipes.pop((coord, ""), None)  # 移除空占位
        recipe = Recipe(coord=coord, chunk=chunk)
        self._recipes[(coord, chunk.chunk_id)] = recipe
        return recipe

    def get_recipe(self, coord: Coord, chunk_id: str) -> Recipe | None:
        return self._recipes.get((coord, chunk_id))

    def remove_chunk(self, coord: Coord, chunk_id: str) -> bool:
        """移除一个 (Coord, Chunk) Recipe（部署回滚用）。返回是否存在并删除。"""
        return self._recipes.pop((coord, chunk_id), None) is not None

    def recipes_for_coord(self, coord: Coord) -> list[Recipe]:
        return [r for (c, _), r in self._recipes.items() if c == coord]

    def all_recipes(self) -> list[Recipe]:
        return list(self._recipes.values())

    def record_round(
        self,
        coord: Coord,
        chunk_id: str,
        binary_rate1: float,
        soft_rate1: float = 0.0,
        advance: bool = True,
    ) -> str | None:
        recipe = self.get_recipe(coord, chunk_id)
        if recipe is None:
            return None
        return recipe.record_round(binary_rate1, soft_rate1, advance=advance)

    def build_system_section(self, coord: Coord) -> str:
        """拼接精确 Coord 与显式全局 Coord 下可注入规则的 fix_text。"""
        candidates = [
            *self.recipes_for_coord(coord),
            *self.recipes_for_coord(("*", coord[1])),
        ]
        seen: set[str] = set()
        fragments: list[str] = []
        for recipe in candidates:
            if (
                not recipe.is_injectable()
                or recipe.chunk is None
                or recipe.chunk.chunk_id in seen
            ):
                continue
            seen.add(recipe.chunk.chunk_id)
            fragments.append(recipe.chunk.fix_text)
        return "\n".join(fragments)

    def on_version_change(self, new_version: str, stage: str = "shadow") -> None:
        """版本切换：所有 Recipe 走 on_version_change（validated→pending_revalidation）。"""
        for recipe in self._recipes.values():
            recipe.on_version_change()

    # ---- 持久化（方案C：Recipe 是版本化资产，落盘 recipes.json）----

    def to_dict(self) -> dict:
        from dataclasses import asdict

        out = []
        for (coord, chunk_id), r in self._recipes.items():
            out.append({
                "coord": list(coord),
                "chunk_id": chunk_id,
                "chunk": asdict(r.chunk) if r.chunk else None,
                "state": r.state,
                "rate1_rounds": list(r.rate1_rounds),
                "promoted_rounds": r.promoted_rounds,
            })
        return {"recipes": out}

    @classmethod
    def from_dict(cls, data: dict) -> "FragmentStore":
        store = cls()
        for raw in data.get("recipes", []):
            coord = tuple(raw.get("coord", ["", ""]))
            chunk_raw = raw.get("chunk")
            chunk = Chunk(**chunk_raw) if chunk_raw else None
            recipe = Recipe(
                coord=coord,
                chunk=chunk,
                state=str(raw.get("state", "deductive_draft")),
                rate1_rounds=list(raw.get("rate1_rounds", [])),
                # 旧存档无此字段：从 0 起算，等于给存量规则一个完整的预算窗口
                promoted_rounds=int(raw.get("promoted_rounds", 0)),
            )
            store._recipes[(coord, str(raw.get("chunk_id", "")))] = recipe
        return store

    def save(self, path) -> None:
        import json
        from pathlib import Path

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")

    @classmethod
    def load(cls, path) -> "FragmentStore":
        """从 JSON 加载；不存在/损坏返回空库。"""
        import json
        from pathlib import Path

        p = Path(path)
        if not p.exists():
            return cls()
        try:
            return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError, TypeError):
            return cls()

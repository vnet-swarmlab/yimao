"""Rule applicability metadata, deliberately separate from Rate-driven Recipe state."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from sn_agent.eval.taxonomy import all_task_types
from sn_agent.eval.taxonomy import normalize as normalize_task_type
from sn_agent.runtime.coord_resolver import CoordPattern, CoordV2
from sn_agent.runtime.fragment_store import Chunk, FragmentStore

RULE_APPLICABILITY_SCHEMA_VERSION = "1.1"
EligibilityClass = Literal["required", "conditional", "advisory"]
RuleScope = Literal["global", "session", "task_epoch", "phase", "step"]


@dataclass(frozen=True, slots=True)
class RuleApplicability:
    rule_id: str
    eligibility_class: EligibilityClass
    coords: tuple[CoordPattern, ...] = ()
    scope: RuleScope = "task_epoch"
    trigger: dict[str, Any] | None = None
    bound_epoch: int | None = None
    bound_phase_id: str | None = None
    bound_step_id: int | None = None
    valid_from_epoch: int | None = None
    valid_until_epoch: int | None = None
    source: str = "catalog"
    schema_version: str = RULE_APPLICABILITY_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RuleApplicability":
        return cls(
            rule_id=str(payload["rule_id"]),
            eligibility_class=str(payload.get("eligibility_class", "advisory")),  # type: ignore[arg-type]
            coords=tuple(CoordPattern.from_dict(dict(item)) for item in payload.get("coords", ())),
            scope=str(payload.get("scope", "task_epoch")),  # type: ignore[arg-type]
            trigger=payload.get("trigger"),
            bound_epoch=payload.get("bound_epoch"),
            bound_phase_id=payload.get("bound_phase_id"),
            bound_step_id=payload.get("bound_step_id"),
            valid_from_epoch=payload.get("valid_from_epoch"),
            valid_until_epoch=payload.get("valid_until_epoch"),
            source=str(payload.get("source", "catalog")),
        )

    def valid_for_epoch(self, epoch: int) -> bool:
        if self.valid_from_epoch is not None and epoch < self.valid_from_epoch:
            return False
        if self.valid_until_epoch is not None and epoch > self.valid_until_epoch:
            return False
        return True

    def valid_for_scope(
        self,
        *,
        epoch: int,
        coord: CoordV2,
        decision_step_id: int,
    ) -> bool:
        if self.scope == "task_epoch":
            return self.bound_epoch is None or self.bound_epoch == epoch
        if self.scope == "phase":
            return self.bound_phase_id is None or self.bound_phase_id == coord.phase_id
        if self.scope == "step":
            return self.bound_step_id is None or self.bound_step_id == decision_step_id
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuleApplicabilityCatalog:
    def __init__(self, rules: list[RuleApplicability] | None = None) -> None:
        self._rules = {rule.rule_id: rule for rule in rules or []}

    def get(self, rule_id: str) -> RuleApplicability | None:
        return self._rules.get(rule_id)

    def upsert(self, rule: RuleApplicability) -> None:
        self._rules[rule.rule_id] = rule

    def remove(self, rule_id: str) -> bool:
        """移除规则绑定；容量置换和语义合并必须与 Recipe/Markdown 同步。"""
        return self._rules.pop(rule_id, None) is not None

    def all(self) -> tuple[RuleApplicability, ...]:
        return tuple(self._rules.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RULE_APPLICABILITY_SCHEMA_VERSION,
            "rules": [rule.to_dict() for rule in self.all()],
        }

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "RuleApplicabilityCatalog":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = payload.get("rules", payload) if isinstance(payload, dict) else payload
        return cls([RuleApplicability.from_dict(dict(item)) for item in records])

    @classmethod
    def from_fragment_store(cls, store: FragmentStore) -> "RuleApplicabilityCatalog":
        rules: dict[str, RuleApplicability] = {}
        for recipe in store.all_recipes():
            chunk = recipe.chunk
            if chunk is None:
                continue
            phase, segment_type = recipe.coord
            eligibility_class: EligibilityClass = (
                "required"
                if chunk.policy_required
                else ("conditional" if chunk.trigger_condition else "advisory")
            )
            coords, inferred_trigger, source = _legacy_binding(
                phase,
                segment_type,
                chunk,
            )
            rule = RuleApplicability(
                rule_id=chunk.chunk_id,
                eligibility_class=(
                    "conditional"
                    if inferred_trigger is not None and eligibility_class == "advisory"
                    else eligibility_class
                ),
                coords=coords,
                trigger=_merge_triggers(chunk.trigger_condition, inferred_trigger),
                source=source,
            )
            previous = rules.get(chunk.chunk_id)
            if previous is None:
                rules[chunk.chunk_id] = rule
            else:
                rules[chunk.chunk_id] = RuleApplicability(
                    rule_id=previous.rule_id,
                    eligibility_class=(
                        "required"
                        if "required"
                        in {
                            previous.eligibility_class,
                            rule.eligibility_class,
                        }
                        else previous.eligibility_class
                    ),
                    coords=(*previous.coords, *rule.coords),
                    scope=previous.scope,
                    trigger=previous.trigger or rule.trigger,
                    source=previous.source,
                )
        return cls(list(rules.values()))


_GLOBAL_COORD_MARKERS = {"*", "global:*", "all:*"}


def _merge_triggers(
    explicit: dict[str, Any] | None,
    inferred: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if explicit and inferred:
        return {"all": [explicit, inferred]}
    return explicit or inferred


def _legacy_binding(
    phase: str,
    segment_type: str,
    chunk: Chunk,
) -> tuple[tuple[CoordPattern, ...], dict[str, Any] | None, str]:
    """Translate one legacy Recipe coord without guessing across namespaces.

    ``general`` remains the taxonomy fallback task type. Global applicability
    must be explicit (empty coords in a catalog, or a legacy ``*`` marker).
    """

    raw = str(phase or "").strip()
    segment = str(segment_type or "default")
    if raw.lower() in _GLOBAL_COORD_MARKERS:
        return (), None, "fragment_store_adapter:explicit_global"

    normalized = normalize_task_type(raw)
    if raw.lower() in set(all_task_types()) or normalized != "general":
        return (
            (CoordPattern(task_type=normalized, segment_type=segment),),
            None,
            "fragment_store_adapter:task_type",
        )

    if raw.startswith("phase:"):
        return (
            (CoordPattern(phase_id=raw.removeprefix("phase:").strip(), segment_type=segment),),
            None,
            "fragment_store_adapter:phase",
        )

    if raw.startswith("error:"):
        error_text = raw.removeprefix("error:").strip()
        trigger = (
            {"obs_contains_any": [error_text]}
            if error_text
            else {"field": "failure_streak", "op": "gte", "value": 1}
        )
        return (
            (CoordPattern(segment_type=segment),),
            trigger,
            "fragment_store_adapter:error_trigger",
        )

    if raw.startswith("tool:"):
        tool_name, separator, error_text = raw.removeprefix("tool:").partition(":")
        predicates: list[dict[str, Any]] = []
        if tool_name.strip():
            predicates.append(
                {
                    "field": "tool_names",
                    "op": "contains",
                    "value": tool_name.strip(),
                }
            )
        if separator and error_text.strip():
            predicates.append({"obs_contains_any": [error_text.strip()]})
        trigger: dict[str, Any] | None
        if not predicates:
            trigger = None
        elif len(predicates) == 1:
            trigger = predicates[0]
        else:
            trigger = {"all": predicates}
        return (
            (CoordPattern(segment_type=segment),),
            trigger,
            "fragment_store_adapter:tool_error_trigger",
        )

    # Unknown legacy hints are treated only as phase labels. They are never
    # widened into task_type OR phase matches.
    return (
        (CoordPattern(phase_id=raw, segment_type=segment),),
        None,
        "fragment_store_adapter:legacy_phase",
    )

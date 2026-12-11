"""Stable coverage of explicitly enumerated user requirements, owned by Goal."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from sn_agent.runtime.evidence_verifier import verify_step_references

_ITEM = re.compile(r"(?m)^[ \t]*(?:[-*][ \t]+)?(?P<id>[A-Za-z][\w]*-\d+(?:-\d+)*|\d+[.)、])[ \t]+(?P<title>[^\n]+)")
_ORDER = re.compile(r"按(?:编号|顺序)|依次|in (?:numbered )?order|sequentially", re.IGNORECASE)


@dataclass
class TaskRequirement:
    requirement_id: str
    description: str
    source_start: int
    source_end: int
    evidence_refs: tuple[str, ...] = ()
    evidence_quote: str = ""
    judgment: str = ""


@dataclass
class RequirementCompletion:
    requirement_id: str
    evidence_refs: tuple[str, ...]
    evidence_quote: str
    judgment: str


@dataclass
class TaskRequirements:
    items: list[TaskRequirement] = field(default_factory=list)
    ordered: bool = False

    @classmethod
    def from_text(cls, text: str):
        matches = list(_ITEM.finditer(text))
        # A lone numeric label is often prose, not an enumerated task contract.
        if len(matches) < 2:
            return cls()
        ids = [m.group("id").rstrip(".)、") for m in matches]
        if len(set(ids)) != len(ids):
            # Repeated local numbering must not silently remove coverage.
            ids = [f"requirement-{i + 1}" for i in range(len(matches))]
        return cls([
            TaskRequirement(ids[i], text[m.start():end].strip(), m.start(), end)
            for i, m in enumerate(matches)
            for end in [matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        ], bool(_ORDER.search(text[:matches[0].start()])))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls([TaskRequirement(**item) for item in value.get("items", [])],
                   bool(value.get("ordered")))

    def accept(self, completions, *, verified_refs, recorder, allow_failed=False):
        """Validate the entire proposed batch before changing the projection."""
        proposed = {item.requirement_id: item for item in completions}
        known = {item.requirement_id for item in self.items}
        if len(proposed) != len(completions) or not set(proposed) <= known:
            raise ValueError("requirement_completions contains duplicate or unknown requirement IDs")
        accepted = []
        previous_complete = True
        for item in self.items:
            completion = proposed.get(item.requirement_id)
            if completion:
                refs = completion.evidence_refs
                if not refs or not set(refs) <= set(verified_refs):
                    raise ValueError("requirement evidence must reference verified task observations before the report cutoff")
                if not completion.judgment.strip() or not completion.evidence_quote.strip():
                    raise ValueError("requirement completion needs a judgment and an observation quote")
                numbers = [int(ref.split(":")[1]) for ref in refs]
                check = verify_step_references(recorder, numbers, claim=completion.evidence_quote, allow_failed=allow_failed)
                if not check.verified:
                    raise ValueError(check.reason)
                if self.ordered and not previous_complete:
                    raise ValueError("accept the preceding numbered requirement first; retain incidental evidence")
                accepted.append((item, completion))
            previous_complete = previous_complete and bool(item.evidence_refs or completion)
        for item, completion in accepted:
            item.evidence_refs = tuple(completion.evidence_refs)
            item.evidence_quote = completion.evidence_quote
            item.judgment = completion.judgment

    def pending_message(self):
        pending = [item.requirement_id for item in self.items if not item.evidence_refs]
        return "尚未逐项验收用户要求：" + ", ".join(pending) if pending else None

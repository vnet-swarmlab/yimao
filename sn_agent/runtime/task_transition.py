"""Deterministic task-transition decisions for the Task Structure v2 experiment."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal

from sn_agent.utils.text_similarity import token_cosine

TASK_TRANSITION_SCHEMA_VERSION = "1.0"
TaskTransitionKind = Literal[
    "clarify",
    "correct",
    "append",
    "replace",
    "resume",
    "resource_rebase",
]

_REPLACE_PATTERNS = (
    r"(?:放弃|停止|不要)(?:之前|刚才|当前)?(?:的)?任务",
    r"(?:改为|换成|切换到|转而)(?:做|处理|研究)?",
    r"\b(?:instead|replace the task|switch to|new task)\b",
)
_CORRECT_PATTERNS = (
    r"(?:更正|纠正|说错了|不是.+而是|应该是)",
    r"\b(?:correction|I meant|not .+ but|actually)\b",
)
_APPEND_PATTERNS = (
    r"(?:另外|此外|再加|同时|还需要|然后再)",
    r"\b(?:also|additionally|as well|and then)\b",
)
_RESUME_PATTERNS = (
    r"(?:继续|恢复|接着)(?:之前|刚才|上次)?",
    r"\b(?:continue|resume|pick up)\b",
)


def _matches_any(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


@dataclass(frozen=True, slots=True)
class TaskTransitionDecision:
    kind: TaskTransitionKind
    starts_new_epoch: bool
    reason_codes: tuple[str, ...]
    confidence: float
    evidence: tuple[str, ...] = ()
    schema_version: str = TASK_TRANSITION_SCHEMA_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


class TaskTransitionClassifier:
    """Classify turn semantics from external signals, never from Rate₁/Rate₂."""

    classifier_id = "task-transition-deterministic-v1"

    def classify(
        self,
        *,
        previous_task: str,
        incoming_text: str,
        previous_task_type: str,
        incoming_task_type: str,
        resource_conflicts: tuple[dict, ...] = (),
    ) -> TaskTransitionDecision:
        text = incoming_text.strip()
        if resource_conflicts:
            evidence = tuple(
                f"{item.get('namespace')}.{item.get('key')}" for item in resource_conflicts
            )
            return TaskTransitionDecision(
                kind="resource_rebase",
                starts_new_epoch=True,
                reason_codes=("authoritative_resource_conflict",),
                confidence=1.0,
                evidence=evidence,
            )
        if not previous_task.strip():
            return TaskTransitionDecision(
                kind="append",
                starts_new_epoch=False,
                reason_codes=("initial_task_install",),
                confidence=1.0,
            )
        if _matches_any(text, _REPLACE_PATTERNS):
            return TaskTransitionDecision(
                kind="replace",
                starts_new_epoch=True,
                reason_codes=("explicit_replace_cue",),
                confidence=0.98,
                evidence=(text[:160],),
            )
        if _matches_any(text, _CORRECT_PATTERNS):
            return TaskTransitionDecision(
                kind="correct",
                starts_new_epoch=False,
                reason_codes=("explicit_correction_cue",),
                confidence=0.95,
                evidence=(text[:160],),
            )
        if _matches_any(text, _RESUME_PATTERNS):
            return TaskTransitionDecision(
                kind="resume",
                starts_new_epoch=False,
                reason_codes=("explicit_resume_cue",),
                confidence=0.9,
                evidence=(text[:160],),
            )
        if _matches_any(text, _APPEND_PATTERNS):
            return TaskTransitionDecision(
                kind="append",
                starts_new_epoch=False,
                reason_codes=("explicit_append_cue",),
                confidence=0.9,
                evidence=(text[:160],),
            )

        similarity = token_cosine(previous_task, text)
        if incoming_task_type != previous_task_type and similarity < 0.15:
            return TaskTransitionDecision(
                kind="replace",
                starts_new_epoch=True,
                reason_codes=("task_type_changed", "low_semantic_overlap"),
                confidence=0.8,
                evidence=(f"similarity={similarity:.3f}",),
            )
        return TaskTransitionDecision(
            kind="clarify",
            starts_new_epoch=False,
            reason_codes=("same_task_default",),
            confidence=0.65,
            evidence=(f"similarity={similarity:.3f}",),
        )

"""Generic task continuity contracts for stateful runtime capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True, slots=True)
class ResourceClaim:
    """One authoritative value required by the latest user turn."""

    namespace: str
    key: str
    value: str

    @property
    def claim_id(self) -> tuple[str, str]:
        return self.namespace, self.key

    def to_dict(self) -> dict[str, str]:
        return {"namespace": self.namespace, "key": self.key, "value": self.value}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ResourceClaim":
        return cls(
            namespace=str(payload["namespace"]),
            key=str(payload["key"]),
            value=str(payload["value"]),
        )


@dataclass(frozen=True, slots=True)
class TaskContract:
    """A domain-neutral set of explicit resource claims.

    Environment adapters and stateful tools extract claims. The agent runtime
    only reconciles claim identities, so adding a database, browser, device, or
    game adapter does not require another domain branch in the core loop.
    """

    claims: tuple[ResourceClaim, ...]

    @classmethod
    def build(cls, claims: Iterable[ResourceClaim]) -> "TaskContract":
        merged: dict[tuple[str, str], ResourceClaim] = {}
        for claim in claims:
            if claim.value:
                merged[claim.claim_id] = claim
        return cls(tuple(sorted(merged.values(), key=lambda item: item.claim_id)))

    @classmethod
    def merge(cls, contracts: Iterable["TaskContract"]) -> "TaskContract":
        return cls.build(claim for contract in contracts for claim in contract.claims)

    def conflicts(self, previous: "TaskContract | None") -> tuple[dict[str, str], ...]:
        if previous is None:
            return ()
        old = {claim.claim_id: claim for claim in previous.claims}
        conflicts = []
        for current in self.claims:
            prior = old.get(current.claim_id)
            if prior is not None and prior.value != current.value:
                conflicts.append({
                    "namespace": current.namespace,
                    "key": current.key,
                    "previous": prior.value,
                    "current": current.value,
                })
        return tuple(conflicts)

    def select(self, namespace: str) -> dict[str, str]:
        return {
            claim.key: claim.value
            for claim in self.claims
            if claim.namespace == namespace
        }

    def to_dict(self) -> dict[str, Any]:
        return {"claims": [claim.to_dict() for claim in self.claims]}

    @classmethod
    def from_dict(cls, payload: Any) -> "TaskContract | None":
        if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
            return None
        try:
            return cls.build(ResourceClaim.from_dict(item) for item in payload["claims"])
        except (KeyError, TypeError, ValueError):
            return None

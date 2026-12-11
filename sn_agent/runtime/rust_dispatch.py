"""Bindings for the Rust decisions that schedule an agent run."""

from __future__ import annotations

from sn_agent.runtime.native_channel import NativeChannel


class RustDispatch:
    """Keep one scheduling process for a run and send only numeric metadata."""

    def __init__(
        self,
        max_iterations: int | None,
        max_total_tokens: int | None,
        checkpoint_fractions: tuple[float, ...] = (),
        checkpoint_min_iterations: int = 0,
    ) -> None:
        self._checkpoint_fractions = ()
        thresholds = ""
        if max_iterations is not None and max_iterations >= checkpoint_min_iterations:
            self._checkpoint_fractions = tuple(dict.fromkeys(checkpoint_fractions))
            thresholds = ",".join(
                str(int(fraction * max_iterations)) for fraction in self._checkpoint_fractions
            )
        self._host = NativeChannel(
            "dispatch",
            "-" if max_iterations is None else str(int(max_iterations)),
            "-" if max_total_tokens is None else str(int(max_total_tokens)),
            thresholds,
        )

    async def __aenter__(self) -> RustDispatch:
        await self._host.__aenter__()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self._host.__aexit__(*exc)

    async def next_turn(self, used_tokens: int) -> tuple[int, bool] | None:
        reply = await self._host.exchange(f"next {used_tokens}")
        if reply == "iterations":
            return None
        kind, _, index = reply.partition(" ")
        if kind not in {"turn", "tokens"} or not index.isdecimal():
            raise RuntimeError(f"Invalid Rust turn dispatch response: {reply!r}")
        return int(index), kind == "tokens"

    async def budget_checkpoint(self) -> float | None:
        if not self._checkpoint_fractions:
            return None
        reply = await self._host.exchange("checkpoint")
        if reply == "-":
            return None
        if not reply.isdecimal() or int(reply) >= len(self._checkpoint_fractions):
            raise RuntimeError(f"Invalid Rust checkpoint response: {reply!r}")
        return self._checkpoint_fractions[int(reply)]

    async def tool_batches(self, concurrency_profile: str) -> list[int]:
        if not concurrency_profile:
            return []
        reply = await self._host.exchange(f"batches {concurrency_profile}")
        try:
            lengths = [int(length) for length in reply.split(",")]
        except ValueError as exc:
            raise RuntimeError(f"Invalid Rust tool scheduling response: {reply!r}") from exc
        if any(length < 1 for length in lengths) or sum(lengths) != len(concurrency_profile):
            raise RuntimeError(f"Invalid Rust tool scheduling response: {reply!r}")
        return lengths

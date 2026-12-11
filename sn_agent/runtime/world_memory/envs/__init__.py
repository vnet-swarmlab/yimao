"""Environment layers (docs/memory-v1/stage2-plan.md J, L): what one kind of environment adds to the
environment-agnostic memory core — a receipt parser for its places and moves, filters and examples."""

import re
from types import ModuleType

from sn_agent.runtime.world_memory.envs import mud

_SERVER = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}_\d{2,5}$")


def layer_for(scope: str) -> ModuleType | None:
    """The environment layer of a store. ponytail: MUD servers are named by IPv4 and port, every
    other store has the core alone; a second kind of environment would be declared with its scope."""
    return mud if _SERVER.match(scope or "") else None

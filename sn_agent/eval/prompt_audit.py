"""Offline audit of the decision prompt's static layers; never calls a model.

Reports fingerprints and size estimates, not prompt bodies or task text. This is
not a full request/billing measurement: live state and tool schemas are excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from sn_agent.harnesses.manifest import load_harness
from sn_agent.runtime.context import ContextBuilder
from sn_agent.utils.helpers import estimate_message_tokens


def audit_prompt(builder: ContextBuilder, *, task: str = "", channel: str = "cli") -> dict[str, Any]:
    harness_path = Path(__file__).resolve().parents[1] / "harnesses" / "root"
    manifest, decision = load_harness(harness_path)
    identity = builder.build_system_prompt(channel=channel)
    layers = [
        ("system_identity_and_decision", {"role": "system", "content": identity + "\n\n---\n\n" + decision}),
        *zip(("project_instructions", "skill_catalog"), builder.build_session_context()),
        ("task_skills", builder.build_turn_context(task)),
    ]
    components = []
    for name, message in layers:
        content = message["content"]
        components.append({
            "name": name,
            "role": message["role"],
            "chars": len(content),
            "estimated_tokens": estimate_message_tokens(message),
            "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        })
    return {
        "schema_version": 1,
        "harness_version": manifest.version,
        "scope": "static decision layers only; excludes user task, tool schemas, live memory/goals, capabilities, and asset inventory",
        "counter": "estimate_message_tokens; not provider billing",
        "available_tools": sorted(builder.available_tools) if builder.available_tools is not None else None,
        "components": components,
        "total_chars": sum(item["chars"] for item in components),
        "total_estimated_tokens": sum(item["estimated_tokens"] for item in components),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--task", default="", help="Used only to select explicit skills; never printed")
    parser.add_argument("--tools", nargs="*", default=None, help="Available tool names; omit for generic policy")
    args = parser.parse_args()
    builder = ContextBuilder(
        args.workspace, project_dir=args.project,
        available_tools=set(args.tools) if args.tools is not None else None,
    )
    print(json.dumps(audit_prompt(builder, task=args.task), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

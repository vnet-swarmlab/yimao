"""Local MineRL client for the prepared Docker environment.

Run ``python -m sn_agent.environments.minerl_client --steps 3`` for a bounded
connection check. Without ``--steps``, keep the session open and send one
command per line, for example ``forward 3`` or a MineRL action JSON object.
This is a game client; it does not inspect Minecraft server code.
"""

from __future__ import annotations

import argparse
import json
import select
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any


CONTAINER = "codex-minerl-smoke"
JAVA_HOME = "/mnt/minerl-linux-jdk/zulu8.96.0.205-ca-jdk8.0.504-linux_x64"
HOST_MOUNT = Path("/private/tmp")
GUEST_SCRIPT = "/mnt/minerl_smoke.py"
SIMPLE_ACTIONS = frozenset({"forward", "back", "left", "right", "jump", "attack", "sneak", "sprint"})


def _parse_command(line: str) -> dict[str, Any]:
    line = line.strip()
    if not line:
        raise ValueError("empty command")
    if line.startswith("{"):
        command = json.loads(line)
        if not isinstance(command, dict):
            raise ValueError("JSON command must be an object")
        return command
    words = line.lower().split()
    if words[0] in {"quit", "exit"} and len(words) == 1:
        return {"quit": True}
    if words[0] in SIMPLE_ACTIONS and len(words) in {1, 2}:
        count = int(words[1]) if len(words) == 2 else 1
        if not 1 <= count <= 100:
            raise ValueError("step count must be 1..100")
        return {"n": count, "action": {words[0]: 1}}
    if words[0] == "look" and len(words) in {3, 4}:
        pitch, yaw = float(words[1]), float(words[2])
        count = int(words[3]) if len(words) == 4 else 1
        if not 1 <= count <= 100:
            raise ValueError("step count must be 1..100")
        return {"n": count, "action": {"camera": [pitch, yaw]}}
    raise ValueError("use 'forward 3', 'look 0 15', 'attack 5', 'quit', or action JSON")


def _read_report(process: subprocess.Popen[str], timeout: float) -> dict[str, Any]:
    assert process.stdout is not None
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
            raise TimeoutError(f"MineRL did not return a game observation within {timeout:.0f}s")
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"MineRL process exited (code {process.poll()}) before an observation")
        try:
            report = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(report, dict) and "steps" in report and "frame" in report:
            return report


def _copy_frame(report: dict[str, Any], frame_dir: Path, run_id: str) -> dict[str, Any]:
    guest_path = Path(str(report["frame"]))
    if guest_path.parent != Path("/mnt") or not guest_path.name.startswith("minerl-frame-"):
        raise ValueError("unexpected frame path returned by MineRL client")
    source = HOST_MOUNT / guest_path.name
    if not source.is_file():
        raise FileNotFoundError(f"MineRL frame was not saved: {source}")
    frame_dir.mkdir(parents=True, exist_ok=True)
    target = frame_dir / f"{run_id}-{guest_path.name}"
    shutil.copyfile(source, target)
    report["frame"] = str(target.resolve())
    return report


def _send(process: subprocess.Popen[str], command: dict[str, Any]) -> None:
    assert process.stdin is not None
    process.stdin.write(json.dumps(command, ensure_ascii=False) + "\n")
    process.stdin.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Connect to the prepared MineRL Minecraft game")
    parser.add_argument("--steps", type=int, help="move forward N steps, report, and exit (1..100)")
    parser.add_argument("--frames-dir", type=Path, default=Path.cwd() / "data" / "minerl-frames")
    args = parser.parse_args(argv)
    if args.steps is not None and not 1 <= args.steps <= 100:
        parser.error("--steps must be 1..100")
    if not (HOST_MOUNT / Path(GUEST_SCRIPT).name).is_file():
        print("MineRL client script is missing from the prepared container mount", file=sys.stderr)
        return 1

    run_id = uuid.uuid4().hex[:8]
    log_dir = args.frames_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    error_log = log_dir / f"{run_id}-stderr.log"
    command = [
        "docker", "exec", "-i",
        "-e", f"JAVA_HOME={JAVA_HOME}",
        "-e", f"PATH={JAVA_HOME}/bin:/usr/local/bin:/usr/bin:/bin",
        "-e", "LIBGL_ALWAYS_SOFTWARE=1",
        CONTAINER,
        "xvfb-run", "-a", "-s", "-screen 0 1024x768x24 -ac +extension GLX +render -noreset",
        "python", "-u", GUEST_SCRIPT,
    ]
    process: subprocess.Popen[str] | None = None
    try:
        with error_log.open("w", encoding="utf-8") as errors:
            process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                text=True, bufsize=1,
            )
            initial = _copy_frame(_read_report(process, 120), log_dir, run_id)
            print(json.dumps(initial, ensure_ascii=False), flush=True)
            if args.steps is not None:
                _send(process, {"n": args.steps, "action": {"forward": 1}})
                result = _copy_frame(_read_report(process, 120), log_dir, run_id)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                return 0 if result.get("steps") == args.steps else 1
            for line in sys.stdin:
                try:
                    action = _parse_command(line)
                    if action.get("quit"):
                        break
                    _send(process, action)
                    result = _copy_frame(_read_report(process, 120), log_dir, run_id)
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                    if result.get("done"):
                        break
                except (ValueError, json.JSONDecodeError) as exc:
                    print(json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True)
        return 0
    except (OSError, RuntimeError, TimeoutError) as exc:
        detail = error_log.read_text(encoding="utf-8", errors="replace")[-1500:]
        print(f"MineRL connection failed: {exc}\n{detail}", file=sys.stderr)
        return 1
    finally:
        if process is not None and process.poll() is None:
            try:
                _send(process, {"quit": True})
                process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    raise SystemExit(main())

"""Offline child used by the real-PTY regression test (never contacts a provider)."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from sn_agent.console import ConsoleHook
from sn_agent.interactive import InteractiveController
from sn_agent.terminal_ui import TerminalUI


async def main():
    root = Path(sys.argv[1])
    ui = TerminalUI()
    calls = []
    received = []

    class Session:
        run_dir = root

        def contract_status_line(self):
            return "exp 未测"

        async def send(self, text, *, steering_callback, model_input_callback, **kwargs):
            calls.append(text)
            step = 0
            while True:
                ui.console.print(f"tool output {step}")
                step += 1
                messages = await steering_callback()
                received.extend(message["content"] for message in messages)
                model_input_callback(messages, step)
                if any(message["content"] == "finish" for message in messages):
                    return SimpleNamespace(stop_reason="completed", error=None)
                await asyncio.sleep(0.01)

    controller = InteractiveController(ui, Session(), ConsoleHook(ui.console, managed_terminal=True))

    def snapshot(app):
        screen = app.renderer._last_screen
        if screen is None:
            return
        position = screen.get_cursor_position(ui.editor.window)
        payload = {
            "draft": ui.draft, "phase": controller.phase, "paused": controller.queue_paused,
            "pending": len(controller.inbox.items), "calls": calls, "received": received,
            "height": screen.height, "cursor_y": position.y,
            "terminal_rows": app.output.get_size().rows,
            "editor_height": ui.editor.window.render_info.window_height,
            "reviewing": ui.reviewing, "history_position": ui.transcript.position,
            "history_rows": ["".join(text for _, text in row) for row in ui.transcript.visible_rows],
        }
        temporary = root / "frame.tmp"
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(root / "frame.json")

    ui.app.after_render += snapshot
    return await ui.run(lambda: controller.run("first"))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

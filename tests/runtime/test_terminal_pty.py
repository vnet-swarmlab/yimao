"""Real Unix tty: raw input, output flooding, resize and terminal restoration."""

import json
import os
import re
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Unix PTY regression")


@pytest.mark.parametrize("exit_method", ["command", "signal"])
def test_live_terminal_keeps_editor_and_restores_tty(tmp_path, exit_method):
    import fcntl
    import pty
    import struct
    import termios

    master, slave = pty.openpty()
    original = termios.tcgetattr(slave)
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 80, 0, 0))
    # This test PTY is not a terminal emulator; explicitly disable automatic
    # cursor-position queries. Split CPR parsing is still exercised below.
    env = dict(os.environ, TERM="xterm-256color", PROMPT_TOOLKIT_NO_CPR="1",
               PYTHONPATH=str(Path(__file__).resolve().parents[2]))
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("terminal_ui_fixture.py")), str(tmp_path)],
        stdin=slave, stdout=slave, stderr=slave, env=env, start_new_session=True,
    )
    output = bytearray()

    def pump():
        while select.select([master], [], [], 0)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            output.extend(chunk)

    def frame_matches(predicate):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            pump()
            if child.poll() is not None:
                pytest.fail(f"child exited {child.returncode}: {output[-5000:]!r}")
            try:
                frame = json.loads((tmp_path / "frame.json").read_text())
            except (OSError, ValueError):
                frame = {}
            if frame and predicate(frame):
                return frame
            time.sleep(0.01)
        pytest.fail(f"frame timeout: {frame!r}; output={output[-3000:]!r}")

    try:
        frame_matches(lambda frame: frame["phase"] == "运行中")
        for chunk in (b"\x1b", b"[7", b";10R", *[bytes([b]) for b in "中文草稿".encode()]):
            os.write(master, chunk)
            time.sleep(0.005)
        frame_matches(lambda frame: frame["draft"] == "中文草稿")
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 32, 100, 0, 0))
        os.kill(child.pid, signal.SIGWINCH)
        frame = frame_matches(lambda frame: frame["terminal_rows"] == 32)
        assert frame["cursor_y"] == 1 and frame["editor_height"] == 1
        frame_matches(lambda frame: len(output) > 3000)
        os.write(master, b"\x1b[5~")
        frame = frame_matches(lambda frame: frame["reviewing"] and bool(frame["history_rows"]))
        position = frame["history_position"]
        rows = frame["history_rows"]
        frame_matches(lambda frame: frame["reviewing"] and frame["history_position"] == position)
        assert frame["draft"] == "中文草稿" and rows
        os.write(master, b"\x1b[1;5F")
        frame_matches(lambda frame: not frame["reviewing"])
        # Submit guidance, then immediately begin the next draft in the same read.
        os.write(master, "\x15finish\r保留草稿".encode())
        frame = frame_matches(lambda frame: frame["phase"] == "空闲")
        assert frame["draft"] == "保留草稿" and frame["received"] == ["finish"]
        os.write(master, b"\r")
        frame_matches(lambda frame: len(frame["calls"]) == 2)
        os.write(master, "后续任务\x1b\r".encode())
        frame_matches(lambda frame: frame["pending"] == 1)
        os.write(master, b"\x03")
        frame = frame_matches(lambda frame: frame["paused"] and frame["phase"] == "空闲")
        assert frame["calls"] == ["first", "保留草稿"]
        if exit_method == "signal":
            os.kill(child.pid, signal.SIGTERM)
        else:
            os.write(master, b"/exit\r")
        deadline = time.monotonic() + 5
        while child.poll() is None and time.monotonic() < deadline:
            pump()
            time.sleep(0.01)
        assert child.wait(timeout=1) == 130
        pump()
        restored = termios.tcgetattr(slave)
        # macOS may set the transient "retype pending input" bit on restoration.
        restored[3] &= ~getattr(termios, "PENDIN", 0)
        original[3] &= ~getattr(termios, "PENDIN", 0)
        assert restored == original
        assert b"\x1b[?1049h" not in output and b"\x1b[?1049l" not in output
        assert b"\x1b[?1000h" not in output and b"\x1b[?1003h" not in output
        plain = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", bytes(output))
        assert b"tool output 0" in plain  # Output is committed to the normal screen.
        saved = json.loads((tmp_path / "terminal-input.json").read_text())
        assert saved["pending"] == [{"text": "后续任务", "mode": "follow_up"}]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        os.close(master)
        os.close(slave)

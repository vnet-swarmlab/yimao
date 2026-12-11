"""Memory N2: python clients' game traffic becomes map edges (learn12-14 kept rooms but 0 edges)."""

import os
import socket
import subprocess
import sys
import threading
import time
import types

from sn_agent.runtime.world_memory.envs.mud import WIRE_KEEP
from sn_agent.runtime.world_memory.service import WIRE_DIR, WorldMemory

ROOM = "{title}\n    {desc}\n    这里明显的方向有 {exits}。\n"
# Raw game bytes as the server sends them: telnet negotiation, colour codes, \r\n.
START = b"\xff\xfb\x01\x1b[1;36m" + ROOM.format(title="客店", desc="这是一家价钱低廉的客栈。", exits="north").replace(
    "\n", "\r\n").encode() + b"\x1b[0m"
NORTH = ROOM.format(title="北大街", desc="你走在一条繁忙的街道上。", exits="south")


def _serve(server):
    conn, _ = server.accept()
    with conn:
        conn.sendall(START[:12])  # splits 客 across two packets
        time.sleep(0.05)
        conn.sendall(START[12:])
        buffer = b""
        while b"north\n" not in buffer:
            buffer += conn.recv(1024)
        conn.sendall(NORTH.encode())


def test_a_python_client_move_becomes_an_edge_and_secrets_stay_off_disk(tmp_path):
    server = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=_serve, args=(server,), daemon=True).start()
    task = "mud游戏服务 127.0.0.1 6666 创建一个新的账号"
    memory = WorldMemory(tmp_path / ".world-memory", "r1", lambda: task)
    memory.log_path = tmp_path / "run" / "memory_retrievals.jsonl"
    memory.bind(task)
    assert os.environ["SN_WIRE_PATH"] == str(WIRE_DIR) and os.environ["SN_WIRE_KEEP"] == WIRE_KEEP
    client = (
        "import socket, time\n"
        f"s = socket.create_connection(('127.0.0.1', {server.getsockname()[1]}))\n"
        "time.sleep(0.3); s.recv(4096)\n"
        "s.sendall(b'secret-pass\\n'); s.sendall(b'north\\n')\n"
        "time.sleep(0.3); print(s.recv(4096).decode())\n"
    )
    env = {**os.environ, "PYTHONPATH": str(WIRE_DIR)}
    printed = subprocess.run([sys.executable, "-c", client], env=env, capture_output=True, text=True, timeout=20)
    assert "北大街" in printed.stdout, printed.stderr

    wire = memory.log_path.parent / "wire.jsonl"
    assert "secret-pass" not in wire.read_text(encoding="utf-8")
    memory.observe(types.SimpleNamespace(action="[]", environment_response=printed.stdout, step=1))
    edges = memory.store.db.execute("SELECT dir FROM edges").fetchall()
    assert edges == [("north",)]
    assert memory.store.db.execute("SELECT COUNT(*) FROM rooms").fetchone()[0] == 2  # not doubled by stdout
    for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP", "SN_WIRE_PATH"):
        os.environ.pop(key, None)


def test_a_resumed_run_starts_the_wire_log_before_any_tool(tmp_path):
    """zongshi run segment 2: a resumed run never plans again, so bind never ran and nothing was logged."""
    for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP", "SN_WIRE_PATH"):
        os.environ.pop(key, None)
    fresh = WorldMemory(tmp_path / ".world-memory", "r1", lambda: "")
    fresh.start_wire()  # task not known yet: no store is created, no log is started
    assert "SN_WIRE_LOG" not in os.environ and not (tmp_path / ".world-memory").exists()
    resumed = WorldMemory(tmp_path / ".world-memory", "r1", lambda: "mud游戏服务 127.0.0.1 6666 成为宗师")
    resumed.log_path = tmp_path / "run" / "memory_retrievals.jsonl"
    resumed.start_wire()
    assert os.environ["SN_WIRE_LOG"] == str((tmp_path / "run" / "wire.jsonl").resolve())
    for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP", "SN_WIRE_PATH"):
        os.environ.pop(key, None)


def test_relative_run_dir_resolves_wire_log_for_workspace_subprocesses(tmp_path, monkeypatch):
    """learn15: without --data-dir, run_dir is relative; PythonKernel runs in workspace/ and missed wire.jsonl."""
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    workspace = tmp_path / "data" / "runs" / "r1" / "workspace"
    workspace.mkdir(parents=True)
    server = socket.create_server(("127.0.0.1", 0))
    threading.Thread(target=_serve, args=(server,), daemon=True).start()
    task = "mud游戏服务 127.0.0.1 6666 创建一个新的账号"
    memory = WorldMemory(Path(".world-memory"), "r1", lambda: task)
    memory.log_path = Path("data/runs/r1/memory_retrievals.jsonl")
    try:
        memory.bind(task)
        assert Path(os.environ["SN_WIRE_LOG"]).is_absolute()
        client = (
            "import socket, time\n"
            f"s = socket.create_connection(('127.0.0.1', {server.getsockname()[1]}))\n"
            "time.sleep(0.3); s.recv(4096)\n"
            "s.sendall(b'north\\n')\n"
            "time.sleep(0.3); print(s.recv(4096).decode())\n"
        )
        env = {**os.environ, "PYTHONPATH": os.environ["SN_WIRE_PATH"]}
        printed = subprocess.run([sys.executable, "-c", client], cwd=workspace, env=env,
                                 capture_output=True, text=True, timeout=20)
        assert "北大街" in printed.stdout, printed.stderr
        assert (tmp_path / "data" / "runs" / "r1" / "wire.jsonl").exists()
        memory.observe(types.SimpleNamespace(action="[]", environment_response=printed.stdout, step=1))
        assert memory.store.db.execute("SELECT dir FROM edges").fetchall() == [("north",)]
    finally:
        server.close()
        for key in ("SN_WIRE_LOG", "SN_WIRE_KEEP", "SN_WIRE_PATH"):
            os.environ.pop(key, None)

import asyncio
import contextlib
import os
import signal
import sys
import textwrap

import pytest

from sn_agent.runtime.python_kernel import PythonKernel
from sn_agent.runtime.rust_host import host_binary
from sn_agent.tools.implementations.python_tool import PythonTool
from sn_agent.tools.registry import ToolRegistry

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="interrupt needs POSIX signals")


@pytest.fixture
async def tool(tmp_path):
    kernel = PythonKernel(cwd=str(tmp_path), build_env=lambda: {"HOME": str(tmp_path)})
    tool = PythonTool(kernel)
    yield tool
    await tool.aclose()


async def test_state_persists_between_calls(tool):
    await tool.execute(code="counter = 41\ndef bump():\n    global counter\n    counter += 1\n    return counter")
    result = await tool.execute(code="bump()")

    assert result["status"] == "ok"
    assert result["result"] == "42"


async def test_output_and_final_expression_are_returned(tool):
    result = await tool.execute(code="print('hello')\n1 + 1")

    assert result["status"] == "ok"
    assert result["output"] == "hello\n"
    assert result["result"] == "2"


async def test_silent_success_has_placeholder_output(tool):
    result = await tool.execute(code="x = 1")

    assert result["status"] == "ok"
    assert result["output"] == "(no output)"
    assert "result" not in result


async def test_exception_reports_error_with_traceback_and_keeps_state(tool):
    await tool.execute(code="kept = 7")
    result = await tool.execute(code="1 / 0")

    assert result["status"] == "error"
    assert "ZeroDivisionError" in result["message"]
    assert "Traceback" in result["output"]
    assert "python_worker" not in result["output"]
    assert (await tool.execute(code="kept"))["result"] == "7"


async def test_syntax_error_does_not_kill_interpreter(tool):
    result = await tool.execute(code="def broken(:\n    pass")

    assert result["status"] == "error"
    assert "SyntaxError" in result["message"]
    assert (await tool.execute(code="2 * 3"))["result"] == "6"


async def test_sys_exit_does_not_end_the_interpreter(tool):
    await tool.execute(code="alive = True")
    result = await tool.execute(code="import sys; sys.exit(3)")

    assert result["status"] == "error"
    assert "SystemExit" in result["message"]
    assert (await tool.execute(code="alive"))["result"] == "True"


async def test_long_run_keeps_running_and_can_be_polled(tool):
    first = await tool.execute(
        code="import time\nfor i in range(3):\n    print('tick', i, flush=True)\n    time.sleep(0.4)\n'finished'",
        wait_ms=300,
    )
    assert first["status"] == "running"
    assert "tick 0" in first["output"]

    final = await tool.execute(code="", wait_ms=5000)
    assert final["status"] == "ok"
    assert final["result"] == "'finished'"
    assert "tick 2" in final["output"]
    assert "tick 0" not in final["output"]  # output already delivered is not repeated


async def test_new_code_while_running_is_refused(tool):
    await tool.execute(code="import time\ntime.sleep(5)", wait_ms=100)
    result = await tool.execute(code="1", wait_ms=100)

    assert result["status"] == "error"
    assert "still executing" in result["message"]
    await tool.execute(interrupt=True)


async def test_interrupt_stops_run_and_keeps_state(tool):
    await tool.execute(code="saved = 'still here'")
    await tool.execute(code="import time\nwhile True:\n    time.sleep(0.05)", wait_ms=200)

    result = await tool.execute(interrupt=True, wait_ms=3000)

    assert result["status"] == "cancelled"
    assert (await tool.execute(code="saved"))["result"] == "'still here'"


async def test_stubborn_code_forces_restart_and_reports_lost_state(tool):
    await tool.execute(code="saved = 1")
    stubborn = textwrap.dedent("""
        import time
        while True:
            try:
                time.sleep(0.05)
            except BaseException:
                pass
    """)
    await tool.execute(code=stubborn, wait_ms=200)
    result = await tool.execute(interrupt=True, wait_ms=300)  # also the grace before a forced restart

    assert result["status"] == "cancelled"
    assert "restarted" in result["message"]
    fresh = await tool.execute(code="'saved' in globals()")
    assert fresh["result"] == "False"
    assert "new interpreter" in fresh["notice"]


async def test_run_limit_interrupts_the_run(tool):
    result = await tool.execute(code="import time\ntime.sleep(30)", wait_ms=5000, timeout=1)

    assert result["status"] == "cancelled"
    assert "1s run limit" in result["message"]


async def test_reset_discards_state(tool):
    await tool.execute(code="value = 5")
    reset = await tool.execute(reset=True)
    assert reset["status"] == "ok"

    assert (await tool.execute(code="'value' in globals()"))["result"] == "False"


async def test_crash_is_reported_and_next_call_restarts(tool):
    await tool.execute(code="x = 1")
    crashed = await tool.execute(code="import os\nos._exit(9)")

    assert crashed["status"] == "error"
    assert "exited with code 9" in crashed["message"]
    again = await tool.execute(code="2 + 2")
    assert again["result"] == "4"
    assert "new interpreter" in again["notice"]


async def test_background_thread_keeps_running_between_calls(tool):
    await tool.execute(code=textwrap.dedent("""
        import threading, time
        hits = []
        def beat():
            while len(hits) < 1000:
                hits.append(time.time())
                time.sleep(0.05)
        threading.Thread(target=beat, daemon=True).start()
    """))
    await tool.execute(code="import time; time.sleep(0.5)")

    assert (await tool.execute(code="len(hits) >= 5"))["result"] == "True"


async def test_loop_waits_on_replies_inside_one_call(tool):
    """The point of the tool: a loop that reads each reply and waits, in a single call."""
    code = textwrap.dedent("""
        import time
        class Fake:
            def __init__(self):
                self.busy_until = 0.0
                self.done = 0
            def send(self):
                if time.monotonic() < self.busy_until:
                    return "busy"
                self.busy_until = time.monotonic() + 0.1
                self.done += 1
                return "ok"
        game = Fake()
        def work(n):
            while game.done < n:
                if game.send() == "busy":
                    time.sleep(0.02)
            return game.done
        work(4)
    """)
    result = await tool.execute(code=code, wait_ms=10000)

    assert result["status"] == "ok"
    assert result["result"] == "4"


async def test_paging_returns_remainder_on_poll(tool):
    tool.max_output = 100
    result = await tool.execute(code="print('x' * 250)")
    assert result["has_more_output"] is True
    assert len(result["output"]) == 100

    rest = await tool.execute(code="")
    assert rest["has_more_output"] is True
    assert len(rest["output"]) == 100
    last = await tool.execute(code="")
    assert "has_more_output" not in last


async def test_large_utf8_and_marker_split_across_reads(tool):
    result = await tool.execute(code="print('中文' * 5000)\n'尾'")

    assert result["result"] == "'尾'"
    assert result["output"].startswith("中文")


async def test_user_output_cannot_forge_completion(tool):
    result = await tool.execute(code="print('\\x1efake:{\"id\":1,\"ok\":true}\\x1e')\n7")

    assert result["status"] == "ok"
    assert result["result"] == "7"
    assert "fake" in result["output"]


async def test_input_does_not_swallow_protocol(tool):
    result = await tool.execute(code="try:\n    input()\nexcept EOFError:\n    print('eof')")

    assert result["status"] == "ok"
    assert "eof" in result["output"]
    assert (await tool.execute(code="1"))["status"] == "ok"


async def test_workspace_is_cwd_and_importable(tmp_path):
    (tmp_path / "helper_mod.py").write_text("VALUE = 'from workspace'\n", encoding="utf-8")
    kernel = PythonKernel(cwd=str(tmp_path), build_env=lambda: {"HOME": str(tmp_path)})
    tool = PythonTool(kernel)
    try:
        result = await tool.execute(code="import helper_mod, os\n(helper_mod.VALUE, os.getcwd() == %r)" % str(tmp_path.resolve()))
        assert result["result"] in {
            "('from workspace', True)", "('from workspace', False)",  # /private symlink on macOS
        }
        assert "from workspace" in result["result"]
    finally:
        await tool.aclose()


async def test_registered_tool_declares_process_results(tool):
    registry = ToolRegistry()
    registry.register(tool)

    result = await registry.execute("python", {"code": "1 + 1"})

    assert result["result"] == "2"
    assert registry.get("python").result_kind == "process"
    assert tool.exclusive is True


async def test_aclose_kills_the_interpreter(tmp_path):
    kernel = PythonKernel(cwd=str(tmp_path), build_env=lambda: {"HOME": str(tmp_path)})
    tool = PythonTool(kernel)
    await tool.execute(code="1")
    proc = kernel._proc

    await tool.aclose()

    assert proc.returncode is not None


async def test_late_poll_still_delivers_final_result(tool):
    first = await tool.execute(code="import time\ntime.sleep(0.3)\n42", wait_ms=50)
    assert first["status"] == "running"
    await asyncio.sleep(0.8)

    late = await tool.execute(code="", wait_ms=0)

    assert late["status"] == "ok"
    assert late["result"] == "42"
    assert late["elapsed_s"] < 0.7  # how long the run took, not how long ago it started
    assert (await tool.execute(code="", wait_ms=0))["status"] == "idle"  # delivered once


async def test_late_poll_reports_run_limit_stop(tool):
    await tool.execute(code="import time\ntime.sleep(30)", wait_ms=50, timeout=1)
    await asyncio.sleep(2.5)

    late = await tool.execute(code="", wait_ms=0)

    assert late["status"] == "cancelled"
    assert "1s run limit" in late["message"]


async def test_late_failure_is_still_reported(tool):
    await tool.execute(code="import time\ntime.sleep(0.2)\n1 / 0", wait_ms=20)
    await asyncio.sleep(0.6)

    late = await tool.execute(code="", wait_ms=0)

    assert late["status"] == "error"
    assert "ZeroDivisionError" in late["message"]


async def test_new_code_after_unreported_run_carries_its_outcome(tool):
    await tool.execute(code="import time\ntime.sleep(0.2)\n'old'", wait_ms=20)
    await asyncio.sleep(0.6)

    result = await tool.execute(code="'new'")

    assert result["result"] == "'new'"
    assert result["previous_run"]["status"] == "ok"
    assert result["previous_run"]["result"] == "'old'"
    assert "previous_run" not in await tool.execute(code="'again'")


async def test_idle_crash_is_flagged_on_poll_and_on_next_run(tool):
    await tool.execute(code="v = 1")
    os.kill(tool.kernel._proc.pid, signal.SIGKILL)
    await asyncio.sleep(0.4)

    polled = await tool.execute(code="", wait_ms=0)
    assert polled["status"] == "idle"
    assert "interpreter exited" in polled["notice"]

    rerun = await tool.execute(code="'v' in globals()")
    assert rerun["result"] == "False"
    assert "new interpreter" in rerun["notice"]
    assert "notice" not in await tool.execute(code="1")


async def test_deliberate_reset_is_not_reported_as_a_loss(tool):
    await tool.execute(code="v = 1")
    await tool.execute(reset=True)

    result = await tool.execute(code="2")

    assert "notice" not in result


async def test_list_reports_live_interpreter_for_goal_handoff(tool):
    assert tool.kernel.list() == {"processes": []}
    await tool.execute(code="import time\ntime.sleep(5)", wait_ms=50)

    (live,) = tool.kernel.list()["processes"]
    assert live["status"] == "running"
    assert live["run_in_progress"] is True
    await tool.execute(interrupt=True)
    (idle,) = tool.kernel.list()["processes"]
    assert idle["status"] == "running" and idle["run_in_progress"] is False

    os.kill(tool.kernel._proc.pid, signal.SIGKILL)
    await asyncio.sleep(0.4)
    assert tool.kernel.list()["processes"][0]["status"] == "exited"


async def test_crashed_run_is_reported_when_new_code_follows_without_polling(tool):
    first = await tool.execute(code="import os, time\ntime.sleep(0.2)\nos._exit(7)", wait_ms=20)
    assert first["status"] == "running"
    await asyncio.sleep(0.8)

    result = await tool.execute(code="'fresh'")

    assert result["result"] == "'fresh'"
    assert "new interpreter" in result["notice"]
    assert result["previous_run"]["status"] == "error"
    assert "exited with code 7" in result["previous_run"]["message"]


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _spawn_sleeper(tool, *, exit_code=None):
    tail = f"\nos._exit({exit_code})" if exit_code is not None else ""
    result = await tool.execute(code=(
        "import os, subprocess, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "print('child', child.pid, flush=True)" + tail
    ), wait_ms=3000)
    return int(result["output"].split("child ")[1].split()[0]), result


async def test_rust_host_killed_while_owner_is_alive_cleans_up_worker_group(tool):
    await _spawn_sleeper(tool)
    result = await tool.execute(code="print(os.getpid(), os.getppid(), os.getpgrp())")
    worker_pid, supervisor_pid, group_id = map(int, result["output"].split())
    assert worker_pid != supervisor_pid
    assert supervisor_pid == group_id == tool.kernel._proc.pid

    reader, watcher = tool.kernel._reader, tool.kernel._watcher
    os.kill(supervisor_pid, signal.SIGKILL)
    # The worker and its sleeper both inherited stdout. EOF requires both to exit.
    await asyncio.wait_for(asyncio.shield(reader), 4)
    await asyncio.wait_for(asyncio.shield(watcher), 4)

    fresh = await tool.execute(code="'child' in globals()")
    assert fresh["result"] == "False"
    assert "new interpreter" in fresh["notice"]


async def test_rust_host_preserves_worker_exit_signal(tool):
    result = await tool.execute(code="import os, signal; os.kill(os.getpid(), signal.SIGTERM)")

    assert result["status"] == "error"
    assert f"exited with code {-signal.SIGTERM}" in result["message"]


async def test_rust_host_cleans_up_busy_worker_when_owner_exits_abruptly(tmp_path):
    worker = textwrap.dedent("""\
        import pathlib, subprocess, sys, time

        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        pathlib.Path(sys.argv[1]).touch()
        time.sleep(60)
        """)
    owner = textwrap.dedent("""\
        import os, pathlib, subprocess, sys, time

        host, ready, worker = sys.argv[1:]
        supervisor = subprocess.Popen(
            [host, 'python-worker', str(os.getpid()), sys.executable, '-u', '-c', worker, ready],
            start_new_session=True,
        )
        print(supervisor.pid, flush=True)
        deadline = time.monotonic() + 4
        while not pathlib.Path(ready).exists():
            if time.monotonic() >= deadline or supervisor.poll() is not None:
                os._exit(2)
            time.sleep(0.01)
        os._exit(0)
        """)
    native_host = await asyncio.to_thread(host_binary)
    ready = tmp_path / "worker-ready"
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", owner, str(native_host), str(ready), worker,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    supervisor_pid = None
    group_closed = False
    try:
        supervisor_pid = int(await asyncio.wait_for(process.stdout.readline(), 4))
        # The busy interpreter and its child hold the inherited I/O open until
        # the Rust supervisor notices it has lost its owner and kills its group.
        stdout, stderr = await asyncio.wait_for(process.communicate(), 6)
        group_closed = True
        assert process.returncode == 0, (stdout, stderr)
        assert ready.exists()
    finally:
        if supervisor_pid is not None and not group_closed:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(supervisor_pid, signal.SIGKILL)
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()


async def test_stop_interrupts_a_run_that_already_returned_running(tool):
    await tool.execute(code="saved = 1")
    first = await tool.execute(code="import time\nwhile True:\n    time.sleep(0.05)", wait_ms=100)
    assert first["status"] == "running"

    await tool.on_turn_cancelled()

    assert not tool.kernel.running
    assert (await tool.execute(code="saved"))["result"] == "1"  # interrupted, interpreter kept


async def test_stop_waits_for_fresh_worker_to_accept_interrupt(tool, monkeypatch):
    import sn_agent.runtime.python_kernel as module

    monkeypatch.setattr(module, "_WORKER_SOURCE", "import time\ntime.sleep(0.3)\n" + module._WORKER_SOURCE)
    first = await tool.execute(code="import time\ntime.sleep(60)", wait_ms=20)
    assert first["status"] == "running"
    proc = tool.kernel._proc

    await tool.on_turn_cancelled()

    assert tool.kernel.alive and not tool.kernel.running
    assert tool.kernel._proc is proc
    assert (await tool.execute(code="3 * 4"))["result"] == "12"


async def test_stop_while_waiting_forces_restart_when_interrupt_is_ignored(tool, monkeypatch):
    import sn_agent.runtime.python_kernel as module
    monkeypatch.setattr(module, "_INTERRUPT_GRACE_SECONDS", 0.3)
    stubborn = "import time\nwhile True:\n    try:\n        time.sleep(0.05)\n    except BaseException:\n        pass"
    waiting = asyncio.create_task(tool.execute(code=stubborn, wait_ms=60000))
    await asyncio.sleep(0.4)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting

    await tool.on_turn_cancelled()

    assert not tool.kernel.running
    assert (await tool.execute(code="1 + 1"))["result"] == "2"


async def test_children_of_a_crashed_interpreter_are_cleaned_up_on_close(tmp_path):
    kernel = PythonKernel(cwd=str(tmp_path), build_env=lambda: {"HOME": str(tmp_path)})
    tool = PythonTool(kernel)
    pid, _ = await _spawn_sleeper(tool, exit_code=0)
    await asyncio.sleep(0.3)
    assert _alive(pid)

    await tool.aclose()
    await asyncio.sleep(0.2)

    assert not _alive(pid)


async def test_exit_is_detected_even_when_a_child_holds_the_output_pipe(tool):
    pid, result = await _spawn_sleeper(tool, exit_code=7)
    try:
        assert result["status"] == "error"
        assert "exited with code 7" in result["message"]
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


async def test_unread_output_of_an_earlier_run_is_not_attributed_to_the_next_run(tool):
    tool.max_output = 20
    first = await tool.execute(code="print('A' * 60)")
    assert first["has_more_output"] is True

    second = await tool.execute(code="x = 1")

    assert second["status"] == "ok"
    assert "A" not in second["output"]
    assert "A" in second["earlier_output"] and "omitted" in second["earlier_output"]


async def test_previous_run_survives_a_failed_restart_and_a_cancelled_call(tool, monkeypatch):
    await tool.execute(code="import os, time\ntime.sleep(0.2)\nos._exit(5)", wait_ms=20)
    await asyncio.sleep(0.7)
    real = tool.kernel._ensure_started
    calls = {"n": 0}

    async def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("workspace missing")
        await real()

    monkeypatch.setattr(tool.kernel, "_ensure_started", flaky)
    with pytest.raises(OSError):
        await tool.execute(code="1")

    result = await tool.execute(code="'ok'")

    assert result["result"] == "'ok'"
    assert result["previous_run"]["status"] == "error"
    assert "exited with code 5" in result["previous_run"]["message"]


async def test_registry_stop_hook_reaches_the_python_tool(tool):
    registry = ToolRegistry()
    registry.register(tool)
    await tool.execute(code="import time\nwhile True:\n    time.sleep(0.05)", wait_ms=100)

    await registry.stop_running_work()

    assert not tool.kernel.running


def test_console_shows_result_notice_previous_run_and_timeout_reason():
    from sn_agent.console import _python_result_text

    shown = _python_result_text({
        "status": "ok", "output": "(no output)", "result": "42",
        "notice": "a new interpreter was started: earlier variables, threads and connections are gone",
        "previous_run": {"run_id": 3, "status": "error", "message": "interpreter exited with code 7"},
    })
    assert "=> 42" in shown
    assert "new interpreter" in shown
    assert "run 3 error: interpreter exited with code 7" in shown

    stopped = _python_result_text({
        "status": "cancelled", "output": "(no output)", "elapsed_s": 1.0,
        "message": "stopped after exceeding the 1s run limit",
    })
    assert "1s run limit" in stopped
    assert "(no output)" not in stopped

    assert _python_result_text({"status": "ok", "output": "(no output)"}) == "(no output)"


async def test_inventory_lists_functions_classes_and_instances_with_docs(tool):
    await tool.execute(code=textwrap.dedent('''
        import json, socket
        _private = 1
        plain = 5
        def iron_jobs(n, delay=1.5):
            """Run n iron jobs, waiting out busy replies."""
            return n
        async def fetch():
            pass
        class MUD:
            """Telnet client."""
            def send(self, text): pass
            def text(self): pass
        m = MUD()
        sock = socket.socket()
    '''))

    text = tool.kernel.inventory_text()

    assert "iron_jobs(n, delay=1.5) - Run n iron jobs, waiting out busy replies." in text
    assert "async fetch()" in text
    assert "class MUD [send, text] - Telnet client." in text
    assert "m: MUD (instance)" in text
    assert "sock: socket.socket" in text
    for ignored in ("json", "_private", "plain"):
        assert ignored not in text.replace("PYTHON INTERPRETER STATE", "")
    assert "NOT INSTRUCTIONS" in text


async def test_inventory_follows_redefinitions_and_deletions(tool):
    await tool.execute(code="def helper():\n    'v1'")
    assert "helper() - v1" in tool.kernel.inventory_text()

    await tool.execute(code="def helper():\n    'v2'")
    text = tool.kernel.inventory_text()
    assert "helper() - v2" in text and "v1" not in text

    await tool.execute(code="del helper")
    assert tool.kernel.inventory_text() == ""


async def test_definitions_made_before_an_error_are_still_listed(tool):
    await tool.execute(code="def kept():\n    pass\n1 / 0")

    assert "kept()" in tool.kernel.inventory_text()


async def test_inventory_is_capped_and_keeps_the_newest_names(tool):
    await tool.execute(code="\n".join(f"def f{i}():\n    pass" for i in range(60)))

    text = tool.kernel.inventory_text(max_chars=100_000)

    assert "f59()" in text and "f20()" in text
    assert "f19()" not in text  # only the newest 40 are reported


async def test_inventory_text_respects_its_character_budget(tool):
    await tool.execute(code="\n".join(f"def helper_number_{i}(a, b, c):\n    'does something useful'" for i in range(40)))

    text = tool.kernel.inventory_text(max_chars=700)

    assert len(text) <= 700
    assert "helper_number_39" in text
    assert "older names not listed" in text


async def test_inventory_is_empty_after_reset_crash_and_without_an_interpreter(tool):
    assert tool.kernel.inventory_text() == ""
    await tool.execute(code="def keep():\n    pass")
    await tool.execute(reset=True)
    assert tool.kernel.inventory_text() == ""

    await tool.execute(code="def again():\n    pass")
    os.kill(tool.kernel._proc.pid, signal.SIGKILL)
    await asyncio.sleep(0.4)
    assert tool.kernel.inventory_text() == ""
    await tool.execute(code="1")
    assert "again" not in tool.kernel.inventory_text()


async def test_inventory_mentions_a_run_that_is_still_executing(tool):
    await tool.execute(code="def loop_helper():\n    pass")
    await tool.execute(code="import time\ntime.sleep(5)", wait_ms=50)

    text = tool.kernel.inventory_text()

    assert "still executing" in text
    assert "loop_helper()" in text
    await tool.execute(interrupt=True)


async def test_list_reports_how_many_names_are_defined(tool):
    await tool.execute(code="def one():\n    pass\ndef two():\n    pass")

    assert tool.kernel.list()["processes"][0]["defined_names"] == 2


async def test_inspect_getsource_works_for_defined_functions_and_classes(tool):
    await tool.execute(code=textwrap.dedent('''
        def grind(n):
            return n * 2

        class Bot:
            def ping(self):
                return "pong"
    '''))

    fn_src = await tool.execute(code="import inspect; inspect.getsource(grind)")
    cls_src = await tool.execute(code="import inspect; inspect.getsource(Bot)")
    method_src = await tool.execute(code="import inspect; inspect.getsource(Bot.ping)")

    assert fn_src["status"] == "ok" and "return n * 2" in fn_src["result"]
    assert cls_src["status"] == "ok" and "class Bot:" in cls_src["result"]
    assert method_src["status"] == "ok" and "pong" in method_src["result"]
    import inspect as py_inspect
    assert py_inspect.signature(tool.execute).parameters["wait_ms"].default == 120000
    assert "120000" in tool.parameters["properties"]["wait_ms"]["description"]


async def test_source_cache_evicts_old_snippets_while_keeping_live_definitions(tool):
    # Define a long-lived helper, then run enough throwaway snippets to exceed a small cache cap.
    await tool.execute(code="def keeper():\n    return 'alive'")
    # Lower the worker's cap inside the live interpreter process to test eviction quickly.
    await tool.execute(code=textwrap.dedent('''
        import sys
        worker = sys.modules["__main__"]
        worker._MAX_CACHED_SOURCES = 4
    '''))
    for i in range(8):
        await tool.execute(code=f"_tmp = {i}")

    check = await tool.execute(code=textwrap.dedent('''
        import inspect, linecache, sys
        worker = sys.modules["__main__"]
        cached = [k for k in linecache.cache if k.startswith("<python:")]
        (len(cached) <= 4, "return 'alive'" in inspect.getsource(keeper))
    '''))
    assert check["status"] == "ok"
    assert check["result"] == "(True, True)"

"""Stopping a program that a launcher started, as npm, Chocolatey and pip leave on Windows."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from prompture.capabilities import process
from prompture.capabilities.probe import probe_command
from prompture.capabilities.process import kill_program, run_program
from prompture.infra.coding_agents import astream_coding_agent, run_coding_agent
from prompture.infra.discovery import verify_coding_agent_binary
from prompture.media.understand.errors import MediaProcessingError
from prompture.media.understand.ffmpeg import run_media_command
from prompture.tools.cli.adapter import run_process
from prompture.tools.web._common import CommandError, run_command

windows = pytest.mark.skipif(sys.platform != "win32", reason="only Windows has these launchers")

# writes down its process number, says one thing (an event of Claude Code's), then stays for
# longer than a test takes
REAL = """
import os, time
from pathlib import Path
Path(__file__).with_name("pid").write_text(str(os.getpid()))
print('{"type": "system", "subtype": "init", "session_id": "s1"}', flush=True)
time.sleep(60)
"""


@pytest.fixture
def launcher(tmp_path: Path) -> Callable[[str], str]:
    """launcher(name): a .cmd of its own that runs REAL as its child and waits for it."""

    def make(name: str) -> str:
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / "real.py").write_text(REAL)
        cmd = folder / "claude.cmd"
        cmd.write_text(f'@"{sys.executable}" "{folder / "real.py"}"\n')
        return str(cmd)

    return make


def child(cmd: str) -> int | None:
    pid = Path(cmd).with_name("pid")
    text = pid.read_text() if pid.exists() else ""
    return int(text) if text else None


def is_running(pid: int | None) -> bool:
    import ctypes
    import ctypes.wintypes as w

    assert pid is not None, "the launcher never got to its child"
    k32 = ctypes.WinDLL("kernel32")
    k32.OpenProcess.restype = w.HANDLE
    k32.WaitForSingleObject.argtypes = (w.HANDLE, w.DWORD)
    k32.CloseHandle.argtypes = (w.HANDLE,)
    handle = k32.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return False
    try:
        return k32.WaitForSingleObject(handle, 0) != 0  # 0: it has ended
    finally:
        k32.CloseHandle(handle)


def _media(cmd: str, limit: float) -> None:
    with pytest.raises(MediaProcessingError, match="timed out"):
        run_media_command([cmd], timeout=limit, what="ffmpeg")


def _web(cmd: str, limit: float) -> None:
    with pytest.raises(CommandError, match="timed out"):
        run_command([cmd], timeout=limit)


def _probe(cmd: str, limit: float) -> None:
    assert probe_command(cmd, timeout=limit).status == "timeout"


def _cli(cmd: str, limit: float) -> None:
    assert run_process([cmd], env=None, timeout=limit, max_bytes=1000).timed_out


def _agent(cmd: str, limit: float) -> None:
    result = run_coding_agent("claude", "hi", binary=cmd, verify_binary=False, timeout=int(limit))
    assert result.timed_out
    assert not child(cmd) or '"session_id"' in result.output  # what it said until then is kept


def _verify(cmd: str, limit: float) -> None:
    healthy, error = verify_coding_agent_binary("claude", cmd, timeout=int(limit))
    assert not healthy and "timed out" in (error or "")


TIMED = [_media, _web, _probe, _cli, _agent, _verify]


@windows
def test_a_timeout_ends_the_program_behind_a_launcher(launcher):
    cmds = [launcher(fn.__name__) for fn in TIMED]

    def go(fn: Callable[[str, float], None], cmd: str, limit: float) -> float:
        began = time.monotonic()
        fn(cmd, limit)
        return time.monotonic() - began

    for limit in (3, 10, 20):  # a busy machine may need longer to get to the children
        with ThreadPoolExecutor(len(TIMED)) as pool:  # all at once: each has to wait for its limit
            took = list(pool.map(go, TIMED, cmds, [limit] * len(TIMED)))
        assert max(took) < limit + 25  # the child alone would take a minute
        if all(child(cmd) for cmd in cmds):
            break
    assert [fn.__name__ for fn, cmd in zip(TIMED, cmds, strict=True) if is_running(child(cmd))] == []


@windows
def test_too_much_output_ends_the_program_behind_a_launcher(launcher):
    cmd = launcher("cli")
    began = time.monotonic()
    result = run_process([cmd], env=None, timeout=50, max_bytes=10)
    assert result.truncated and not result.timed_out
    assert time.monotonic() - began < 40
    assert not is_running(child(cmd))


@windows
def test_leaving_a_stream_ends_the_agent_behind_a_launcher(launcher):
    cmd = launcher("stream")

    async def first_event() -> str:
        events = astream_coding_agent("claude", "hi", binary=cmd, verify_binary=False)
        event = await anext(events)
        assert is_running(child(cmd))
        await events.aclose()
        return event.type

    assert asyncio.run(first_event()) == "system"
    assert not is_running(child(cmd))


@windows
def test_a_program_that_ends_by_itself_keeps_what_it_started():
    code = (
        "import subprocess as s, sys; n = s.DEVNULL;"
        "print(s.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdin=n, stdout=n, stderr=n).pid)"
    )
    helper = int(run_program([sys.executable, "-c", code], timeout=40).stdout)
    assert is_running(helper)
    process.kill_tree(helper)
    assert not is_running(helper)


@windows
def test_a_program_whose_parent_only_had_the_same_number_is_left_alone(monkeypatch):
    # Windows gives numbers out again: a program outlives its parent, whose number then goes
    # to the one being stopped
    sleep = [sys.executable, "-c", "import time; time.sleep(60)"]
    older, stopped, younger = (subprocess.Popen(sleep) for _ in range(3))
    real = process._parents
    monkeypatch.setattr(process, "_parents", lambda: {**real(), older.pid: stopped.pid, younger.pid: stopped.pid})
    try:
        kill_program(stopped)
        assert (is_running(stopped.pid), is_running(younger.pid), is_running(older.pid)) == (False, False, True)
    finally:
        for p in (older, stopped, younger):
            p.kill()
            p.wait()


def test_run_program_is_subprocess_run_with_the_output_captured(tmp_path):
    code = "import os, sys; print(os.getcwd()); sys.stderr.write('err'); sys.exit(3)"
    r = run_program([sys.executable, "-c", code], timeout=30, cwd=tmp_path, text=True)
    assert (r.returncode, Path(r.stdout.strip()).resolve(), r.stderr) == (3, tmp_path.resolve(), "err")
    with pytest.raises(FileNotFoundError):
        run_program(["definitely-not-a-program"], timeout=30)
    with pytest.raises(subprocess.TimeoutExpired):
        run_program([sys.executable, "-c", "import time; time.sleep(60)"], timeout=0.5)


def test_kill_program_ends_a_program_without_a_launcher():
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    kill_program(proc)
    assert proc.wait(timeout=10) != 0

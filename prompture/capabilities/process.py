"""Run external programs so that stopping one also stops what it started.

On Windows the program on ``PATH`` is often a launcher that runs the real one as its
child: Chocolatey's and Scoop's ffmpeg, npm's ``.cmd`` files (claude, codex), pip's
``.exe`` files (yt-dlp). Ending a process there leaves its children alone, so the real
program went on working after a stop or a timeout, and the timeout itself only came back
once it was done, because it still held the output pipes.

A program that ends by itself is left as it is, with anything it started on purpose
(``adb`` keeps a server running, for one).
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

#: Seconds a stopped program gets to let go of its output.
STOP_SECONDS = 5.0


if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as w

    _ACCESS = 0x1 | 0x1000 | 0x100000  # PROCESS_TERMINATE, _QUERY_LIMITED_INFORMATION, SYNCHRONIZE
    _SNAP_PROCESSES = 0x2

    class _Entry(ctypes.Structure):  # PROCESSENTRY32W
        _fields_ = [
            ("size", w.DWORD),
            ("usage", w.DWORD),
            ("pid", w.DWORD),
            ("heap", ctypes.c_size_t),
            ("module", w.DWORD),
            ("threads", w.DWORD),
            ("parent", w.DWORD),
            ("priority", w.LONG),
            ("flags", w.DWORD),
            ("exe", w.WCHAR * 260),
        ]

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for _fn, _result, _args in (
        (_k32.CreateToolhelp32Snapshot, w.HANDLE, (w.DWORD, w.DWORD)),
        (_k32.Process32FirstW, w.BOOL, (w.HANDLE, w.LPVOID)),
        (_k32.Process32NextW, w.BOOL, (w.HANDLE, w.LPVOID)),
        (_k32.OpenProcess, w.HANDLE, (w.DWORD, w.BOOL, w.DWORD)),
        (_k32.GetProcessTimes, w.BOOL, (w.HANDLE, w.LPVOID, w.LPVOID, w.LPVOID, w.LPVOID)),
        (_k32.TerminateProcess, w.BOOL, (w.HANDLE, w.UINT)),
        (_k32.WaitForSingleObject, w.DWORD, (w.HANDLE, w.DWORD)),
        (_k32.CloseHandle, w.BOOL, (w.HANDLE,)),
    ):
        _fn.restype, _fn.argtypes = _result, _args

    def _parents() -> dict[int, int]:
        """Every process and the number of the one that started it."""
        snapshot = _k32.CreateToolhelp32Snapshot(_SNAP_PROCESSES, 0)
        entry = _Entry(size=ctypes.sizeof(_Entry))
        found = {}
        more = _k32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            found[entry.pid] = entry.parent
            more = _k32.Process32NextW(snapshot, ctypes.byref(entry))
        _k32.CloseHandle(snapshot)
        return found

    def _open(pid: int) -> tuple[int, int] | None:
        """A handle to end *pid* with, and when it started; ``None`` when it is gone or not ours to end."""
        handle = _k32.OpenProcess(_ACCESS, False, pid)
        if not handle:
            return None
        times = [ctypes.c_ulonglong() for _ in range(4)]  # started, ended, kernel, user
        _k32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times))
        return handle, times[0].value

    def _kill_tree(pid: int) -> None:
        root = _open(pid)
        level = {pid: root} if root else {}
        while level:
            for handle, _ in level.values():
                _k32.TerminateProcess(handle, 1)
            for handle, _ in level.values():
                _k32.WaitForSingleObject(handle, int(STOP_SECONDS * 1000))
            # Looked up only now: a program that is gone can't start another one meanwhile.
            below = {}
            for child, parent in _parents().items():
                if parent in level and (opened := _open(child)):
                    if opened[1] >= level[parent][1]:
                        below[child] = opened
                    else:  # older than its "parent": that one only got a number used before
                        _k32.CloseHandle(opened[0])
            for handle, _ in level.values():
                _k32.CloseHandle(handle)
            level = below


def kill_tree(pid: int) -> None:
    """On Windows, end process *pid* and everything it started; elsewhere do nothing.

    Not taskkill: that takes seconds on a busy machine.
    """
    if sys.platform == "win32":
        _kill_tree(pid)


def kill_program(proc: subprocess.Popen[Any]) -> None:
    """``proc.kill()``, on Windows for everything *proc* started too."""
    kill_tree(proc.pid)
    proc.kill()


def run_program(argv: Sequence[str], *, timeout: float | None, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run(argv, capture_output=True)`` whose timeout ends what *argv* started too."""
    if sys.platform != "win32":
        return subprocess.run(  # nosec B603 - argv list, no shell
            list(argv), capture_output=True, timeout=timeout, check=False, **kwargs
        )
    proc = subprocess.Popen(  # nosec B603 - argv list, no shell
        list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        kill_program(proc)
        with contextlib.suppress(subprocess.TimeoutExpired):
            exc.stdout, exc.stderr = proc.communicate(timeout=STOP_SECONDS)
        raise
    except BaseException:
        kill_program(proc)
        raise
    return subprocess.CompletedProcess(list(argv), proc.returncode, out, err)

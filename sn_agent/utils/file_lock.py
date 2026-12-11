"""Cross-platform advisory file locking (POSIX ``fcntl.flock`` + Windows ``LockFileEx``).

Preserves three invariants across platforms:
- Locks bind to the open file handle (lock files are never unlinked/recreated).
- Both shared (read) and exclusive (write) modes support blocking and non-blocking acquisition.
- The OS kernel automatically releases locks if the holding process exits or crashes.
"""

from __future__ import annotations

import os
from typing import Any

_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_ERROR_SHARING_VIOLATION = 32
_ERROR_LOCK_VIOLATION = 33
_ERROR_NOT_LOCKED = 158
_ERROR_IO_PENDING = 997
_WINDOWS_CONTENTION_ERRORS = {
    _ERROR_SHARING_VIOLATION,
    _ERROR_LOCK_VIOLATION,
    _ERROR_IO_PENDING,
}


def _fileno(fd_or_stream: int | Any) -> int:
    return fd_or_stream if isinstance(fd_or_stream, int) else fd_or_stream.fileno()


def _win32_lock_backend():
    """Lazily bind Win32 LockFileEx / UnlockFileEx with 64-bit-safe signatures."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_void_p),
            ("InternalHigh", ctypes.c_void_p),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_OVERLAPPED),
    ]
    kernel32.LockFileEx.restype = wintypes.BOOL
    kernel32.UnlockFileEx.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(_OVERLAPPED),
    ]
    kernel32.UnlockFileEx.restype = wintypes.BOOL
    return ctypes, wintypes, msvcrt, kernel32, _OVERLAPPED


def _lock_windows(fd: int, *, shared: bool, blocking: bool) -> None:
    ctypes, wintypes, msvcrt, kernel32, overlapped_cls = _win32_lock_backend()
    handle = msvcrt.get_osfhandle(fd)
    flags = 0 if shared else _LOCKFILE_EXCLUSIVE_LOCK
    if not blocking:
        flags |= _LOCKFILE_FAIL_IMMEDIATELY
    overlapped = overlapped_cls()
    ok = kernel32.LockFileEx(
        wintypes.HANDLE(handle),
        flags,
        0,
        1,
        0,
        ctypes.byref(overlapped),
    )
    if not ok:
        err = ctypes.get_last_error()
        if err in _WINDOWS_CONTENTION_ERRORS:
            raise BlockingIOError(err, f"file lock is already held (winerror {err})")
        raise OSError(err, f"LockFileEx failed (winerror {err})")


def _unlock_windows(fd: int) -> None:
    ctypes, wintypes, msvcrt, kernel32, overlapped_cls = _win32_lock_backend()
    handle = msvcrt.get_osfhandle(fd)
    overlapped = overlapped_cls()
    ok = kernel32.UnlockFileEx(
        wintypes.HANDLE(handle),
        0,
        1,
        0,
        ctypes.byref(overlapped),
    )
    if not ok:
        err = ctypes.get_last_error()
        if err != _ERROR_NOT_LOCKED:
            raise OSError(err, f"UnlockFileEx failed (winerror {err})")


def lock_file(fd_or_stream: int | Any, *, shared: bool = False, blocking: bool = True) -> None:
    """Acquire an advisory OS file lock on *fd_or_stream*.

    Raises ``BlockingIOError`` when *blocking* is ``False`` and the lock is held.
    """
    fd = _fileno(fd_or_stream)
    if os.name == "nt":
        _lock_windows(fd, shared=shared, blocking=blocking)
        return
    import fcntl

    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    fcntl.flock(fd, mode if blocking else mode | fcntl.LOCK_NB)


def unlock_file(fd_or_stream: int | Any) -> None:
    """Release an advisory OS file lock previously acquired on *fd_or_stream*."""
    fd = _fileno(fd_or_stream)
    if os.name == "nt":
        _unlock_windows(fd)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)

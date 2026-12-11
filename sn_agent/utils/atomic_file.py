"""Atomic text snapshots and a process-safe lock for read/modify/write operations."""
import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from sn_agent.utils.file_lock import lock_file, unlock_file

_IS_WINDOWS = os.name == "nt"
_WINDOWS_REPLACE_RETRIES = 5


def _replace_file(temporary: Path, target: Path) -> None:
    if not _IS_WINDOWS:
        temporary.replace(target)
        return
    # On Windows, antivirus scanners or concurrent readers can briefly hold the
    # target handle open, causing MoveFileEx/os.replace to raise PermissionError.
    for attempt in range(_WINDOWS_REPLACE_RETRIES):
        try:
            temporary.replace(target)
            return
        except PermissionError:
            if attempt == _WINDOWS_REPLACE_RETRIES - 1:
                raise
            time.sleep(0.02 * (attempt + 1))


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
        _replace_file(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def exclusive_file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        lock_file(stream, shared=False, blocking=True)
        try:
            yield
        finally:
            unlock_file(stream)

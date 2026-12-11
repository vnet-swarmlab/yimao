"""跨进程建议锁：本机同一资源同时只允许一个持有者。

从任务记忆服务上提为通用设施。三条已被生产验证的纪律保持不变：

- **句柄常驻**。锁随打开的文件句柄存在，不删除也不重建锁文件，因此 inode 稳定；
  「删掉过期锁文件再建一把」会让两个进程各自持有不同 inode 上的锁而互不可见。
- **默认非阻塞**。取不到就立刻失败并交回调用方处理，不排队等待。
- **OS 锁决定活性**。文件里写的 PID 与时间只供诊断；进程崩溃后锁由内核释放，
  不需要心跳判活，也就不存在「心跳过期误抢活持有者」这一类问题。
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sn_agent.utils.file_lock import lock_file, unlock_file


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FileLock:
    """Non-blocking advisory lock; exclusive locks may be held for a task lifetime."""

    def __init__(
        self,
        path: Path,
        *,
        shared: bool = False,
        blocking: bool = False,
        subject: str = "resource",
    ) -> None:
        self.path = path
        self.shared = shared
        self.blocking = blocking
        # 取不到锁时的报错主语，由调用方给出，便于诊断说清是哪一类资源被占。
        self.subject = subject
        self._file: Any = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            lock_file(handle, shared=self.shared, blocking=self.blocking)
        except (BlockingIOError, OSError) as exc:
            handle.close()
            raise RuntimeError(
                f"{self.subject} is already active in another session"
            ) from exc
        if not self.shared:
            handle.seek(0)
            handle.truncate()
            handle.write(f"pid={os.getpid()} acquired_at={_utc_now()}\n")
            handle.flush()
        self._file = handle

    def release(self) -> None:
        handle, self._file = self._file, None
        if handle is None:
            return
        try:
            unlock_file(handle)
        finally:
            handle.close()

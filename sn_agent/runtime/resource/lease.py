"""外部资源的本机租约：同一资源同时只允许一个持有者。

与 run 锁的分工：run 锁管「同一条轨迹不被两个进程同时续跑」，租约管「同一个
**外部**对象不被两个 run 同时控制」。后者无法靠目录隔离解决——外部服务端的语义
往往是「后来者取代先到者」，本机再怎么隔离，两个持有同一句柄的连接都会互相顶掉。

核心只判断「是否同一个资源、是否允许并用、谁持有、现在第几代」，不解析资源键的
领域含义：账号、角色、URL、设备都由提交描述符的工具或适配器自己决定。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sn_agent.runtime.resource.lock import FileLock

# 资源键只做形态校验，不猜语义。放行 URL/端点常见字符，但拒绝空白与控制字符——
# 键要能稳定地在日志与诊断里被原样引用。
_KEY_RE = re.compile(r"^[^\s\x00-\x1f]{1,512}$")
_ACCESS_MODES = frozenset({"shared", "exclusive"})

# 锁域与项目、data_root 都无关：同一台机器上换项目、换 data_root 跑同一个外部
# 对象，争用依然存在，锁域必须跨这些维度稳定。
DEFAULT_LEASE_ROOT = Path("~/.sn_agent/resource_leases").expanduser()

STATE_ACTIVE = "active"
STATE_PAUSED_CONFLICT = "paused_conflict"


def normalize_resource_key(key: str) -> str:
    """规范化资源键：去除首尾空白并校验形态。

    不做小写化——大小写在 URL 路径、设备 ID 等场景里可能是有意义的；由提交方
    保证同一对象产出同一个键，这正是设计里「地址别名与代理不能成为绕过方式」
    所要求的适配器职责。
    """
    normalized = str(key or "").strip()
    if not _KEY_RE.fullmatch(normalized):
        raise ValueError("resource key must be 1-512 printable characters without whitespace")
    return normalized


def _key_digest(key: str) -> str:
    """用摘要作文件名：资源键可以含 ``/``、``:`` 等不能直接进路径的字符。"""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class LeaseRecord:
    """租约元数据。不保存凭据，诊断字段也不得带秘密。"""

    resource_key: str
    kind: str
    access_mode: str
    owner_run: str
    pid: int
    generation: int
    acquired_at: str
    state: str = STATE_ACTIVE
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResourceLease:
    """一个资源的本机独占/共享租约。

    生命周期与 ``FileLock`` 相同：取不到立即失败并交回调用方；活性由 OS 锁判定，
    元数据里的 PID 与时间只供诊断。``generation`` 每次成功获取递增，用于拒绝旧
    handle 与迟到的回调——它约束的是本机调用方，不能让远端服务或手工客户端服从。
    """

    def __init__(
        self,
        root: str | Path,
        resource_key: str,
        *,
        kind: str = "",
        owner_run: str = "",
        access_mode: str = "exclusive",
    ) -> None:
        if access_mode not in _ACCESS_MODES:
            raise ValueError(f"access_mode must be one of {sorted(_ACCESS_MODES)}")
        self.root = Path(root).expanduser()
        self.resource_key = normalize_resource_key(resource_key)
        self.kind = str(kind or "")
        self.owner_run = str(owner_run or "")
        self.access_mode = access_mode
        digest = _key_digest(self.resource_key)
        self._meta_path = self.root / ".metadata" / f"{digest}.json"
        self._lock = FileLock(
            self.root / ".locks" / f"{digest}.lock",
            shared=(access_mode == "shared"),
            subject=f"resource {self.resource_key}",
        )
        self._record: LeaseRecord | None = None

    @property
    def record(self) -> LeaseRecord | None:
        return self._record

    @property
    def generation(self) -> int:
        return self._record.generation if self._record else 0

    def acquire(self) -> LeaseRecord:
        self._lock.acquire()
        try:
            previous = read_lease(self.root, self.resource_key)
            # 持久化的冲突暂停跨重启生效：拿到 OS 锁不等于解除裁决。
            if previous is not None and previous.state == STATE_PAUSED_CONFLICT:
                raise RuntimeError(
                    f"resource {self.resource_key} is paused after an ownership conflict; "
                    "resolve it before acquiring"
                )
            record = LeaseRecord(
                resource_key=self.resource_key,
                kind=self.kind,
                access_mode=self.access_mode,
                owner_run=self.owner_run,
                pid=os.getpid(),
                generation=(previous.generation + 1) if previous else 1,
                acquired_at=_utc_now(),
            )
            _write_lease(self._meta_path, record)
        except BaseException:
            self._lock.release()
            raise
        self._record = record
        return record

    def release(self) -> None:
        self._record = None
        self._lock.release()

    def pause_conflict(self, reason: str) -> LeaseRecord:
        """标记所有权冲突并持久化。普通「继续」不解除，需要显式裁决。"""
        if self._record is None:
            raise RuntimeError("lease is not held")
        record = LeaseRecord(
            **{**self._record.to_dict(), "state": STATE_PAUSED_CONFLICT, "reason": reason}
        )
        _write_lease(self._meta_path, record)
        self._record = record
        return record


def _write_lease(path: Path, record: LeaseRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8",
    )


def read_lease(root: str | Path, resource_key: str) -> LeaseRecord | None:
    """读取资源的租约记录；不存在或损坏时返回 None。"""
    path = Path(root).expanduser() / ".metadata" / f"{_key_digest(normalize_resource_key(resource_key))}.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    try:
        return LeaseRecord(**payload)
    except TypeError:
        return None


def list_leases(root: str | Path) -> list[LeaseRecord]:
    """列出锁域内全部租约记录，供 ``resources status`` 诊断使用。"""
    directory = Path(root).expanduser() / ".metadata"
    records = []
    for path in sorted(directory.glob("*.json")):
        try:
            records.append(LeaseRecord(**json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, json.JSONDecodeError, TypeError):
            continue
    return records


def resume_lease(root: str | Path, resource_key: str) -> LeaseRecord | None:
    """外部裁决：解除冲突暂停。仅由运行时管理入口调用，不暴露给 Goal/Action。"""
    record = read_lease(root, resource_key)
    if record is None or record.state != STATE_PAUSED_CONFLICT:
        return record
    resumed = LeaseRecord(**{**record.to_dict(), "state": STATE_ACTIVE, "reason": ""})
    _write_lease(
        Path(root).expanduser() / ".metadata" / f"{_key_digest(record.resource_key)}.json",
        resumed,
    )
    return resumed

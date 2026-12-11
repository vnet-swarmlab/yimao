"""运行时资源归属设施：跨进程建议锁、任务私有目录边界与外部资源租约。

本包只提供通用机制，不解释任何领域语义——谁是账号、谁是角色、谁是连接，
一律由调用方（工具或领域适配器）决定。首个使用者是任务记忆服务，其
「活跃任务持锁、锁释放后同域才可读」的规则由此上提为通用能力。
"""

from sn_agent.runtime.resource.binding import (
    BINDING_ESTABLISHED,
    BINDING_UNCHANGED,
    STATE_CONFLICT,
    SUBJECT_CHANGED,
    BindingRegistry,
    ResourceBinding,
)
from sn_agent.runtime.resource.jail import jailed_registry, jailed_tool_kwargs
from sn_agent.runtime.resource.lease import (
    STATE_ACTIVE,
    STATE_PAUSED_CONFLICT,
    LeaseRecord,
    ResourceLease,
    list_leases,
    normalize_resource_key,
    read_lease,
    resume_lease,
)
from sn_agent.runtime.resource.lock import FileLock
from sn_agent.runtime.resource.scope import ResourceScope, ScopeEvent

__all__ = [
    "BINDING_ESTABLISHED",
    "BINDING_UNCHANGED",
    "STATE_ACTIVE",
    "STATE_CONFLICT",
    "SUBJECT_CHANGED",
    "STATE_PAUSED_CONFLICT",
    "BindingRegistry",
    "FileLock",
    "LeaseRecord",
    "ResourceBinding",
    "ResourceScope",
    "ScopeEvent",
    "ResourceLease",
    "jailed_registry",
    "jailed_tool_kwargs",
    "list_leases",
    "normalize_resource_key",
    "read_lease",
    "resume_lease",
]

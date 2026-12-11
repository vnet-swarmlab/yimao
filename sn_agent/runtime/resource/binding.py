"""目标对象绑定：区分「换了连接」与「换了对象」。

实证背景（2026-09-16）：两个 run 争用同一外部资源，一方的记忆说「已拜师、经验
4510」，另一方实测「未拜师、经验 0」。仅凭记忆矛盾无法断定是对象被重置、还是
两边在看不同对象——所以核心不做这个判断，只维护**绑定版本**，由适配器提供实际
观测到的对象指纹，再由版本决定哪些既有状态还算数。

连接重建只增加 ``connection_generation``，不动 ``binding_epoch``；普通状态变化
（移动、计数递增、文档编辑）同样不等于换了对象。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sn_agent.runtime.resource.lease import normalize_resource_key

# 统一事件：核心只认这几种，具体回执由领域适配器翻译。
BINDING_ESTABLISHED = "binding_established"
BINDING_UNCHANGED = "binding_unchanged"
SUBJECT_CHANGED = "subject_changed"
STATE_CONFLICT = "state_conflict"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class ResourceBinding:
    """一个资源当前绑定到的实际目标对象。

    ``subject_fingerprint`` 是对象的区分标识，不是秘密的哈希；核心不解释其结构，
    游戏角色、浏览器登录主体、远程会话、设备 ID 都可以放进来。
    """

    resource_key: str
    subject_fingerprint: str
    incarnation: str = ""
    binding_epoch: int = 1
    connection_generation: int = 1
    # 本绑定版本开始的轨迹步号。早于它的证据属于上一个对象，不能用于当前验收。
    # 每个资源各自一条分界，不是全局单一分界——一个资源换对象不牵连其他资源。
    opened_at_step: int = 0
    verified_at: str = ""
    verification_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BindingRegistry:
    """每个资源一条当前绑定，外加它见过的全部对象档案。

    记住见过的对象是必要的：``binding_epoch`` 标识的是**对象**，不是切换次数。
    实测轨迹里有一次瞬时误读——本 run 的回执里短暂出现了另一个实例的角色，随后
    又切回来。若每次切换都开新版本，这一次误读会把整个 run 已核验的证据全部推出
    作用域（实测为 step:234/251 的拜师回执）。回到见过的对象应当恢复它原来的版本。
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self._bindings: dict[str, ResourceBinding] = {}
        # resource_key -> {(指纹, 创建代次): (binding_epoch, opened_at_step)}
        self._known: dict[str, dict[tuple[str, str], tuple[int, int]]] = {}
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError):
            return
        if not isinstance(payload, dict):
            return
        for key, value in payload.items():
            if not isinstance(value, dict):
                continue
            try:
                self._bindings[key] = ResourceBinding(**value["current"])
            except (TypeError, KeyError):
                continue
            self._known[key] = {
                (str(item["subject_fingerprint"]), str(item.get("incarnation", ""))):
                    (int(item["binding_epoch"]), int(item.get("opened_at_step", 0)))
                for item in value.get("known", [])
                if isinstance(item, dict) and "subject_fingerprint" in item
                and "binding_epoch" in item
            }

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(
                {
                    key: {
                        "current": item.to_dict(),
                        "known": [
                            {
                                "subject_fingerprint": fingerprint,
                                "incarnation": incarnation,
                                "binding_epoch": epoch,
                                "opened_at_step": opened,
                            }
                            for (fingerprint, incarnation), (epoch, opened)
                            in sorted(self._known.get(key, {}).items(), key=lambda x: x[1][0])
                        ],
                    }
                    for key, item in self._bindings.items()
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    def current(self, resource_key: str) -> ResourceBinding | None:
        return self._bindings.get(normalize_resource_key(resource_key))

    def observe(
        self,
        resource_key: str,
        subject_fingerprint: str,
        *,
        incarnation: str = "",
        verification_ref: str = "",
        reconnected: bool = False,
        suspect_reset: bool = False,
        at_step: int = 0,
    ) -> tuple[str, ResourceBinding]:
        """登记一次实际观测，返回（统一事件, 当前绑定）。

        ``suspect_reset`` 由适配器给出：同一指纹但实测状态与既有作用域严重矛盾时
        置位。核心不猜——「疑似重置」和「本来就是另一个对象」在指纹相同时无法
        自动区分，需要更多观测或外部裁决。
        """
        key = normalize_resource_key(resource_key)
        fingerprint = str(subject_fingerprint or "").strip()
        if not fingerprint:
            raise ValueError("subject_fingerprint must not be empty")
        previous = self._bindings.get(key)

        known = self._known.setdefault(key, {})
        subject = (fingerprint, str(incarnation or ""))

        if previous is None:
            binding = ResourceBinding(
                resource_key=key, subject_fingerprint=fingerprint,
                incarnation=str(incarnation or ""),
                opened_at_step=max(0, int(at_step)),
                verified_at=_utc_now(), verification_ref=str(verification_ref or ""),
            )
            known[subject] = (binding.binding_epoch, binding.opened_at_step)
            self._bindings[key] = binding
            self._save()
            return BINDING_ESTABLISHED, binding

        changed_subject = fingerprint != previous.subject_fingerprint
        changed_incarnation = bool(incarnation) and str(incarnation) != previous.incarnation
        if changed_subject or changed_incarnation:
            # 见过的对象回来了：恢复它原来的版本与作用域起点，不开新版本。否则
            # 一次瞬时误读（实测 step:888 读到另一实例的角色，随后切回）就会把整个
            # run 的已核验证据推出作用域。
            remembered = known.get(subject)
            epoch, opened = remembered or (
                max([item[0] for item in known.values()] + [previous.binding_epoch]) + 1,
                max(0, int(at_step)),
            )
            binding = ResourceBinding(
                resource_key=key, subject_fingerprint=fingerprint,
                incarnation=str(incarnation or ""),
                binding_epoch=epoch,
                connection_generation=previous.connection_generation + 1,
                opened_at_step=opened,
                verified_at=_utc_now(), verification_ref=str(verification_ref or ""),
            )
            known[subject] = (epoch, opened)
            self._bindings[key] = binding
            self._save()
            return SUBJECT_CHANGED, binding

        # 指纹与创建代次都没变：连接重建只推进 connection_generation。
        known[(fingerprint, previous.incarnation)] = (
            previous.binding_epoch, previous.opened_at_step,
        )
        binding = ResourceBinding(
            resource_key=key, subject_fingerprint=fingerprint,
            incarnation=previous.incarnation,
            binding_epoch=previous.binding_epoch,
            connection_generation=previous.connection_generation + (1 if reconnected else 0),
            opened_at_step=previous.opened_at_step,
            verified_at=_utc_now(),
            verification_ref=str(verification_ref or previous.verification_ref),
        )
        self._bindings[key] = binding
        self._save()
        return (STATE_CONFLICT if suspect_reset else BINDING_UNCHANGED), binding

    def out_of_scope_steps(
        self, resource_key: str, step_numbers: list[int] | tuple[int, ...],
    ) -> list[int]:
        """返回这些步号里属于**上一个**对象的部分。

        设计里「阻止新报告转引旧对象 step」落在这里：绑定版本开启前记录的观察
        描述的是另一个对象，既不能支撑当前验收，也不该被记忆注入当作现状。
        资源没有绑定、或绑定是本 run 第一版（``opened_at_step`` 为 0）时不设限——
        没有换过对象就没有旧作用域可言。
        """
        binding = self.current(resource_key)
        if binding is None or binding.opened_at_step <= 0:
            return []
        return sorted(
            number for number in step_numbers
            if isinstance(number, int) and not isinstance(number, bool)
            and number < binding.opened_at_step
        )

    def world_state(self) -> dict[str, Any]:
        """投影成 FeasibilityLedger 的世界状态，供目标声明依赖。

        变量名带资源键，因此一个任务用多个资源时各自独立——不会出现「一个资源
        换了对象，把所有资源的目标一起作废」。
        """
        state: dict[str, Any] = {}
        for key, item in self._bindings.items():
            state[f"binding_epoch:{key}"] = item.binding_epoch
            state[f"subject:{key}"] = item.subject_fingerprint
        return state

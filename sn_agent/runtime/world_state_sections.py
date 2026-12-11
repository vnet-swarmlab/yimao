"""运行时自算的观察分节，独立于 Action 的工作记忆。

参照 codex 的 world_state（``codex-rs/core/src/context/world_state/mod.rs``）：

- 状态是**分节的类型化结构**，每节自己 ``snapshot()`` 与 ``render_diff()``；
- 渲染**差异**而非全量：无变化返回 ``None``，一个字都不进上下文；
- **运行时自己算**，不要求模型输出或维护——模型不可能漏填，也不必每轮重述；
- 用快照判断「模型已经看到过什么」，上下文被压缩后仍能对齐。

存在的理由是实测的：run 20260908-134743-c9e653 的 1131 步里 ``working_memory``
100% 是默认空模板，于是智能体讨饭 184 次仍在继续讨、同一个 NPC 问了 26 次。
它看不到自己的历史（上下文被压缩），而运行时手上有完整轨迹——这是信息不对称。

**边界**：本模块只陈述能被证明的事实（某条指令最近重复了多少次、回的字是否
一模一样），不做「有没有进展」的判断。四次实测证明运行时判断不了语义，详见
``_fingerprint``。把判断留给模型，运行时只负责把它看不见的事实摆出来。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

# 至少重复这么多次才值得记；低于此的重复是正常操作噪声。
_MIN_REPEATS = 8
# 只看最近这么多步内的重复。「重复」是对当下的判断，不是对全程的统计：
# 实测 hp 在 889→1123 步间查了 16 次（间隔几十步），那是正常查状态；而触发本
# 特性的 beg×184 是密集连发。不加时间局部性就会把正常轮询报成异常。
_RECENT_WINDOW = 40
# 渲染时最多列出几条，避免这段本身变成上下文负担。
_MAX_ROWS = 4
# 重复次数的提醒档位：每个连续重复阶段只在跨档时提醒一次。
_LEVELS = (8, 16, 32)


class WorldStateSection(Protocol):
    """一节状态。``ID`` 稳定，因为它会进入模型可见文本并被后续比对。"""

    ID: str

    def snapshot(self) -> Any:
        """只含「决定下一步要告诉模型什么」所需的比较数据。"""

    def render_diff(self, previous: Any) -> str | None:
        """相对 ``previous`` 渲染；无变化返回 None。"""


def response_text(result: Any) -> str:
    """从工具回执里取出「环境的回答」。

    回执常带信封：exec 返回 ``{'process_id': 'proc-84f916d1', 'output': ...}``。
    其中 ``process_id`` 是运行时自己现造的句柄，每次必然不同——把它算进指纹，
    「回的字一模一样」就永远测不出来。实测 14 次完全相同的 ``echo stuck`` 产生
    了 14 种指纹，差异全部来自 ``process_id``。

    标识符按定义就是「每个东西各不相同」，从来不是回答的一部分，因此结构化回执
    只取非标识符字段。纯文本回执原样返回。
    """

    if isinstance(result, Mapping):
        return "\n".join(
            f"{key}={result[key]}"
            for key in sorted(result, key=str)
            if str(key) != "id" and not str(key).endswith("_id")
        )
    return str(result)


def _fingerprint(response: str) -> str:
    """回应的指纹：只去掉**可证明与内容无关**的成分。

    去时间戳、ANSI 转义与本地回显，其余一概保留。这里刻意不做任何「语义相同」
    的猜测——四次实测证明运行时做不到：

    1. 全文比对：被无关 NPC 的动静打散，同一条 beg 的 37 次回应产生 19 种指纹；
    2. 取最长行：整片地图共用同一行出口说明，连走 15 格全被判成同一个回应；
    3. 抹掉数字：坐标 (64,65)→(71,65) 正是唯一在变的状态，抹掉就等于抹掉进展；
    4. 以上组合：把正常移动报成「原地打转」，把状态轮询报成「受阻」。

    因此指纹只回答一个能被证明的问题：环境这次回的字，跟上次是否一模一样。
    """

    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(response or ""))
    text = re.sub(r"\[\d{2}:\d{2}:\d{2}\]", "", text)
    text = re.sub(r"<<SENT>>[^\n]*", "", text)
    text = text.replace("<<RECV>>", " ")
    return " ".join(text.split())[:600]


def _level(calls: int) -> int:
    """重复次数所处的升级档位；未达最低档返回 0。"""

    reached = [item for item in _LEVELS if calls >= item]
    return reached[-1] if reached else 0


@dataclass
class _CommandStat:
    """该指令在最近窗口内的 ``(步号, 回应指纹)``。

    步号与指纹必须一起剪枝。只剪步号会留下一个永不过期的指纹集合——早期一次
    偶发的不同回应就能永久取消这条指令的资格。
    """

    recent: list[tuple[int, str]] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.recent)

    @property
    def identical(self) -> bool:
        """窗口内每次回的字都一模一样。"""

        return len({fingerprint for _, fingerprint in self.recent}) == 1


@dataclass
class RepetitionSection:
    """最近反复发出的同一条指令——运行时能算、且不需要领域知识的事实。

    只陈述「重复了多少次」，以及「回的字是不是一模一样」。不说这是好是坏：
    连发 15 次 ``e`` 横穿地图是正常赶路，连发 15 次 ``beg`` 是空转，运行时
    分不出来，模型能。它缺的只是被压缩掉的那段历史。
    """

    ID: str = "repetition"
    stats: dict[str, _CommandStat] = field(default_factory=dict)
    notified_levels: dict[str, int] = field(default_factory=dict)

    def observe(self, attempt: dict[str, Any], step: int = 0) -> None:
        command = str(attempt.get("command") or "").strip()
        if not command:
            return
        stat = self.stats.setdefault(command, _CommandStat())
        stat.recent.append((step, _fingerprint(attempt.get("response") or "")))
        self._prune(step)

    def _prune(self, step: int) -> None:
        """丢弃窗口外的记录，让计数始终表示「最近这些步里」。"""

        cutoff = step - _RECENT_WINDOW
        for key, stat in list(self.stats.items()):
            if stat.recent and stat.recent[0][0] <= cutoff:
                stat.recent = [item for item in stat.recent if item[0] > cutoff]
            if not stat.recent:
                del self.stats[key]
                self.notified_levels.pop(key, None)
            elif stat.calls < _MIN_REPEATS:
                # The previous repetition burst has ended. A future burst may
                # notify at the first level again.
                self.notified_levels.pop(key, None)

    def _rows(self) -> list[tuple[str, int, bool]]:
        rows = [
            (key, stat.calls, stat.identical)
            for key, stat in self.stats.items()
            if stat.calls >= _MIN_REPEATS
        ]
        return sorted(rows, key=lambda row: -row[1])[:_MAX_ROWS]

    def snapshot(self) -> tuple[tuple[str, int, bool], ...]:
        """按**档位**比较，不按精确次数。

        次数每加一就复述一遍，正是分节渲染要消除的每轮重述；而档位跨越
        （8→16→32）才是真的有新信息。同理按 key 排序而非按次数：``n×10 · s×9``
        与 ``s×9 · n×9`` 说的是同一件事，名次互换不该算变化。
        """

        return tuple(
            sorted(
                (key, _level(calls), identical)
                for key, calls, identical in self._rows()
            )
        )

    def render_diff(self, previous: Any) -> str | None:
        rows = self._rows()
        if not rows or self.snapshot() == previous:
            return None
        body = " · ".join(
            f"{key}×{calls}" + ("（回应逐字相同）" if identical else "")
            for key, calls, identical in rows
        )
        return f"最近 {_RECENT_WINDOW} 步内重复动作：{body}"

    def render_milestones(self) -> str | None:
        """只在重复次数首次跨过 8、16、32 档时提醒。"""

        rows: list[tuple[str, int, bool]] = []
        for key, calls, identical in self._rows():
            level = _level(calls)
            if level > self.notified_levels.get(key, 0):
                rows.append((key, calls, identical))
                self.notified_levels[key] = level
        if not rows:
            return None
        body = " · ".join(
            f"{key}×{calls}" + ("（回应逐字相同）" if identical else "")
            for key, calls, identical in rows
        )
        return f"最近 {_RECENT_WINDOW} 步内重复动作：{body}"


@dataclass
class LocationSection:
    """当前所在位置。只在换地方时渲染。"""

    ID: str = "location"
    room: str = ""

    def observe_room(self, room: str) -> None:
        text = str(room or "").strip()
        if text:
            self.room = text

    def snapshot(self) -> str:
        return self.room

    def render_diff(self, previous: Any) -> str | None:
        if not self.room or previous == self.room:
            return None
        return f"当前位置：{self.room}"


class WorldStateStore:
    """把各节聚合成一段模型可见文本，只输出发生了变化的节。"""

    def __init__(self) -> None:
        self.repetition = RepetitionSection()
        self.location = LocationSection()
        self._seen: dict[str, Any] = {}
        self._step = 0

    def observe(
        self,
        *,
        command: str = "",
        response: Any = "",
        room: str = "",
        step: int = 0,
    ) -> None:
        if command:
            self._step = max(self._step, step) if step > 0 else self._step + 1
            self.repetition.observe(
                {"command": command, "response": response_text(response)}, self._step
            )
        if room:
            self.location.observe_room(room)

    def advance(self, step: int) -> None:
        """按真实步骤推进窗口，即使本轮没有可统计的指令也让旧统计过期。"""
        self._step = max(self._step, step)
        self.repetition._prune(self._step)

    def render_snapshot(self) -> str:
        """用于临时上下文项的当前快照，不消费差异，也不写入工作记忆。"""
        return "\n".join(
            text for section in (self.location, self.repetition)
            if (text := section.render_diff(None))
        )

    def render_prompt_notice(self) -> str:
        """渲染本轮提示：位置保持当前快照，重复动作只报升级档位。"""

        lines: list[str] = []
        if text := self.location.render_diff(None):
            lines.append(text)
        if text := self.repetition.render_milestones():
            lines.append(text)
        return "\n".join(lines)

    def render(self) -> str:
        """渲染本次的变化部分；全都没变时返回空串。"""

        lines: list[str] = []
        for section in (self.location, self.repetition):
            text = section.render_diff(self._seen.get(section.ID))
            if text:
                lines.append(text)
                self._seen[section.ID] = section.snapshot()
        return "\n".join(lines)

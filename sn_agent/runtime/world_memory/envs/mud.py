"""MUD environment layer: rooms, NPCs and moves parsed from MUD receipts (docs/memory-v1/prd.md §5.4).

Stage 2 J moved it here from the memory core, which now only stores places and moves.

Ported from ``experiments/world-map/extract_map.py``. Per game session (process id) it keeps a
queue of sent move/look commands; every room block in the output takes the oldest pending one,
"no exit" replies consume a move, and a move becomes an edge only if its direction is one of the
previous room's exits.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

DIRS = {"n": "north", "s": "south", "e": "east", "w": "west", "u": "up", "d": "down",
        "ne": "northeast", "nw": "northwest", "se": "southeast", "sw": "southwest"}
FULL = set(DIRS.values()) | {"enter", "out", "northup", "southup", "eastup", "westup",
                             "northdown", "southdown", "eastdown", "westdown"}
_EXITS = re.compile(r"这里(?:明显的方向有|唯一的出口是)\s*(.+?)。")
_NO_EXIT = ("这个方向没有出路", "你要往哪", "这里没有这个方向", "指令错误")
_NPC = re.compile(r"^\s{2}.*?([一-鿿]{2,4})\(([a-z]+(?: [a-z]+)*)\)\s*$")
_TITLE = re.compile(r"^(?:>\s*)?([一-鿿·「」]{2,12})$")
# Raw game text (the wire log, N2) still carries colour codes and telnet negotiation; python
# clients strip them before printing, which is all the parser saw before (zongshi run: 1 room of 120).
_RAW = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\xff[\xfb-\xfe].|\xff[\xf0-\xfa]|[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")


# Sent lines the wire log (memory N2) keeps verbatim: what ``_command`` reads as a move or look.
WIRE_KEEP = r"^(?:s\s+)?(?:" + "|".join(sorted(FULL | set(DIRS) | {"look", "l"}, key=len, reverse=True)) + r")(?:\s|$)"


def _command(line: str) -> str | None:
    """A sent line as a move direction, 'look', or None (client meta or other commands)."""
    word = line.strip()
    if word.startswith("s "):  # common agent REPL prefix: "s <server command>"
        word = word[2:].strip()
    if not word or word.startswith(("/", "r ")):
        return None
    word = word.split()[0].lower()
    if word in FULL:
        return word
    if word in DIRS:
        return DIRS[word]
    return "look" if word in {"look", "l"} else None


def _output(receipt: Any) -> tuple[str | None, str]:
    if isinstance(receipt, str):
        try:
            receipt = ast.literal_eval(receipt)
        except (ValueError, SyntaxError):
            return None, receipt
    if isinstance(receipt, dict):
        return receipt.get("process_id"), str(receipt.get("output") or "")
    return None, str(receipt or "")


def room_blocks(text: str):
    """Yield ('room', room) and ('noexit', None) in stream order."""
    lines = [line.rstrip() for line in text.replace("\r", "").split("\n")]
    i = 0
    while i < len(lines):
        line = lines[i]
        if any(token in line for token in _NO_EXIT):
            yield "noexit", None
        title = _TITLE.match(line.strip())
        if title and i + 1 < len(lines) and lines[i + 1].startswith("    ") and lines[i + 1].strip():
            j, desc, exits = i + 1, [], None
            while j < len(lines) and j < i + 30:
                found = _EXITS.search(lines[j])
                if found:
                    exits = sorted(set(re.split(r"、|和|\s+", found.group(1))) - {""})
                    break
                if lines[j].startswith("    ") or (desc and not lines[j].startswith((">", "  "))):
                    desc.append(lines[j].strip())
                j += 1
            if exits is not None:
                npcs, k = [], j + 1
                while k < len(lines) and (match := _NPC.match(lines[k])):
                    npcs.append(match.group(1))
                    k += 1
                body = [d for d in desc if not d.startswith("【")]  # weather/time lines change
                # Title + full description + exits: road segments and city streets share titles.
                key = "|".join([title.group(1), "".join(body), ",".join(exits)])
                yield "room", {"id": hashlib.sha1(key.encode()).hexdigest()[:12], "title": title.group(1),
                               "desc": body[0] if body else "", "exits": exits, "npcs": npcs}
                i = k
                continue
        i += 1


@dataclass
class Extractor:
    """Stateful per run: feed steps in order, collect rooms and edges."""

    queues: dict[str, deque] = field(default_factory=lambda: defaultdict(deque))
    current: dict[str, dict | None] = field(default_factory=lambda: defaultdict(lambda: None))
    answered: dict[str, bool] = field(default_factory=lambda: defaultdict(bool))
    last_room: dict | None = None
    # (title, exits) → ids of rooms seen with a description; seeded from the store.
    full: dict[tuple, set[str]] = field(default_factory=lambda: defaultdict(set))

    def feed(self, action: Any, receipt: Any, step: int) -> list[tuple]:
        """Return ``("room", room)`` and ``("edge", from_id, direction, to_id)`` observations."""
        try:
            actions = json.loads(action) if isinstance(action, str) else action
        except ValueError:
            actions = []
        pid_hint = None
        for item in actions if isinstance(actions, list) else []:
            if not isinstance(item, dict) or item.get("tool") != "write_stdin":
                continue
            args = item.get("arguments") or {}
            pid_hint = args.get("process_id")
            self.send(pid_hint, str(args.get("chars") or ""))
        pid, text = _output(receipt)
        return self.receive(pid or pid_hint or f"exec-{step}", text)  # exec output: rooms only, no queue

    def send(self, pid: Any, chars: str) -> None:
        """Lines sent on one game session: move/look commands wait for the rooms coming back."""
        commands = [c for line in chars.splitlines() if (c := _command(line))]
        if commands and self.answered[pid] and self.queues[pid]:
            # Replies already came back: what is still queued got no room (busy, silent fail).
            self.queues[pid].clear()
        if commands:
            self.answered[pid] = False
        self.queues[pid].extend(commands)

    def receive(self, pid: Any, text: str) -> list[tuple]:
        """Text that came back on one game session → rooms, and edges for queued moves."""
        out: list[tuple] = []
        for kind, room in room_blocks(_RAW.sub("", text)):
            self.answered[pid] = True  # only room / failed-move replies count; broadcasts do not
            queue = self.queues[pid]
            if kind == "noexit":
                while queue and queue[0] == "look":
                    queue.popleft()
                if queue:
                    queue.popleft()
                continue
            command = queue.popleft() if queue else None
            key = (room["title"], tuple(room["exits"]))
            if room["desc"]:
                self.full[key].add(room["id"])
            elif len(self.full[key]) == 1:
                # Brief display (title and exits only) repeats a room seen in full; learn8 宗师
                # kept a second, empty 三清殿 with wrong edges.
                room = {**room, "id": next(iter(self.full[key]))}
            else:  # never seen in full, or several streets alike: not a room we can place
                self.current[pid] = self.last_room = None
                continue
            out.append(("room", room))
            prev = self.current[pid]
            if command and command != "look" and prev is not None and command in prev["exits"]:
                out.append(("edge", prev["id"], command, room["id"]))
            self.current[pid] = self.last_room = room
        return out


# Room descriptions and walked routes: the map already holds them (rooms, edges, ``route``), and
# each run words them anew, so as facts they never merge. learn3 钓鱼: 267 of 590 facts, and 34 of
# the 59 run 5 added.
# learn5 钓鱼: receipts read “明显的方向有 …”“唯一的出口是 …”“出口 east、west”, which slipped past.
MAP_TEXT = re.compile(r"明显的?出口|明显的?方向|唯一的?出口|出口(是|为|有|只有|均为)?\s*(east|west|north|south|up|down|enter|out)\b"
                       r"|实走|路线实测|已走过|已走通|实地走通"
                       # learn6: "客店 west 出口通往北大街", "路线（step:94-95 实测）：…" (磨药 39, 种花 34 a store).
                       r"|\b(east|west|north|south|up|down|enter|out)\s*出口通往|^路线（[^）]*实测）"
                       # Channel chatter and wandering NPCs pass by; learn5 钓鱼 kept 21 of 201 global facts.
                       r"|^【(故事传闻|东拉西扯|谣言|闲聊)】|来回走动")


def map_text(text: str) -> bool:
    """MUD wording of what the map already holds (rooms, exits, walked routes) and channel chatter."""
    return bool(MAP_TEXT.search(text or ""))


# The distillation prompt with MUD examples (stage 2 L: the core prompt has none).
PROCEDURE_PROMPT = """你在为 MUD 游戏智能体整理“流程经验”：一个子目标是怎么完成（或为什么没做成）的，供以后的运行复用。

输入：子目标描述、结局（completed=完成；superseded/abandoned=被替换或放弃）、用了多少步、这段时间的动作摘要、执行方交回子目标时的报告（handoffs，说明是怎么做的）、账本里关于世界的事实、失败记录、已有的同类候选流程。

输出 JSON：
- same_as：若与某个候选做的是同一件事（目的相同，地点或做法可以不同），填它的 id；否则 null。
- title：一句话写清“在哪、做什么、为了什么、效果多少”，用途要写成以后的子目标会用的说法（刷经验、赚钱、买某物、去某地），效果写回执里的单次实测收益，如“在扬州东大街打铁铺打铁刷经验和铜钱，每次约 24 点经验”“从扬州马厩坐马车 goto kaifeng 到开封”；不写本次从多少涨到多少、累计做了多少次；但目标是把某个数值累计到门槛（如经验到 5000）时，要写这次达到门槛总共用了多少步（输入的 steps_used），如“…每次约 22 点经验，达到 5000 用了约 240 步”，以后才能比较做法的快慢。没做成时写尝试的做法和没做成的原因，如“在长安城内找铁匠铺领活：城内没有铁匠铺”。
- preconditions：做这件事前必须满足、能在游戏里随时核对的角色或世界条件，写成“名称 比较 值”，如“经验>=5000”“性别=女”“持有银两>=20两”；门槛值只用回执、帮助或 NPC 明确说出的数，不要用本次角色刚好达到的数（达到 5195 时成功，不能写成“经验>=5195”）；不要写本次任务的进度（如“已接某任务”）、所在位置、连接方式或服务器地址；没有就给空列表。
- key_steps：3 到 8 条关键命令与地点，按先后顺序；只写回执证实有效的。若这次是写循环脚本或连发命令批量完成重复劳动的，写出批量做法本身（循环里发哪些命令、每轮间隔、要检查和补充的状态，如“写循环脚本连发 ask tie jiang about job 与对应工序，每轮间隔约 6 秒，精神或饥渴不足先吃喝再继续”），不写文件名和路径。脚本或批量做法跑通前踩过并解决的坑（如登录冷却、同一账号重复登录被踢、正忙时发命令无效），合成一条写进去，让下次照着处理。这一段若要从别处到达目标地点，第一条写到达方式和实际指令（如“goto changan 坐马车”“rideto chengdu 骑马”“recall 打开地图后向西移到长安”“沿某某路步行”），以及这种方式要先备好什么、在哪里备（如“先在扬州马厩向马夫牵一匹马”），下次照着做才不会因缺前提退回老路。即使与候选是同一件事也要填写。
- scripts（输入，可能没有）：这段时间运行过的脚本源码；python_step<N>.py 是第 N 步在 python 工具里直接执行的代码。靠脚本完成时，title 与 key_steps 照脚本里实际发给游戏的命令、走的路线和地点写游戏内做法；不要写本地目录、路径或“执行某某命令/脚本”。
- script：这次若是靠自己写的脚本跑通的（动作或报告里运行过它），填那个脚本的文件名，如 "grind4.py"，在 python 工具里跑的填 scripts 里对应的 python_step<N>.py；改过多版时填最后跑通的那版；没用脚本或没跑通填 null。
- leads：这段时间看到了但没去处理、以后可能有用的东西，每条一句，写清在哪、是什么，如“扬州钱庄老板提到可以存钱生息”“北边小屋有扇锁着的门没打开”“背包里的旧地图还没读过”；看到了可能让某一段更快完成的方式（坐骑、车马、传送、批量指令等）也记为线索；只写回执里真出现过的，没有就给空列表，最多 5 条。
- worked：这条做法是否走通了。子目标虽标为完成，但结论是此路不通（如查明某地没有某店、某途径不给钱或不给经验、条件达不到）时填 false，并在 title 写明没走通的原因；查明后找到了可行途径，或目的已达成，填 true。

规则：只用输入里的信息，不要编造；不写本次角色的名字、账号、密码或身上物品的具体数量；不涉及游戏服务端源码。"""

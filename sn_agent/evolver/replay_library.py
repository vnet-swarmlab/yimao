"""Segment Replay Library（Direction 3 · F2，设计文档 §934 长程 gate）。

存储 segment（S0.3 SegmentTrace）+ 其步序列 + 初始环境快照（F1），供候选 harness 在
录制片段上**回放对照**：把候选决策与录制动作逐步比对，得匹配率——长程 gate / replay
monitor 的判据。决策由注入的 ``decide_fn`` 产出（真实场景=候选 harness 跑一步）。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

from sn_agent.runtime.snapshot import EnvironmentSnapshot
from sn_agent.runtime.trace import AgentStep, SegmentTrace, TraceRecorder, is_valid_run_dir


@dataclass
class SegmentReplay:
    """一段可回放的录制片段。"""

    segment: SegmentTrace
    steps: list[AgentStep] = field(default_factory=list)
    initial_snapshot: EnvironmentSnapshot | None = None


@dataclass
class ReplayResult:
    """回放对照结果。"""

    segment_id: str
    total: int
    matched: int

    @property
    def match_rate(self) -> float:
        return self.matched / self.total if self.total else 0.0


class ReplayLibrary:
    """segment 回放库。"""

    def __init__(self) -> None:
        self._replays: dict[str, SegmentReplay] = {}

    def add(self, replay: SegmentReplay) -> None:
        self._replays[replay.segment.segment_id] = replay

    def get(self, segment_id: str) -> SegmentReplay | None:
        return self._replays.get(segment_id)

    def segment_ids(self) -> list[str]:
        return sorted(self._replays)

    def for_type(self, segment_type: str) -> list[SegmentReplay]:
        return [r for r in self._replays.values() if r.segment.segment_type == segment_type]

    def replay(
        self,
        segment_id: str,
        decide_fn: Callable[[AgentStep], str],
        compare_fn: Callable[[str, str], bool] | None = None,
    ) -> ReplayResult:
        """逐步回放：decide_fn(录制步) → 候选动作，与录制动作比对。

        ``compare_fn(recorded, candidate)`` 默认精确相等。

        每步决策彼此独立（只看该步的 working_memory/environment），故 decide_fn 若带
        ``decide_many(steps)`` 批量入口就整段交给它并发求解；没有则逐步串行。
        """
        replay = self._replays.get(segment_id)
        if replay is None:
            return ReplayResult(segment_id, 0, 0)
        compare = compare_fn or (lambda a, b: a == b)
        # A decider receives only information available before the action.
        inputs = [AgentStep(s.step, s.timestamp, "", "", "", "",
                            decision_context=s.decision_context) for s in replay.steps]
        decide_many = getattr(decide_fn, "decide_many", None)
        if decide_many is not None:
            candidates = decide_many(inputs)
        else:
            candidates = [decide_fn(step) for step in inputs]
        matched = sum(
            1 for step, cand in zip(replay.steps, candidates)
            if compare(step.action, cand)
        )
        return ReplayResult(segment_id, len(replay.steps), matched)


def _is_successful_run(run) -> bool:
    """Only verified completion is a baseline; progress and clean exits are not."""
    from sn_agent.eval.outcomes import completion_verdict

    return completion_verdict(run) == "pass"


def collect_replays(
    data_dir: str | Path,
    run_ids: list[str] | None = None,
    *,
    task_type: str | None = None,
    limit: int = 12,
    max_steps_per_segment: int = 40,
    require_success: bool = True,
) -> ReplayLibrary:
    """从真实 run 轨迹采集 segment replay（P2⑧）：让 stateful gate L1 离线可比。

    - segment_id 命名空间化为 ``<run_id>/<segment_id>``（各 run 的段 id 会重复）。
    - 步骤按 ``step.segment_id`` 归属；旧 trace（步骤无 segment_id）按段的步区间兜底。
    - 回放成本 = 每步一次单步决策调用（baseline/candidate 各一遍），故新 run 优先、
      最多 ``limit`` 段，超长段截取前 ``max_steps_per_segment`` 步。

    ``require_success``：只用**成功**轨迹当基准。gate 比的是「候选决策与录制动作的
    匹配率」，若录制里含着正在修的毛病（挖掘出的弱点恰恰来自卡死的 run），一条真正
    管用的规则会让智能体偏离录制、反而被判更差——gate 对它要修的失败模式是反向的。
    只有「接近录制 == 接近成功」时这个代理指标才成立。
    筛不出成功轨迹时返回空库，由调用方按「无 replay 数据」弃权（乐观放行 + 哨兵兜底），
    这比拿失败轨迹当标尺去否决正确修复要安全。
    """
    library = ReplayLibrary()
    runs_root = Path(data_dir) / "runs"
    if run_ids is None:
        if not runs_root.exists():
            return library
        # run id 以时间戳开头，倒序即最新优先（脏目录会污染最新优先排序，先过滤）
        run_ids = sorted(
            (p.name for p in runs_root.iterdir() if is_valid_run_dir(p)), reverse=True
        )
    from sn_agent.evolver.exam_set import training_run_ids
    run_ids = training_run_ids(data_dir, run_ids)
    collected = 0
    for run_id in run_ids:
        if collected >= limit:
            break
        recorder = TraceRecorder(runs_root / run_id)
        run = recorder.read_run()
        if run is None or (task_type is not None and run.task_type != task_type):
            continue
        if require_success and not _is_successful_run(run):
            continue
        steps = recorder.read_steps()
        for step in steps:
            restored = []
            for item in step.decision_context or []:
                ref = item.get("message_ref", "")
                if not re.fullmatch(r"[a-f0-9]{64}", ref):
                    restored = []
                    break
                try:
                    message = json.loads((recorder.run_dir / "replay_messages" / f"{ref}.json").read_text(encoding="utf-8"))
                    encoded = json.dumps(message, sort_keys=True, ensure_ascii=False).encode()
                    if hashlib.sha256(encoded).hexdigest() != ref:
                        restored = []
                        break
                    restored.append(message)
                except (OSError, ValueError):
                    restored = []
                    break
            step.decision_context = restored or None
        if not steps:
            continue
        by_segment: dict[str, list[AgentStep]] = {}
        for step in steps:
            if step.segment_id:
                by_segment.setdefault(step.segment_id, []).append(step)
        last_step = max(s.step for s in steps)
        for segment in recorder.read_segments():
            if collected >= limit:
                break
            seg_steps = by_segment.get(segment.segment_id)
            if not seg_steps:
                end = segment.end_step if segment.end_step is not None else last_step
                seg_steps = [s for s in steps if segment.start_step <= s.step <= end]
            if not seg_steps:
                continue
            library.add(SegmentReplay(
                replace(segment, segment_id=f"{run_id}/{segment.segment_id}"),
                seg_steps[:max_steps_per_segment],
            ))
            collected += 1
    return library

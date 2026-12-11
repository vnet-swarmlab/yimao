"""Direction 3 · F2：Segment Replay Library 测试。"""

from sn_agent.evolver.replay_library import ReplayLibrary, SegmentReplay
from sn_agent.runtime.snapshot import EnvironmentSnapshot
from sn_agent.runtime.trace import AgentStep, SegmentTrace


def _seg(sid, stype="combat"):
    return SegmentTrace(sid, stype, start_step=1, end_step=2)


def _steps(actions):
    return [AgentStep(i + 1, "t", a, "r", "wm", "env") for i, a in enumerate(actions)]


class TestReplayLibrary:
    def test_add_get_and_for_type(self):
        lib = ReplayLibrary()
        lib.add(SegmentReplay(_seg("s1", "combat"), _steps(["attack", "attack"])))
        lib.add(SegmentReplay(_seg("s2", "navigate"), _steps(["go north"])))
        assert lib.get("s1") is not None
        assert [r.segment.segment_id for r in lib.for_type("combat")] == ["s1"]

    def test_replay_match_rate(self):
        lib = ReplayLibrary()
        lib.add(SegmentReplay(
            _seg("s1"), _steps(["attack", "defend", "attack"]),
            initial_snapshot=EnvironmentSnapshot("snap-0", 0, {"hp": 100}),
        ))
        # 录制动作 ["attack","defend","attack"]；候选第2步不一致
        candidate = iter(["attack", "flee", "attack"])
        result = lib.replay("s1", decide_fn=lambda step: next(candidate))
        assert result.total == 3 and result.matched == 2
        assert abs(result.match_rate - 2 / 3) < 1e-9

    def test_replay_missing_segment(self):
        lib = ReplayLibrary()
        r = lib.replay("nope", decide_fn=lambda s: "x")
        assert r.total == 0 and r.match_rate == 0.0

    def test_custom_compare_fn(self):
        lib = ReplayLibrary()
        lib.add(SegmentReplay(_seg("s1"), _steps(["ATTACK"])))
        # 大小写不敏感比较
        r = lib.replay("s1", decide_fn=lambda s: "attack",
                       compare_fn=lambda a, b: a.lower() == b.lower())
        assert r.matched == 1

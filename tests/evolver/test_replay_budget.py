"""replay gate 预算护栏:LLM 挂起时必须弃权放行,而不是卡死整条进化链。"""

from __future__ import annotations

import pytest

from sn_agent.cli import (
    _budgeted_decider_factory,
    _ReplayBudget,
    _ReplayBudgetError,
)


class TestReplayBudget:
    def test_call_limit_raises(self):
        budget = _ReplayBudget(max_seconds=999, max_calls=3)
        for _ in range(3):
            budget.consume()
        with pytest.raises(_ReplayBudgetError, match="调用超过"):
            budget.consume()

    def test_time_limit_raises(self):
        budget = _ReplayBudget(max_seconds=-1, max_calls=999)  # 立即超时
        with pytest.raises(_ReplayBudgetError, match="耗时超过"):
            budget.consume()

    def test_within_budget_passes(self):
        budget = _ReplayBudget(max_seconds=999, max_calls=10)
        for _ in range(10):
            budget.consume()  # 不抛
        assert budget.calls == 10


class TestBudgetedDecider:
    def test_each_decision_consumes_budget(self):
        budget = _ReplayBudget(max_seconds=999, max_calls=2)
        factory = _budgeted_decider_factory(
            lambda content: (lambda step: "look"), budget)
        decide = factory("候选规则正文")
        assert decide({"step": 1}) == "look"
        assert decide({"step": 2}) == "look"
        with pytest.raises(_ReplayBudgetError):
            decide({"step": 3})

    def test_budget_shared_across_factory_calls(self):
        """baseline 与 candidate 两轮共用同一预算——总量受控。"""
        budget = _ReplayBudget(max_seconds=999, max_calls=3)
        factory = _budgeted_decider_factory(
            lambda content: (lambda step: "ok"), budget)
        baseline = factory(None)
        candidate = factory("规则")
        baseline({"s": 1})
        candidate({"s": 1})
        candidate({"s": 2})
        with pytest.raises(_ReplayBudgetError):
            baseline({"s": 2})


class TestEvolverTimeout:
    def test_evolver_provider_has_short_timeout(self):
        """进化 provider 必须有短超时——SDK 默认 600s 会拖死进化链。"""
        from sn_agent.config.loader import load_config
        from sn_agent.runtime.providers.factory import (
            _EVOLVER_REQUEST_TIMEOUT_SECONDS,
            make_evolver_provider,
        )
        try:
            provider, _ = make_evolver_provider(load_config())
        except Exception:  # noqa: BLE001 - 无可用 provider 配置的环境跳过
            pytest.skip("环境无可用 provider 配置")
        client = getattr(provider, "_client", None)
        assert client is not None
        assert client.timeout == _EVOLVER_REQUEST_TIMEOUT_SECONDS

    def test_timeout_failure_is_silent(self):
        """client 不支持 with_options 时静默跳过,不炸。"""
        from sn_agent.runtime.providers.factory import _apply_evolver_timeout

        class NoOptions:
            _client = object()  # 没有 with_options

        _apply_evolver_timeout(NoOptions())  # 不抛异常
        _apply_evolver_timeout(object())     # 无 _client 也不抛


class _FakeSeg:
    def __init__(self, n):
        from types import SimpleNamespace
        self.steps = [SimpleNamespace(decision_context=[{"content": str(i)}]) for i in range(n)]


class _FakeLib:
    """步数固定、replay 计数的假 library。"""

    def __init__(self, sizes: dict[str, int]):
        self._sizes = sizes
        self.replayed: list[str] = []

    def get(self, sid):
        return _FakeSeg(self._sizes[sid])

    def segment_ids(self):
        return sorted(self._sizes)

    def replay(self, sid, decide):
        self.replayed.append(sid)
        for step in range(self._sizes[sid]):
            decide(step)
        return type("R", (), {"match_rate": 0.5})()


class TestSegmentSampling:
    def test_picks_shortest_segments(self):
        from sn_agent.cli import _pick_gate_segments
        lib = _FakeLib({"a": 40, "b": 6, "c": 24, "d": 40, "e": 34})
        picked = _pick_gate_segments(lib, lib.segment_ids(), 3)
        assert set(picked) == {"b", "c", "e"}  # 6/24/34

    def test_deterministic_across_calls(self):
        """整轮所有候选必须拿到同一批段,否则 baseline 缓存不成立。"""
        from sn_agent.cli import _pick_gate_segments
        lib = _FakeLib({"a": 40, "b": 6, "c": 24, "d": 40, "e": 34})
        first = _pick_gate_segments(lib, lib.segment_ids(), 3)
        assert first == _pick_gate_segments(lib, lib.segment_ids(), 3)

    def test_no_cap_when_under_limit(self):
        from sn_agent.cli import _pick_gate_segments
        lib = _FakeLib({"a": 10, "b": 20})
        ids = lib.segment_ids()
        assert _pick_gate_segments(lib, ids, 5) == ids
        assert _pick_gate_segments(lib, ids, 0) == ids


class TestBaselineCache:
    def test_baseline_replayed_once_across_candidates(self):
        """第二个候选只回放 candidate 侧——成本减半。"""
        from sn_agent.evolver.gate_runner import run_replay_gate
        lib = _FakeLib({"a": 5, "b": 5})
        cache: dict = {}
        factory = lambda content: (lambda step: "look")  # noqa: E731

        run_replay_gate("规则1", lib, lib.segment_ids(), factory, baseline_cache=cache)
        assert len(lib.replayed) == 4  # baseline 2 段 + candidate 2 段
        run_replay_gate("规则2", lib, lib.segment_ids(), factory, baseline_cache=cache)
        assert len(lib.replayed) == 6  # 仅新增 candidate 2 段

    def test_no_cache_recomputes_baseline(self):
        from sn_agent.evolver.gate_runner import run_replay_gate
        lib = _FakeLib({"a": 5, "b": 5})
        factory = lambda content: (lambda step: "look")  # noqa: E731
        run_replay_gate("规则1", lib, lib.segment_ids(), factory)
        run_replay_gate("规则2", lib, lib.segment_ids(), factory)
        assert len(lib.replayed) == 8  # 各自 baseline+candidate

    def test_cache_is_per_segment_and_reusable_across_sets(self):
        """按段缓存:段集合变化时已算过的段直接复用,只补新段。"""
        from sn_agent.evolver.gate_runner import run_replay_gate
        lib = _FakeLib({"a": 5, "b": 5})
        cache: dict = {}
        factory = lambda content: (lambda step: "look")  # noqa: E731
        run_replay_gate("规则", lib, ["a"], factory, baseline_cache=cache)
        assert set(cache) == {"a"}
        lib.replayed.clear()
        run_replay_gate("规则", lib, ["a", "b"], factory, baseline_cache=cache)
        assert set(cache) == {"a", "b"}
        # baseline 只补跑了 b（a 命中缓存）+ candidate 跑 a、b
        assert lib.replayed == ["b", "a", "b"]

    def test_partial_baseline_survives_interruption(self):
        """预算中途打断时,已跑完的段必须留在缓存里——否则下个候选从零开始,
        缓存永远不会生效(实测两个候选连续各烧满 900s 预算、缓存全空)。"""
        from sn_agent.evolver.gate_runner import run_replay_gate
        lib = _FakeLib({"a": 5, "b": 5, "c": 5})
        cache: dict = {}

        class _StopError(Exception):
            pass

        calls = {"n": 0}

        def exploding_factory(content):
            def decide(step):
                calls["n"] += 1
                if calls["n"] > 7:  # 跑完 a 段(5 步)、b 段跑到一半时炸
                    raise _StopError
                return "look"
            return decide

        with pytest.raises(_StopError):
            run_replay_gate("规则", lib, ["a", "b", "c"], exploding_factory,
                            baseline_cache=cache)
        assert set(cache) == {"a"}, "已完成的段必须已落缓存"


class TestBudgetFitsWorkload:
    def test_default_budget_covers_sampled_workload(self):
        """默认配额必须容得下抽样后的工作量,否则 gate 永远弃权(修复前的病根)。"""
        from sn_agent.cli import _pick_gate_segments
        from sn_agent.config.schema import ReplayGateConfig
        cfg = ReplayGateConfig()
        # 真实 interactive_env 录制的段长分布（12 段 418 步，全量配对需 836 次调用）
        sizes = {f"s{i}": n for i, n in enumerate(
            [6, 24, 34, 34, 40, 40, 40, 40, 40, 40, 40, 40])}
        lib = _FakeLib(sizes)
        picked = _pick_gate_segments(lib, lib.segment_ids(), cfg.max_segments)
        steps = sum(sizes[s] for s in picked)
        # 首个候选最贵：baseline + candidate 两侧都要跑
        assert steps * 2 <= cfg.max_calls, (
            f"抽样后仍需 {steps * 2} 次调用 > 配额 {cfg.max_calls}，"
            "gate 将永远超预算弃权"
        )
        # 时间同理：实测 4 路并发下单步等效 2.85s，留 15% 余量
        measured_seconds_per_step = 2.85 * 1.15
        assert steps * 2 * measured_seconds_per_step <= cfg.max_seconds, (
            f"抽样后仍需约 {steps * 2 * measured_seconds_per_step:.0f}s "
            f"> 配额 {cfg.max_seconds}s，冷缓存的首个候选跑不完"
        )

    def test_sign_test_can_reach_significance(self):
        """段数必须够 n 全胜时 p ≤ 0.05,否则 gate 永远无法放行。"""
        from sn_agent.config.schema import ReplayGateConfig
        from sn_agent.evolver.validation_gate import DEFAULT_ALPHA, _binomial_tail
        n = ReplayGateConfig().max_segments
        assert _binomial_tail(n, n) <= DEFAULT_ALPHA


def _mk_step(n: int, action: str):
    from sn_agent.runtime.trace import AgentStep
    return AgentStep(
        step=n, timestamp="2026-01-01T00:00:00Z", action=f"{action}-{n}",
        reasoning="", working_memory=f"wm-{n}", environment_response=f"env-{n}",
        segment_id="s", decision_context=[{"role": "user", "content": f"env-{n}"}],
    )


class TestParallelReplay:
    def test_replay_uses_batch_entry_when_available(self):
        """decide_fn 带 decide_many 时整段走批量,不再逐步调用。"""
        from sn_agent.evolver.replay_library import (
            ReplayLibrary,
            SegmentReplay,
        )
        from sn_agent.runtime.trace import SegmentTrace
        lib = ReplayLibrary()
        lib.add(SegmentReplay(SegmentTrace("s", "goal", 1, end_step=3),
                              [_mk_step(i, a) for i, a in
                               enumerate(("up", "down", "left"), 1)]))

        seen = {"single": 0, "batch": 0}

        def decide(step):
            seen["single"] += 1
            return "up"

        def decide_many(steps):
            seen["batch"] += 1
            assert all(s.action == "" and s.environment_response == "" for s in steps)
            return ["up-1", "down-2", "left-3"]

        decide.decide_many = decide_many
        r = lib.replay("s", decide)
        assert seen == {"single": 0, "batch": 1}
        assert r.match_rate == 1.0

    def test_replay_falls_back_to_sequential(self):
        """没有 decide_many 的普通 decider 照常逐步串行。"""
        from sn_agent.evolver.replay_library import (
            ReplayLibrary,
            SegmentReplay,
        )
        from sn_agent.runtime.trace import SegmentTrace
        lib = ReplayLibrary()
        lib.add(SegmentReplay(SegmentTrace("s", "goal", 1, end_step=2),
                              [_mk_step(1, "up"), _mk_step(2, "down")]))
        calls = []
        r = lib.replay("s", lambda st: calls.append(st) or "up-1")
        assert len(calls) == 2
        assert r.match_rate == 0.5  # 只有第 1 步动作是 up-1

    def test_batch_entry_is_budgeted(self):
        """批量路径必须计入预算,否则并发回放整段绕过护栏。"""
        from sn_agent.cli import _budgeted_decider_factory
        budget = _ReplayBudget(max_seconds=999, max_calls=5)

        def factory(content):
            def decide(step):
                return "x"
            decide.decide_many = lambda steps: ["x"] * len(list(steps))
            return decide

        decide = _budgeted_decider_factory(factory, budget)("规则")
        decide.decide_many(range(5))
        assert budget.calls == 5
        with pytest.raises(_ReplayBudgetError):
            decide.decide_many(range(1))

    def test_batch_charges_before_calling(self):
        """先扣后发:预算不够时不做注定要丢弃的半截工作。"""
        from sn_agent.cli import _budgeted_decider_factory
        budget = _ReplayBudget(max_seconds=999, max_calls=3)
        called = []

        def factory(content):
            def decide(step):
                return "x"
            decide.decide_many = lambda steps: called.append(1) or ["x"] * len(list(steps))
            return decide

        decide = _budgeted_decider_factory(factory, budget)("规则")
        with pytest.raises(_ReplayBudgetError):
            decide.decide_many(range(10))
        assert called == [], "超预算时不应发出任何请求"


class TestAdaptiveReplayConcurrency:
    def test_capacity_failure_retries_only_failed_items_and_persists_limit(self, monkeypatch):
        from sn_agent.evolver import llm_backends
        from sn_agent.runtime.providers.base import LLMResponse

        state: dict[str, int] = {}
        attempts: dict[str, int] = {}

        class Provider:
            async def chat_with_retry(self, *, messages, **_kwargs):
                key = messages[-1]["content"]
                attempts[key] = attempts.get(key, 0) + 1
                if "env-2" in key and attempts[key] == 1:
                    return LLMResponse(
                        content="concurrency limit exceeded for user",
                        finish_reason="error",
                    )
                return LLMResponse(content="look")

        async def no_sleep(_delay):
            return None

        # asyncio is imported inside the factory; patch the shared module object.
        monkeypatch.setattr("asyncio.sleep", no_sleep)
        factory = llm_backends.make_llm_step_decider(
            Provider(), "m", concurrency=8, capacity_state=state
        )
        decide = factory("规则")
        steps = [_mk_step(i, "act") for i in range(1, 4)]

        assert decide.decide_many(steps) == ["look", "look", "look"]
        assert sorted(attempts.values()) == [1, 1, 2]
        assert state["limit"] == 4

        decide.decide_many(steps[:1])
        assert state["limit"] == 4


class TestGateNeverBreaksCycle:
    """gate 是尽力而为的顾问:任何失败都只该让这一个候选弃权,不能拖垮整轮进化。"""

    def _run_gate(self, tmp_path, monkeypatch, boom):
        from types import SimpleNamespace

        from sn_agent import cli as cli_mod
        from sn_agent.config.schema import ReplayGateConfig
        from sn_agent.evolver import gate_runner

        monkeypatch.setattr(gate_runner, "run_two_level_gate", boom)
        monkeypatch.setattr(
            "sn_agent.evolver.replay_library.collect_replays",
            lambda *a, **k: SimpleNamespace(segment_ids=lambda: ["s"],
                                            get=lambda sid: SimpleNamespace(steps=[SimpleNamespace(decision_context=[{"content": "before"}])])),
        )
        monkeypatch.setattr(
            "sn_agent.evolver.llm_backends.make_llm_step_decider",
            lambda *a, **k: (lambda c: (lambda s: "x")),
        )
        monkeypatch.setattr(
            "sn_agent.runtime.providers.factory.make_evolver_provider",
            lambda cfg: (object(), "m"),
        )
        cand = SimpleNamespace(target_hint="interactive_env", content="补丁")
        config = SimpleNamespace(evolution=SimpleNamespace(
            replay_gate=ReplayGateConfig()))
        return cli_mod._stateful_replay_gate(
            cand, config=config, data_dir=tmp_path,
            scorer=lambda r: 0.0, min_effect=0.05,
        )

    def test_upstream_failure_abstains(self, tmp_path, monkeypatch):
        """线上实证:一次 upstream_error 让 RuntimeError 穿透,整轮进化崩在收尾前。"""
        def boom(*a, **k):
            raise RuntimeError("LLM 内容生成失败：upstream_error")

        result = self._run_gate(tmp_path, monkeypatch, boom)
        assert result.accepted is False
        assert result.method == "abstain_stateful_error"

    def test_abstain_on_error_does_not_block_deploy(self):
        """弃权(含失败弃权)必须放行——只拦证明更差的。"""
        from sn_agent.evolver.cycle import _gate_blocks
        from sn_agent.evolver.validation_gate import ValidationResult
        gate = ValidationResult(
            False, "abstain_stateful_error", 0, 0.0, 0, 0, 0, 1.0)
        assert _gate_blocks(gate) is False

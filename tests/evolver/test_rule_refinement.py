"""候选精炼闭环（进化③）：promoted 是精炼中间态，不是停车场。"""

from __future__ import annotations

import json

from sn_agent.evolver import auto_cycle as ac
from sn_agent.evolver.rule_metrics import measure_deployed_rules
from sn_agent.runtime.fragment_store import Chunk, FragmentStore
from sn_agent.runtime.trace import AgentStep, TraceRecorder, utc_now_iso


def _setup(tmp_path, *, fix_text="原始规则正文：会话与连接的处理方式"):
    """造一个 stable 通道 + 一条规则 + 带 reasoning 的 run（度量需要样本）。"""
    data = tmp_path / "data"
    (data / "evolver" / "channels").mkdir(parents=True)
    (data / "evolver" / "channels" / "stable.json").write_text(
        json.dumps({"stage": "stable", "version": "0.1.1"}), encoding="utf-8")
    bundle = data / "evolver" / "release_bundles" / "0.1.1"
    bundle.mkdir(parents=True)
    store = FragmentStore()
    store.add_chunk(("general", "default"),
                    Chunk(chunk_id="r1", text="理由", fix_text=fix_text))
    store.save(bundle / "recipes.json")
    run_dir = data / "runs" / "run1"
    rec = TraceRecorder(run_dir)
    # is_valid_run_dir 以 session.json 为准，缺了样本采集不到（度量会静默返回空）
    (run_dir / "session.json").write_text(
        json.dumps({"session_id": "run1", "status": "completed", "release_version": "0.1.1"}), encoding="utf-8")
    for i in range(1, 4):
        # reasoning 与 fix_text 有部分词重叠 → soft Rate₁ ≥0.15 但未真正激活，
        # 判为 promoted（精炼态）。若毫不相关会判 removed，精炼分支就测不到。
        rec.append_step(AgentStep(
            step=i, timestamp=utc_now_iso(), action="[]",
            reasoning=f"第{i}步先整理任务清单与优先级，稍后再处理连接相关事项",
            working_memory="", environment_response="ok", exposed_rule_ids=("r1",)))
    return data


class TestRefinement:
    def test_promoted_rule_gets_refined(self, tmp_path):
        data = _setup(tmp_path)
        calls = []

        def refiner(chunk):
            calls.append(chunk.chunk_id)
            return "精炼后的规则正文：更贴近该场景的触发时机与做法"

        # allow_retirement=False：本组只验精炼，不连带触发淘汰 release
        report = measure_deployed_rules(data, allow_transitions=True, refiner=refiner, allow_retirement=False)
        # 夹具刻意让 binary=0、soft≈0.28 落在 promoted 区间——无条件断言，
        # 否则状态一变测试就静默失效、精炼路径无人守护
        assert report.measured["r1"]["state"] == "promoted"
        assert calls == ["r1"], "promoted 规则应触发精炼"
        assert "r1" in report.refined_chunk_ids

    def test_no_refiner_keeps_behaviour(self, tmp_path):
        """不传 refiner 时只度量、不改写——保持旧行为。"""
        data = _setup(tmp_path)
        report = measure_deployed_rules(data, allow_transitions=True, allow_retirement=False)
        assert report.refined_chunk_ids == []

    def test_refiner_failure_does_not_break_measurement(self, tmp_path):
        data = _setup(tmp_path)

        def boom(chunk):
            raise RuntimeError("LLM 挂了")

        report = measure_deployed_rules(data, allow_transitions=True, refiner=boom, allow_retirement=False)
        assert report.measured, "精炼失败不应阻断度量"
        assert report.refined_chunk_ids == []

    def test_refined_text_persisted(self, tmp_path):
        data = _setup(tmp_path)
        new_text = "精炼后的规则正文：明确何时触发与如何验证"
        report = measure_deployed_rules(data, allow_transitions=True, refiner=lambda c: new_text, allow_retirement=False)
        assert report.refined_chunk_ids == ["r1"]
        from sn_agent.evolver.rule_metrics import rule_metrics_store_path
        saved = FragmentStore.load(rule_metrics_store_path(data, "0.1.1"))
        texts = [r.chunk.fix_text for r in saved.all_recipes() if r.chunk]
        assert new_text in texts, "精炼结果必须落盘，否则下轮又回到原文"


class TestRefinerFactory:
    def test_none_config_returns_none(self):
        assert ac._make_refiner(None) is None

    def test_broken_config_degrades_silently(self):
        """provider 构造失败时返回 None，而不是让维护链路崩掉。"""
        assert ac._make_refiner(object()) is None

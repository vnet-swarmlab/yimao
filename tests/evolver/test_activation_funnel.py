"""规则激活漏斗:定位规则卡在「没投放到 / 没命中 / 没照做」哪一环。"""

from __future__ import annotations

from sn_agent.evolver.graph_analyzer import StepSample, measure_rates
from sn_agent.runtime.fragment_store import Chunk


def _chunk(**kw):
    base = dict(chunk_id="c1", text="原因", fix_text="必须复用持久会话",
                keyword_anchors=["持久会话"], trigger_condition=None)
    base.update(kw)
    return Chunk(**base)


def _sample(thought, obs="", field_correct=None):
    return StepSample(thought=thought, obs=obs, field_correct=field_correct)


class TestCoverageStage:
    def test_trigger_filters_shrink_coverage(self):
        """trigger 把候选池筛掉一半 → coverage=0.5,定位到「投放太窄」。"""
        chunk = _chunk(trigger_condition={"obs_contains_any": ["战斗"]})
        samples = [_sample("t", obs="进入战斗"), _sample("t", obs="日常")]
        r = measure_rates(samples, chunk, similarity_fn=lambda a, b: 0.0)
        assert r.sampled == 2
        assert r.total == 1
        assert r.funnel()["coverage"] == 0.5

    def test_zero_coverage_still_records_pool(self):
        """一条都没投放到时,候选池大小仍要留下——否则和「没样本」分不开。"""
        chunk = _chunk(trigger_condition={"obs_contains_any": ["永不出现"]})
        r = measure_rates([_sample("t", obs="日常")] * 5, chunk)
        assert r.sampled == 5
        assert r.total == 0
        assert r.funnel()["coverage"] == 0.0


class TestActivationStage:
    def test_keyword_and_similarity_counted_separately(self):
        """两种激活来源分开计:锚点没命中但语义命中 → 该改锚点而非改内容。"""
        chunk = _chunk()
        samples = [
            _sample("我要复用持久会话"),   # 关键词命中
            _sample("语义相近的表述"),      # 仅相似度命中
            _sample("完全无关"),
        ]
        sims = {"我要复用持久会话": 0.0, "语义相近的表述": 0.9, "完全无关": 0.0}
        r = measure_rates(samples, chunk, similarity_fn=lambda a, b: sims[b])
        assert r.keyword_hits == 1
        assert r.similarity_hits == 1
        assert r.activated == 2  # 并集
        assert r.funnel()["activation"] == 2 / 3

    def test_overlapping_sources_not_double_counted(self):
        chunk = _chunk()
        r = measure_rates([_sample("复用持久会话")], chunk,
                          similarity_fn=lambda a, b: 1.0)
        assert r.keyword_hits == 1 and r.similarity_hits == 1
        assert r.activated == 1  # 并集不重复计


class TestAdoptionStage:
    def test_adoption_measured_over_activated_only(self):
        """采纳率只在激活样本上算——没激活谈不上照没照做。"""
        chunk = _chunk()
        samples = [
            _sample("复用持久会话", field_correct=True),
            _sample("复用持久会话", field_correct=False),
            _sample("无关", field_correct=True),   # 没激活,不进分母
        ]
        r = measure_rates(samples, chunk, similarity_fn=lambda a, b: 0.0)
        assert r.rate2_total == 2
        assert r.rate2_correct == 1
        assert r.funnel()["adoption"] == 0.5

    def test_no_judgeable_samples_gives_zero(self):
        chunk = _chunk()
        r = measure_rates([_sample("复用持久会话")], chunk,
                          similarity_fn=lambda a, b: 0.0)
        assert r.rate2_total == 0
        assert r.funnel()["adoption"] == 0.0


class TestFunnelDiagnosis:
    def test_low_rate1_from_coverage_vs_activation_distinguishable(self):
        """同样是 Rate1 低,漏斗能区分是没投放到还是没命中——这是本次埋点的目的。"""
        chunk_narrow = _chunk(trigger_condition={"obs_contains_any": ["罕见"]})
        pool = [_sample("复用持久会话", obs="日常")] * 10
        narrow = measure_rates(pool, chunk_narrow, similarity_fn=lambda a, b: 0.0)

        chunk_bad_anchor = _chunk(keyword_anchors=["对不上的锚点"])
        bad = measure_rates(pool, chunk_bad_anchor, similarity_fn=lambda a, b: 0.0)

        assert narrow.funnel()["coverage"] == 0.0      # 投放没覆盖
        assert bad.funnel()["coverage"] == 1.0         # 覆盖满,但
        assert bad.funnel()["activation"] == 0.0       # 锚点没命中


class TestFunnelPersistence:
    """埋点必须落盘。算出来只放在返回对象里、被调用方丢掉,等于没埋。"""

    def _measure(self, tmp_path, monkeypatch, measured):
        from types import SimpleNamespace

        from sn_agent.evolver import rule_metrics

        monkeypatch.setattr(rule_metrics, "channel_version", lambda d, s: "0.1.200")
        rule_metrics._append_funnel_log(tmp_path, "0.1.200", measured)
        return SimpleNamespace()

    def test_each_round_appended_not_overwritten(self, tmp_path, monkeypatch):
        """逐轮追加:判断精炼有没有让激活率往上走要看趋势,单点快照看不出来。"""
        import json

        from sn_agent.evolver.rule_metrics import (
            _append_funnel_log,
            rule_funnel_log_path,
        )
        for rate in (0.0, 0.1):
            _append_funnel_log(tmp_path, "0.1.200", {"c1": {
                "state": "promoted", "binary_rate1": rate, "soft_rate1": 0.2,
                "funnel": {"coverage": 1.0, "activation": rate, "adoption": 0.0},
            }})
        lines = rule_funnel_log_path(tmp_path).read_text().strip().splitlines()
        assert len(lines) == 2
        assert [json.loads(x)["binary_rate1"] for x in lines] == [0.0, 0.1]

    def test_funnel_fields_flattened_into_record(self, tmp_path):
        import json

        from sn_agent.evolver.rule_metrics import (
            _append_funnel_log,
            rule_funnel_log_path,
        )
        _append_funnel_log(tmp_path, "0.1.200", {"c1": {
            "state": "promoted", "binary_rate1": 0.0, "soft_rate1": 0.2,
            "funnel": {"sampled": 10, "relevant": 4, "keyword_hits": 0,
                       "similarity_hits": 1, "activated": 1,
                       "coverage": 0.4, "activation": 0.25, "adoption": 0.0},
        }})
        rec = json.loads(rule_funnel_log_path(tmp_path).read_text().strip())
        assert rec["chunk_id"] == "c1" and rec["version"] == "0.1.200"
        assert rec["sampled"] == 10 and rec["coverage"] == 0.4
        assert rec["keyword_hits"] == 0 and rec["similarity_hits"] == 1

    def test_write_failure_does_not_break_measurement(self, tmp_path, monkeypatch):
        """诊断数据丢一轮,不该让度量整体失败。"""
        from sn_agent.evolver.rule_metrics import _append_funnel_log

        def boom(*a, **k):
            raise OSError("磁盘满")
        monkeypatch.setattr("pathlib.Path.open", boom)
        _append_funnel_log(tmp_path, "0.1.200", {"c1": {"funnel": {}}})  # 不抛

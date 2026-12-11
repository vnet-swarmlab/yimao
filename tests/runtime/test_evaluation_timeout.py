"""进化旁路的短超时:gate 真跑不能按用户任务的 600s 默认值等。"""

from __future__ import annotations

import pytest

from sn_agent.runtime.providers.factory import (
    _EVOLVER_REQUEST_TIMEOUT_SECONDS,
    apply_short_request_timeout,
)


class _Client:
    def __init__(self, timeout=600):
        self.timeout = timeout

    def with_options(self, *, timeout):
        return _Client(timeout)


class _Provider:
    def __init__(self):
        self._client = _Client()


class TestApplyShortTimeout:
    def test_shortens_client_timeout(self):
        p = _Provider()
        apply_short_request_timeout(p)
        assert p._client.timeout == _EVOLVER_REQUEST_TIMEOUT_SECONDS

    def test_missing_client_is_noop(self):
        apply_short_request_timeout(object())  # 不抛

    def test_unsupported_client_is_noop(self):
        class NoOptions:
            _client = object()
        p = NoOptions()
        apply_short_request_timeout(p)  # 不抛，沿用默认

    def test_legacy_alias_still_works(self):
        from sn_agent.runtime.providers.factory import _apply_evolver_timeout
        p = _Provider()
        _apply_evolver_timeout(p)
        assert p._client.timeout == _EVOLVER_REQUEST_TIMEOUT_SECONDS


class TestEvaluationModeWiring:
    @pytest.mark.parametrize("evaluation_mode,expect_short", [(True, True), (False, False)])
    @pytest.mark.asyncio
    async def test_session_timeout_depends_on_evaluation_mode(
        self, tmp_path, evaluation_mode, expect_short
    ):
        """gate 真跑（evaluation_mode=True）用短超时，用户任务保持默认。"""
        from sn_agent.config.loader import load_config
        from sn_agent.runtime.agent import AgentSession
        try:
            config = load_config()
        except Exception:  # noqa: BLE001
            pytest.skip("环境无可用配置")
        config.agents.defaults.workspace = str(tmp_path / "workspace")
        session = await AgentSession.create(
            config=config, session_id=f"t-{evaluation_mode}",
            evaluation_mode=evaluation_mode, data_dir=tmp_path,
        )
        try:
            timeout = getattr(getattr(session._provider, "_client", None), "timeout", None)
            if timeout is None:
                pytest.skip("provider 无 _client")
            if expect_short:
                assert timeout == _EVOLVER_REQUEST_TIMEOUT_SECONDS
            else:
                assert timeout != _EVOLVER_REQUEST_TIMEOUT_SECONDS
        finally:
            await session.close()


class TestCuratorTimeoutFitsWorkload:
    def test_default_exceeds_measured_latency(self):
        """An L3-sized model summary measured 33.2s; the curator default must leave headroom."""
        from sn_agent.config.schema import CuratorConfig
        assert CuratorConfig().timeout_seconds >= 33.2 * 1.5

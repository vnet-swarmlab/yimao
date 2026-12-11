from sn_agent.runtime.capability_activation import (
    RuntimeCapability,
    detect_runtime_capabilities,
    register_runtime_capability,
    resolve_runtime_capability,
)


def test_registry_has_no_domain_specific_builtin():
    assert detect_runtime_capabilities("连接任意远程服务并执行任务") == set()


def test_new_adapter_registers_without_agent_core_branch():
    capability = RuntimeCapability(
        name="test-device",
        detect=lambda text: text == "activate-test-device",
        enabled=lambda config: False,
        install=lambda context: None,
    )
    register_runtime_capability(capability)
    assert detect_runtime_capabilities("activate-test-device") == {"test-device"}
    assert resolve_runtime_capability("test-device") is capability

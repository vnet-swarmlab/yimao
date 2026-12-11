from types import SimpleNamespace

from sn_agent.runtime.progress_monitor import StrategyEscalationGate, action_families


def _call(name: str, **arguments):
    return SimpleNamespace(name=name, arguments=arguments)


def test_action_family_distinguishes_adapter_actions():
    assert action_families([_call("environment", action="observe")]) == (
        "environment:observe",
    )
    assert action_families([_call("environment", action="run_program")]) == (
        "environment:run_program",
    )


def test_gate_rejects_same_family_until_new_mechanism_produces_progress():
    gate = StrategyEscalationGate()
    gate.arm(("environment:command",))
    assert "Strategy escalation required" in gate.reject_reason([
        _call("environment", action="command", command="different parameter")
    ])
    assert gate.reject_reason([_call("write_file", path="automation.py")]) is None
    assert gate.blocked == ("environment:command",)
    gate.resolve(progressed=True)
    assert gate.blocked == ()


class TestExecFamilyIgnoresContextPrefixes:
    """族签名必须反映「用的是什么机制」，而不是「命令以什么词开头」。

    实证缺陷：签名直接取命令第一个词，而 ``cd X && ...`` 是最常用的 shell 惯用法，
    于是跑探针、grep、ls、起 python 全部塌成 ``exec:cd``。策略升级门禁据此判定
    「同一机制反复重试」并拦截，而模型其实每次都在换机制；更糟的是它给的出路
    （改写成绝对路径）恰恰是消息里说「不算换族」的纯措辞变更。
    """

    def _family(self, command: str) -> str:
        return action_families([_call("exec", command=command)])[0]

    def test_cd_prefix_no_longer_collapses_unrelated_commands(self):
        families = {
            self._family("cd /w/scripts && python3 -u mud_probe.py snagent01"),
            self._family("cd /w/scripts && grep -n MCCP mud_probe.py"),
            self._family("cd /tmp && ls -la"),
        }
        assert families == {"exec:python3", "exec:grep", "exec:ls"}

    def test_env_and_timeout_prefixes_are_penetrated(self):
        assert self._family("env FOO=1 python3 x.py") == "exec:python3"
        assert self._family("timeout 60 python3 x.py") == "exec:python3"
        assert self._family("nohup python3 grind.py") == "exec:python3"
        assert self._family("nice -n 5 python3 x.py") == "exec:python3"

    def test_plain_commands_are_unchanged(self):
        assert self._family("python3 -u probe.py") == "exec:python3"
        assert self._family("ls -la") == "exec:ls"
        assert self._family("./scripts/run.sh") == "exec:./scripts/run.sh"

    def test_a_command_that_is_only_a_prefix_keeps_its_own_family(self):
        """``cd /tmp`` 本身就是这条命令做的全部事情，不该被穿透成空。"""
        assert self._family("cd /tmp") == "exec:cd"
        assert self._family("cd") == "exec:cd"

    def test_sudo_is_deliberately_not_penetrated(self):
        """``-u user`` 的取值会被误认成程序名；宁可保持原行为也不半吊子穿透。"""
        assert self._family("sudo -u me python3 y.py") == "exec:sudo"

    def test_gate_no_longer_fires_on_genuinely_different_mechanisms(self):
        """真实场景回放：cd 前缀下换了机制，门禁不该再拦。"""
        gate = StrategyEscalationGate()
        gate.arm(action_families([
            _call("exec", command="cd /w/scripts && grep -n MCCP mud_probe.py"),
        ]))
        blocked = gate.reject_reason([
            _call("exec", command="cd /w/scripts && python3 -u mud_probe.py snagent01"),
        ])
        assert blocked is None

    def test_gate_still_fires_on_a_genuinely_repeated_mechanism(self):
        gate = StrategyEscalationGate()
        gate.arm(action_families([_call("exec", command="cd /a && python3 probe.py")]))
        blocked = gate.reject_reason([_call("exec", command="cd /b && python3 probe2.py")])
        assert blocked is not None and "exec:python3" in blocked

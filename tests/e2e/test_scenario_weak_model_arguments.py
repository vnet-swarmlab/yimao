"""场景 1：弱模型畸形参数（阶段 1 的验收工具）。

对抗行为：把 ``tool_arguments`` 双重编码成 JSON 字符串、把数字写成字符串、
注册承诺时省略可选参数而调用时填上。这三种写法此前都会被承诺门禁拒掉——
门禁读的是模型原样吐出的参数，而修复能力在 prepare_call 里、发生在门禁之后。
"""

from __future__ import annotations

import pytest

from tests.e2e.scenario import ScriptedModel, Turn, run_scenario

# Exercise execution/memory/evolution below the separately tested Goal controller.
pytestmark = pytest.mark.usefixtures("action_executor_only")


def _register(candidate_id: str, tool_arguments) -> Turn:
    return Turn(
        tool="verification",
        arguments={
            "action": "register",
            "candidate_id": candidate_id,
            "claim": "确认脚本可运行",
            "next_action": "运行脚本",
            "tool_name": "exec",
            "tool_arguments": tool_arguments,
        },
    )


def _resolve(candidate_id: str, evidence_step: int) -> Turn:
    """解决承诺；``evidence_refs`` 必须指向此前**已成功**的轨迹步。"""
    return Turn(
        tool="verification",
        arguments={
            "action": "resolve",
            "candidate_id": candidate_id,
            "status": "verified",
            "resolution": "已执行绑定动作并观察到结果",
            "evidence_refs": [f"step:{evidence_step}"],
        },
    )


@pytest.mark.asyncio
async def test_double_encoded_tool_arguments_do_not_deadlock(tmp_path, monkeypatch):
    """注册承诺时 tool_arguments 是 JSON 字符串 —— 必须被修好而不是被拒。"""
    model = ScriptedModel([
        # 弱模型典型写法：嵌套对象被再编码了一次
        _register("v1", '{"command": "echo ok"}'),
        Turn(tool="exec", arguments={"command": "echo ok"}),
        _resolve("v1", evidence_step=2),
        Turn(final="脚本已运行完成。"),
    ])

    result = await run_scenario(
        "请运行一下这个脚本",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="wm-args-1", max_steps=12,
    )

    seen = model.injected_text() + "\n".join(model.tool_results())
    assert "must be a JSON object" not in seen
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_extra_optional_argument_still_matches_the_commitment(tmp_path, monkeypatch):
    """注册时省略、调用时填上可选参数 —— 约束语义下不再失配。

    注意绑定的是 ``read_file``：``exec`` 属于广谱执行器，仍保留严格相等
    （见 verification._STRICT_MATCH_TOOLS），欠指定的候选不得授权无关调用。
    """
    target = tmp_path / "note.txt"
    target.write_text("hello\nworld\n", encoding="utf-8")

    model = ScriptedModel([
        Turn(
            tool="verification",
            arguments={
                "action": "register",
                "candidate_id": "v2",
                "claim": "确认文件内容",
                "next_action": "读文件",
                "tool_name": "read_file",
                "tool_arguments": {"path": str(target)},
            },
        ),
        # 调用时多带了 offset/limit：候选没写这两个键，不应因此失配
        Turn(tool="read_file", arguments={"path": str(target), "offset": 1, "limit": 5}),
        _resolve("v2", evidence_step=2),
        Turn(final="已确认文件内容。"),
    ])

    result = await run_scenario(
        "请确认这个文件的内容",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="wm-args-2", max_steps=12,
        configure=lambda config: config.tools.allowed_dirs.append(str(tmp_path)),
    )

    seen = model.injected_text() + "\n".join(model.tool_results())
    assert "already bound to a different" not in seen
    assert result.stop_reason == "completed"


@pytest.mark.asyncio
async def test_malformed_arguments_still_produce_a_readable_error(tmp_path, monkeypatch):
    """规范化是尽力而为：真正非法的参数仍要报出清晰错误，不能被悄悄吞掉。"""
    model = ScriptedModel([
        Turn(tool="exec", arguments={"not_a_command": 1}),  # 缺 required 的 command
        Turn(final="收到错误，停止。"),
    ])

    await run_scenario(
        "请运行一下",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="wm-args-3", max_steps=6,
    )

    assert "Error" in "\n".join(model.tool_results())


@pytest.mark.asyncio
async def test_unresolved_candidate_defers_finalization_but_not_forever(tmp_path, monkeypatch):
    """承诺纪律仍然生效，但拦截次数有上限。

    已验证/拒绝仍需要执行证据；行政性 abandon 不声明任务完成，因此可以直接
    释放错误候选。即使模型不释放，无上限的收尾拦截也会变成死锁。
    """
    model = ScriptedModel([
        _register("v3", {"command": "echo ok"}),
        Turn(tool="exec", arguments={"command": "echo ok"}),
        *[Turn(final="我直接收尾。") for _ in range(10)],
    ])

    result = await run_scenario(
        "请运行一下这个脚本",
        model=model, monkeypatch=monkeypatch, tmp_path=tmp_path,
        session_id="wm-args-4", max_steps=20,
    )

    injected = model.injected_text()
    # 纪律：确实拦过，并且告诉了模型怎么放弃候选
    assert "Verification commitment" in injected
    assert "action='abandon'" in injected
    assert "requires no execution evidence" in injected
    # 出口：没有把预算耗尽
    assert result.stop_reason == "completed"
    assert result.steps < 20

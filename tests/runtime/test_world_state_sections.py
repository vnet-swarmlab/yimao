"""运行时自算的工作记忆分节。

设计参照 codex 的 world_state（``codex-rs/core/src/context/world_state/mod.rs``）：

1. 状态是**分节的类型化结构**，不是一段自由文本；每节自己负责渲染。
2. 渲染的是**差异**：``render_diff`` 在无变化时返回 None，一个字都不进上下文。
3. **运行时自己算，不问模型要** —— 模型不可能漏填，也不必每轮重述。
4. 用**快照**判断「模型已经看到过什么」，压缩后仍能对齐。

要解决的实测问题（run 20260908-134743-c9e653，1131 步）：
- ``working_memory`` 100% 为默认空模板，智能体没有任何跨步记忆
- ``beg`` 讨了 184 次仍在继续讨——它不记得前 183 次
- ``ask tie jiang about job`` 问了 26 次

本文件里的每条测试都对应一次真实回放中暴露的误报或漏报。
"""

from __future__ import annotations

from sn_agent.runtime.world_state_sections import (
    LocationSection,
    RepetitionSection,
    WorldStateStore,
    response_text,
)


def _attempt(command: str, *, response: str = "同一个回应"):
    return {"command": command, "response": response}


def test_a_section_renders_nothing_when_it_has_not_changed():
    """不变即沉默——这是分节渲染相对整段重述的全部意义。"""

    section = RepetitionSection()
    # 零星重复是正常操作噪声，不该占用上下文。
    for step in range(3):
        section.observe(_attempt("beg du ke"), step=step)
    assert section.render_diff(None) is None, "少量重复不值得记"

    for step in range(3, 12):
        section.observe(_attempt("beg du ke"), step=step)
    assert section.render_diff(None), "反复连发后必须渲染"

    snapshot = section.snapshot()
    assert section.render_diff(snapshot) is None, "无新观测时不得重复渲染"


def test_repeated_action_becomes_visible_state():
    """复现 beg×184：反复连发同一条指令，必须成为模型看得见的状态。

    智能体看不到自己的历史（上下文被压缩），而运行时手上有完整轨迹——这正是
    codex 所说的信息不对称：不是顾问更聪明，是它读得到执行器读不到的表。
    """

    section = RepetitionSection()
    for step in range(30):
        section.observe(_attempt("beg du ke"), step=step)

    text = section.render_diff(None)
    assert text is not None
    assert "beg du ke" in text
    assert "回应逐字相同" in text, f"回的字一模一样是可证明的事实：{text!r}"


def test_a_count_that_merely_ticks_up_does_not_re_render():
    """次数每加一就复述一遍，正是分节渲染要消除的每轮重述。"""

    section = RepetitionSection()
    for step in range(9):
        section.observe(_attempt("beg du ke"), step=step)
    snapshot = section.snapshot()
    assert section.render_diff(None), "首次达标必须渲染"

    section.observe(_attempt("beg du ke"), step=9)
    assert section.render_diff(snapshot) is None, "9→10 没有新信息，不该再说"

    for step in range(10, 20):
        section.observe(_attempt("beg du ke"), step=step)
    assert section.render_diff(snapshot) is not None, "跨到 16 档才是真的升级"


def test_repetition_prompt_only_appears_at_8_16_and_32():
    section = RepetitionSection()

    for step in range(1, 34):
        section.observe(_attempt("beg du ke"), step=step)
        notice = section.render_milestones()
        if step in (8, 16, 32):
            assert notice is not None
            assert f"beg du ke×{step}" in notice
        else:
            assert notice is None


def test_a_status_query_spread_over_time_is_not_reported():
    """时间局部性：隔几十步查一次状态是正常轮询，不是重复动作。

    真实轨迹里 ``hp`` 在 889→1123 步间查了 16 次，回应始终相同。没有时间窗口
    时它会被报出来，而那只是正常的状态查询。
    """

    section = RepetitionSection()
    for index in range(16):
        section.observe(_attempt("hp"), step=889 + index * 15)
    assert section.render_diff(None) is None, "间隔轮询不该报"

    burst = RepetitionSection()
    for index in range(16):
        burst.observe(_attempt("beg du ke"), step=100 + index)
    assert burst.render_diff(None) is not None, "密集连发必须报出来"


def test_moving_across_a_map_is_not_reported_as_an_identical_response():
    """真实误报：连走 15 格横穿地图，被判成「回应完全相同」。

    整片战斗区共用同一行出口说明，唯一在变的是坐标 (64,65)→(71,65)。取最长行
    会锁定那行公共说明，抹掉数字会抹掉坐标本身——两个「聪明」的归一化叠加，
    正常赶路就成了原地打转。指纹因此只做可证明的归一化。
    """

    section = RepetitionSection()
    for index in range(15):
        section.observe(
            _attempt(
                "e",
                response=(
                    "这里的出口有 西(w)、東(e)、東南(se)、南(s)。\n"
                    f"华夏地图  戰鬥區 ( {64 + index}, 65)"
                ),
            ),
            step=950 + index,
        )

    text = section.render_diff(None)
    assert text is not None, "连发 15 次仍是值得陈述的事实"
    assert "回应逐字相同" not in text, f"坐标在变就不是同一个回应：{text!r}"


def test_a_runtime_minted_handle_does_not_count_as_a_new_response():
    """回执信封里的句柄不是回答的一部分。

    exec 的回执是 ``{'process_id': 'proc-84f916d1', 'output': 'stuck\\n', ...}``，
    ``process_id`` 每次现造。端到端实测：14 次完全相同的 ``echo stuck`` 产生了
    14 种指纹，于是「回的字一模一样」永远测不出来，整个特性静默失效。
    """

    section = RepetitionSection()
    for index in range(12):
        section.observe(
            {
                "command": "echo stuck",
                "response": response_text(
                    {
                        "process_id": f"proc-{index:010x}",
                        "output": "stuck\n",
                        "exit_code": 0,
                    }
                ),
            },
            step=index,
        )

    text = section.render_diff(None)
    assert text is not None and "echo stuck" in text
    assert "回应逐字相同" in text, f"句柄不同不等于回应不同：{text!r}"


def test_location_only_renders_when_the_room_changes():
    section = LocationSection()
    section.observe_room("破庙")
    first = section.render_diff(None)
    assert first is not None and "破庙" in first

    snapshot = section.snapshot()
    section.observe_room("破庙")
    assert section.render_diff(snapshot) is None, "同一房间不该重复渲染"

    section.observe_room("大街")
    assert "大街" in (section.render_diff(snapshot) or "")


def test_the_store_emits_only_changed_sections():
    """整体契约：一次渲染只包含发生了变化的节。"""

    store = WorldStateStore()
    store.observe(command="beg du ke", response="你抱住他的两腿", room="破庙")
    first = store.render()
    assert "破庙" in first, f"首次进入房间应渲染位置：{first!r}"

    for _ in range(11):
        store.observe(command="beg du ke", response="你抱住他的两腿", room="破庙")
    second = store.render()
    assert "破庙" not in second, f"位置未变不该重复渲染：{second!r}"
    assert "beg du ke" in second, f"反复连发应进入状态：{second!r}"


def test_the_store_is_silent_when_nothing_changed():
    store = WorldStateStore()
    store.observe(command="look", response="破庙内景", room="破庙")
    store.render()
    assert store.render() == "", "没有新观测时必须完全沉默"

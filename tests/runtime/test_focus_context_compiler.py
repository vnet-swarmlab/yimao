import asyncio
import json

import pytest

from sn_agent.config.schema import ContextGovernanceConfig
from sn_agent.runtime.compiled_context import ContextBuildError
from sn_agent.runtime.context_item import ContextItem
from sn_agent.runtime.focus_context import (
    FocusContextCompiler,
    FocusSources,
    _lease_notice,
    split_units,
)
from sn_agent.runtime.ledger import LedgerStore, Op
from sn_agent.runtime.ledger.render import (
    GoalView,
    ViewLimits,
    render_focus_card,
    render_state_view,
    tokens,
)
from sn_agent.runtime.message_origin import human_message, runtime_notice_message


def _history(run_dir, last):
    with (run_dir / "history.jsonl").open("w") as stream:
        for step in range(1, last + 1):
            stream.write(json.dumps({"step": step, "action": "a", "environment_response": "r"}) + "\n")


def _turn(step, text="ok"):
    call_id = f"c{step}"
    return [
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "send", "arguments": f'{{"n": {step}}}'}}]},
        {"role": "tool", "tool_call_id": call_id, "name": "send", "content": f"[step:{step}]\n{text}"},
    ]


GOAL = GoalView(
    focus_id="G2",
    path=[{"goal_id": "G0", "description": "出城", "status": "open"},
          {"goal_id": "G2", "description": "筹钱", "status": "open"}],
    others=[{"goal_id": "G3", "description": "离开", "status": "open"}],
    criteria=[{"key": "silver", "label": "银两", "target_text": ">=50"},
              {"key": "account", "label": "账号已创建", "target_text": "==True", "satisfied": True}],
    instruction="筹集 18 银两",
)


@pytest.fixture
def ledger(tmp_path):
    _history(tmp_path, 30)
    store = LedgerStore(tmp_path)
    store.goal_ids_fn = lambda: {"G0", "G2", "G3"}
    store.apply([Op("append_anchor", {"text": "拿到通行证并出城", "kind": "task"})], writer="user", step=0)
    store.apply([Op("set_reading", {"key": "silver", "value": 32, "target": ">=50"})], writer="program", step=1)
    store.apply([Op("set_focus_notes", {"goal_id": "G2", "exclusions": ["卖玉佩"]})], writer="goal", step=1)
    store.apply([
        Op("add_fact", {"text": "NPC 在驿站", "scope": "G2", "status": "verified", "evidence_refs": ["step:3"]}),
        Op("add_fact", {"text": "当铺收旧物", "scope": "G2", "status": "assumed"}),
        Op("add_fact", {"text": "城门夜里关", "scope": "G3", "status": "verified", "evidence_refs": ["step:4"]}),
    ], writer="curator", step=5)
    return store


def test_state_view_sections_and_trim(ledger):
    text = render_state_view(ledger.state, GOAL, step=30, limits=ViewLimits(), max_tokens=5_000,
                             experience="规则一")
    assert text.startswith("[TASK STATE]") and text.endswith("[/TASK STATE]")
    assert "目标路径：G0「出城」[open] → G2「筹钱」[open]" in text
    assert "F1 NPC 在驿站 · 证据 step:3" in text and "可能过期" not in text
    assert "待验证：\n  F2 当铺收旧物" in text
    assert "城门夜里关" not in text  # other branch facts stay off the view
    assert "G3「离开」[open]，有 1 条事实" in text
    assert "适用经验（参考）" in text
    assert "账号已创建：已达成" in text and "当前 None" not in text
    trimmed = render_state_view(ledger.state, GOAL, step=30, limits=ViewLimits(), max_tokens=60,
                                experience="规则一")
    assert "其他分支" not in trimmed and "适用经验" not in trimmed
    assert "目标路径" in trimmed  # never trimmed


def test_state_view_fills_token_budget_then_trims_gradually(ledger):
    ledger.apply([Op("add_fact", {"text": f"全局规则{n}", "status": "verified", "evidence_refs": ["step:6"]})
                  for n in range(60)], writer="program", step=6)
    roomy = render_state_view(ledger.state, GOAL, step=30, limits=ViewLimits(), max_tokens=20_000)
    assert "全局规则0 ·" in roomy and "全局规则59 ·" in roomy  # no fixed 40-row cut while budget allows
    tight_budget = tokens(roomy) - 200
    tight = render_state_view(ledger.state, GOAL, step=30, limits=ViewLimits(), max_tokens=tight_budget)
    assert tokens(tight) <= tight_budget
    shown = tight.count("全局规则")
    assert 5 < shown < 60  # halved, not dropped to the floor
    assert "全局规则0 ·" in tight and "全局规则59 ·" in tight  # the middle drops, both ends stay


def test_state_view_shows_completed_branch_facts_in_turns(ledger):
    done = GoalView(focus_id=GOAL.focus_id, path=GOAL.path, criteria=GOAL.criteria,
                    others=[{"goal_id": "G3", "description": "离开", "status": "completed"},
                            {"goal_id": "G4", "description": "打听", "status": "completed"}])
    ledger.goal_ids_fn = lambda: {"G0", "G2", "G3", "G4"}
    ledger.apply([Op("add_fact", {"text": f"G4 线索{n}", "scope": "G4", "status": "verified",
                                  "evidence_refs": ["step:5"]}) for n in range(3)], writer="curator", step=6)
    text = render_state_view(ledger.state, done, step=30, limits=ViewLimits(max_completed_facts=2),
                             max_tokens=5_000)
    # One per branch before a second from any: the older G3 fact is not crowded out by G4.
    assert "已完成分支的事实" in text and "[G3] 城门夜里关" in text and "[G4] G4 线索" in text
    assert "另有 2 条未展示" in text


def test_unread_criteria_are_hidden(ledger):
    goal = GoalView(focus_id=GOAL.focus_id, path=GOAL.path,
                    criteria=[*GOAL.criteria, {"key": "rank", "label": "宗师", "target_text": "==True"}])
    text = render_state_view(ledger.state, goal, step=30, limits=ViewLimits(), max_tokens=5_000)
    assert "宗师" not in text and "宗师" not in render_focus_card(ledger.state, goal)


def test_focus_card_contents(ledger):
    card = render_focus_card(ledger.state, GOAL, advisory="先问价", notices=["请调用 mem_curate"])
    assert card.splitlines()[0] == "[FOCUS]" and card.endswith("[/FOCUS]")
    assert "当前焦点：G2「筹钱」" in card and "本段要做：筹集 18 银两" in card
    assert "此刻不做：卖玉佩" in card and "下一步意图" not in card
    assert "Goal 建议：先问价" in card and "框架通知：\n请调用 mem_curate" in card
    assert "完成判据：当前焦点达成，由回执证实；银两：当前 32（目标 >=50）" in card
    assert "账号已创建" not in card  # met task-level criteria only appear in [TASK STATE]
    assert "待追线索" not in card


def test_focus_card_skips_instruction_equal_to_focus(ledger):
    goal = GoalView(focus_id="G2", path=[{"goal_id": "G2", "description": "筹钱", "status": "open"}],
                    instruction="筹钱")
    card = render_focus_card(ledger.state, goal)
    assert card.count("筹钱") == 1 and "本段要做" not in card


def test_open_leads_reach_the_focus_card_first(ledger):
    ledger.apply([Op("add_question", {"text": "南门通往哪里", "scope": "G2"}),
                  Op("add_question", {"text": "问醉仙楼伙计去开封的路", "scope": "global", "lead": True}),
                  Op("add_question", {"text": "城门何时开", "scope": "G3", "lead": True})],
                 writer="curator", step=6)
    card = render_focus_card(ledger.state, GOAL)
    assert "待追线索：Q3 城门何时开；Q2 问醉仙楼伙计去开封的路" in card  # off-path leads still show
    view = render_state_view(ledger.state, GOAL, step=30, limits=ViewLimits(), max_tokens=5_000)
    assert view.index("Q2 [线索] 问醉仙楼伙计") < view.index("Q1 南门通往哪里")
    assert "Q3 [线索] 城门何时开" in view
    ledger.apply([Op("resolve_question", {"id": "Q2", "resolution": "伙计说往北"}),
                  Op("drop_question", {"id": "Q3", "reason": "不再需要"})], writer="curator", step=7)
    assert "待追线索" not in render_focus_card(ledger.state, GOAL)


def test_split_units_repairs_tool_protocol():
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "orphan", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "a", "function": {"name": "send", "arguments": "{}"}},
            {"id": "b", "function": {"name": "send", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "[step:7]\nok"},
    ]
    systems, _, units = split_units(messages)
    assert len(systems) == 1 and len(units) == 1
    turn = units[0]
    assert turn.step == 7
    assert [m["tool_call_id"] for m in turn.messages[1:]] == ["a", "b"]


def _compiler(tmp_path, ledger, **overrides):
    config = ContextGovernanceConfig()
    for key, value in overrides.items():
        section, field = key.split("__")
        setattr(getattr(config, section), field, value)
    return FocusContextCompiler(provider=None, store=ledger, config=config, run_dir=tmp_path,
                                sources=FocusSources(goal_view=lambda: GoalView(**{
                                    k: getattr(GOAL, k) for k in ("focus_id", "path", "others", "criteria",
                                                                   "instruction")})))


def _build(compiler, messages, **kwargs):
    return asyncio.run(compiler.build(messages, tools=[], model="m", context_window_tokens=kwargs.pop("window", 64_000),
                                      requested_output_tokens=1_000, iteration=kwargs.pop("iteration", 30),
                                      **kwargs))


def _messages(turns=12, text="result"):
    messages = [{"role": "system", "content": "sys"},
                runtime_notice_message("[PROJECT INSTRUCTIONS]\nrules\n[/PROJECT INSTRUCTIONS]", "p"),
                human_message("拿到通行证并出城")]
    for step in range(1, turns + 1):
        messages += _turn(step, f"{text} {step}")
    messages.append(runtime_notice_message("请先写记忆", "task_memory.goal_review_flush"))
    return messages


def test_layout_working_set_and_archive(tmp_path, ledger):
    compiler = _compiler(tmp_path, ledger, working_set__max_turns=8)
    original = _messages()
    snapshot = json.dumps(original, sort_keys=True)
    version = ledger.state["version"]
    compiled = _build(compiler, original, context_items=[ContextItem(
        item_id="action.resolved_consultation", kind="runtime_notice", source="s", role="user",
        content="按回复继续")])
    view = compiled.messages
    assert view[0]["role"] == "system"
    head = view[1]["content"]
    assert head.startswith("[PROJECT INSTRUCTIONS]") and "[USER INSTRUCTION ANCHOR]" in head
    assert "[ARCHIVE INDEX]" in head and "step:1" in head
    tail = view[-1]["content"]
    assert tail.startswith("[TASK STATE]") and tail.rstrip().endswith("[/FOCUS]")
    assert "Goal 建议：按回复继续" in tail and "请先写记忆" in tail
    steps = compiler.last_record["working_set_steps"]
    assert len(steps) == 8 and steps[-3:] == [10, 11, 12]
    assert 3 in steps  # cited by F1 in the focus branch
    assert 4 not in steps  # cited only by another branch
    assert json.dumps(original, sort_keys=True) == snapshot  # R-22
    shown = json.loads((tmp_path / "context_view.json").read_text())  # the /context page's source
    assert shown["state_view"].startswith("[TASK STATE]") and shown["focus_card"].startswith("[FOCUS]")
    assert shown["step"] == 30 and "messages" not in shown
    assert ledger.state["version"] == version
    roles = [m["role"] for m in view]
    assert all(not (a == b == "user") for a, b in zip(roles, roles[1:]))


def test_archive_index_stays_within_its_budget(tmp_path, ledger):
    _history(tmp_path, 200)
    compiler = _compiler(tmp_path, ledger, budget__archive_index_ratio=0.005)
    _build(compiler, _messages(200), window=200_000, iteration=200)
    record = compiler.last_record
    assert not record["degrade_actions"]  # collapsed by its own budget, not by overflow
    assert record["collapsed_turns"] > 0 and record["segments"]["archive"] <= 0.006 * 200_000
    assert record["working_set_max_turns"] == 64
    assert 136 in record["archived_steps"]  # the newest archived steps stay listed


def test_consecutive_requests_mostly_extend_the_previous_one(tmp_path, ledger):
    # Prompt caching reuses only an identical prefix; learn9 宗师 cached 25% because the archive
    # index slid by one line a step near the top of every request.
    _history(tmp_path, 200)
    compiler = _compiler(tmp_path, ledger, budget__archive_index_ratio=0.005)
    heads, sets = [], []
    for n in range(100, 120):
        view = _build(compiler, _messages(n), window=200_000, iteration=n).messages
        heads.append(view[1]["content"])
        sets.append(compiler.last_record["working_set_steps"])
    assert sum(a != b for a, b in zip(heads, heads[1:])) == 0
    resets = sum(b[:len(a)] != a for a, b in zip(sets, sets[1:]))
    assert resets == 0 and all(len(s) >= 64 and s[-1] == n for s, n in zip(sets, range(100, 120)))


def test_working_set_scales_with_context_window(tmp_path, ledger):
    _history(tmp_path, 120)
    msgs = _messages(120)
    for window, expected in ((32_768, 12), (65_536, 24), (131_072, 48), (262_144, 64)):
        compiler = _compiler(tmp_path, ledger)
        _build(compiler, msgs, window=window, iteration=120)
        assert compiler.last_record["working_set_max_turns"] == expected
        assert len(compiler.last_record["working_set_steps"]) == expected
    pinned = _compiler(tmp_path, ledger, working_set__max_turns=10)
    _build(pinned, msgs, window=262_144, iteration=120)
    assert pinned.last_record["working_set_max_turns"] == 10
    assert len(pinned.last_record["working_set_steps"]) == 10


def test_running_polls_do_not_evict_code_turns_from_working_set(tmp_path, ledger):
    _history(tmp_path, 30)
    ledger.apply([Op("set_curation", {"curated_through_step": 8})], writer="program", step=8)
    compiler = _compiler(tmp_path, ledger, working_set__max_turns=8)
    messages = _messages(8, "code def")
    for step in range(9, 21):
        call_id = f"p{step}"
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "python", "arguments": '{"code": ""}'}}]},
            {"role": "tool", "tool_call_id": call_id, "name": "python",
             "content": f'[step:{step}]\n{{"status": "running", "output": "(no output)", "run_id": 1}}'},
        ]
    _build(compiler, messages, iteration=20)
    steps = compiler.last_record["working_set_steps"]
    assert 6 in steps and 8 in steps  # earlier substantive turns survive 12 consecutive polls
    assert steps[-1] == 20  # latest poll remains visible
    assert all(p not in steps for p in range(9, 20))  # superseded polls swept out
    assert compiler.last_record["uncurated_eviction"] is False


def test_prefix_is_byte_stable(tmp_path, ledger):
    compiler = _compiler(tmp_path, ledger)
    _build(compiler, _messages(4))
    _build(compiler, _messages(5))
    assert compiler.last_record["prefix_stable"] is True


def test_degrades_then_raises_when_mandatory_overflows(tmp_path, ledger):
    compiler = _compiler(tmp_path, ledger)
    compiled = _build(compiler, _messages(12, "门锁住了，钥匙在井里。" * 60), window=7_000)
    assert compiler.last_record["degrade_actions"]
    assert len(compiler.last_record["working_set_steps"]) >= 3
    assert compiled.post_tokens <= compiled.hard_input_limit
    with pytest.raises(ContextBuildError) as error:
        _build(compiler, _messages(3), window=2_400)
    assert error.value.kind == "static_context_overflow"


def test_lease_becomes_a_readable_notice_and_policy_moves_to_prefix(tmp_path, ledger):
    discussion = "[GOAL-ACTION DISCUSSION — HISTORICAL DATA]\n" + json.dumps({"recent_exchanges": [
        {"as_of_step": 17, "goal_reply": "旧建议"}, {"as_of_step": 21, "goal_reply": "回到原会话继续建号"}]},
        ensure_ascii=False) + "\n[/GOAL-ACTION DISCUSSION]"
    assert _lease_notice({"task_id": "t", "goal_id": "g1", "consultation_context": discussion}) == (
        "Goal 授权：当前目标 g1\n最近一次 Goal 回复（历史，以新回执为准）：step:21 回到原会话继续建号")
    assert _lease_notice({"goal_id": "g2", "current_exchange_id": 7, "current_reply_kind": "suggestion",
                          "historical_exchange_note": "…", "extra": 1}) == (
        "Goal 授权：当前目标 g2；按交流 #7（建议）执行，更早的交流只是背景，不是新的行动条件\n其他授权字段：{\"extra\": 1}")
    lease = {"task_id": "t", "goal_id": "G2", "goal_guidance_policy": "完成后直接交接", "consultation_context": discussion}
    compiled = _build(_compiler(tmp_path, ledger), _messages(), context_items=[ContextItem(
        item_id="action.current_goal", kind="runtime_notice", source="goal.current_task", role="user",
        content="[ACTION LEASE]\n" + json.dumps(lease, ensure_ascii=False))])
    head, tail = compiled.messages[1]["content"], compiled.messages[-1]["content"]
    assert "[GOAL GUIDANCE POLICY]\n完成后直接交接" in head and "完成后直接交接" not in tail
    assert "Goal 授权：当前目标 G2" in tail and "旧建议" not in tail and "[ACTION LEASE]" not in tail

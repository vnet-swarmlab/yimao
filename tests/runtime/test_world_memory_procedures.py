# 本测试文件中的 198.51.100.10:6666 为 RFC 5737 文档保留占位地址，非真实服务
import asyncio
import json
import types

from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree
from sn_agent.runtime.world_memory.service import WorldMemory, task_key


class Provider:
    def __init__(self, *drafts):
        self.drafts = list(drafts)
        self.calls = []

    async def chat_stream_with_retry(self, messages, **kwargs):
        self.calls.append(json.loads(messages[-1]["content"]))
        return types.SimpleNamespace(content=json.dumps(self.drafts.pop(0), ensure_ascii=False),
                                     finish_reason="stop", usage={})


def llm(*drafts):
    return types.SimpleNamespace(provider=Provider(*drafts), model="m", retry_mode=None, timeout_seconds=5)


GRIND = {"title": "在扬州擦鞋刷经验", "preconditions": [], "key_steps": ["buy shua zi", "caxie"]}
LEDGER = {"facts": [{"text": "角色经验 4539", "kind": "character", "status": "verified", "confirmed_step": 252},
                    {"text": "擦鞋每次加 2 经验", "kind": "world", "status": "verified", "confirmed_step": 30}]}


def finished(tree, description, start, end, status="completed"):
    goal = tree.add_goal(description, tree.root_id)
    tree.set_focus(goal)
    tree.mark_steps(start)
    if status == "completed":
        tree.complete(goal, "x")
    else:
        tree.set_status(goal, status)
    tree.set_focus(tree.root_id)
    return tree.mark_steps(end)


def test_same_kind_goals_merge_and_failures_only_add_evidence(tmp_path):
    lines = {n: f"caxie → ok · step {n}" for n in range(1, 200)}
    first = WorldMemory(tmp_path, "run-aaaaaa", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "把经验刷到 5000", 10, 110)
    model = llm(GRIND)
    proc = asyncio.run(first.distill_goal(node, LEDGER, lines, model))
    sent = model.provider.calls[0]
    assert sent["steps_used"] == 100 and sent["world_facts"] == ["擦鞋每次加 2 经验"]

    second = WorldMemory(tmp_path, "run-bbbbbb", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "经验提升到 5000 以上", 5, 85)
    assert asyncio.run(second.distill_goal(node, {}, lines, llm({**GRIND, "same_as": proc}))) == proc
    [node] = finished(tree, "继续刷经验到 5000", 90, 95, status="abandoned")
    asyncio.run(second.distill_goal(node, {}, lines, llm({**GRIND, "same_as": proc})))
    [saved] = second.store.procedures()
    assert (saved["tries"], saved["wins"], saved["median_steps"]) == (3, 2, 100)

    # A re-planned goal with nothing similar on record founds nothing and costs no model call.
    [node] = finished(tree, "学会钓鱼", 100, 120, status="superseded")
    assert asyncio.run(second.distill_goal(node, {}, lines, llm())) is None
    # An abandoned one founds a dead end, so a later run is told the attempt does not work.
    [node] = finished(tree, "在长安城内找铁匠铺领活", 120, 150, status="abandoned")
    dead = {"title": "在长安城内找铁匠铺领活：城内没有铁匠铺", "preconditions": [], "key_steps": ["map changan"]}
    dead_id = asyncio.run(second.distill_goal(node, {}, lines, llm(dead)))
    [saved] = [p for p in second.store.procedures() if p["id"] == dead_id]
    assert (saved["tries"], saved["wins"]) == (1, 0)
    assert "做不通" in second.procedures_text("在长安找铁匠铺赚钱")


def test_downstream_outcome_lowers_confidence(tmp_path):
    memory = WorldMemory(tmp_path, "run-cccccc", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    parent = tree.add_goal("成为宗师", tree.root_id)
    child = tree.add_goal("拜全冠清为师", parent)
    tree.set_focus(child)
    tree.mark_steps(1)
    tree.complete(child, "x")
    [node] = tree.mark_steps(9)
    asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": "拜全冠清", "key_steps": ["bai quan"]})))
    before = memory.store.procedures()[0]["confidence"]
    tree.set_status(parent, "abandoned")
    memory.on_goals_ended(tree.mark_steps(20), tree, {}, {}, None)
    assert memory.store.procedures()[0]["confidence"] < before


def test_procedures_for_goal_pair_preconditions_with_this_run(tmp_path):
    memory = WorldMemory(tmp_path, "run-dddddd", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "领取磨药工作", 1, 40)
    asyncio.run(memory.distill_goal(node, {}, {}, llm(
        {"title": "开封药铺找平一指领磨药", "preconditions": ["经验>=5000", "性别=女"], "key_steps": ["ask ping about job"]})))
    [item] = memory.procedures_for(["在开封药铺领取磨药工作"], LEDGER)
    checks = {c["condition"]: c["this_run"] for c in item["preconditions"]}
    assert checks["经验>=5000"].startswith("角色经验 4539")
    assert checks["性别=女"].startswith("未知")
    assert "开封药铺找平一指领磨药" in memory.procedures_text("磨药")


def test_import_rebuilds_segments_from_timestamps(tmp_path):
    from sn_agent.runtime.world_memory.importer import import_procedures

    run = tmp_path / "20261103-120000-abcdef"
    run.mkdir()
    (run / "session.json").write_text(json.dumps({"task": "198.51.100.10 6666 种花"}))
    rows = [{"step": n, "timestamp": f"2026-11-03T12:{n:02d}:00Z", "action": "caxie"} for n in range(1, 40)]
    (run / "history.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    tree = GoalEvolutionTree("root")
    goal = tree.add_goal("把经验刷到 5000", tree.root_id)
    tree.complete(goal, "x")
    data = tree.to_dict()
    data["nodes"][1].update(created_at="2026-11-03T12:05:30Z", updated_at="2026-11-03T12:30:10Z")
    for node in data["nodes"]:
        node.pop("started_step"), node.pop("ended_step")  # an old tree
    (run / "goal_state.json").write_text(json.dumps({"tree": data}))
    model = llm(GRIND)
    root = tmp_path / "mem"
    assert asyncio.run(import_procedures(root, run, model)) == "1 procedure evidence"
    assert model.provider.calls[0]["steps_used"] == 30 - 6
    assert "skipped" in asyncio.run(import_procedures(root, run, llm()))


def test_state_view_leads_with_procedures_for_the_focus_and_logs_them(tmp_path):
    memory = WorldMemory(tmp_path, "run-eeeeee", lambda: "198.51.100.10 6666")
    memory.log_path = tmp_path / "memory_retrievals.jsonl"
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "把实战经验刷到 500", 1, 46)
    asyncio.run(memory.distill_goal(node, {}, {}, llm(
        {"title": "在扬州东大街打铁铺打铁刷经验，每次约 24 点", "key_steps": ["ask tiejiang about job", "dapi"]})))
    goal = types.SimpleNamespace(path=[{"description": "做满二十件针线活"}, {"description": "实战经验提升到 500"}],
                                 instruction="")
    view = memory.knowledge_for(goal)
    assert view.startswith("参考做法") and "打铁铺打铁刷经验" in view and "dapi" in view
    logged = [json.loads(line) for line in memory.log_path.read_text().splitlines()]
    assert logged[-1]["timing"] == "state_view" and logged[-1]["procedures"] == ["在扬州东大街打铁铺打铁刷经验，每次约 24 点"]
    memory.log_goal_procedures(["实战经验提升到 500"], memory.procedures_for(["实战经验提升到 500"], {}))
    assert json.loads(memory.log_path.read_text().splitlines()[-1])["timing"] == "goal_review"


def test_session_close_distills_goals_ended_after_the_last_step(tmp_path):
    """The last sub-goal ends in Goal's review after the final step; closing still stores it."""
    from sn_agent.runtime.ledger.hook import LedgerHook

    memory = WorldMemory(tmp_path, "run-dddddd", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    goal = tree.add_goal("把经验刷到 5000", tree.root_id)
    tree.set_focus(goal)
    tree.mark_steps(10)
    tree.complete(goal, "Goal 复盘验收")  # no step follows the review
    lines = {n: f"caxie → ok · step {n}" for n in range(1, 60)}
    stack = types.SimpleNamespace(
        store=types.SimpleNamespace(state=LEDGER),
        history=types.SimpleNamespace(summaries=lambda step: lines, reports=lambda step: {}),
        scheduler=types.SimpleNamespace(_background=None, curator=llm(GRIND)),
    )
    session = types.SimpleNamespace(_world_memory=memory, _goal_runtime=types.SimpleNamespace(tree=tree),
                                    recorder=types.SimpleNamespace(max_step_number=lambda: 50))
    hook = LedgerHook(session, stack)

    asyncio.run(hook.finish())

    [saved] = memory.store.procedures()
    assert saved["title"] == GRIND["title"] and saved["median_steps"] == 40
    assert [f["text"] for f in memory.store.facts()] == ["擦鞋每次加 2 经验"]
    asyncio.run(hook.finish())  # closing twice adds nothing
    assert memory.store.procedures()[0]["tries"] == 1


def test_blocked_finding_is_a_dead_end_and_a_much_cheaper_success_takes_over_the_steps(tmp_path):
    lines = {n: f"sew → ok · step {n}" for n in range(1, 300)}
    memory = WorldMemory(tmp_path, "run-eeeeee", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    sew = {"title": "在成衣店领活缝衣", "key_steps": ["ask zeng rou about job", "sew"]}
    [node] = finished(tree, "缝满二十件衣服", 1, 81)
    proc = asyncio.run(memory.distill_goal(node, {}, lines, llm(sew)))

    # Same kind in 16 steps with a looping script: its steps replace the manual ones.
    [node] = finished(tree, "做满二十件针线活", 100, 116)
    loop = {**sew, "same_as": proc, "key_steps": ["写循环脚本连发 ask zeng rou about job 与 sew"]}
    model = llm(loop)
    reports = {116: "g3 达成：写了循环脚本，每轮 ask zeng rou about job 后 sew", 90: "g2 达成"}
    asyncio.run(memory.distill_goal(node, {}, lines, model, reports=reports))
    sent = model.provider.calls[0]
    assert sent["candidates"][0]["median_steps"] == 80
    assert sent["handoffs"] == ["step:116 g3 达成：写了循环脚本，每轮 ask zeng rou about job 后 sew"]
    [saved] = memory.store.procedures()
    assert saved["key_steps"] == loop["key_steps"] and saved["tries"] == 2
    # Not much cheaper: the steps stay.
    [node] = finished(tree, "再缝二十件", 120, 170)
    asyncio.run(memory.distill_goal(node, {}, lines, llm({**sew, "same_as": proc})))
    assert memory.store.procedures()[0]["key_steps"] == loop["key_steps"]

    # Completed, but it only found the way blocked: a dead end of its own, even when the model
    # calls it the same kind as the working procedure.
    [node] = finished(tree, "在长安城内查明筹钱途径并缝衣", 200, 240)
    blocked = {"title": "在长安城内找成衣店：城内没有成衣店", "key_steps": ["map changan"],
               "worked": False, "same_as": proc}
    dead = asyncio.run(memory.distill_goal(node, {}, lines, llm(blocked)))
    assert dead != proc
    saved = {p["id"]: p for p in memory.store.procedures()}
    assert (saved[dead]["tries"], saved[dead]["wins"]) == (1, 0)
    assert (saved[proc]["tries"], saved[proc]["wins"]) == (3, 3)


def test_goals_ending_together_and_near_identical_new_titles_merge(tmp_path):
    lines = {n: f"buy → ok · step {n}" for n in range(1, 100)}
    memory = WorldMemory(tmp_path, "run-ffffff", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    # learn3 钓鱼 run 1: both distills ran at once and each called itself new.
    first = {"title": "在长安华瑞街杂货铺向刘老实购买钓竿与鱼饵，用于钓鱼，买后背包回执确认两样均在身",
             "key_steps": ["list", "buy diao gan", "buy yu er"]}
    again = {"title": "在长安华瑞街北侧杂货铺向刘老实购买钓竿与鱼饵，用于钓鱼，买后背包确认两样在身",
             "key_steps": ["buy diao gan", "buy yu er"]}
    other = {"title": "在长安华瑞街北侧杂货铺向刘老实 list 核实钓竿每根20两白银、鱼饵每块7文铜板",
             "key_steps": ["list"]}
    [a] = finished(tree, "在长安杂货铺买齐钓竿和鱼饵", 1, 20)
    [b] = finished(tree, "买钓竿鱼饵并确认在身上", 20, 30)

    async def both():
        return await asyncio.gather(memory.distill_goal(a, {}, lines, llm(first)),
                                    memory.distill_goal(b, {}, lines, llm(again)))

    one, two = asyncio.run(both())
    assert one == two and memory.store.procedures()[0]["tries"] == 2
    [c] = finished(tree, "核实钓竿鱼饵价格", 30, 40)
    assert asyncio.run(memory.distill_goal(c, {}, lines, llm(other))) != one


def test_room_descriptions_and_walked_routes_stay_in_the_map_not_in_facts(tmp_path):
    from sn_agent.runtime.world_memory.store import WorldStore

    store = WorldStore(tmp_path, "198.51.100.10_6666")
    assert store.add_fact("r1", 3, "长安「东城门」：从大官道西行即到；明显出口 east、west", "verified") is None
    assert store.add_fact("r1", 4, "实走路线（洛阳→长安）：城西桥 westdown→大官道→长安东城门", "verified") is None
    assert store.add_fact("r1", 5, "长安杂货铺老板刘老实出售钓竿，20 两白银一根", "verified")
    assert store.add_fact("r1", 6, "已走过：扬州客店 west→北大街", "verified") is None
    assert store.add_fact("r1", 7, "据 step:19 记忆脚本（未验证）：精神不足时领活失败", "assumed") is None
    # learn5: the receipts' own wording, channel chatter and wandering NPCs.
    assert store.add_fact("r1", 8, "长安「萧家前院」：这里明显的方向有 east 和 west", "verified") is None
    assert store.add_fact("r1", 9, "开封药铺：药味浓；这里唯一的出口是 east", "verified") is None
    assert store.add_fact("r1", 10, "扬州北大街：出口 north、south；东为客店", "verified") is None
    assert store.add_fact("r1", 11, "【故事传闻】广播：赤脚大仙把铸骨丹转交南极仙翁", "verified") is None
    assert store.add_fact("r1", 12, "卫坚跋在西大街来回走动", "verified") is None
    assert store.add_fact("r1", 14, "客店 west 出口通往「北大街」。", "verified") is None
    assert store.add_fact("r1", 15, "路线（step:94-95 实测）：汉水北岸 north→南阳城", "verified") is None
    assert store.add_fact("r1", 16, "碎石路为多段同名小路，出口只有 north、south", "verified") is None
    assert store.add_fact("r1", 13, "chat 向全服发言，回显「【东拉西扯】角色名：内容」", "verified")


def test_a_restated_fact_adds_evidence_to_the_stored_one(tmp_path):
    from sn_agent.runtime.world_memory.store import WorldStore

    store = WorldStore(tmp_path, "198.51.100.10_6666")
    key = store.add_fact("r1", 3, "钓鱼收杆指令为 draw diao gan", "verified")
    assert store.add_fact("r2", 9, "浮子剧烈震荡时用 draw diao gan 收杆即可上鱼", "verified", same_as=key) == key
    [fact] = store.facts()
    assert fact["support"] == 2 and fact["text"] == "钓鱼收杆指令为 draw diao gan"
    assert store.add_fact("r3", 4, "新说法", "verified", same_as="gone") != key  # unknown key: stored as new


def test_the_script_that_did_the_work_is_kept_with_the_procedure(tmp_path):
    run_dir = tmp_path / "runs" / "run-gggggg"
    (run_dir / "workspace" / "scripts").mkdir(parents=True)
    (run_dir / "workspace" / "scripts" / "grind7.py").write_text("print('v7')")
    memory = WorldMemory(tmp_path / "mem", "run-gggggg", lambda: "198.51.100.10 6666")
    memory.log_path = run_dir / "memory_retrievals.jsonl"
    lines = {n: f"exec python3 grind7.py · step {n}" for n in range(1, 300)}
    tree = GoalEvolutionTree("root")
    grind = {"title": "在洛阳打铁铺打铁刷经验，每次约 25 点", "key_steps": ["写循环脚本连发 ask tiejiang about job"],
             "script": "grind7.py"}
    [node] = finished(tree, "刷经验到 5000", 1, 200)
    proc = asyncio.run(memory.distill_goal(node, {}, lines, llm(grind)))
    assert memory.script_for(proc).read_text() == "print('v7')"
    assert str(memory.script_for(proc)) in memory.procedures_text("刷经验到 5000")

    # A slower run does not replace it; a faster one does.
    (run_dir / "workspace" / "scripts" / "grind9.py").write_text("print('v9')")
    [node] = finished(tree, "再刷经验到 5000", 200, 450)
    asyncio.run(memory.distill_goal(node, {}, lines, llm({**grind, "same_as": proc, "script": "grind9.py"})))
    assert memory.script_for(proc).name == "grind7.py"
    [node] = finished(tree, "又刷经验到 5000", 400, 450)
    asyncio.run(memory.distill_goal(node, {}, lines, llm({**grind, "same_as": proc, "script": "grind9.py"})))
    assert memory.script_for(proc).read_text() == "print('v9')"


def test_distill_gets_a_third_try_after_two_empty_answers():
    # learn6 磨药: reasoning used up the budget, then the blank-length retry came back empty too.
    from sn_agent.runtime.world_memory.procedures import distill

    class Flaky:
        replies = [("", "length"), ("", "stop"), (json.dumps(GRIND, ensure_ascii=False), "stop")]

        async def chat_stream_with_retry(self, messages, **kwargs):
            content, reason = self.replies.pop(0)
            return types.SimpleNamespace(content=content, finish_reason=reason, usage={})

    model = types.SimpleNamespace(provider=Flaky(), model="m", retry_mode=None, timeout_seconds=5)
    assert asyncio.run(distill(model, {"goal": "把经验刷到 5000"})).title == GRIND["title"]


def test_steps_count_only_while_the_goal_is_the_focus_and_a_later_success_renames_it(tmp_path):
    # learn7 种花: 下种 waited on the grind and was closed at the run's end, a 751-step span.
    lines = {n: f"zhonghua → ok · step {n}" for n in range(1, 300)}
    memory = WorldMemory(tmp_path, "run-gggggg", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    sow = tree.add_goal("在苗园下种", tree.root_id)
    tree.set_focus(sow)
    tree.mark_steps(10)
    grind = tree.add_goal("经验刷到 5000", sow)
    tree.set_focus(grind)
    tree.mark_steps(14)
    tree.complete(grind, "x")
    tree.set_focus(tree.root_id)
    [ground] = tree.mark_steps(90)
    tree.complete(sow, "x")
    [node] = tree.mark_steps(200)
    assert (ground.focus_steps, node.focus_steps, node.ended_step - node.started_step) == (76, 4, 190)
    model = llm({"title": "在苗园下种，达到 500 用了约 4 步", "key_steps": ["zhonghua"]})
    proc = asyncio.run(memory.distill_goal(node, {}, lines, model))
    assert model.provider.calls[0]["steps_used"] == 4
    assert memory.store.procedures()[0]["median_steps"] == 4

    [again] = finished(tree, "苗园下种", 210, 216)
    newer = {"title": "在苗园下种，用了约 6 步", "key_steps": ["zhonghua"], "same_as": proc}
    asyncio.run(memory.distill_goal(again, {}, lines, llm(newer)))
    [saved] = memory.store.procedures()
    assert saved["title"] == newer["title"] and saved["tries"] == 2
    [lost] = finished(tree, "再下种", 220, 230, status="abandoned")
    asyncio.run(memory.distill_goal(lost, {}, lines, llm({**newer, "title": "下种失败"})))
    assert memory.store.procedures()[0]["title"] == newer["title"]  # a failure does not rename


def test_a_phase_goal_never_focused_is_left_to_its_children(tmp_path):
    """learn8: the whole-run g1 merged into 建号 (711 步) and 做活 (141–588 步)."""
    memory = WorldMemory(tmp_path, "run-ffffff", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    phase = tree.add_goal("创建账号并刷经验到 5000", tree.root_id)
    child = tree.add_goal("把经验刷到 5000", phase)
    tree.set_focus(child)
    tree.mark_steps(10)
    tree.complete(child, "x")
    tree.complete(phase, "x")
    model = llm(GRIND)

    async def run():
        memory.on_goals_ended(tree.mark_steps(50), tree, LEDGER, {}, model)
        await asyncio.gather(*memory._jobs)

    asyncio.run(run())
    assert [c["goal"] for c in model.provider.calls] == ["把经验刷到 5000"]


def _run(memory, task, *, success=True, steps=100, score=None):
    memory.score = score
    memory.record_run(task, success=success, steps=steps, started_at="2026-11-10T00:00:00Z")


def test_runs_of_a_task_summarise_the_best_one_and_its_goal_order(tmp_path):
    task = "mud游戏服务 198.51.100.10 6666 创建一个新的账号，找到厨娘学会基本厨艺。"
    memory = WorldMemory(tmp_path, "20261110-000001-aaaaaa", lambda: task)
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "建号", 1, 20)
    asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": "建号并登录", "key_steps": ["new"]})))
    [node] = finished(tree, "学厨艺", 20, 60)
    asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": "成都酒楼后厨找厨娘学艺", "key_steps": ["learn"]})))
    _run(memory, task, steps=62)
    assert memory.store.runs_for("other") == []

    later = WorldMemory(tmp_path, "20261110-000002-bbbbbb", lambda: task)
    text = later.procedures_text(task.replace("6666", "7777"))  # numbers are not the task
    assert "以前跑过 1 次" in text and "建号并登录（19 步） → 成都酒楼后厨找厨娘学艺（40 步）" in text
    # 好好 2026-11-16: memory states what it holds; no "按最好那次做", no exploration quota.
    for directive in ("按最好那次", "探索", "准备挪到出发前", "尝试：", "优先", "照做"):
        assert directive not in text


def test_the_costliest_segment_is_shown_with_what_memory_says_about_other_ways(tmp_path):
    # learn12 厨娘: walked to 成都 (69 of 234 steps) with horses on record; memory states it, Goal decides.
    task = "mud游戏服务 198.51.100.10 6666 创建一个新的账号，找到成都厨娘学会基本厨艺。"
    memory = WorldMemory(tmp_path, "20261110-000001-aaaaaa", lambda: task)
    memory.bind(task)
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "建号", 1, 20)
    asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": "建号并登录", "key_steps": ["new"]})))
    [node] = finished(tree, "抵达成都蓉城酒楼后厨", 20, 120)
    asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": "从扬州沿官道步行去成都", "key_steps": ["west"],
                                                         "leads": ["扬州马厩有马，骑马可直达成都酒楼一带"]})))
    _run(memory, task, steps=120)

    text = WorldMemory(tmp_path, "20261110-000002-bbbbbb", lambda: task).runs_text(task)
    assert "「从扬州沿官道步行去成都」这一类子目标是本任务最花步数的一段（第 1 次 100 步）" in text
    assert "扬州马厩有马" in text
    assert "尝试：" not in text and "不超过" not in text


def test_exploration_only_after_runs_stop_beating_the_best(tmp_path):
    task = "玩文字冒险游戏 ztuu，这是第 1 局（共 50 局）\n当前画面 ..."
    memory = WorldMemory(tmp_path, "r", lambda: task)
    memory.store.add_leads("r", ["北边小屋有扇锁着的门没打开", "背包里的旧地图还没读过"])
    memory.store.add_leads("r", ["北边小屋那扇锁着的门没打开"])  # a restatement
    assert len(memory.store.open_leads()) == 2
    for n, score in enumerate([10, 40, 30, 35, 38], 1):  # 40 at run 2, then 3 runs no better
        memory.run_id = f"2026111000000{n}"
        _run(memory, task.replace("1 局", f"{n} 局"), steps=200, score=score)
    memory.run_id = "20261110000009"
    text = memory.runs_text(task)
    assert "得分 40（200 步）" in text and "最近 3 次都没超过" in text and "探索" not in text
    assert "旧地图" in text and memory.store.open_leads() == []  # shown once, not again
    _run(memory, task, steps=200, score=41)
    assert "最近 3 次都没超过" not in memory.runs_text(task)


def test_an_open_task_reports_cost_only_and_the_score_comes_from_receipts(tmp_path):
    task = "mud游戏服务 198.51.100.10 6666 创建一个新的账号, 成为游戏宗师"
    memory = WorldMemory(tmp_path, "r1", lambda: task)
    _run(memory, task, success=False, steps=3000)
    assert "未完成 3000 步" in memory.runs_text(task) and "最好" not in memory.runs_text(task)
    step = types.SimpleNamespace(action="x", step=1,
                                 environment_response='{"state": {}, "objective_score": 35}\n\n{"objective_score": 40}')
    memory.observe(step)
    assert memory.score == 40.0


def test_the_latest_run_is_told_where_it_lost_steps_and_keeps_its_first_task(tmp_path):
    # learn10 钓鱼: runs 3-5 walked back for more bait; pentari: a "继续" nudge became the task.
    task = "mud游戏服务 198.51.100.10 6666 创建一个新的账号，钓上一条鱼。"
    for run_id, goals, steps in [("20261110-000001-aaaaaa", [("买钓竿", 1, 20), ("钓鱼", 20, 40)], 40),
                                 ("20261110-000002-bbbbbb", [("买钓竿", 1, 20), ("回杂货铺再买鱼饵", 20, 70),
                                                             ("钓鱼", 70, 130)], 130)]:
        memory = WorldMemory(tmp_path, run_id, lambda: task)
        memory.bind(task)
        tree = GoalEvolutionTree("root")
        for title, start, end in goals:
            [node] = finished(tree, title, start, end)
            asyncio.run(memory.distill_goal(node, {}, {}, llm({"title": title, "key_steps": ["x"]})))
        memory.bind("本局还没结束：已用 30 步，继续。")
        _run(memory, "本局还没结束：已用 30 步，继续。", steps=steps)
    text = WorldMemory(tmp_path, "20261110-000003-cccccc", lambda: task).runs_text(task)
    assert "以前跑过 2 次" in text
    assert "回杂货铺再买鱼饵：多 50 步（最好那次没有这一步）；钓鱼：多 40 步" in text


def test_distillation_reads_the_scripts_the_segment_ran(tmp_path):
    # learn10 磨药: shown only "cd …/yimao-exp-learn10-moyao && python3 grind.py", the distiller
    # wrote the directory down as the way to grind.
    run_dir = tmp_path / "run"
    (run_dir / "workspace" / "scripts").mkdir(parents=True)
    (run_dir / "workspace" / "scripts" / "grind.py").write_text("send('ask ping about job')\nsend('peiyao')\n")
    memory = WorldMemory(tmp_path / "mem", "r1", lambda: "198.51.100.10 6666")
    memory.log_path = run_dir / "memory_retrievals.jsonl"
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "刷经验到 5000", 1, 10)
    model = llm(GRIND)
    lines = {5: "exec cd /x/yimao-exp-learn10-moyao && python3 grind.py 3 5000 → ok", 6: "exec python3 missing.py"}
    asyncio.run(memory.distill_goal(node, {}, lines, model))
    assert model.provider.calls[0]["scripts"] == {"grind.py": "send('ask ping about job')\nsend('peiyao')\n"}


def test_code_run_in_the_python_tool_is_read_and_kept_like_a_script(tmp_path):
    # The persistent python tool leaves no file: its code is only in the run's history.
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    code = "for _ in range(400):\n    send('ask ping about job')\n" + "#" * 5000
    rows = [{"step": 5, "action": json.dumps([{"tool": "python", "arguments": {"code": code}}])},
            {"step": 30, "action": json.dumps([{"tool": "python", "arguments": {"code": "print('later goal')"}}])},
            {"step": 6, "action": "look"}]
    (run_dir / "history.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    memory = WorldMemory(tmp_path / "mem", "r1", lambda: "198.51.100.10 6666")
    memory.log_path = run_dir / "memory_retrievals.jsonl"
    tree = GoalEvolutionTree("root")
    [node] = finished(tree, "刷经验到 5000", 1, 10)
    model = llm({**GRIND, "script": "python_step5.py"})
    proc = asyncio.run(memory.distill_goal(node, {}, {5: "python for _ in range(400): …"}, model))
    assert model.provider.calls[0]["scripts"] == {"python_step5.py": code[:4000]}
    assert memory.script_for(proc).read_text() == code


def test_a_stalled_scored_task_is_shown_what_did_nothing_and_where(tmp_path):
    # Z3 pentari: fwoosh did nothing upstairs, was remembered as useless and never cast at the chest.
    task = "玩文字冒险游戏 pentari，这是第 1 局（共 50 局）"
    memory = WorldMemory(tmp_path, "r", lambda: task)
    memory.integrate({"facts": [{"id": "F1", "scope": "global", "status": "verified", "source": "curator",
                                 "kind": "world", "confirmed_step": 3,
                                 "text": "无效：在 upper level、木箱拿在手上时念 fwoosh，只觉微热、不加分"}]}, 3)
    for n in range(1, 6):
        memory.run_id = f"pentari-ep-00{n}"
        _run(memory, task.replace("1 局", f"{n} 局"), steps=120, score=30)
    text = memory.runs_text(task)
    assert "最近 3 次都没超过" in text and "在当时情形下无效的动作" in text and "木箱拿在手上时念 fwoosh" in text
    mud = "mud游戏服务 198.51.100.10 6666 创建一个新的账号，钓上一条鱼。"
    for n in range(1, 6):
        memory.run_id = f"20261114-00000{n}-bbbbbb"
        _run(memory, mud, steps=100 + n)
    assert "无效的动作" not in memory.runs_text(mud)  # tasks without a score are not sent to retry


def test_goal_review_asks_for_the_current_goal_first():
    """learn14 厨娘 / 承硕 long run: in tree order the root and early goals took all 6 slots."""
    from sn_agent.runtime.goal.model_context import _procedure_goals
    from sn_agent.runtime.goal_evolution_tree import GoalEvolutionTree

    tree = GoalEvolutionTree("创建一个新的账号，成为宗师")
    early = tree.add_goal("创建新账号并出生", tree.root_id)
    phase = tree.add_goal("拜师学艺", tree.root_id)
    current = tree.add_goal("基本拳脚练到 40 级", phase)
    tree.focused_goal_id = current

    order = _procedure_goals(tree, current)
    assert order[:3] == ["基本拳脚练到 40 级", "拜师学艺", "创建新账号并出生"]
    assert order[-1] == "创建一个新的账号，成为宗师"


def test_a_goal_blocked_again_on_a_like_prerequisite_marks_the_first_one_unreleased(tmp_path):
    # 承硕's long run: 内力上限 raised (success), 叫花棒法 still said 内力修为太弱; no feedback until much later.
    memory = WorldMemory(tmp_path, "20261116-000001-aaaaaa", lambda: "198.51.100.10 6666")
    tree = GoalEvolutionTree("root")
    target = tree.add_goal("学会叫花棒法", tree.root_id)
    first = tree.add_auxiliary_goal("把内力上限提高到 100", target)
    tree.mark_steps(10)
    tree.complete(first, "x")
    tree.mark_steps(40)
    asyncio.run(memory.distill_goal(tree.get(first), {}, {}, llm({"title": "打坐提高内力上限", "key_steps": ["dazuo"]})))
    money = tree.add_auxiliary_goal("攒够二十两学费", target)
    memory.on_goals_ended([], tree, {}, {}, None)
    downstream = lambda: memory.store.db.execute(  # noqa: E731
        "SELECT downstream FROM proc_evidence WHERE goal_id = ?", (first,)).fetchone()[0]
    assert downstream() is None  # a different prerequisite says nothing about the first one
    tree.add_auxiliary_goal("把内力上限再提高到 200", target)
    memory.on_goals_ended([], tree, {}, {}, None)
    assert downstream() == 0
    tree.complete(money, "x")
    tree.complete(target, "x")
    memory.on_goals_ended([tree.get(target)], tree, {}, {}, None)
    assert downstream() == 0  # the parent's end does not overwrite it


def test_no_effect_facts_take_at_most_two_view_slots(tmp_path):
    # learn14 厨娘: 28% of the state view's facts were "无效：" ones; zongshi run: 26%.
    task = "mud游戏服务 198.51.100.10 6666 在扬州打铁铺打铁"
    memory = WorldMemory(tmp_path, "r", lambda: task)
    facts = [{"id": f"F{i}", "scope": "global", "status": "verified", "source": "curator", "kind": "world",
              "confirmed_step": i, "text": f"无效：在扬州打铁铺{what}，{why}"} for i, (what, why) in enumerate([
                  ("空手敲铁砧", "只回你要做什么"), ("对铁匠 bow", "铁匠不理你"), ("拉风箱 la", "指令错误"),
                  ("买铁锤 buy chui", "这里不卖"), ("夜里 ask job", "铁匠说明天再来"), ("拿着钓竿 work", "你手上没空")], 1)]
    facts += [{"id": "F20", "scope": "global", "status": "verified", "source": "curator", "kind": "world",
               "confirmed_step": 20, "text": "扬州打铁铺向铁匠 ask tie jiang about job 领活，每件约 25 点经验"}]
    memory.integrate({"facts": facts}, 20)
    text = memory.knowledge("扬州打铁铺 打铁", max_facts=6)
    assert text.count("无效：") == 2 and "ask tie jiang about job" in text

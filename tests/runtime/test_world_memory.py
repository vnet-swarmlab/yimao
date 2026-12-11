# 本测试文件中的 198.51.100.10:6666 为 RFC 5737 文档保留占位地址，非真实服务
import asyncio
import json
from types import SimpleNamespace

from sn_agent.runtime.ledger.render import GoalView, ViewLimits, render_state_view
from sn_agent.runtime.ledger.store import fact_kind
from sn_agent.runtime.world_memory.envs.mud import Extractor
from sn_agent.runtime.world_memory.importer import import_run
from sn_agent.runtime.world_memory.service import WorldMemory, WorldQueryTool
from sn_agent.runtime.world_memory.store import WorldStore, confidence, scope_for


def room(title, desc, exits, npcs=()):
    exit_text = "、".join(exits[:-1]) + " 和 " + exits[-1] if len(exits) > 1 else exits[0]
    lines = [title, f"    {desc}", f"    这里明显的方向有 {exit_text}。", *(f"  {n}" for n in npcs), "> "]
    return "\r\n".join(lines) + "\r\n"


def send(chars, pid="p1"):
    return json.dumps([{"tool": "write_stdin", "arguments": {"chars": chars, "process_id": pid}}])


def receipt(text, pid="p1"):
    return str({"process_id": pid, "status": "running", "output": text})


INN = room("客店", "这是一家价钱低廉的客栈。", ["south", "west"], ["店小二(xiao er)"])
STREET = room("北大街", "你走在一条繁忙的街道上。", ["east", "north", "south"])
SHOP = room("杂货铺", "这是一家小小的杂货铺。", ["north", "up"], ["杂货铺老板 杨永福(yang yongfu)"])
TAILOR = room("成衣店", "这里是扬州名媛贵妇常到之处。", ["down"], ["曾柔(zeng rou)"])
ROAD = room("关洛道", "这是一条宽阔笔直的官道。", ["east", "west"])
GATE = room("函谷关", "这里就是古函谷关。", ["east", "west"])


def test_extractor_pairs_moves_across_steps_and_checks_exits():
    ex = Extractor()
    assert [o[0] for o in ex.feed(send("look\n"), receipt(INN), 1)] == ["room"]
    out = ex.feed(send("s west\n"), receipt(""), 2)  # reply comes on the next (empty) read
    assert out == []
    out = ex.feed(send(""), receipt("张三断线了。\r\n> " + STREET), 3)  # broadcasts are not replies
    assert out[1][0] == "edge" and out[1][2] == "west"
    out = ex.feed(send("s north\ns south\n"), receipt("这个方向没有出路。\r\n> " + SHOP), 4)
    assert ("edge", out[0][1]["id"]) and out[-1][2] == "south"  # north failed, south reached the shop
    out = ex.feed(send("s up\n"), receipt(TAILOR), 5)
    assert out[-1][0] == "edge" and out[-1][2] == "up"
    out = ex.feed(send("s east\n"), receipt(INN), 6)  # east is not an exit of the tailor: no edge
    assert [o[0] for o in out] == ["room"]
    assert ex.last_room["title"] == "客店"


def test_extractor_drops_commands_that_never_got_a_room():
    ex = Extractor()
    ex.feed(send("look\n"), receipt(INN), 1)
    ex.feed(send("s west\ns west\n"), receipt(STREET), 2)  # one room back: the second west got none
    ex.feed(send("s north\n"), receipt(""), 3)  # replies had arrived, so the leftover west is dropped
    assert list(ex.queues["p1"]) == ["north"]
    ex.feed(send(""), receipt(""), 4)  # still waiting: a delayed reply keeps its command
    assert list(ex.queues["p1"]) == ["north"]


def test_store_votes_routes_and_handles_corridors(tmp_path):
    store = WorldStore(tmp_path, "s")
    ex = Extractor()
    steps = [("look\n", INN), ("s west\n", STREET), ("s south\n", SHOP), ("s up\n", TAILOR)]
    for n, (chars, text) in enumerate(steps, 1):
        store.record("r1", n, ex.feed(send(chars), receipt(text), n))
    road = [("look\n", ROAD), ("s west\n", ROAD), ("s west\n", ROAD), ("s west\n", GATE)]
    ex2 = Extractor()
    for n, (chars, text) in enumerate(road, 1):
        store.record("r2", n, ex2.feed(send(chars), receipt(text), n))
    inn, tailor = store.find_rooms("客店")[0], store.find_rooms("曾柔")[0]
    path = store.route(inn, [tailor])
    assert [d for d, _ in path] == ["west", "south", "up"]
    assert "up→成衣店" in store.describe_route(path)
    back = store.route(tailor, [inn])  # reverse moves vote when the other room lists that exit
    assert [d for d, _ in back] == ["down", "north", "east"]
    road_id, gate = store.find_rooms("关洛道")[0], store.find_rooms("函谷关")[0]
    assert store.route(road_id, [gate]) == [("west", gate)]  # self-loops ignored, the way out kept
    assert "杂货铺" in store.known_names() and "杨永福" in store.known_names()


def test_confidence_and_scope():
    assert confidence("verified", 1, 0) == 0.8 and confidence("verified", 2, 0) == 0.96
    assert confidence("verified", 1, 1) == 0.4 and confidence("assumed", 0, 2) == 0.0
    assert scope_for("mud游戏服务 198.51.100.10  6666 创建") == "198.51.100.10_6666"
    assert scope_for("连 198.51.100.10:6666") == "198.51.100.10_6666" and scope_for("") == "default"
    # stage 2 M: explicit host:port, the environment's own name, else the task (episode numbers aside)
    assert scope_for("连 mud.example.com 4000 建号") == "mud.example.com_4000"
    assert scope_for("玩文字冒险游戏 deephome\nVisit http://www.angelfire.com/nj2/Yesuslave").startswith("task-")
    assert scope_for("打开 https://Shop.example.cn/cart 下单").startswith("task-")
    assert scope_for("玩 pentari", declared="zmachine/pentari 1a2b") == "zmachine_pentari_1a2b"
    first, other = scope_for("玩文字冒险游戏 pentari，第 1 局"), scope_for("玩文字冒险游戏 pentari，第 37 局")
    assert first == other and first.startswith("task-") and scope_for("整理实验报告") not in {first, "default"}
    assert scope_for("读取 grind.py 的输出") .startswith("task-")  # a file name is not a host


def _ledger(*facts):
    # The curator labels every fact (stage 2 K: an unlabelled one is not world knowledge).
    return {"facts": [{"id": f"F{i}", "scope": "global", "status": "verified", "source": "curator",
                       "confirmed_step": 3, "kind": "world", **fact} for i, fact in enumerate(facts, 1)]}


def test_integrate_keeps_only_curated_world_facts(tmp_path):
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    state = _ledger({"text": "裁缝活要求经验 500"},
                    {"text": "角色的师父是全冠清", "kind": None},  # unlabelled: not guessed, kept out
                    {"text": "身上有一两白银", "kind": "character"},
                    {"text": "记忆说打铁赚钱", "source": "memory"},
                    {"text": "g3 已领活", "scope": "g3", "kind": "progress"},
                    {"text": "醉仙楼伙计知道开封怎么走", "status": "assumed", "kind": "world"},
                    {"text": "打铁铺在城南", "status": "invalid", "invalid_reason": "回执推翻"})
    assert fact_kind(state["facts"][1]) == "progress"
    assert memory.integrate(state, 10) == 2
    memory.integrate(state, 20)  # idempotent within a run
    facts = {f["text"]: f for f in memory.store.facts()}
    assert set(facts) == {"裁缝活要求经验 500", "醉仙楼伙计知道开封怎么走", "打铁铺在城南"}
    assert facts["裁缝活要求经验 500"]["support"] == 1 and facts["打铁铺在城南"]["confidence"] == 0.0
    WorldMemory(tmp_path, "r2", lambda: "198.51.100.10 6666").integrate(state, 5)
    assert {f["text"]: f for f in memory.store.facts()}["裁缝活要求经验 500"]["confidence"] == 0.96


def test_knowledge_routes_named_places_and_separates_guesses(tmp_path):
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    for n, (chars, text) in enumerate([("look\n", INN), ("s west\n", STREET), ("s south\n", SHOP),
                                       ("s up\n", TAILOR), ("s down\n", SHOP), ("s north\n", STREET),
                                       ("s east\n", INN)], 1):
        memory.observe(SimpleNamespace(step=n, action=send(chars), environment_response=receipt(text)))
    memory.integrate(_ledger({"text": "裁缝活在成衣店曾柔处领取，要求经验 500"},
                             {"text": "成衣店可能还有后门", "status": "assumed", "kind": "world"}), 7)
    text = memory.knowledge("扬州的成衣店只收女工")
    assert "从客店到成衣店（3 步）：west→北大街 south→杂货铺 up→成衣店" in text
    assert text.index("事实：") < text.index("裁缝活") < text.index("待验证") < text.index("后门")
    # The query names no unique place: route to the NPC its best fact names.
    assert "到曾柔" in memory.knowledge("去领裁缝活")
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "抵达成衣店", "status": "open"}])
    assert memory.knowledge_for(goal) is memory.knowledge_for(goal)  # cached until room or focus changes
    assert asyncio.run(WorldQueryTool(memory).execute(q="火星")) == "没有相关记忆。"


def test_routes_list_shared_titles_and_reach_a_named_city(tmp_path):
    # learn7 种花: "洛阳打铁铺" (a title in three cities) and "从扬州到洛阳" got no route.
    smith = room("打铁铺", "炉火正旺。", ["north"])
    square = room("洛阳中心广场", "这里是洛阳城的中心。", ["south", "west"])
    smith2 = room("打铁铺", "洛阳城里的铁匠铺。", ["east"])
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    walk = [("look\n", INN), ("s west\n", STREET), ("s south\n", smith), ("s north\n", STREET),
            ("s north\n", square), ("s west\n", smith2), ("s east\n", square), ("s south\n", STREET),
            ("s east\n", INN)]
    for n, (chars, text) in enumerate(walk, 1):
        memory.observe(SimpleNamespace(step=n, action=send(chars), environment_response=receipt(text)))
    text = memory.knowledge("去洛阳的打铁铺")
    assert "从客店到打铁铺（2 步）" in text and "从客店到打铁铺（3 步）：west→北大街 north→洛阳中心广场 west→打铁铺" in text
    assert "从客店到洛阳中心广场（2 步）" in memory.knowledge("从扬州到洛阳怎么走")


def test_routes_skip_names_inside_longer_ones_and_start_from_the_named_origin(tmp_path):
    # learn8 宗师: 松林 (inside 松林小路) took the lines; "从解剑岩到三清殿" asked in 扬州 got nothing.
    rock = room("解剑岩", "石壁陡峭。", ["west"])
    path = room("松林小路", "松树成林。", ["east", "north", "west"])
    wood = room("松林", "林木幽深。", ["south"])
    hall = room("三清殿", "供着三清像。", ["east"])
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    walk = [("look\n", INN), ("s west\n", STREET), ("s ride\n", rock), ("s west\n", path),
            ("s north\n", wood), ("s south\n", path), ("s west\n", hall), ("s ride\n", INN)]
    for n, (chars, text) in enumerate(walk, 1):
        memory.observe(SimpleNamespace(step=n, action=send(chars), environment_response=receipt(text)))
    assert "从解剑岩到三清殿（2 步）：west→松林小路 west→三清殿" in memory.knowledge("从解剑岩到三清殿怎么走")
    text = memory.knowledge("从松林小路到三清殿怎么走")
    assert "从松林小路到三清殿（1 步）" in text and "到松林（" not in text


def test_a_brief_room_is_the_full_room_it_repeats(tmp_path):
    hall = room("三清殿", "供着三清像。", ["east"])
    brief = "三清殿\r\n    这里明显的方向有 east。\r\n> "
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    memory.observe(SimpleNamespace(step=1, action=send("look\n"), environment_response=receipt(hall)))
    later = WorldMemory(tmp_path, "r2", lambda: "198.51.100.10 6666")  # seeded from the store
    later.observe(SimpleNamespace(step=1, action=send("look\n"), environment_response=receipt(brief)))
    assert later.extractor.last_room["id"] == memory.extractor.last_room["id"]
    assert later.store.room(later.extractor.last_room["id"])["desc"] == "供着三清像。"
    unknown = "后院\r\n    这里明显的方向有 north。\r\n> "
    later.observe(SimpleNamespace(step=2, action=send("s south\n"), environment_response=receipt(unknown)))
    assert later.extractor.last_room is None and later.store.find_rooms("后院") == []


def test_world_section_in_state_view_yields_first(tmp_path):
    state = {"facts": [], "questions": [], "failures": [], "interpretations": [], "readings": {}}
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "抵达成衣店", "status": "open"}])
    view = render_state_view(state, goal, step=1, limits=ViewLimits(), max_tokens=5000, world="- 路线 A")
    assert "历史世界知识（跨运行记忆，参考）：\n- 路线 A" in view
    tight = render_state_view(state, goal, step=1, limits=ViewLimits(), max_tokens=40, world="- 路线 A" * 50)
    assert "历史世界知识" not in tight and "目标路径" in tight


def test_importer_replays_runs_once(tmp_path):
    run = tmp_path / "runs" / "20261103-000000-aaaaaa"
    run.mkdir(parents=True)
    (run / "session.json").write_text(json.dumps({"task": "mud 198.51.100.10 6666 去成衣店"}))
    rows = [{"step": n, "action": send(c), "environment_response": receipt(t)}
            for n, (c, t) in enumerate([("look\n", INN), ("s west\n", STREET)], 1)]
    (run / "history.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (run / "ledger.json").write_text(json.dumps(_ledger({"text": "北大街往南是中央广场"}), ensure_ascii=False))
    root = tmp_path / "wm"
    assert import_run(root, run).startswith("2 steps, 1 world facts")
    assert import_run(root, run) == "skipped (already imported)"
    store = WorldStore(root, "198.51.100.10_6666")
    assert store.route(store.find_rooms("客店")[0], store.find_rooms("北大街")) is not None
    assert (root / "198.51.100.10_6666.changes.jsonl").read_text().count('"op": "fact"') == 1


def test_ledger_hook_feeds_world_memory(tmp_path):
    from sn_agent.runtime.ledger.hook import LedgerHook

    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    stack = SimpleNamespace(updater=SimpleNamespace(on_step=lambda step: None),
                            scheduler=SimpleNamespace(observe=lambda step: None),
                            store=SimpleNamespace(state=_ledger({"text": "客店往西是北大街"})))
    hook = LedgerHook(SimpleNamespace(_world_memory=memory, _goal_runtime=None), stack)
    hook.on_step(SimpleNamespace(step=1, action=send("look\n"), environment_response=receipt(INN)))
    assert memory.store.find_rooms("客店") and memory.store.facts()[0]["text"] == "客店往西是北大街"


def test_session_uses_world_memory_instead_of_task_memory(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from sn_agent.config.schema import Config
    from sn_agent.runtime.agent import AgentSession
    from sn_agent.runtime.providers import factory
    from sn_agent.runtime.providers.base import LLMResponse

    monkeypatch.chdir(tmp_path)  # the store lives under the launch directory
    provider = MagicMock()
    provider.chat_with_retry = provider.chat_stream_with_retry = AsyncMock(return_value=LLMResponse(content="完成"))
    provider.aclose = AsyncMock()
    monkeypatch.setattr(factory, "make_provider", lambda config: provider)
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    config.agents.defaults.data_dir = str(tmp_path / "data")

    async def scenario():
        session = await AgentSession.create(config=config, session_id="wm", execution_mode="action_only")
        try:
            assert isinstance(session.registry.get("mem_query"), WorldQueryTool)
            assert session.registry.get("mem_curate") is None
            assert session._world_memory is not None
        finally:
            await session.close()

    asyncio.run(scenario())


def test_scope_is_not_pinned_before_the_task_names_the_server(tmp_path):
    WorldStore(tmp_path, "198.51.100.10_6666").add_fact("old", 1, "打铁铺在东大街南侧", "verified")
    anchors: list[str] = []
    memory = WorldMemory(tmp_path, "r1", lambda: " ".join(anchors))
    WorldStore(tmp_path, "10.0.0.1_23")  # a second server: no unique fallback
    assert memory.store.scope == "default" and memory._store is None  # not cached
    memory.bind("mud游戏服务 198.51.100.10 6666 去打铁铺")  # Goal planning, before any anchor
    assert memory.store.scope == "198.51.100.10_6666"
    assert "打铁铺" in memory.knowledge("打铁铺在哪")
    # A task without a server never borrows the directory's only server store (the main
    # checkout held just the MUD store, so any non-game run there wrote into it).
    lone = WorldMemory(tmp_path / "one", "r2", lambda: "整理这周的实验报告")
    WorldStore(tmp_path / "one", "198.51.100.10_6666")
    lone.bind("整理这周的实验报告")
    assert lone.store.scope.startswith("task-")  # its own store, not a shared default (stage 2 M)
    lone.store.add_fact("r2", 1, "报告放在 report 目录", "verified")
    assert not WorldStore(tmp_path / "one", "198.51.100.10_6666").facts()


def test_same_fact_wordings_merge_but_different_numbers_do_not(tmp_path):
    store = WorldStore(tmp_path, "s")
    store.add_fact("r1", 1, "系统公告提示：发现 BUG 可到武庙地下「英雄圣殿」(help herohall) 的 BUG 留言室中反馈。", "verified")
    store.add_fact("r2", 9, "系统公告提示：发现 BUG 请到武庙地下「英雄圣殿」(help herohall) 的 BUG 留言室反馈。", "verified")
    store.add_fact("r3", 4, "step:40 系统公告提示：发现 BUG 请到武庙地下「英雄圣殿」(help herohall) 的 BUG 留言室反馈。", "assumed")
    store.add_fact("r1", 2, "扬州打铁铺打铁一次约得 25 点经验，有冷却时间。", "verified")
    store.add_fact("r2", 3, "扬州打铁铺打铁一次约得 30 点经验，有冷却时间。", "verified")
    assert sorted(f["support"] for f in store.facts()) == [1, 1, 3]  # 25 and 30 stay apart


def test_merge_facts_folds_existing_duplicates(tmp_path):
    store = WorldStore(tmp_path, "s")
    store.db.executemany("INSERT INTO facts VALUES (?, ?)", [("a", "五岳剑派由华山、恒山、嵩山、衡山、泰山五派组成，势力庞大。"),
                                                           ("b", "【五岳剑派】由华山派、恒山派、嵩山派、衡山派、泰山派组成，势力庞大。")])
    store.db.executemany("INSERT INTO fact_evidence VALUES (?, ?, 1, 1, 'verified')", [("a", "r1"), ("b", "r2")])
    assert store.merge_facts() == 1
    [fact] = store.facts()
    assert fact["support"] == 2
    store.add_fact("r3", 5, "【五岳剑派】由华山派、恒山派、嵩山派、衡山派、泰山派组成，势力庞大。", "verified")
    assert store.facts()[0]["support"] == 3  # the folded wording now resolves through its alias


def test_run_local_facts_stay_out_and_rare_words_rank_first(tmp_path):
    store = WorldStore(tmp_path, "s")
    # 以下账号、密码与地址均为测试占位符（RFC 5737 保留 IP），用于验证局部敏感信息过滤规则
    for text in ["账号 demo_user（密码 demo_pass_1）可成功登录 198.51.100.10:6666。",
                 "新账号已创建并进入游戏：中文名 示例角色，管理密码 DemoAdminPass，普通密码 DemoUserPass。",
                 "用已存在的英文名 demo_account 登录后服务器返回「重新连线完毕。」",
                 "workspace/scripts/mud.py 是自建的 MUD 客户端，连接 198.51.100.10:6666。"]:
        store.add_fact("r1", 1, text, "verified")
    assert store.facts() == []
    store.add_fact("r1", 1, "建号流程：服务器提示「请输入密码：」后输入密码，再确认一次。", "verified")
    store.add_fact("r1", 2, "服务器 198.51.100.10:6666 运行中文 MUD，账号新建后进入游戏。", "verified")
    store.add_fact("r1", 3, "开封药铺的平一指派磨药活：ask ping about job。", "verified")
    top = store.search_facts("mud游戏服务 198.51.100.10 6666 创建一个新的账号，开封药铺的平一指需要人手磨药。", k=3)
    assert top[0]["text"].startswith("开封药铺的平一指") and len(store.facts()) == 3


def test_assumed_facts_fade_when_shown_without_confirmation(tmp_path):
    memory = WorldMemory(tmp_path, "20261104-000000-aaaaaa", lambda: "198.51.100.10 6666")
    memory.store.add_fact("20261104-000000-aaaaaa", 1, "醉仙楼伙计知道开封怎么走", "assumed")
    memory.store.add_fact("20261104-000000-aaaaaa", 1, "醉仙楼在扬州北大街", "verified")
    start = {f["text"]: f["confidence"] for f in memory.store.facts()}["醉仙楼伙计知道开封怎么走"]
    for n in range(1, 6):
        later = WorldMemory(tmp_path, f"20261104-00000{n}-bbbbbb", lambda: "198.51.100.10 6666")
        later.log_path = tmp_path / f"retrievals-{n}.jsonl"
        assert "醉仙楼" in later.knowledge("醉仙楼", timing="startup")
        fade = {f["text"]: f["confidence"] for f in later.store.facts()}
        assert fade["醉仙楼在扬州北大街"] == 0.8  # only guesses fade
    assert fade["醉仙楼伙计知道开封怎么走"] < 0.15 < start
    assert "伙计" not in later.knowledge("醉仙楼")  # hidden once below the threshold
    logged = [json.loads(line) for line in later.log_path.read_text().splitlines()]
    assert [row["timing"] for row in logged] == ["startup", "mem_query"]
    assert later.store.stats(later.run_id)["shown"] == 2


def test_ledger_revisions_replace_their_earlier_wording(tmp_path):
    """Run a09125's ledger rewrote one sew fact ten times; each version used to stay as a fact."""
    memory = WorldMemory(tmp_path, "r1", lambda: "198.51.100.10 6666")
    first = "裁缝 sew 流程（step:92–95、99–108 实收）：ask 领活后输入 sew，收益 23–34 经验"
    revised = "裁缝 sew 流程（step:92–95、99–116 实收）：ask 领活后输入 sew 自动缝纫，需多轮空输入等待，收益 20–38 经验"
    memory.integrate(_ledger({"text": first}), 108)
    memory.integrate(_ledger({"text": revised}), 116)  # same ledger id F1, new wording
    [fact] = memory.store.facts()
    assert fact["text"] == revised and fact["support"] == 1
    # Another run's wording that differs only in step references joins the same fact.
    WorldStore(tmp_path, "198.51.100.10_6666").add_fact("r2", 5, first.replace("99–108", "99–131"), "verified")
    assert len(memory.store.facts()) == 2  # first's text is gone; the r2 text differs from revised
    other = WorldStore(tmp_path, "198.51.100.10_6666")
    other.add_fact("r3", 7, revised.replace("99–116", "99–140"), "verified")
    assert {f["text"]: f["support"] for f in other.facts()}[revised] == 2


def test_state_view_finds_facts_for_the_focus_and_shows_guesses(tmp_path):
    """Run a8b23a: 「长安城内没有铁匠铺」was a guess and ranked 37th under the root task's words."""
    memory = WorldMemory(tmp_path, "r9", lambda: "198.51.100.10 6666")
    for n in range(14):
        memory.store.add_fact("r1", n, f"长安杂货铺刘老实卖钓竿和鱼饵，钓竿与鱼饵的价目第 {n} 条", "verified")
    memory.store.add_fact("r1", 20, "据长安城图推断：长安城内没有铁匠铺", "assumed")
    memory.store.add_fact("r1", 21, "洛阳景云道有打铁铺，ask tie jiang about job 可领活", "verified")
    path = "长安的杂货铺能买到钓竿和鱼饵。买齐之后钓上一条鱼。 筹钱买钓竿和鱼饵"
    view = memory.knowledge(path, focus="在长安城内找一处可领活的做工点（如铁匠铺）", timing="state_view")
    assert "洛阳景云道有打铁铺" in view.split("待验证")[0]
    assert "长安城内没有铁匠铺" in view.split("待验证")[1]
    assert "长安城内没有铁匠铺" not in memory.knowledge(path, timing="state_view").split("待验证")[0]


def test_global_facts_leave_room_descriptions_to_the_map():
    fact = lambda i, text: {"id": f"F{i}", "text": text, "status": "verified", "scope": "global",  # noqa: E731
                            "confirmed_step": i, "evidence_refs": [f"step:{i}"]}
    state = {"facts": [fact(1, "长安「东城门」：从大官道西行即到；明显出口 east、west"),
                       fact(2, "钓竿 20 两白银一根")],
             "questions": [], "failures": [], "interpretations": [], "readings": {}}
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "买钓竿", "status": "open"}])
    view = render_state_view(state, goal, step=3, limits=ViewLimits(), max_tokens=5000)
    assert "钓竿 20 两白银一根" in view and "东城门" not in view


def test_state_view_shows_what_is_known_about_where_the_player_stands(tmp_path):
    # ludicorp round 2: the death at the gate was in memory, but the view searched only by the goal.
    memory = WorldMemory(tmp_path, "r1", lambda: "ludicorp")
    memory.integrate(_ledger({"text": "the delivery bay gateway 的大闸门顶上有铁丝网，门旁有个上锁的岗亭"},
                             {"text": "发电机在 generator room，需要装入保险丝"}), 5)
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "启动发电机", "status": "open"}])
    assert "岗亭" not in memory.knowledge_for(goal)
    gate = json.dumps({"state": {"observation": "a large gate blocks the way"}, "location": "the delivery bay gateway"})
    memory.observe(SimpleNamespace(step=6, action="[]", environment_response=gate))
    view = memory.knowledge_for(goal)
    assert view.startswith("当前位置（the delivery bay gateway）的已知事实：\n- the delivery bay gateway 的大闸门")


def test_fatal_actions_are_in_every_view_with_their_condition(tmp_path):
    # Z round 2 deephome: `say manaz` killed at step 2 in any room; a lookup by place comes too late.
    memory = WorldMemory(tmp_path, "r1", lambda: "deephome")
    memory.integrate(_ledger({"text": "致死：在任何房间说 manaz 都会被力量撕碎，本局结束"},
                             {"text": "有条件致死：hit elf 在精灵未受伤时被斩首；巫师把它打伤缠住时动手成功、得分"},
                             {"text": "发电机在 generator room，需要装入保险丝"}), 5)
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "启动发电机", "status": "open"}])
    view = memory.knowledge_for(goal)
    head = view.split("\n")
    assert head[0].startswith("本环境记录过的致死动作") and "不要一概回避" in head[0]
    assert {line[:8] for line in head[1:3]} == {"- 致死：在任何", "- 有条件致死："}
    assert "保险丝" in view


def test_routes_through_a_place_do_not_crowd_out_what_is_there(tmp_path):
    # Z round 2 ludicorp 46-49: three short routes via the gateway outranked the death fact.
    memory = WorldMemory(tmp_path, "r1", lambda: "ludicorp")
    memory.integrate(_ledger({"text": "路线：the main carpark →west→ the delivery bay gateway"},
                             {"text": "the delivery bay gateway →south→ front of the office"},
                             {"text": "路线（本局走过）：the delivery bay gateway →west→ delivery bay"},
                             {"text": "the delivery bay gateway 的 up 是攀爬大闸门，门顶有 razor-wire，会割破脖子致死"}), 5)
    goal = GoalView(focus_id="g1", path=[{"goal_id": "g1", "description": "启动发电机", "status": "open"}])
    gate = json.dumps({"state": {"observation": "a large gate"}, "location": "the delivery bay gateway"})
    memory.observe(SimpleNamespace(step=6, action="[]", environment_response=gate))
    here = memory.knowledge_for(goal).split("\n\n")[0].split("\n")
    assert here[1].startswith("- the delivery bay gateway 的 up 是攀爬大闸门")
    assert not any("→" in line for line in here[1:4])


def test_a_fact_refuted_after_its_last_support_goes_back_to_unconfirmed(tmp_path):
    # Z2 pentari: 「火球无收益」 kept its standing after the chest blew open (8 refutations in 758 facts).
    claim = {"text": "无效：在 upper level 念 fwoosh 只觉微热、不加分", "kind": "world"}
    for run in ("pentari-ep-001", "pentari-ep-002"):
        WorldMemory(tmp_path, run, lambda: "pentari").integrate(_ledger(claim), 5)
    store = WorldMemory(tmp_path, "pentari-ep-003", lambda: "pentari").store
    [old] = [f for f in store.facts() if "fwoosh" in f["text"]]
    assert old["level"] == "verified" and store.search_facts("fwoosh 不加分")
    memory = WorldMemory(tmp_path, "pentari-ep-003", lambda: "pentari")
    memory.integrate(_ledger({"text": "在 treasury 对地上的 oaken chest 念 fwoosh，箱子炸开，+10 分", "kind": "world",
                              "refutes_memory": old["key"]}), 7)
    [old] = [f for f in memory.store.facts() if f["key"] == old["key"]]
    assert old["level"] == "assumed" and old["refute"] == 1
    assert all("upper level" not in f["text"] for f in memory.store.search_facts("fwoosh 不加分"))
    assert any("upper level" in f["text"] for f in memory.store.search_facts("fwoosh 不加分", guesses=True))
    WorldMemory(tmp_path, "pentari-ep-004", lambda: "pentari").integrate(_ledger(claim), 5)  # backed again
    assert next(f for f in memory.store.facts() if f["key"] == old["key"])["level"] == "verified"


def test_reworded_leads_count_once_per_run_and_the_most_noted_come_first(tmp_path, monkeypatch):
    import sn_agent.runtime.world_memory.store as store_module
    monkeypatch.setattr(store_module, "MAX_OPEN_LEADS", 3)
    store = WorldStore(tmp_path, "pentari")
    store.add_leads("ep-001", ["treasury 的 oaken chest 上锁，open 无效，尚未找到开启方式", "kitchen 本局未探"])
    store.add_leads("ep-002", ["treasury 的 oaken chest 仍上锁，尚未找到正确开启方式", "library 的 morden 未互动"])
    store.add_leads("ep-002", ["treasury 的 oaken chest 上锁，开启方式未知"])  # same run: counted once
    store.add_leads("ep-003", ["armory 北面拱门未探", "dungeon 的 cell 未进入"])
    assert store.open_leads(1) == ["treasury 的 oaken chest 上锁，open 无效，尚未找到开启方式"]
    assert store.db.execute("SELECT seen FROM leads WHERE lead LIKE 'treasury%'").fetchone()[0] == 2
    assert len(store.open_leads(10)) == 3 and "kitchen 本局未探" not in store.open_leads(10)


def test_places_an_adapter_reports_become_rooms_and_routes(tmp_path):
    # Stage 2 J: Z-machine reports "location"; its store had 0 rooms, so no route was ever shown.
    memory = WorldMemory(tmp_path, "ep-001", lambda: "玩文字冒险游戏 deephome")
    walk = [("look", "railway station"), ("get in northwest", "smithy court"), ("get in southwest", "blacksmith"),
            ("take gear", "blacksmith")]
    for n, (command, place) in enumerate(walk, 1):
        memory.observe(SimpleNamespace(step=n, action=json.dumps([{"tool": "game_action", "arguments": {"action": command}}]),
                                       environment_response=json.dumps({"state": {}, "location": place})))
    assert memory.here["title"] == "blacksmith" and memory.place == "blacksmith"
    assert memory.store.db.execute("SELECT COUNT(*) FROM rooms").fetchone()[0] == 3
    later = WorldMemory(tmp_path, "ep-002", lambda: "玩文字冒险游戏 deephome")
    later.observe(SimpleNamespace(step=1, action="[]", environment_response='{"location": "railway station"}'))
    assert "从railway station到blacksmith（2 步）：get in northwest→smithy court get in southwest→blacksmith" \
        in later.knowledge("blacksmith 的 gear 怎么拿")


def test_mud_wording_filters_and_examples_live_in_the_mud_layer(tmp_path):
    # Stage 2 L: a MUD server store hides map wording and distills with MUD examples; other stores
    # keep route facts (Z-machine had no map) and get the core prompt without game examples.
    from sn_agent.runtime.world_memory import procedures
    from sn_agent.runtime.world_memory.envs import mud
    route = "客店 west 出口通往北大街"
    server, other = WorldStore(tmp_path, "198.51.100.10_6666"), WorldStore(tmp_path, "task-0123456789")
    assert server.layer is mud and other.layer is None
    assert server.add_fact("r", 1, route, "verified") is None or not server.facts()
    other.add_fact("r", 1, route, "verified")
    assert [f["text"] for f in other.facts()] == [route]
    assert "打铁" in mud.PROCEDURE_PROMPT and "打铁" not in procedures.SYSTEM_PROMPT and "MUD" not in procedures.SYSTEM_PROMPT

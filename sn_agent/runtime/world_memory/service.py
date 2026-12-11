"""Per-session world memory: extract each step, integrate ledger world facts, answer queries.

World facts (phase 1) and procedures (phase 2, §5.6): every ended sub-goal is distilled in the
background into a procedure, or into one more piece of evidence for a procedure of the same kind.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from sn_agent.runtime.ledger.store import fact_kind
from sn_agent.runtime.trace import utc_now_iso
from sn_agent.runtime.world_memory.envs.mud import Extractor
from sn_agent.runtime.world_memory.reported import PLACE as _PLACE, ReportedPlaces
from sn_agent.runtime.world_memory.procedures import distill, segment_payload
from sn_agent.runtime.world_memory.store import WorldStore, _terms, scope_for, task_key  # noqa: F401 (task_key re-exported)
from sn_agent.tools.base import Tool

FILL_FROM_PATH = 4  # state-view fact slots left for the goal path beyond the focus
INTEGRATE_EVERY = 10  # steps; integration is idempotent per run, so a crash loses at most this much
SAME_TITLE = 0.55  # title bigram overlap (Dice) above which a "new" procedure is the same kind
STALL_RUNS = 3  # no better result in this many runs of a task in a row: exploration is due
OTHER_WAYS, CANDIDATE_CHARS = 5, 60  # keeps the costliest-segment note near 300 tokens (startup prompt is 4-8k)
SAME_METHOD = 0.3  # bigram overlap with the procedure's own title and steps above which a fact restates it
_SCORE = re.compile(r'"objective_score"\s*:\s*(-?\d+(?:\.\d+)?)')
# A walked route ("路线：A →west→ B", "A →east→ B（首次进入 +1）"): how to get somewhere, not what is here.
_ROUTE = re.compile(r"^路线|→[^→]{1,20}→")
# learn10-12: 6 of 7 departures from the best order did better, all of one kind: the preparation the
# best run found it needed only on arrival (学费、经验门槛) done before setting out (method-trial-plan §9).
FATAL_SHOWN = 4  # fatal facts are few per environment; more would crowd the view
# The curator starts these facts with the tag (curator_system.md 4a); a bare word match also caught
# 「饥饿不会致死」「失手伤人致命」 in the main MUD store.
_FATAL = re.compile(r"^(有条件)?致死[：:]")
_NO_EFFECT = re.compile(r"^无效[：:]")  # curator_system.md 4a: an action that did nothing, with where and on what
NO_EFFECT_SHOWN = 3
# learn14: "无效：" facts (R) took 6-28% of the state view's fact slots (zongshi run: 26%) and pushed
# rules and places out; they rank like any fact, so each list keeps at most this many of them.
NO_EFFECT_IN_VIEW = 2
WIRE_DIR = Path(__file__).resolve().parent / "wire"  # holds only sitecustomize.py
WORLD_PREFACE = "跨运行积累的世界知识，括号内为置信度与支持运行数；只有本次回执能证明当前状态。"


class WorldMemory:
    def __init__(self, root: str | Path, run_id: str, scope_text: Any, scope: str | None = None) -> None:
        self.root = Path(root)
        self.run_id = run_id
        self._scope_text = scope_text  # callable → the user's words, read lazily (task arrives later)
        self.scope = scope  # the environment's own identity (worldMemory.scope), when its launcher gives one
        self._store: WorldStore | None = None
        self.extractor = Extractor()  # MUD receipts
        self.reported = ReportedPlaces()  # adapters that report "location" (Z-machine)
        self._wire: Path | None = None  # N2: what python clients sent and received, per connection
        self._wire_at = 0
        self._wire_seen = False
        self._integrated_at = 0
        self._integrated_goals = -1
        self._view_cache: tuple[tuple, str] | None = None
        self._jobs: set[asyncio.Task] = set()
        # One distillation at a time: goals that end together (run batch learn3 钓鱼 run 1) each
        # searched before the other was stored and founded two "长安杂货铺买钓竿鱼饵" procedures.
        self._distill_lock = asyncio.Lock()
        # (run, ledger fact id) → long-term key: a revised ledger fact replaces its earlier wording.
        # ponytail: in memory, a resumed run keeps at most one stale wording per revised fact.
        self._ledger_keys: dict[tuple[str, str], str] = {}
        self.log_path: Path | None = None  # run_dir/memory_retrievals.jsonl (§5.12)
        self.score: float | None = None  # last ``objective_score`` an adapter put in a tool receipt
        self.place: str | None = None  # last ``location`` an adapter put in a tool receipt
        # The run's first task. Z-machine round 2: an adapter's "本局还没结束…继续" nudge became
        # the task, and pentari filed 5 runs (its first 70) under that wording.
        self.task: str | None = None

    def bind(self, task_text: str) -> None:
        """The user's task names the server; Goal plans before Action registers any anchor."""
        self.task = self.task or task_text
        if self._store is None and (scope := scope_for(task_text, self.scope)) != "default":
            self._store = WorldStore(self.root, scope)
        self.start_wire()

    def start_wire(self) -> None:
        """N2: before the first tool runs, tell the python kernel and exec scripts where to log game
        traffic (shell.py passes it on; wire/sitecustomize.py does the logging). Called by ``bind`` and
        by the session at start: a resumed run never plans again, so ``bind`` alone missed it
        (zongshi run segment 2: no wire records, rooms from tool output only, no edges)."""
        if self._wire is not None or (self._store is None and scope_for(self._scope_text() or "", self.scope) == "default"):
            return  # already on, or the task (and so the environment) is not known yet: bind does it
        keep = getattr(self.store.layer, "WIRE_KEEP", None)
        if keep:
            self._wire = (self.log_path.parent / "wire.jsonl" if self.log_path is not None
                          else self.root / "wire" / f"{self.run_id}.jsonl").resolve()
            self._wire.parent.mkdir(parents=True, exist_ok=True)
            self._wire_at = self._wire.stat().st_size if self._wire.exists() else 0  # a resumed run: already read
            os.environ.update(SN_WIRE_LOG=str(self._wire), SN_WIRE_KEEP=keep, SN_WIRE_PATH=str(WIRE_DIR))

    @property
    def store(self) -> WorldStore:
        if self._store is None:
            scope = scope_for(self._scope_text() or "", self.scope)
            if scope == "default":
                # Too early to know the task: not cached, so the task's own store wins once it is
                # known (run batch 13:47 pinned to an empty default). Never borrow the directory's
                # only server store: a task without a server is not that game's.
                return WorldStore(self.root, "default")
            self._store = WorldStore(self.root, scope)
        return self._store

    def observe(self, step: Any) -> None:
        if not self.extractor.full:
            for room_id, title, exits in self.store.db.execute(
                    "SELECT room_id, title, exits FROM rooms WHERE descr <> ''"):
                self.extractor.full[(title, tuple(json.loads(exits)))].add(room_id)
        if scores := _SCORE.findall(step.environment_response or ""):
            self.score = float(scores[-1])
        if places := _PLACE.findall(step.environment_response or ""):
            self.place = places[-1]
        wire = self._wire_feed()
        observations = wire if self._wire_seen else self.extractor.feed(step.action, step.environment_response, step.step)
        observations += self.reported.feed(step.action, step.environment_response, step.step)
        self.store.record(self.run_id, step.step, observations)

    def _wire_feed(self) -> list[tuple]:
        """New wire records → rooms and edges. Once a run has any, tool outputs are not parsed
        too: the same rooms would count twice (python clients print what they received)."""
        if self._wire is None or not self._wire.exists():
            return []
        with self._wire.open("rb") as wire:
            wire.seek(self._wire_at)
            data = wire.read()
        data = data[:data.rfind(b"\n") + 1]  # a line still being written waits for the next step
        self._wire_at += len(data)
        out, pending = [], {}
        for line in data.decode("utf-8", "replace").splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            self._wire_seen = True
            conn = "wire-" + str(record.get("c"))
            if record.get("d") == "in":
                pending[conn] = pending.get(conn, "") + str(record.get("x") or "")
                continue
            if conn in pending:
                out += self.extractor.receive(conn, pending.pop(conn))
            self.extractor.send(conn, str(record.get("x") or ""))
        for conn, text in pending.items():
            out += self.extractor.receive(conn, text)
        return out

    @property
    def here(self) -> dict[str, Any] | None:
        """The room the player stands in, from whichever environment layer placed it."""
        return self.extractor.last_room or self.reported.last_room

    def maybe_integrate(self, ledger_state: dict[str, Any], step: int, completed_goals: int) -> None:
        if completed_goals != self._integrated_goals or step - self._integrated_at >= INTEGRATE_EVERY:
            self.integrate(ledger_state, step)
            self._integrated_goals = completed_goals

    def integrate(self, ledger_state: dict[str, Any], step: int, *, run_id: str | None = None) -> int:
        """Curator-written world facts → long-term facts; invalidated ones count against the text."""
        added = 0
        for fact in ledger_state.get("facts", []):
            if fact.get("source", "curator") != "curator" or fact_kind(fact) != "world":
                continue
            if fact["status"] in {"verified", "assumed"}:
                run = run_id or self.run_id
                key = self.store.add_fact(run, fact.get("confirmed_step", step), fact["text"], fact["status"],
                                         same_as=fact.get("memory_key"))
                if fact.get("refutes_memory") and fact["status"] == "verified":
                    self.store.refute(run, fact.get("confirmed_step", step), fact["refutes_memory"])
                old = self._ledger_keys.get((run, fact.get("id", "")))
                if key and old and old != key:
                    self.store.supersede(run, old, key)
                if key and fact.get("id"):
                    self._ledger_keys[(run, fact["id"])] = key
                added += 1
            elif fact["status"] == "invalid" and not str(fact.get("invalid_reason", "")).startswith(
                    ("合并到", "superseded")):
                self.store.add_fact(run_id or self.run_id, step, fact["text"], "verified", refute=True)
        self._integrated_at = step
        self._view_cache = None
        return added

    # -- procedures (§5.6) ----------------------------------------------------------------
    def on_goals_ended(self, ended: list[Any], tree: Any, ledger_state: dict[str, Any], lines: dict[int, str],
                       llm: Any, *, reports: dict[int, str] | None = None) -> None:
        """Downstream outcome for the children of each ended goal; distill each ended sub-goal."""
        self._unreleased(tree)
        for node in ended:
            kids = [child.goal_id for child in tree.children(node.goal_id)]
            self.store.set_downstream(self.run_id, kids, node.status == "completed")
            if node.goal_id == tree.root_id or node.started_step is None or llm is None:
                continue
            if kids and not getattr(node, "focus_steps", 0):
                # A phase node never focused: its children did the work and are distilled on their
                # own. learn8: the whole-run g1 merged into 建号 (711 步) and 做活 (141–588 步).
                continue
            job = self.distill_goal(node, ledger_state, lines, llm, reports=reports,
                                    audit_path=getattr(llm, "audit_path", None))
            try:
                task = asyncio.get_running_loop().create_task(job, name=f"procedure-{node.goal_id}")
            except RuntimeError:  # no loop (offline tools): nothing to run it on
                job.close()
                continue
            self._jobs.add(task)
            task.add_done_callback(self._jobs.discard)

    def _unreleased(self, tree: Any) -> None:
        """N3: a goal blocked again on a prerequisite like one already done — that one did its own
        job but did not lift the block (承硕's long run: 内力上限 raised, 叫花棒法 still said 内力修为太弱;
        the procedure stayed a plain success until the parent ended, far later). Scanned on every
        call because the earlier prerequisite's evidence is written by distillation, asynchronously."""
        number = lambda node: int(re.sub(r"\D", "", node.goal_id) or 0)  # noqa: E731 - ids grow with creation
        for target in tree.all_goals():
            pre = [c for c in tree.children(target.goal_id) if c.resume_goal_id == target.goal_id]
            done = [c for c in pre if c.status == "completed"]
            stale = {d.goal_id for later in pre for d in done if number(d) < number(later)
                     and _overlap(d.description, later.description) >= SAME_METHOD}
            self.store.set_downstream(self.run_id, sorted(stale), False)

    async def distill_goal(self, node: Any, ledger_state: dict[str, Any], lines: dict[int, str], llm: Any,
                           *, reports: dict[int, str] | None = None, run_id: str | None = None,
                           audit_path: Any = None) -> str | None:
        """One ended sub-goal → a new procedure or evidence for a same-kind one.

        An abandoned sub-goal with nothing like it on record, or a completed one that only found
        the way blocked (``worked`` false), founds a dead end (0 successes), so a later run is told
        the attempt does not work; a superseded one was only re-planned. A same-kind success that
        took at most half the usual steps replaces the procedure's key steps.
        """
        async with self._distill_lock:
            return await self._distill_goal(node, ledger_state, lines, llm, reports=reports, run_id=run_id,
                                            audit_path=audit_path)

    async def _distill_goal(self, node: Any, ledger_state: dict[str, Any], lines: dict[int, str], llm: Any,
                            *, reports: dict[int, str] | None, run_id: str | None, audit_path: Any) -> str | None:
        success = node.status == "completed"
        candidates = self.store.search_procedures(node.description)
        if node.status == "superseded" and not candidates:
            return None
        start, end = node.started_step, node.ended_step
        # Its own focus steps: time spent waiting on prerequisites is theirs (phase nodes: the span).
        used = getattr(node, "focus_steps", 0) or end - start
        payload = segment_payload(node.description, node.status, start, end, lines, ledger_state, candidates,
                                  reports or {}, steps_used=used)
        if scripts := self._scripts_run(payload, start, end):
            payload["scripts"] = scripts
        if audit_path is not None:
            audit_path = Path(audit_path).with_name("procedure_calls.jsonl")
        try:
            layer = self.store.layer
            draft = await distill(llm, payload, audit_path=audit_path,
                                  system_prompt=layer.PROCEDURE_PROMPT if layer else None)
        except Exception:  # noqa: BLE001 - memory bookkeeping must not stop the run
            logger.exception("Procedure distillation failed for {}", node.goal_id)
            return None
        run_id = run_id or self.run_id
        success = success and draft.worked
        # A completed goal that found its way blocked is a dead end of its own, not a failed try
        # of a working procedure (查明长安没有铁匠铺 must not count against 扬州打铁).
        mergeable = {c["id"]: c for c in candidates if node.status != "completed" or success or not c["wins"]}
        proc_id = draft.same_as if draft.same_as in mergeable else None
        if proc_id is None and draft.title and mergeable:
            # The distiller still calls near-identical titles new (learn3 钓鱼: 打铁铺领活赚钱 twice,
            # title overlap 0.61; distinct procedures there stayed at 0.49 or below).
            # ponytail: one fixed threshold on title bigrams; judge with the steps too if it misfires.
            best = max(mergeable.values(), key=lambda c: _overlap(draft.title, c["title"]))
            if _overlap(draft.title, best["title"]) >= SAME_TITLE:
                proc_id = best["id"]
        cand = mergeable.get(proc_id)
        cheaper = bool(cand and success and cand["median_steps"] and used <= cand["median_steps"] / 2)
        if cheaper and draft.key_steps:
            # Run batch learn2: a looping script sewed in 16 steps, but the merge kept the manual
            # steps (median 62) and the next run went back to sewing by hand.
            self.store.set_key_steps(proc_id, run_id, end, draft.key_steps)
        if cand and success and draft.title and draft.title != cand["title"]:
            # learn7 种花: the grind kept run 1's "达到 500 用了约 47 步" while later runs ground to 5000.
            self.store.set_title(proc_id, run_id, end, draft.title)
        if proc_id is None:
            if not draft.title:
                return None
            proc_id = self.store.add_procedure(run_id, node.goal_id, end, draft.title, draft.preconditions,
                                               draft.key_steps)
        self.store.add_proc_evidence(proc_id, run_id, node.goal_id, node.description, end,
                                     success=success, steps=used)
        self.store.add_leads(run_id, draft.leads)
        if success and draft.script:
            self._keep_script(proc_id, draft.script, steps=used, sources=self._python_code(start, end))
        return proc_id

    def _scripts_run(self, payload: dict[str, Any], start: int, end: int, limit: int = 2) -> dict[str, str]:
        """Source of the last scripts a segment ran. learn10 磨药: the distiller saw only
        "cd …/yimao-exp-learn10-moyao && python3 grind.py" and wrote the directory down as the method."""
        if self.log_path is None:
            return {}
        workspace = self.log_path.parent / "workspace"
        names = dict.fromkeys(re.findall(r"[\w.-]+\.(?:py|sh)\b", " ".join(payload["actions"] + payload["handoffs"])))
        out: dict[str, str] = {}
        for name in reversed(names):  # the last ones run did the work
            found = next((p for p in workspace.rglob(name) if p.is_file()), None)
            if found:
                out[name] = found.read_text(encoding="utf-8", errors="ignore")[:4000]
            if len(out) >= limit:
                return out
        # Code sent to the persistent python tool leaves no file behind.
        code = self._python_code(start, end)
        for name in list(reversed(code))[:limit - len(out)]:
            out[name] = code[name][:4000]
        return out

    def _python_code(self, start: int, end: int) -> dict[str, str]:
        """Code the segment ran in the python tool, by step, read from the run's history."""
        out: dict[str, str] = {}
        try:
            with (self.log_path.parent / "history.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    if not start <= int(row.get("step") or 0) <= end:
                        continue
                    for call in json.loads(row.get("action") or "[]"):
                        code = (call.get("arguments") or {}).get("code") if call.get("tool") == "python" else None
                        if code:
                            out[f"python_step{row['step']}.py"] = code
        except (OSError, ValueError, AttributeError, TypeError):
            pass  # a plain-text action or a missing history: no python code to show
        return out

    def _keep_script(self, proc_id: str, name: str, *, steps: int, sources: dict[str, str] | None = None) -> None:
        """The script that did the work, kept beside the procedure; a faster run's script replaces
        it. learn3 种花 run 2 rewrote its grind loop five times though run 1 had one that worked."""
        if self.log_path is None:  # offline import: the run's workspace may be gone
            return
        found = next((p for p in (self.log_path.parent / "workspace").rglob(Path(name).name) if p.is_file()), None)
        code = (sources or {}).get(name)  # python tool code has no file of its own
        dest = self.root / "scripts" / proc_id
        try:
            kept = int((dest / ".steps").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = None if not self.script_for(proc_id) else 10 ** 9  # kept before steps were recorded
        if (found is None and code is None) or (kept is not None and steps >= kept):
            return
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        if found is not None:
            shutil.copy2(found, dest / found.name)
        else:
            (dest / Path(name).name).write_text(code, encoding="utf-8")
        (dest / ".steps").write_text(str(steps), encoding="utf-8")

    def script_for(self, proc_id: str) -> Path | None:
        return next((p for p in (self.root / "scripts" / proc_id).glob("*") if not p.name.startswith(".")), None)

    def procedures_for(self, goals: list[str], ledger_state: dict[str, Any], *, k: int = 3) -> list[dict]:
        """For Goal (§5.9): same-kind procedures per open goal, each precondition next to the
        character-state fact of this run that mentions it most, so Goal can judge met/unmet."""
        character = [f for f in ledger_state.get("facts", [])
                     if f.get("kind") == "character" and f.get("status") == "verified"]
        out, seen = [], set()
        for goal in goals:
            for proc in self.store.search_procedures(goal, k=k):
                if proc["id"] in seen:
                    continue
                seen.add(proc["id"])
                checks = []
                for pre in proc["preconditions"]:
                    terms = _terms(pre)
                    best = max(character, default=None, key=lambda f: (
                        sum(min(n, _terms(f["text"])[t]) for t, n in terms.items()), f.get("confirmed_step", 0)))
                    hit = best and any(t in _terms(best["text"]) for t in terms)
                    checks.append({"condition": pre, "this_run": (
                        f"{best['text']}（step:{best.get('confirmed_step')}）" if hit else "未知：本次账本没有相关读数")})
                out.append({"for_goal": goal, "procedure": proc["title"], "key_steps": proc["key_steps"],
                            "preconditions": checks, "tries": proc["tries"], "successes": proc["wins"],
                            "median_steps": proc["median_steps"], "confidence": proc["confidence"],
                            **({"script": str(path)} if (path := self.script_for(proc["id"])) else {})})
        return out

    def log_goal_procedures(self, goals: list[str], items: list[dict[str, Any]]) -> None:
        """Goal's review input is not stored elsewhere; keep what procedures it was shown."""
        self._record("goal_review", " / ".join(goals), [], [], [item["procedure"] for item in items])

    def procedures_text(self, task: str) -> str:
        """Startup planning input: earlier runs of this task, then procedures that served goals like it."""
        procs = self.store.search_procedures(task, k=8)
        self._record("startup_procedures", task, [], [], [p["title"] for p in procs])
        rows = _procedure_lines(procs, self.script_for)
        return self.runs_text(task) + ("\n历史流程经验（以前同类子目标的做法，按以往效果排序；标“做不通”的是以前没走通的）："
                                       "记忆只是参考，以本次回执为准。\n" + "\n".join(rows) if rows else "")

    # -- runs (exploration-plan.md A, B) ---------------------------------------------------
    def record_run(self, task: str, *, success: bool, steps: int, started_at: str = "") -> None:
        """One row per run of a task: outcome, cost and the adapter's last score, if any."""
        try:
            minutes = round((datetime.now().astimezone() - datetime.fromisoformat(started_at)).total_seconds() / 60, 1)
        except (TypeError, ValueError):
            minutes = None
        self.store.add_run(self.run_id, task_key(self.task or task), success=success, steps=steps, minutes=minutes,
                           score=self.score)

    def runs_text(self, task: str) -> str:
        """How earlier runs of this task went: the best one's sub-goal order and steps, where the latest
        run lost steps, and, once the last ``STALL_RUNS`` did no better, that fact with untried leads.

        Only states what memory holds; Goal decides (好好 2026-11-16: no "照最好那次做" or exploration
        quotas — those made the choice for it)."""
        runs = self.store.runs_for(task_key(self.task or task))
        if not runs:
            return ""
        best = _best(runs)
        out = [f"\n同类任务以前跑过 {len(runs)} 次。最近几次：" + "；".join(map(_run_cost, runs[-STALL_RUNS:])) + "。"]
        if best is None:  # an open task: nothing to compare runs by yet
            return "\n".join(out)
        order = self.store.run_goals(best["run_id"])
        out.append(f"最好的一次（{_run_cost(best)}）" + (
            f"依次完成：{' → '.join(f'{title}（{steps} 步）' for _, title, steps in order)}。" if order else "。"))
        if runs[-1] is not best and (waste := _extra_steps(order, self.store.run_goals(runs[-1]["run_id"]))):
            # learn10 钓鱼: runs 3-5 bought one bait, lost it and walked back for more (+50-110 steps
            # each); the summary showed only the best order, never where the latest run lost steps.
            out.append("最近一次比最好那次多花步数的环节：" + "；".join(waste) + "。")
        before = _best(runs[:-STALL_RUNS]) if len(runs) > STALL_RUNS else None
        if before is None or any(_better(r, before) for r in runs[-STALL_RUNS:]):
            if best["score"] is None and (other := self._costliest_text(runs, best, order)):
                out.append(other)
            return "\n".join(out)
        out.append(f"最近 {STALL_RUNS} 次都没超过之前的最好成绩。")
        if leads := self.store.open_leads(3):
            out += ["未试线索（以前看到了但没处理）：", *(f"- {lead}" for lead in leads)]
            self.store.mark_tried(self.run_id, leads)
        if best["score"] is not None and (tried := self._no_effect(order)):
            # Z3 pentari: fwoosh did nothing upstairs and was never cast at the chest in 50 runs.
            out += ["以前试过、在当时情形下无效的动作：", *(f"- {text}" for text in tried)]
        return "\n".join(out)

    def _no_effect(self, order: list[tuple[str, str, int]]) -> list[str]:
        query = "无效 " + " ".join(title for _, title, _ in order[-2:])
        return [f["text"] for f in self.store.search_facts(query, k=NO_EFFECT_SHOWN * 4)
                if _NO_EFFECT.search(f["text"])][:NO_EFFECT_SHOWN]

    def _costliest_text(self, runs: list[dict[str, Any]], best: dict[str, Any],
                        order: list[tuple[str, str, int]]) -> str:
        """The costliest segment of the latest and best runs, and what memory says about other ways.

        learn9-12 钓鱼: three chains walked to 长安 five times while memory held facts about horses.
        """
        spent: dict[str, list] = {}
        for run in {id(r): r for r in (runs[-1], best)}.values():
            for proc_id, title, steps in (order if run is best else self.store.run_goals(run["run_id"])):
                spent.setdefault((run["run_id"], proc_id), [title, 0])[1] += steps
        if not spent:
            return ""
        (run_id, proc_id), (title, steps) = max(spent.items(), key=lambda item: item[1][1])
        # Search by what the segment was for (到达成都酒楼后厨), not by its title: the title names the
        # method, and facts found by it describe that same method (learn12 厨娘: 步行路线, not 马厩有马).
        proc = next((p for p in self.store.procedures() if p["id"] == proc_id), None)
        purpose = (proc or {}).get("goals") or title
        method = " ".join([title, *((proc or {}).get("key_steps") or [])])
        other = lambda text: not _ROUTE.search(text) and _overlap(text, method) < SAME_METHOD  # noqa: E731
        # Leads first: distillation records faster ways it saw as leads; word search over facts is
        # weak (learn12 厨娘 after run 1: the rideto fact ranked 11th behind 扬州客店 and help facts).
        leads = [lead for lead in self.store.related_leads(purpose, k=4) if other(lead)][:2]
        facts = [f["text"] for f in self.store.search_facts(purpose, k=8) if other(f["text"])][:3]
        guesses = [f["text"] for f in self.store.search_facts(purpose, k=4, guesses=True) if other(f["text"])][:2]
        candidates = list(dict.fromkeys(leads + facts + guesses))[:OTHER_WAYS]
        if not candidates:
            return ""
        nth = next(i for i, r in enumerate(runs, 1) if r["run_id"] == run_id)
        return (f"「{title}」这一类子目标是本任务最花步数的一段（第 {nth} 次 {steps} 步）。"
                "记忆里提到过、可能和这一段有关的其他说法：" + "；".join(c[:CANDIDATE_CHARS] for c in candidates) + "。")

    # -- retrieval ---------------------------------------------------------------------
    def _routes(self, query: str, facts: list[dict[str, Any]], limit: int = 3) -> list[str]:
        """Routes from the current room to places the query names, else NPCs its top facts name.

        The task may only say "长安的杂货铺" (a title every city has); the facts name the
        shopkeeper (刘老实), whose room the map can find. A shared title then adds its two
        nearest rooms, a city name its most visited room.
        """
        here = self.here
        if here is None:
            return []
        known = {n for n in self.store.known_names() if len(n) >= 2}
        npcs = {row[0] for row in self.store.db.execute("SELECT DISTINCT name FROM npcs")}
        titles = [t for t in self.store.titles_by_use() if len(t) >= 2]

        def named(text: str, pool: set[str]) -> list[str]:
            return sorted((n for n in pool if n in text), key=text.index)

        # learn7 种花: "洛阳打铁铺" (3 rooms titled 打铁铺) and "从扬州到洛阳" (a city, no room) got no
        # route though the map had 客店→苗铺 in 27 steps. A shared title lists its two nearest rooms.
        candidates = named(query, known)
        for fact in facts[:3] if not candidates else ():  # only when the query names no unique place
            candidates += [n for n in named(fact["text"], known & npcs) if n not in candidates][:2]
        candidates += [n for n in named(query, set(titles)) if n not in candidates]
        if not candidates:  # a city: the most visited room titled after it (洛阳中心广场)
            prefixes = {}
            for title in titles:
                if len(title) > 2 and title[:2] in query:
                    prefixes.setdefault(title[:2], title)
            candidates = list(prefixes.values())
        # learn8: 松林 (inside 松林小路) and 山路 (the room we stand in) took all three lines.
        candidates = [n for n in candidates if not any(n != m and n in m for m in candidates)]
        if len(candidates) > 1:
            candidates = [n for n in candidates if n != here["title"]]
        # "从解剑岩到三清殿" asked in 扬州: a horse ride is no edge, so route from the named start.
        said = re.search(r"从(.{1,12}?)(?:到|去|走|怎么)", query)
        origin = next((n for n in candidates if said and n in said.group(1)), None)
        if origin:
            candidates = [n for n in candidates if n != origin] + [origin]

        def paths(start: str, name: str) -> list:
            rooms = [rid for rid in self.store.find_rooms(name) if rid != start]
            if name in npcs:  # a wandering NPC: the nearest room it was seen in
                return list(filter(None, [self.store.route(start, rooms)])) if rooms else []
            return sorted(filter(None, (self.store.route(start, [rid]) for rid in rooms[:5])), key=len)[:2]

        lines = []
        for name in candidates:
            found, start = paths(here["id"], name), here["title"]
            if not found and origin and name != origin:
                found, start = next(((p, origin) for rid in self.store.find_rooms(origin)[:3]
                                     if (p := paths(rid, name))), ([], start))
            for path in found:
                lines.append(f"从{start}到{name}（{len(path)} 步）：{self.store.describe_route(path)}")
            if len(lines) >= limit:
                break
        return lines[:limit]

    def knowledge_for(self, goal: Any) -> str:
        """State-view section for the focus path; recomputed when the focus or the room changes.

        Procedures that succeeded on goals like the focus come first: in run batch 11-04 v2 Goal
        knew them but dispatched without place or method, and Action searched on its own.
        """
        query = " ".join([*(node.get("description", "") for node in goal.path), goal.instruction or ""])
        here = self.here
        place = here["title"] if here else self.place
        key = (query, here["id"] if here else place)
        if self._view_cache is None or self._view_cache[0] != key:
            focus = " ".join([goal.path[-1].get("description", "") if goal.path else "", goal.instruction or ""])
            procs = self.store.search_procedures(focus, k=2) if focus.strip() else []
            lines = _procedure_lines(procs, self.script_for)
            block = "参考做法（以前同类子目标的做法，附尝试与成功次数；以本次回执为准）：\n" + "\n".join(lines) if lines else ""
            text = self.knowledge(query, focus=focus, timing="state_view", procedures=[p["title"] for p in procs])
            # ludicorp round 2: 「爬门（up）会割颈致死」was stored after episode 2, yet episodes 3-6
            # climbed that gate: the view searched by the goal (发电机、保险丝), never by where we stood.
            # Z round 2 ludicorp 46-49: three short routes through the gateway outranked the 0.99
            # "up here slices your neck" fact and the agent climbed the gate four episodes running.
            local = _few_no_effect([f for f in self.store.search_facts(place, k=12)
                                    if not _ROUTE.search(f["text"])], 3) if place else []
            if local:
                self._record("state_view_place", place, local, [])
            here_block = (f"当前位置（{place}）的已知事实：\n" + "\n".join(f"- {f['text']}" for f in local)) if local else ""
            self._view_cache = (key, "\n".join(part for part in (self._fatal_block(), here_block, block, text) if part))
        return self._view_cache[1]

    def _fatal_block(self) -> str:
        """Actions that killed the character, shown in every view: they happen anywhere and on first use.

        Z round 2: deephome died to ``say manaz`` at step 2 and ztuu to ``take curtain`` 7 times with
        the fact stored; a lookup by place or by recent commands comes too late. pentari's ``hit elf``
        kills too early and scores when the elf is wounded, so a recorded situation bounds the warning.
        """
        fatal = [f for f in self.store.search_facts("致死", k=FATAL_SHOWN * 3) if _FATAL.search(f["text"])]
        fatal = fatal[:FATAL_SHOWN]
        if not fatal:
            return ""
        self._record("state_view_fatal", "致死", fatal, [])
        return ("本环境记录过的致死动作：在记下的同样情形里不要再做；标“有条件致死”的，只在写明能成功的情形下做，不要一概回避。\n"
                + "\n".join(f"- {f['text']}" for f in fatal))

    def _record(self, timing: str, query: str, facts: list[dict[str, Any]], routes: list[str],
                procedures: list[str] = ()) -> None:
        """What memory this run was given: retrieval log, and exposure for the assumed-fact decay."""
        self.store.mark_shown(self.run_id, [f["key"] for f in facts])
        if self.log_path is not None:
            row = {"ts": utc_now_iso(), "timing": timing, "query": query[:300], "routes": routes,
                   "procedures": list(procedures),
                   "facts": [{"text": f["text"][:200], "level": f["level"], "confidence": f["confidence"]}
                             for f in facts]}
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def knowledge(self, query: str, *, focus: str = "", max_facts: int = 12, max_guesses: int = 3,
                  timing: str = "mem_query", procedures: list[str] = ()) -> str:
        """Routes to places named in ``query`` and the most relevant world facts, by confidence.

        With ``focus`` (the current goal), facts are found for it first and the rest of the goal
        path only fills the remaining slots: the root task's words (长安、杂货铺、钓竿) used to
        outweigh what the focus was about. Unconfirmed guesses get their own few slots.
        """
        if not query.strip():
            return ""
        primary = focus.strip() or query
        first = max_facts if not focus.strip() else max_facts - FILL_FROM_PATH
        sure = _few_no_effect(self.store.search_facts(primary, k=first * 2), first)
        if len(sure) < max_facts:
            keys = {f["key"] for f in sure}
            sure = _few_no_effect(sure + [f for f in self.store.search_facts(query, k=max_facts * 2)
                                          if f["key"] not in keys], max_facts)
        unsure = _few_no_effect(self.store.search_facts(primary, k=max_guesses * 2, guesses=True), max_guesses)
        lines = self._routes(query, sure)
        self._record(timing, query, sure + unsure, lines, procedures)

        def row(fact):
            return f"- {fact['text']}（{fact['confidence']:.2f}，{fact['support']} 次运行）"

        out = []
        if lines:
            out += ["路线（按已走过的地图，“×n”表示沿该方向一直走到出口变化）：", *("- " + line for line in lines)]
        if sure:
            out += ["事实：", *map(row, sure)]
        if unsure:
            out += ["待验证（历史推测，未经确认）：", *map(row, unsure)]
        return "\n".join(out)


def _extra_steps(best: list[tuple[str, str, int]], latest: list[tuple[str, str, int]], k: int = 3) -> list[str]:
    """Procedures the latest run spent more steps on than the best run did, largest first."""
    spent: dict[str, list] = {}
    for proc_id, title, steps in latest:
        spent.setdefault(proc_id, [title, 0])[1] += steps
    for proc_id, _, steps in best:
        if proc_id in spent:
            spent[proc_id][1] -= steps
    best_ids = {proc_id for proc_id, _, _ in best}
    rows = sorted(((extra, title, pid in best_ids) for pid, (title, extra) in spent.items() if extra > 0), reverse=True)
    return [f"{title}：多 {extra} 步" + ("" if known else "（最好那次没有这一步）") for extra, title, known in rows[:k]]


def _best(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Highest score when runs report one, else the cheapest success; none for an open task."""
    scored = [r for r in runs if r["score"] is not None]
    if scored:
        return max(scored, key=lambda r: (r["score"], -r["steps"]))
    return min((r for r in runs if r["success"]), key=lambda r: r["steps"], default=None)


def _better(run: dict[str, Any], best: dict[str, Any]) -> bool:
    if best["score"] is not None:
        return run["score"] is not None and run["score"] > best["score"]
    return run["success"] and run["steps"] < best["steps"]


def _run_cost(run: dict[str, Any]) -> str:
    if run["score"] is not None:
        return f"得分 {run['score']:g}（{run['steps']} 步）"
    return f"{'成功' if run['success'] else '未完成'} {run['steps']} 步"


def _few_no_effect(facts: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """The first ``k`` facts in rank order, with at most ``NO_EFFECT_IN_VIEW`` "无效：" ones."""
    out, no_effect = [], 0
    for fact in facts:
        if _NO_EFFECT.search(fact["text"]):
            if no_effect >= NO_EFFECT_IN_VIEW:
                continue
            no_effect += 1
        out.append(fact)
        if len(out) == k:
            break
    return out


def _overlap(a: str, b: str) -> float:
    """Dice coefficient over the bigrams search already uses."""
    x, y = _terms(a), _terms(b)
    return 2 * sum((x & y).values()) / ((sum(x.values()) + sum(y.values())) or 1)


def _procedure_lines(procs: list[dict[str, Any]], script_for: Any = lambda _: None) -> list[str]:
    rows = []
    for proc in procs:
        pre = "；".join(proc["preconditions"]) or "无"
        cost = f"，成功时约 {proc['median_steps']} 步" if proc["median_steps"] is not None else ""
        record = f"{proc['tries']} 次尝试 {proc['wins']} 次成功{cost}" if proc["wins"] else f"做不通：{proc['tries']} 次尝试都没成功"
        script = script_for(proc["id"]) if proc["wins"] else None
        rows.append(f"- {proc['title']}（前置：{pre}；{record}）"
                    f"\n  关键步骤：{' → '.join(proc['key_steps'])}"
                    + (f"\n  以前跑通的脚本：{script}" if script else ""))
    return rows


class WorldQueryTool(Tool):
    """``mem_query`` over long-term world memory: deterministic search and routing, no LLM."""

    def __init__(self, memory: WorldMemory) -> None:
        self.memory = memory

    @property
    def name(self) -> str:
        return "mem_query"

    @property
    def description(self) -> str:
        return ("查询跨运行积累的世界记忆：地点路线（从当前所在房间出发）、NPC、规则、门槛等事实，"
                "附置信度。问题里写出要去的地点或 NPC 名称即可得到路线。记忆只是参考，以本次回执为准。")

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"q": {"type": "string", "description": "要查询的问题"}},
                "required": ["q"]}

    @property
    def read_only(self) -> bool:
        return True

    async def execute(self, q: str, **kwargs: Any) -> str:
        try:
            return self.memory.knowledge(q, max_facts=20, max_guesses=5) or "没有相关记忆。"
        except Exception as exc:  # noqa: BLE001 - a broken memory store must not stop the run
            logger.exception("World memory query failed")
            return f"Error: world memory query failed: {exc}"

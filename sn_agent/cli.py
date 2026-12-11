"""CLI 入口：``sn-agent``（无参数进交互 REPL）或 ``sn-agent run "任务"``（一次性执行）。"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from loguru import logger


def _add_common_args(parser: argparse.ArgumentParser, *, top: bool) -> None:
    """公共参数同时挂在顶层与 run 子命令。

    子命令用 SUPPRESS 默认值：未显式给出时不覆盖顶层解析结果
    （Python < 3.13 子解析器默认值会覆盖主解析器已设的值）。
    """
    def kw(default):
        return {"default": default if top else argparse.SUPPRESS}

    parser.add_argument("--session", help="会话 ID（默认自动生成）", **kw(None))
    parser.add_argument("--resume", action="store_true",
                        help="恢复指定会话的 working memory 与 step 编号", **kw(False))
    parser.add_argument("--model", help="覆盖配置中的模型", **kw(None))
    parser.add_argument("--provider", help="强制使用指定 provider（如 anthropic/custom/deepseek），"
                        "覆盖 model 前缀自动路由", **kw(None))
    parser.add_argument("--max-steps", type=int, help="最大步数", **kw(None))
    parser.add_argument(
        "--execution-mode", choices=["goal_action", "action_only"],
        help="执行模式；恢复会话时默认沿用原模式", **kw(None),
    )
    parser.add_argument("--goal-handoff", action="store_true",
                        help=argparse.SUPPRESS, **kw(None))  # Historical flag retained for CLI compatibility.
    parser.add_argument("--data-dir", help="运行数据根目录（默认取配置 agents.defaults.data_dir）",
                        **kw(None))


def _build_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器（独立函数便于单测参数默认值）。"""
    parser = argparse.ArgumentParser(
        prog="sn-agent",
        description="自进化智能体——无参数进入交互模式（类 codex CLI），run 子命令一次性执行",
    )
    _add_common_args(parser, top=True)
    sub = parser.add_subparsers(dest="command", required=False)

    run_p = sub.add_parser("run", help="执行任务（Goal 模式 --resume 可持续续跑；Action-only 恢复只执行一轮）")
    run_p.add_argument("task", nargs="?", default=None,
                       help="任务描述（--resume 时可省略，自动取会话原任务）")
    _add_common_args(run_p, top=False)
    run_p.add_argument("--release-stage", choices=["stable", "canary", "shadow"], default="stable", help="显式选择发布通道；canary 受试验预算约束")
    run_p.add_argument("--quiet", action="store_true", help="只输出最终答案，不展示执行过程")

    ev_p = sub.add_parser("evolve", help="离线进化：从 run 挖掘弱点并产出候选补丁")
    ev_p.add_argument("--run", dest="run_ids", action="append", default=None,
                      help="待分析的 run session ID（可多次指定）；缺省自动消费上次进化以来的新 runs")
    ev_p.add_argument("--llm-content", action="store_true",
                      help="用配置的 LLM 生成补丁内容（默认用结构化占位内容）")
    ev_p.add_argument("--min-samples", type=int, default=None, help="弱点挖掘最小样本数")
    _add_common_args(ev_p, top=False)

    loop_p = sub.add_parser(
        "evolve-loop",
        help="一键闭环：run → evolve → gate → 可选部署",
    )
    loop_p.add_argument("task", help="要执行并纳入进化闭环的任务描述")
    _add_common_args(loop_p, top=False)
    loop_p.add_argument("--verdict", choices=["pass", "fail"],
                        help="人工/外部 judge 对本次 run 的判定；缺省按 run 状态兜底")
    loop_p.add_argument("--llm-content", action="store_true",
                        help="用配置的 LLM 生成补丁内容（默认用结构化占位内容）")
    loop_p.add_argument("--min-samples", type=int, default=1,
                        help="弱点挖掘最小样本数；闭环单任务默认 1")
    loop_p.add_argument("--exam",
                        help="gate 考卷 JSONL/文本；缺省用当前任务重复采样")
    loop_p.add_argument("--scorer", default="completion",
                        help="gate 客观打分器")
    loop_p.add_argument("--seeds", type=int, default=5,
                        help="gate 配对样本数；缺省重复当前任务 5 次")
    loop_p.add_argument("--min-effect", type=float, default=0.0,
                        help="gate 接受的最小平均效应")
    loop_p.add_argument("--apply", action="store_true",
                        help="部署通过 gate 的候选；缺省 dry-run")
    loop_p.add_argument("--yes", action="store_true",
                        help="跳过部署前确认")
    loop_p.add_argument("--judge-gate", action="store_true",
                        help="gate 打分用 LLM judge 判'做对'（缺省用客观打分器判'做完'）")

    ec_p = sub.add_parser(
        "evolve-cycle",
        help="进化候选：判分→挖掘→生成→门控→暂存 shadow",
    )
    ec_p.add_argument("--run", dest="run_ids", action="append", default=None,
                      help="目标 run（可多次）；缺省=游标里的新 run")
    ec_p.add_argument("--judge", action=argparse.BooleanOptionalAction, default=True,
                      help="用 LLM judge 判分并写回（未过校准闸门时自动降级跳过）；"
                           "--no-judge 关闭")
    ec_p.add_argument("--llm-content", action=argparse.BooleanOptionalAction, default=True,
                      help="用 LLM 生成补丁内容（占位候选不可部署）；--no-llm-content 关闭")
    ec_p.add_argument("--scorer", default="completion")
    ec_p.add_argument("--exam", help="gate 考卷 JSONL；缺省取各 run 原始任务")
    ec_p.add_argument("--seeds", type=int, default=5, help="gate 考卷/配对数上限")
    ec_p.add_argument("--min-effect", type=float, default=0.0)
    ec_p.add_argument("--min-samples", type=int, default=3,
                      help="弱点挖掘最小样本；默认 3（单局仍产 intra_run_stall）")
    ec_p.add_argument("--auto", action="store_true",
                      help="候选自动放行（不逐个确认）；只有 gate 证明更差才拦")
    ec_p.add_argument("--yes", action="store_true", help="全自动放行（等价 --auto）")
    ec_p.add_argument("--rollback", action="store_true",
                      help="撤销上次进化部署，stable 指针退回（出问题一键回滚）")
    _add_common_args(ec_p, top=False)

    cal_p = sub.add_parser("calibrate", help="judge 人类校准：对照标注数据集算一致率")
    cal_p.add_argument("--dataset", default=None,
                       help="标注 JSONL 路径（默认 <data-dir>/eval/calibration.jsonl）")
    cal_p.add_argument("--threshold", type=float, default=0.85, help="一致率达标阈值")
    _add_common_args(cal_p, top=False)

    lb_p = sub.add_parser("label", help="交互式标注最近 run，攒 judge 校准集")
    lb_p.add_argument("--dataset", default=None,
                      help="标注 JSONL 路径（默认 <data-dir>/eval/calibration.jsonl）")
    lb_p.add_argument("--limit", type=int, default=30, help="最多展示多少条待标注 run")
    _add_common_args(lb_p, top=False)

    jr_p = sub.add_parser("judge-runs", help="离线批量 judge：对 run 判分并写回 session.json")
    jr_p.add_argument("--run", dest="run_ids", action="append", default=None,
                      help="run session ID（可多次指定）；缺省=全部有 session.json 的 runs")
    jr_p.add_argument("--force", action="store_true", help="已有同版本判定的也重判")
    _add_common_args(jr_p, top=False)

    ex_p = sub.add_parser("exam-build", help="从历史 runs 抽样构建 gate 考卷（train/frozen 隔离）")
    ex_p.add_argument("--train-size", type=int, default=5, help="train 考卷条数（日常 gate 用）")
    ex_p.add_argument("--frozen-size", type=int, default=3,
                      help="frozen 考卷条数（仅 promote 前跑，防过拟合）")
    _add_common_args(ex_p, top=False)

    rm_p = sub.add_parser("rules-metrics", help="诊断已部署规则的曝光与 Rate₁")
    rm_p.add_argument("--run", dest="run_ids", action="append", default=None,
                      help="用于度量的 run（可多次指定）；缺省=全部 runs")
    _add_common_args(rm_p, top=False)

    ver_p = sub.add_parser("versions", help="版本-指标面板：进化部署时间线 + 各版本真实运行指标")
    ver_p.add_argument("--diagnostics", action="store_true", help="输出指标区分度及进化治理状态")
    _add_common_args(ver_p, top=False)

    mine_p = sub.add_parser(
        "mine",
        help="挖掘执行轨迹、transcript 与运行日志：传统模式 + 可选 LLM 证据化归纳",
    )
    mine_p.add_argument("--run", dest="run_ids", action="append", default=None,
                        help="待分析 run（可多次指定）；缺省分析全部有效 run")
    mine_p.add_argument("--output-dir", default=None,
                        help="结果根目录（默认 <data-dir>/mining/<timestamp>/）")
    mine_p.add_argument("--llm", action=argparse.BooleanOptionalAction, default=True,
                        help="使用配置的 evolver LLM 做证据化语义归纳；--no-llm 关闭")
    _add_common_args(mine_p, top=False)

    dep_p = sub.add_parser("deploy",
                           help="进化发布：客观 gate 打分 → 应用补丁 → 版本落盘（默认 dry-run）")
    dep_p.add_argument("--run", dest="run_ids", action="append",
                       help="取候选/默认考卷的 run session ID（可多次指定）")
    dep_p.add_argument("--candidates",
                       help="候选补丁 JSONL 路径（默认 <data_dir>/evolver/candidates.jsonl）")
    dep_p.add_argument("--exam",
                       help="考卷任务来源 JSONL（每行含 task 字段或纯文本）；默认取各 run 的原始任务")
    dep_p.add_argument("--scorer", default="completion",
                       help="客观打分器（都不需要标注）")
    dep_p.add_argument("--seeds", type=int, default=5,
                       help="考卷任务数上限（gate 会真跑 2×该数 次）；符号检验 α=0.05 需≥5 连胜才可能通过")
    dep_p.add_argument("--min-effect", type=float, default=0.0, help="gate 接受的最小平均效应")
    dep_p.add_argument("--apply", action="store_true",
                       help="过 gate 后真正落地补丁（默认 dry-run 只打分）")
    dep_p.add_argument("--rollback", action="store_true", help="撤销最近一次部署并回退版本")
    dep_p.add_argument("--recheck", action="store_true",
                       help="对最近一次部署做 label-free 配对复测，退化则回滚")
    dep_p.add_argument("--recheck-tolerance", type=float, default=0.0,
                       help="复测提升下滑超过该容差才判退化（默认 0.0）")
    dep_p.add_argument("--promote", choices=["canary", "stable"],
                       help="把最近一次发布晋级到 canary/stable；存在 frozen 考卷时先过 frozen 闸门")
    dep_p.add_argument("--skip-frozen", action="store_true",
                       help="晋级时跳过 frozen 考卷闸门（不建议）")
    dep_p.add_argument("--judge-gate", action="store_true",
                       help="gate 打分用 LLM judge 判'做对'（缺省用客观打分器判'做完'）")
    dep_p.add_argument("--yes", action="store_true", help="跳过应用/回滚前的人工确认")
    _add_common_args(dep_p, top=False)
    res_p = sub.add_parser("resources", help="外部资源租约：查看占用与解除冲突暂停")
    res_p.add_argument("action", choices=["status", "resume"], help="status 列出租约；resume 解除冲突暂停")
    res_p.add_argument("resource_key", nargs="?", help="resume 时必填：要解除暂停的资源键")
    _add_common_args(res_p, top=False)

    dash_p = sub.add_parser("goal-dashboard", help="实时监控指定session的目标树与状态变化")
    dash_p.add_argument("target_session", help="要监控的session ID")
    dash_p.add_argument("--host", default="127.0.0.1")
    dash_p.add_argument("--port", type=int, default=8787)
    _add_common_args(dash_p, top=False)

    return parser


def _configure_windows_stdio() -> None:
    """Force UTF-8 stdout/stderr on Windows so Chinese logs and Rich glyphs do not fail under GBK."""
    if sys.platform != "win32":
        return
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    _configure_windows_stdio()
    args = _build_parser().parse_args(argv)

    if args.resume and not args.session:
        print("错误：--resume 需要同时指定 --session", file=sys.stderr)
        return 2

    # 引导层注册内置环境适配器：核心不反向依赖 environments 包，
    # 由应用入口决定装哪些。未命中 detect 的任务不会安装任何东西。
    import sn_agent.environments  # noqa: F401
    from sn_agent.config.loader import load_config, resolve_config_env_vars

    config = resolve_config_env_vars(load_config())
    _setup_file_logging(_resolve_data_dir(args, config))
    if args.model:
        config.agents.defaults.model = args.model
    if getattr(args, "provider", None):
        from sn_agent.runtime.providers.registry import PROVIDERS, find_by_name

        if args.provider != "auto" and find_by_name(args.provider) is None:
            names = ", ".join(spec.name for spec in PROVIDERS)
            print(f"错误：未知 provider '{args.provider}'。可选：{names}", file=sys.stderr)
            return 2
        config.agents.defaults.provider = args.provider

    if args.resume:
        # session 不存在时立即报错（避免静默新建导致进度没接上）
        error = _validate_resume_session(
            Path(_resolve_data_dir(args, config)) / "runs", args.session
        )
        if error:
            print(error, file=sys.stderr)
            return 2

    if args.command == "run":
        return _run(args, config)
    if args.command == "evolve":
        return _evolve(args, config)
    if args.command == "evolve-loop":
        return _evolve_loop(args, config)
    if args.command == "evolve-cycle":
        return _evolve_cycle(args, config)
    if args.command == "calibrate":
        return _calibrate(args, config)
    if args.command == "label":
        return _label(args, config)
    if args.command == "judge-runs":
        return _judge_runs(args, config)
    if args.command == "exam-build":
        return _exam_build(args, config)
    if args.command == "rules-metrics":
        return _rules_metrics(args, config)
    if args.command == "versions":
        return _versions_panel(args, config)
    if args.command == "mine":
        return _mine(args, config)
    if args.command == "deploy":
        return _deploy(args, config)
    if args.command == "resources":
        return _resources(args)
    if args.command == "goal-dashboard":
        from sn_agent.runtime.goal_dashboard import main as dashboard_main

        run_dir = Path(_resolve_data_dir(args, config)) / "runs" / args.target_session
        if not run_dir.is_dir():
            print(f"错误：session不存在：{args.target_session}", file=sys.stderr)
            return 2
        return dashboard_main([
            str(run_dir), "--host", args.host, "--port", str(args.port),
        ])

    from sn_agent.repl import repl_main

    return repl_main(
        config,
        session_id=args.session,
        resume=args.resume,
        data_dir=args.data_dir,
        max_steps=args.max_steps,
        execution_mode=args.execution_mode,
    )


def _validate_resume_session(runs_root: Path, session_id: str) -> str | None:
    """校验 --resume 的 session 目录存在；不存在则返回含候选列表的错误信息。"""
    if (runs_root / session_id).is_dir():
        return None
    from sn_agent.runtime.trace import is_valid_run_dir

    candidates: list[str] = []
    if runs_root.is_dir():
        candidates = sorted(
            (d.name for d in runs_root.iterdir() if is_valid_run_dir(d)), reverse=True
        )[:5]
    hint = ("最近可用会话：\n  " + "\n  ".join(candidates)) if candidates else "（无历史会话）"
    return (f"错误：会话 '{session_id}' 不存在，--resume 已中止（避免静默新建会话）。\n{hint}")


def _load_session_meta(runs_root: Path, session_id: str) -> dict:
    """读取 run 的 session.json 元信息；缺失或损坏时返回空 dict。"""
    import json

    path = runs_root / session_id / "session.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _build_continuation_task(top_goal: str, last_final: str | None, round_no: int) -> str:
    """构造续跑回合的任务文本：顶层目标 + 上回合收尾结论 + 复用/换法要求。"""
    final = (last_final or "").strip() or "（上一回合无收尾结论）"
    if len(final) > 800:
        final = final[:800] + "…（已截断）"
    return (
        f"[连续任务 · 第 {round_no} 回合] 顶层目标（尚未完成，继续推进）：{top_goal}\n"
        f"上一回合收尾结论：\n{final}\n"
        "要求：基于 [TASK STATE] 中已核验的当前任务事实继续推进；"
        "优先复用已验证路线与结论，避免重复探索；上一回合的卡点要换用不同机制，而非重复原动作。"
    )


def _external_task_lifecycle(run_dir: Path) -> str | None:
    """Return running/terminal for persisted generic tool lifecycles, else None."""
    import json

    try:
        payload = json.loads((run_dir / "external_tasks.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    tasks = payload.get("tasks") if isinstance(payload, dict) else None
    if not isinstance(tasks, list) or not tasks:
        return None
    unfinished = {"running", "active", "pending"}
    return "running" if any(
        isinstance(task, dict)
        and str(task.get("status", "")).lower() in unfinished
        for task in tasks
    ) else "terminal"


def _completed_goal_handoff(run_dir: Path) -> bool:
    """Return whether a persisted Goal run is idle after Root completion."""
    import json

    try:
        payload = json.loads((run_dir / "action_handoff.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return False
    review = payload.get("latest_review")
    return (
        str(payload.get("state") or "") in {"idle", "completed"}
        and isinstance(review, dict)
        and review.get("kind") == "completed_root"
    )


def _sediment_run_memory(args, config, session_id: str) -> None:
    """run 结束后的判分、哨兵与自动进化（失败不影响退出码）。"""
    evolution_cfg = getattr(config, "evolution", None)
    if not getattr(evolution_cfg, "enable", False):
        return
    from sn_agent.eval.judge_runs import auto_judge_run
    from sn_agent.evolver.auto_cycle import auto_cycle_if_due
    from sn_agent.evolver.sentinel import run_end_sentinel

    data_dir = _resolve_data_dir(args, config)
    # 先判分：后续沉淀/哨兵/进化环节都能看到本 run 的 fitness
    judge_note = auto_judge_run(session_id, data_dir, config)
    if judge_note:
        print(f"[{judge_note}]", file=sys.stderr)
    warning = run_end_sentinel(session_id, data_dir, config)
    if warning:
        print(warning, file=sys.stderr)
    cycle_note = auto_cycle_if_due(data_dir, config)
    if cycle_note:
        print(f"[{cycle_note}]", file=sys.stderr)


def _run(args: argparse.Namespace, config) -> int:
    from sn_agent.runtime.agent import run_task
    from sn_agent.terminal_ui import interactive_terminal_available

    runs_root = Path(_resolve_data_dir(args, config)) / "runs"
    saved_meta = _load_session_meta(runs_root, args.session) if args.resume else {}
    execution_mode = getattr(args, "execution_mode", None) or saved_meta.get("execution_mode") or "goal_action"
    if args.resume and getattr(args, "execution_mode", None) is not None:
        saved_mode = saved_meta.get("execution_mode") or "goal_action"
        if execution_mode != saved_mode:
            print(f"错误：会话模式是 {saved_mode}，不能按 {execution_mode} 恢复", file=sys.stderr)
            return 2
    completed_resume = False
    if args.resume and not args.task and execution_mode == "goal_action":
        import json

        run_dir = Path(_resolve_data_dir(args, config)) / "runs" / args.session
        path = run_dir / "action_handoff.json"
        if path.exists():
            # An omitted task is a request to resume, not an answer to an Ask.
            # Do not feed the saved root text back as a fabricated user reply.
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("state") == "waiting_for_user":
                question = (state.get("pending_ask") or {}).get("question", "Goal 正在等待用户答复")
                print(question)
                print("请在交互模式回答，或将实际答复作为 run 的任务参数传入。", file=sys.stderr)
                return 0
            completed_resume = _completed_goal_handoff(run_dir)

    if args.resume and not args.task and execution_mode == "action_only" and saved_meta.get("status") in {"completed", "objective_completed"}:
        print("Action 会话已结束；请显式传入新任务。")
        return 0

    if not args.quiet and interactive_terminal_available() and getattr(args, "release_stage", "stable") == "stable":
        return _run_interactive(args, config)

    if completed_resume:
        print("会话当前处于空闲状态；请显式传入新目标以开始下一轮。")
        return 0

    hook = None
    if not args.quiet:
        from sn_agent.console import ConsoleHook

        hook = ConsoleHook()

    if not args.resume:
        if not args.task:
            print("错误：需要提供任务描述（仅 --resume 可省略）", file=sys.stderr)
            return 2
        result = asyncio.run(run_task(
            args.task,
            config=config,
            session_id=args.session,
            resume=False,
            release_stage=getattr(args, "release_stage", "stable"),
            data_dir=args.data_dir,
            max_steps=args.max_steps,
            hook=hook,
            enable_goal_dashboard=not args.quiet,
            execution_mode=execution_mode,
        ))

        # Goal terminal reports are produced after the Action runner's final
        # hook, so ConsoleHook has not rendered them.
        if result.final_content and (
            args.quiet or result.stop_reason in {"conversation_reply", "goal_completed"}
        ):
            print(result.final_content)
        print(f"\n[session {result.session_id} | steps {result.steps} | {result.stop_reason}"
              f" | task {result.task_outcome}"
              f" | run_dir {result.run_dir}]", file=sys.stderr)
        if result.steps > 0:
            _sediment_run_memory(args, config, result.session_id)
        return 0 if result.error is None else 1

    # --resume：持续回合循环——每当模型收尾，沉淀记忆并立即续起下一回合，
    # 直到 Ctrl+C / 出错 / 连续空转才停（连续性由 CLI 外层提供，执行内核不变）
    meta = saved_meta
    top_goal = (args.task or str(meta.get("task") or "")).strip()
    if not top_goal:
        print(f"错误：会话 {args.session} 的 session.json 缺少 task 字段，"
              "请显式提供任务描述", file=sys.stderr)
        return 2
    if execution_mode == "action_only":
        result = asyncio.run(run_task(
            top_goal,
            config=config, session_id=args.session, resume=True,
            release_stage=getattr(args, "release_stage", "stable"),
            data_dir=args.data_dir, max_steps=args.max_steps, hook=hook,
            enable_goal_dashboard=False, execution_mode=execution_mode,
        ))
        if result.final_content and args.quiet:
            print(result.final_content)
        print(f"\n[session {result.session_id} | steps {result.steps} | {result.stop_reason}"
              f" | task {result.task_outcome} | run_dir {result.run_dir}]", file=sys.stderr)
        if result.steps > int(meta.get("steps") or 0):
            _sediment_run_memory(args, config, result.session_id)
        return 0 if result.error is None else 1
    prev_total_steps = int(meta.get("steps") or 0)
    task_text = top_goal
    round_no = 1
    idle_rounds = 0
    run_dir = runs_root / args.session
    tracked_external_task = _external_task_lifecycle(run_dir) == "running"
    try:
        while True:
            result = asyncio.run(run_task(
                task_text,
                config=config,
                session_id=args.session,
                resume=True,
                release_stage=getattr(args, "release_stage", "stable"),
                data_dir=args.data_dir,
                max_steps=args.max_steps,
                hook=hook,
                enable_goal_dashboard=not args.quiet,
                execution_mode=execution_mode,
            ))
            if result.final_content and (
                args.quiet or result.stop_reason in {"conversation_reply", "goal_completed"}
            ):
                print(result.final_content)
            round_steps = max(result.steps - prev_total_steps, 0)
            prev_total_steps = result.steps
            print(f"\n[round {round_no} | session {result.session_id}"
                  f" | +{round_steps} steps (total {result.steps})"
                  f" | {result.stop_reason} | task {result.task_outcome}"
                  f" | run_dir {result.run_dir}]", file=sys.stderr)
            if round_steps > 0:
                _sediment_run_memory(args, config, result.session_id)
            if result.error is not None:
                print(f"[回合 {round_no} 出错，续跑中止：{result.error}]", file=sys.stderr)
                return 1
            if result.stop_reason == "conversation_reply" or (run_dir / "action_handoff.json").exists():
                # The Goal control plane owns continuation and Ask boundaries.
                # Never turn the legacy CLI loop into an automatic user reply or
                # a fresh budget after a Goal pause/completion.
                return 0
            lifecycle = _external_task_lifecycle(run_dir)
            if lifecycle == "running":
                tracked_external_task = True
            elif lifecycle == "terminal" and tracked_external_task:
                print("[外部长期任务已结束，连续续跑自动停止]", file=sys.stderr)
                return 0
            # 防空转：连续 2 回合零步数推进说明模型不再行动，避免死循环空烧 LLM
            idle_rounds = idle_rounds + 1 if round_steps == 0 else 0
            if idle_rounds >= 2:
                print("[连续 2 回合无步数推进，疑似空转，续跑停止]", file=sys.stderr)
                return 0
            round_no += 1
            task_text = _build_continuation_task(top_goal, result.final_content, round_no)
    except KeyboardInterrupt:
        print(f"\n[人工停止：已完成 {round_no - 1} 个完整回合 | session {args.session}"
              " | 可随时 --resume 继续]", file=sys.stderr)
        return 130


def _run_interactive(args: argparse.Namespace, config) -> int:
    """TTY run shares the persistent editor and a single event loop with the REPL."""
    from sn_agent.repl import _interactive_async

    runs_root = Path(_resolve_data_dir(args, config)) / "runs"
    meta = _load_session_meta(runs_root, args.session) if args.resume else {}
    execution_mode = getattr(args, "execution_mode", None) or meta.get("execution_mode") or "goal_action"
    completed_resume = (
        args.resume
        and not args.task
        and execution_mode == "goal_action"
        and _completed_goal_handoff(runs_root / args.session)
    )
    top_goal = (args.task or ("" if completed_resume else str(meta.get("task") or ""))).strip()
    if not top_goal and not completed_resume:
        print("错误：需要提供任务描述（--resume 时可使用会话原任务）", file=sys.stderr)
        return 2
    previous_steps = int(meta.get("steps") or 0)
    round_no, idle_rounds = 1, 0
    tracked_external = args.resume and _external_task_lifecycle(runs_root / args.session) == "running"

    def continuation(result):
        nonlocal previous_steps, round_no, idle_rounds, tracked_external
        if execution_mode == "action_only":
            return None
        if result.stop_reason == "conversation_reply":
            return None
        round_steps = max(0, result.steps - previous_steps)
        previous_steps = result.steps
        lifecycle = _external_task_lifecycle(result.run_dir)
        if lifecycle == "running":
            tracked_external = True
        elif lifecycle == "terminal" and tracked_external:
            print("[外部长期任务已结束，连续续跑停止]")
            return None
        idle_rounds = idle_rounds + 1 if round_steps == 0 else 0
        if idle_rounds >= 2:
            print("[连续 2 回合无步数推进，续跑停止]")
            return None
        round_no += 1
        return _build_continuation_task(top_goal, result.final_content, round_no)

    return asyncio.run(_interactive_async(
        config, session_id=args.session, resume=args.resume, data_dir=args.data_dir,
        max_steps=args.max_steps,
        initial=top_goal or None,
        initial_is_task=bool(args.task) or (args.resume and execution_mode == "action_only"),
        exit_when_idle=False,
        continuation=continuation if args.resume and top_goal else None,
        execution_mode=execution_mode,
    ))


def _resources(args) -> int:
    """资源租约的管理入口。

    裁决必须走运行时管理入口，不暴露给 Goal/Action 的普通工具——否则模型可以
    自己写控制文件解除暂停，冲突暂停也就失去意义。
    """
    from sn_agent.runtime.resource import list_leases, read_lease, resume_lease
    from sn_agent.runtime.resource.lease import DEFAULT_LEASE_ROOT

    if args.action == "status":
        records = list_leases(DEFAULT_LEASE_ROOT)
        if not records:
            print("当前没有任何资源租约记录。")
            return 0
        for item in records:
            print(
                f"{item.resource_key}\n"
                f"  状态={item.state} 代次={item.generation} 模式={item.access_mode}\n"
                f"  持有者={item.owner_run or '<未记录>'} pid={item.pid} 取得于={item.acquired_at}"
                + (f"\n  原因={item.reason}" if item.reason else "")
            )
        return 0

    if not args.resource_key:
        print("错误：resume 需要指定 resource_key（可用 resources status 查看）", file=sys.stderr)
        return 2
    before = read_lease(DEFAULT_LEASE_ROOT, args.resource_key)
    if before is None:
        print(f"错误：没有该资源的租约记录：{args.resource_key}", file=sys.stderr)
        return 2
    after = resume_lease(DEFAULT_LEASE_ROOT, args.resource_key)
    if before.state == after.state:
        print(f"资源未处于冲突暂停，无需解除（当前状态={after.state}）。")
        return 0
    print(f"已解除冲突暂停：{after.resource_key}（状态={after.state}）")
    return 0


def _resolve_data_dir(args, config) -> str:
    return args.data_dir or config.agents.defaults.data_dir


def _setup_file_logging(data_dir: str) -> None:
    """运行日志落盘（旁路 sink：stderr 输出不变，失败静默不影响任务）。

    离线可据此统计 warning/error 分布（如 auto_cycle 失败原因），不再依赖终端滚屏。
    """
    try:
        from loguru import logger

        logger.add(
            Path(data_dir) / "logs" / "sn_agent_{time:YYYYMMDD}.log",
            rotation="20 MB",
            retention="14 days",
            # DEBUG 起收，但只额外放行带 diag 标记的诊断记录：这类问题（LLM 协议
            # 判错、重试链）事后只能靠日志复盘，而它们不该刷到终端上——两个 stderr
            # sink 都是 INFO，DEBUG 天然不会露出去。其余无关的 debug 仍被挡住。
            level="DEBUG",
            filter=lambda record: (
                record["level"].no >= 20 or bool(record["extra"].get("diag"))
            ),
            enqueue=True,
            encoding="utf-8",
        )
    except Exception:
        pass


def _evolve(args, config) -> int:
    from functools import partial

    from sn_agent.evolver.pipeline import run_evolution

    content_fn = None
    if getattr(args, "llm_content", False):
        import asyncio

        from sn_agent.evolver.llm_backends import llm_generate_patch_content
        from sn_agent.runtime.providers.factory import make_evolver_provider

        provider, model = make_evolver_provider(config)
        _gen = partial(llm_generate_patch_content, provider, model)
        content_fn = lambda attr, evidence="": asyncio.run(_gen(attr, evidence))  # noqa: E731

    kwargs = {}
    if getattr(args, "min_samples", None) is not None:
        kwargs["min_samples"] = args.min_samples
    summary = run_evolution(
        args.run_ids, _resolve_data_dir(args, config), content_fn=content_fn,
        stateful_task_types=tuple(config.evolution.stateful_task_types), **kwargs
    )
    if args.run_ids is None:
        consumed = summary.get("run_ids", [])
        print(f"游标模式：消费新 run {len(consumed)} 个"
              + (f"（{', '.join(consumed)}）" if consumed else "（无新 run）"))
    print(f"观察：{summary['observations']} 条 | 弱点：{len(summary['weaknesses'])}"
          f" | 候选补丁：{len(summary['candidates'])} → {summary['candidates_path']}"
          + (f" | 去重跳过 {summary['deduped_candidates']}" if summary.get("deduped_candidates") else ""))
    for w in summary["weaknesses"]:
        print(f"  弱点 {w['weakness_id']}: {w['category']}"
              f" 失败率={w['failure_rate']:.2f} 样本={w['sample_count']}")
    for c in summary["candidates"]:
        print(f"  候选 {c['candidate_id']} → {c['target_asset_type']}: {c['content'][:80]}")
    if summary["proposed_release"]:
        rel = summary["proposed_release"]
        print(f"待发布版本（未过 gate/未部署）：{rel['base_version']} → {rel['version']}")
    return 0


def _evolve_loop(args, config) -> int:
    from functools import partial

    from sn_agent.evolver.closed_loop import load_exam_tasks, run_evolution_loop
    from sn_agent.evolver.scoring import SCORERS

    if args.apply and not args.yes:
        resp = input("将部署所有通过 gate 的候选。确认? [y/N] ")
        if resp.strip().lower() not in ("y", "yes"):
            print("已取消")
            return 1

    content_fn = None
    if getattr(args, "llm_content", False):
        import asyncio

        from sn_agent.evolver.llm_backends import llm_generate_patch_content
        from sn_agent.runtime.providers.factory import make_evolver_provider

        provider, model = make_evolver_provider(config)
        _gen = partial(llm_generate_patch_content, provider, model)
        content_fn = lambda attr, evidence="": asyncio.run(_gen(attr, evidence))  # noqa: E731

    exam_tasks = load_exam_tasks(args.exam) if args.exam else None
    scorer = SCORERS[args.scorer]
    result = run_evolution_loop(
        args.task,
        config=config,
        session_id=args.session,
        data_dir=args.data_dir,
        max_steps=args.max_steps,
        verdict=args.verdict,
        min_samples=args.min_samples,
        content_fn=content_fn,
        exam_tasks=exam_tasks,
        seeds=args.seeds,
        scorer=scorer,
        judge=_make_judge(config) if args.judge_gate else None,
        min_effect=args.min_effect,
        apply=args.apply,
    )

    task_result = result.task_result
    print(f"任务 run：{task_result.session_id} | {task_result.stop_reason}"
          f" | task={task_result.task_outcome}"
          f" | steps={task_result.steps} | run_dir={task_result.run_dir}")
    print(f"评测：{result.evaluation.verdict} | {result.evaluation.evaluator}"
          f"@{result.evaluation.evaluator_version}")
    print(f"进化：观察 {result.evolution_summary['observations']} 条"
          f" | 弱点 {len(result.evolution_summary['weaknesses'])}"
          f" | 候选 {len(result.evolution_summary['candidates'])}")
    print(f"gate 考卷：{len(result.exam_tasks)} 条 | 打分器 {args.scorer}")

    for item in result.candidates:
        c = item.candidate
        if not item.applicable:
            print(f"  跳过 {c.candidate_id}（{item.skipped_reason}）")
            continue
        assert item.gate is not None
        status = "接受" if item.gate.accepted else "拒绝"
        suffix = f" | deployed={item.deployed_version}" if item.deployed else ""
        print(f"  候选 {c.candidate_id}[{c.target_asset_type}] → gate {status}："
              f"{item.gate.detail}{suffix}")

    if not args.apply:
        print(f"dry-run：{result.accepted_count} 个候选过 gate（未落地）。加 --apply 部署。")
        return 0 if task_result.error is None else 1
    if result.deployed_count == 0:
        print("无候选部署", file=sys.stderr)
        return 1
    print(f"已部署 {result.deployed_count} 个候选。")
    return 0 if task_result.error is None else 1


class _ReplayBudgetError(Exception):
    """回放超出时长/调用预算——转弃权，不阻塞进化循环。"""


class _ReplayBudget:
    """回放预算计数器：任一维度超限即抛 _ReplayBudgetError。"""

    def __init__(self, *, max_seconds: float, max_calls: int) -> None:
        self.max_seconds = max_seconds
        self.max_calls = max_calls
        self.calls = 0
        self._started = time.monotonic()

    def consume(self) -> None:
        self.calls += 1
        if self.calls > self.max_calls:
            raise _ReplayBudgetError(f"LLM 调用超过 {self.max_calls} 次")
        elapsed = time.monotonic() - self._started
        if elapsed > self.max_seconds:
            raise _ReplayBudgetError(f"耗时超过 {self.max_seconds:.0f}s")


def _budgeted_decider_factory(factory, budget: _ReplayBudget):
    """包装单步决策器工厂，使每次决策都计入预算。

    批量入口（decide_many）必须一并包装，否则并发回放整段绕过护栏。整批**先扣后发**：
    预算不够就在发请求之前抛，不做注定要丢弃的半截工作。
    """

    def wrapped_factory(candidate_content):
        decide = factory(candidate_content)

        def decide_with_budget(step):
            budget.consume()
            return decide(step)

        decide_many = getattr(decide, "decide_many", None)
        if decide_many is not None:
            def decide_many_with_budget(steps):
                steps = list(steps)
                for _ in steps:
                    budget.consume()
                return decide_many(steps)

            decide_with_budget.decide_many = decide_many_with_budget
        return decide_with_budget

    wrapped_factory.cache_namespace = getattr(factory, "cache_namespace", str(id(factory)))
    return wrapped_factory


def _pick_gate_segments(library, segment_ids: list[str], max_segments: int) -> list[str]:
    """抽样参与配对检验的 segment：取步数最少的若干段。

    步数直接等于 LLM 调用数，取短段是在固定预算下换取更多配对样本（符号检验的
    统计力来自**段数**而非步数）。按 (步数, id) 排序保证确定性——整轮所有候选拿到
    同一批段，baseline 缓存才成立。
    """
    if max_segments <= 0 or len(segment_ids) <= max_segments:
        return segment_ids

    def steps_of(sid: str) -> int:
        try:
            return len(library.get(sid).steps)
        except Exception:  # noqa: BLE001 - 取不到步数的段排到最后，不影响主流程
            return 1 << 30

    return sorted(sorted(segment_ids, key=steps_of)[:max_segments])


def _stateful_replay_gate(cand, *, config, data_dir, scorer, min_effect,
                          baseline_cache=None, capacity_state=None):
    """有状态任务的 gate（P2⑧）：真跑配对不可靠，用录制 segment 离线 replay 终审。

    从真实 run 采集该 task_type 的 segment replay；无录制数据时保持原弃权语义
    （不放行，转人工）。回放决策由 LLM 单步决策器产出（成本 = 每步一次调用）。

    ``baseline_cache``：整轮共用的 baseline 回放结果缓存，由调用方持有以跨候选存活。
    """
    from sn_agent.evolver.gate_runner import run_two_level_gate
    from sn_agent.evolver.llm_backends import make_llm_step_decider
    from sn_agent.evolver.replay_library import collect_replays
    from sn_agent.evolver.validation_gate import ValidationResult
    from sn_agent.runtime.providers.factory import make_evolver_provider

    library = collect_replays(data_dir, task_type=cand.target_hint)
    segment_ids = library.segment_ids()
    if not segment_ids:
        return ValidationResult(
            False, "abstain_stateful_no_replay", 0, 0.0, 0, 0, 0, 1.0,
            detail=f"有状态任务 {cand.target_hint}：无录制 segment 可回放，转人工裁决",
        )
    cfg = config.evolution.replay_gate
    picked = _pick_gate_segments(library, segment_ids, cfg.max_segments)
    if len(picked) < len(segment_ids):
        logger.info("replay gate 抽样 segment：{}/{}", len(picked), len(segment_ids))
    from sn_agent.evolver.deployer import bundle_hash, channel_version
    expected_calls = 2 * sum(len(library.get(sid).steps) for sid in picked)
    while picked and expected_calls > cfg.max_calls:
        picked.remove(max(picked, key=lambda sid: len(library.get(sid).steps)))
        expected_calls = 2 * sum(len(library.get(sid).steps) for sid in picked)
    if not picked or any(
        not getattr(step, "decision_context", None) for sid in picked for step in library.get(sid).steps
    ):
        return ValidationResult(False, "abstain_replay_preflight", 0, 0, 0, 0, 0, 1,
                                detail="预算不足或缺少动作前上下文", evidence_level="none")
    # 预算护栏：回放是「每步一次 LLM 调用 × baseline/candidate 两轮」，无界时
    # 一次挂起就能拖死整个进化循环（实测：卡在第 2 个候选 54 分钟、0 部署）。
    # 超限即弃权——与 gate 既有纪律一致（只拦「证明更差」，弃权乐观放行）。
    budget = _ReplayBudget(
        max_seconds=cfg.max_seconds,
        max_calls=cfg.max_calls,
    )
    factory = _budgeted_decider_factory(
        make_llm_step_decider(*make_evolver_provider(config),
                              concurrency=cfg.concurrency,
                              capacity_state=capacity_state),
        budget,
    )
    factory.cache_namespace += ":" + str(bundle_hash(data_dir, channel_version(data_dir, "stable")))
    try:
        decision, _l1 = run_two_level_gate(
            cand.content, [], config=config, data_dir=data_dir, scorer=scorer,
            replay_library=library, replay_segment_ids=picked,
            decider_factory=factory, stateful=True, min_effect=min_effect,
            baseline_cache=baseline_cache if cfg.cache_baseline else None,
        )
    except _ReplayBudgetError as exc:
        logger.warning("replay gate 超预算，转弃权放行：{}", exc)
        return ValidationResult(
            False, "abstain_stateful_budget", 0, 0.0, 0, 0, 0, 1.0,
            detail=f"有状态任务 {cand.target_hint}：回放超预算（{exc}），弃权交回滚兜底",
        )
    except Exception as exc:  # noqa: BLE001 - gate 是尽力而为的顾问，不能拖垮进化链
        # 上游网关重试耗尽等任何失败都只该让这一个候选弃权。实测：一次
        # upstream_error 让 RuntimeError 穿透，整轮进化崩在收尾前——已部署的规则留下了，
        # 游标却没推进、维护步骤没跑。
        logger.warning("replay gate 执行失败，转弃权放行：{}", exc)
        return ValidationResult(
            False, "abstain_stateful_error", 0, 0.0, 0, 0, 0, 1.0,
            detail=f"有状态任务 {cand.target_hint}：回放失败（{exc}），弃权交回滚兜底",
        )
    return decision


def _run_rule_maintenance(data_dir, config, on_step) -> None:
    """度量已部署 Coord 规则并淘汰失活项（无度量样本时不做任何迁移）。

    自身失败只告警不外抛：它跑在 finally 里，抛出会**掩盖**进化循环的原始异常，
    让真正的故障原因消失在栈里。
    """
    from sn_agent.evolver.rule_metrics import measure_deployed_rules

    try:
        report = measure_deployed_rules(data_dir, allow_transitions=False, allow_retirement=False)
    except Exception as exc:  # noqa: BLE001 - 见 docstring
        logger.warning("规则维护失败（不影响本轮结论）：{}", exc)
        return
    if report.removed_chunk_ids:
        on_step("维护", f"已淘汰失活规则并摘除：{report.removed_chunk_ids}")


def _evolve_cycle(args, config) -> int:
    """进化候选：判分→挖掘→生成→门控→暂存 shadow。"""
    import asyncio
    from functools import partial

    from sn_agent.evolver.cycle import run_evolution_cycle
    from sn_agent.evolver.gate_runner import run_gate
    from sn_agent.evolver.scoring import SCORERS

    data_dir = _resolve_data_dir(args, config)
    workspace = config.agents.defaults.workspace
    scorer = SCORERS[args.scorer]
    judge = _make_judge(config) if args.judge else None

    # 一键回滚：撤销上次进化部署，stable 指针随之退回
    if getattr(args, "rollback", False):
        from sn_agent.evolver import deployer

        entry = deployer.rollback(data_dir)
        if entry is None:
            print("无可回滚的部署记录", file=sys.stderr)
            return 1
        print(f"已回滚：{entry.get('version_after')} → {entry.get('version_before')}"
              f"（撤销 {str(entry.get('candidate_id'))[:50]}），下次 run 恢复原状态。")
        return 0

    # 关键步骤展示
    _n = {"i": 0}
    def on_step(phase: str, detail: str) -> None:
        _n["i"] += 1
        print(f"[{_n['i']}] {phase}：{detail}")

    # 进化前发现新增轨迹；无新 run 直接返回——再次执行本命令即只消费新增轨迹。
    run_ids = args.run_ids
    from sn_agent.evolver.cycle import pending_cycle_path

    has_pending_cycle = pending_cycle_path(data_dir).exists()
    if run_ids is None and not has_pending_cycle:
        from sn_agent.evolver.state import EvolverState, discover_new_runs
        run_ids = discover_new_runs(data_dir, EvolverState.load(data_dir))
        if not run_ids:
            print("无新轨迹（run）可进化；产生新轨迹后再次执行本命令即可。")
            return 0
    elif run_ids is None and has_pending_cycle:
        on_step("恢复", "检测到未完成进化批次，跳过重新挖掘并从候选断点继续")

    # 判分（可选）+ 校准闸门：一致率未达标前 judge verdict 不参与 outcome
    # （judge 仍可用于 gate 配对对照——相对比较对绝对校准不敏感）
    judge_fn = None
    if judge is not None:
        from sn_agent.eval.calibration import judge_verdicts_usable
        from sn_agent.eval.judge_runs import judge_runs

        usable, reason = judge_verdicts_usable(data_dir)
        if usable:
            judge_fn = lambda rids: asyncio.run(judge_runs(rids, data_dir, judge))  # noqa: E731
        else:
            print(f"judge 校准闸门：{reason}——verdict 不参与本次 outcome（按 run 状态兜底）")

    # LLM 补丁内容（可选）
    content_fn = None
    if args.llm_content:
        from sn_agent.evolver.llm_backends import llm_generate_patch_content
        from sn_agent.runtime.providers.factory import make_evolver_provider
        _gen = partial(llm_generate_patch_content, *make_evolver_provider(config))
        content_fn = lambda attr, ev="": asyncio.run(_gen(attr, ev))  # noqa: E731

    # gate：真跑配对（judge 判"做对"优先）；考卷优先 --exam / --run 原始任务，
    # 缺省（cursor 模式）自动刷新并加载 exam_train——惰性求值：等本轮 judge verdict
    # 写回后再抽样（exam_set 的 outcome 依赖 verdict）
    stateful_types = set(config.evolution.stateful_task_types)
    exam_cache: dict[str, list[str]] = {}

    def _gate_exam() -> list[str]:
        if "tasks" not in exam_cache:
            if args.exam or args.run_ids:
                exam_cache["tasks"] = _load_exam(args, data_dir)[: max(args.seeds, 1)]
            else:
                exam_cache["tasks"] = _auto_exam_tasks(
                    data_dir, max(args.seeds, 1), stateful_types,
                    getattr(config, "evolution", None),
                )
                on_step("考卷", f"自动刷新 exam_train，可门控任务 {len(exam_cache['tasks'])} 条")
        return exam_cache["tasks"]

    # 整轮共用：baseline 回放与候选无关，逐候选重算等于把成本乘以候选数。
    # 按 segment_id 逐段缓存，被预算中断的候选也能把已完成的段留给下一个。
    replay_baseline_cache: dict[str, float] = {}
    replay_capacity_state = {"limit": config.evolution.replay_gate.concurrency}

    def gate_fn(cand):
        # 有状态任务（通用声明）：真跑配对会改变世界 → 录制 segment 离线 replay 终审（P2⑧）
        if cand.target_hint in stateful_types:
            return _stateful_replay_gate(cand, config=config, data_dir=data_dir,
                                         scorer=scorer, min_effect=args.min_effect,
                                         baseline_cache=replay_baseline_cache,
                                         capacity_state=replay_capacity_state)
        exam = _gate_exam()
        if not exam:
            return None  # 无考卷 → 无法门控 → 交人工裁决
        return run_gate(cand.content, exam, config=config, data_dir=data_dir,
                        scorer=scorer, judge=judge, min_effect=args.min_effect,
                        max_steps=getattr(args, "max_steps", None))

    # 放行决策：--yes/--auto 自动放行；否则逐个确认（只有 gate 证明更差的已被 cycle 拦掉）
    def decide(kind: str, cand, gate) -> str:
        if args.yes or args.auto:
            return "deploy"
        detail = gate.detail if gate else "无 gate 信号（仅暂存 shadow）"
        prompt = f"  候选 {cand.candidate_id[:50]}（{detail}）。暂存 shadow? [Y/n] "
        return "skip" if input(prompt).strip().lower() in ("n", "no") else "deploy"

    # 部署可用性：按真实加载器检查 stable 资产，不把目录可见误称为本轮已调用。
    def verify_injection() -> bool:
        from sn_agent.evolver.deployer import release_prompt_assets_available
        try:
            return release_prompt_assets_available(
                data_dir, workspace, disabled_skills=config.agents.defaults.disabled_skills,
            )
        except Exception:
            return False

    # 维护收尾放进 finally：规则状态推进依赖度量，而度量此前只在循环**正常返回后**
    # 才跑——一次上游网关故障就让整轮跳过维护（实证：度量停在 0.1.184 而 stable 已
    # 0.1.193，滞后 9 版）。中途失败时已部署的候选照样需要被度量。
    # 注意：SIGTERM 强杀仍不会走到这里，那种情况靠 `sn-agent rules-metrics` 手动补。
    try:
        result = run_evolution_cycle(
            data_dir, run_ids=run_ids, judge_fn=judge_fn, content_fn=content_fn,
            gate_fn=gate_fn, decide=decide, on_step=on_step, workspace=workspace,
            min_samples=args.min_samples, verify_injection=verify_injection,
            stateful_task_types=tuple(stateful_types),
        )
    finally:
        _run_rule_maintenance(data_dir, config, on_step)

    print(f"\n完成：目标 {len(result.run_ids)} run | 弱点 {len(result.weaknesses)}"
          f" | 候选 {len(result.outcomes)} | 暂存 shadow {len(result.staged)}")
    for o in result.outcomes:
        print(f"  - {o.candidate.candidate_id[:50]} [{o.candidate.target_asset_type}]"
              f" → {o.decision}" + (f" v{o.deployed_version}" if o.deployed_version else "")
              + (f"（{o.note}）" if o.note else ""))
    if result.staged:
        print("候选已暂存 shadow，需对完整发布包评测后使用 promote 晋级。")
    print("有新轨迹后再次执行本命令即可继续进化。")
    return 0


def deployer_deployed_rules_text(data_dir, stage: str = "stable") -> str:
    from sn_agent.evolver.deployer import deployed_rules_path
    p = deployed_rules_path(data_dir, stage)
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _default_calibration_dataset(args, config) -> str:
    from pathlib import Path

    return args.dataset or str(
        Path(_resolve_data_dir(args, config)) / "eval" / "calibration.jsonl"
    )


def _calibrate(args, config) -> int:
    import asyncio
    from pathlib import Path

    from sn_agent.eval.calibration import meets_threshold, run_calibration, save_status
    from sn_agent.eval.dataset import load_labeled_samples
    from sn_agent.eval.judge import LLMJudge
    from sn_agent.runtime.providers.factory import make_evolver_provider

    dataset = _default_calibration_dataset(args, config)
    if not Path(dataset).exists():
        print(f"错误：标注集不存在（{dataset}）。先跑 sn-agent label 攒标注。", file=sys.stderr)
        return 2
    samples, human_labels = load_labeled_samples(dataset)
    if not human_labels:
        print("错误：数据集无 human_verdict 标注，无法校准", file=sys.stderr)
        return 2
    judge = LLMJudge(*make_evolver_provider(config))
    _, report = asyncio.run(run_calibration(judge, samples, human_labels))
    print(f"样本：{len(samples)} | 有标注：{len(human_labels)}")
    for task_type, stat in sorted(report.by_task_type.items()):
        print(f"  {task_type}: 一致率 {stat.rate:.2%} ({stat.agree}/{stat.n})")
    print(f"整体一致率：{report.overall.rate:.2%} ({report.overall.agree}/{report.overall.n})")
    ok = meets_threshold(report, threshold=args.threshold)
    print(f"达标（阈值 {args.threshold:.0%}）：{'是' if ok else '否'}")
    save_status(_resolve_data_dir(args, config), report, threshold=args.threshold)
    print("校准状态已落盘：evolve-cycle 将按此决定 judge verdict 是否参与 outcome。")
    return 0 if ok else 1


def _label(args, config) -> int:
    """交互式标注最近 run：人工判 pass/fail 追加进校准集（judge 校准的数据侧）。"""
    from sn_agent.eval.dataset import append_sample, collect_unlabeled_runs

    data_dir = _resolve_data_dir(args, config)
    dataset = _default_calibration_dataset(args, config)
    pending = collect_unlabeled_runs(data_dir, dataset, limit=args.limit)
    if not pending:
        print("无待标注 run（都已标注或没有已结束的 run）")
        return 0
    print(f"待标注 {len(pending)} 条（p=通过 f=失败 s=跳过 q=退出）")
    labeled = 0
    for record in pending:
        status = record.pop("_status")
        print(f"\n=== {record['task_id']} [{record['task_type']}] 状态={status} ===")
        print(f"任务：{record['task'][:300]}")
        print(f"最终输出：{(record['candidate'] or '（空）')[:500]}")
        answer = input("人工判定 [p/f/s/q] ").strip().lower()
        if answer in ("q", "quit"):
            break
        if answer in ("p", "pass"):
            record["human_verdict"] = "pass"
        elif answer in ("f", "fail"):
            record["human_verdict"] = "fail"
        else:
            continue
        append_sample(dataset, record)
        labeled += 1
    print(f"\n本次标注 {labeled} 条 → {dataset}")
    if labeled:
        print("下一步：sn-agent calibrate 跑一致率并落盘闸门状态。")
    return 0


def _make_judge(config):
    """构造 gate/批量判分用的 judge。默认 progress（开放任务判进度）；completion 回退旧 LLMJudge。"""
    from sn_agent.eval.judge import LLMJudge, ProgressJudge
    from sn_agent.runtime.providers.factory import make_evolver_provider

    provider, model = make_evolver_provider(config)
    jc = config.evolution.judge
    if jc.mode == "progress":
        return ProgressJudge(
            provider, model,
            extractors=jc.extractors, pass_threshold=jc.pass_threshold,
            process_llm=jc.process_llm, reference=jc.progress_reference,
            primary_by_task=jc.primary_by_task, reference_by_task=jc.reference_by_task,
        )
    return LLMJudge(provider, model)


def _all_run_ids(data_dir: str) -> list[str]:
    from pathlib import Path

    runs_root = Path(data_dir) / "runs"
    if not runs_root.exists():
        return []
    from sn_agent.runtime.trace import is_valid_run_dir

    return sorted(
        d.name for d in runs_root.iterdir()
        if is_valid_run_dir(d) and (d / "session.json").exists()
    )


def _judge_runs(args, config) -> int:
    import asyncio

    from sn_agent.eval.judge_runs import judge_runs

    data_dir = _resolve_data_dir(args, config)
    run_ids = args.run_ids or _all_run_ids(data_dir)
    if not run_ids:
        print("无可判分的 run", file=sys.stderr)
        return 1
    judge = _make_judge(config)
    verdicts = asyncio.run(judge_runs(
        run_ids, data_dir, judge, force=args.force, include_progress=True,
    ))
    for rid in run_ids:
        print(f"  {rid}: {verdicts.get(rid, '跳过（无可判内容）')}")
    passed = sum(1 for v in verdicts.values() if v == "pass")
    if judge.scope == "progress":
        print("以下为进度评测，不代表任务完成。")
    print(f"已判分 {len(verdicts)}/{len(run_ids)} | pass={passed}"
          f" fail={len(verdicts) - passed} | judge={judge.version}")
    return 0


def _exam_build(args, config) -> int:
    from sn_agent.evolver.exam_set import build_exam_set, exam_frozen_path, exam_train_path

    data_dir = _resolve_data_dir(args, config)
    train, frozen = build_exam_set(
        data_dir, train_size=args.train_size, frozen_size=args.frozen_size, refresh=True,
    )
    if not train and not frozen:
        print("无可抽样的历史 run（需要含 task 的 session.json）", file=sys.stderr)
        return 1
    print(f"train 考卷 {len(train)} 条 → {exam_train_path(data_dir)}")
    for i in train:
        print(f"  [{i.outcome}] {i.task[:60]}（来自 {i.source_run}）")
    print(f"frozen 考卷 {len(frozen)} 条 → {exam_frozen_path(data_dir)}（仅 promote 前跑）")
    for i in frozen:
        print(f"  [{i.outcome}] {i.task[:60]}（来自 {i.source_run}）")
    return 0


def _rules_metrics(args, config) -> int:
    from sn_agent.evolver.rule_metrics import measure_deployed_rules

    data_dir = _resolve_data_dir(args, config)
    report = measure_deployed_rules(data_dir, run_ids=args.run_ids)
    if not report.measured:
        reason = "无度量样本（runs 里没有带 reasoning 的步）" if report.samples == 0 \
            else "无已部署的 Coord 化规则"
        print(f"未做任何迁移：{reason}", file=sys.stderr)
        return 1
    print(f"度量样本 {report.samples} 步 | 规则 {len(report.measured)} 条")
    if report.evidence_reused:
        print("证据批次与历史度量重复：本次仅报告指标，不推进规则生命周期")
    for cid, m in sorted(report.measured.items()):
        if m.get("binary_rate1") is None:
            print(f"  {cid}: 无可信曝光记录，保持原状态")
            continue
        print(f"  {cid}: {m['state']}"
              f"（binary={m['binary_rate1']:.2f} soft={m['soft_rate1']:.2f}）")
    if report.removed_chunk_ids:
        print(f"已淘汰并从 deployed_rules.md 摘除：{report.removed_chunk_ids}")
    return 0


def _mine(args, config) -> int:
    """Run deterministic trace/log mining plus optional evidence-constrained LLM synthesis."""
    from sn_agent.mining.trajectory_mining import mine_data

    provider = model = None
    if args.llm:
        try:
            from sn_agent.runtime.providers.factory import make_evolver_provider

            provider, model = make_evolver_provider(config)
        except Exception as exc:
            print(f"LLM 归纳不可用，将仅输出传统挖掘结果：{exc}", file=sys.stderr)
    try:
        result = mine_data(
            _resolve_data_dir(args, config),
            run_ids=args.run_ids,
            output_root=args.output_dir,
            provider=provider,
            model=model,
        )
    except ValueError as exc:
        print(f"挖掘失败：{exc}", file=sys.stderr)
        return 2
    print(f"挖掘完成：runs={result.run_count} steps={result.step_count}"
          f" evidence={result.evidence_count} llm={result.llm_status}")
    print(f"结果目录：{result.output_dir}")
    return 0


def _versions_panel(args, config) -> int:
    """版本-指标面板（P3⑪）：部署时间线 join 各版本真实运行指标。"""
    from rich.console import Console
    from rich.table import Table

    from sn_agent.evolver.sentinel import version_report

    data_dir = _resolve_data_dir(args, config)
    if getattr(args, "diagnostics", False):
        import json

        from sn_agent.evolver.governance import refresh_policy
        from sn_agent.evolver.sentinel import metric_discrimination

        print(json.dumps({"metrics": metric_discrimination(data_dir),
                          "governance": refresh_policy(data_dir)}, ensure_ascii=False, indent=2))
        return 0
    report = version_report(data_dir)
    console = Console()

    def _pct(value) -> str:
        return "—" if value is None else f"{value * 100:.0f}%"

    def _short_what(row) -> str:
        cid = str(row.get("candidate_id") or "")
        kind = row.get("asset_kind") or "?"
        # 从 candidate_id 里剥出弱点关键词（wk-plan-stall / wk-stall-... / wk-error-...）
        weakness = cid.split("wk-", 1)[-1][:22] if "wk-" in cid else cid[:22]
        return f"{kind}·{weakness}" if weakness else kind

    if not report["rows"]:
        print("暂无进化部署记录（还没有版本）。", file=sys.stderr)
        console.print(
            f"[dim]stable={report['stable'] or '—'}  shadow={report['shadow'] or '—'}[/dim]"
        )
        return 0

    table = Table(title="进化版本-指标面板", title_style="bold cyan", expand=False)
    table.add_column("版本", justify="right")
    table.add_column("指针", justify="center")
    table.add_column("部署内容")
    table.add_column("部署时基线", justify="right")
    table.add_column("运行", justify="right")
    table.add_column("成功率", justify="right")
    table.add_column("停滞率", justify="right")
    table.add_column("子目标/run", justify="right")

    for row in report["rows"]:
        pointer = " ".join(filter(None, [
            "stable" if row["is_stable"] else "",
            "shadow" if row["is_shadow"] else "",
        ])) or "—"
        # 停滞率越高越差：显著（≥50% 且有样本）标红
        stall = row["stall_rate"]
        stall_txt = _pct(stall)
        if stall is not None and stall >= 0.5:
            stall_txt = f"[red]{stall_txt}[/red]"
        succ = row["success_rate"]
        succ_txt = _pct(succ)
        if succ is not None and succ >= 0.5:
            succ_txt = f"[green]{succ_txt}[/green]"
        subgoals = row.get("avg_subgoals")
        subgoals_txt = "—" if subgoals is None else f"{subgoals:.1f}"
        table.add_row(
            row["version"],
            f"[bold cyan]{pointer}[/bold cyan]" if pointer != "—" else "—",
            _short_what(row),
            _pct(row["deployed_success_rate"]),
            str(row["n_runs"]) if row["n_runs"] else "—",
            succ_txt,
            stall_txt,
            subgoals_txt,
        )

    console.print(table)
    console.print(
        f"[dim]当前 stable={report['stable'] or '—'} · shadow={report['shadow'] or '—'} · "
        f"共 {report['total_deploys']} 次部署。"
        f"运行指标来自 run_metrics.jsonl（哨兵每次 run 收尾落账）。[/dim]"
    )
    return 0


def _auto_exam_tasks(
    data_dir: str, seeds: int, stateful_types, evolution=None
) -> list[str]:
    """无 --exam 时的 gate 考卷自动化：刷新 exam_train（确定性重建）并取可真跑配对任务。

    按配置的规模与可 gate 下限建卷——默认 5 条时实测只剩 1 条可配对，gate 名存实亡。
    """
    from sn_agent.evolver.exam_set import (
        build_exam_set,
        exam_train_path,
        gateable_tasks,
        load_exam_items,
    )

    kwargs = {}
    if evolution is not None:
        kwargs = {
            "train_size": evolution.exam_train_size,
            "frozen_size": evolution.exam_frozen_size,
            "min_gateable": evolution.exam_min_gateable,
        }
    build_exam_set(data_dir, stateful_task_types=stateful_types, **kwargs)
    return gateable_tasks(load_exam_items(exam_train_path(data_dir)))[:seeds]


def _load_exam(args, data_dir: str) -> list[str]:
    """考卷任务：优先 --exam 文件，否则取各 --run 的原始任务（label-free）。"""
    import json
    from pathlib import Path

    if args.exam:
        tasks: list[str] = []
        for line in Path(args.exam).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tasks.append(obj["task"] if isinstance(obj, dict) else str(obj))
            except (json.JSONDecodeError, KeyError):
                tasks.append(line)
        return tasks

    from sn_agent.runtime.trace import TraceRecorder

    tasks = []
    for rid in (args.run_ids or []):
        run = TraceRecorder(Path(data_dir) / "runs" / rid).read_run()
        if run and run.task:
            tasks.append(run.task)
    return tasks


def _deploy(args, config) -> int:
    import json
    from pathlib import Path

    from sn_agent.evolver import deployer
    from sn_agent.evolver.gate_runner import run_gate
    from sn_agent.evolver.patch_generator import PatchCandidate
    from sn_agent.evolver.pipeline import candidates_path
    from sn_agent.evolver.scoring import SCORERS

    data_dir = _resolve_data_dir(args, config)
    workspace = config.agents.defaults.workspace

    if args.promote:
        from sn_agent.evolver.exam_set import exam_frozen_path, gateable_tasks, load_exam_items

        frozen: list[str] = []
        if not args.skip_frozen:
            frozen = gateable_tasks(load_exam_items(exam_frozen_path(data_dir)))
            frozen = frozen[: max(args.seeds, 1)]
        promote_kwargs = {"config": config}
        if frozen:
            print(f"frozen 考卷闸门：{len(frozen)} 条（真跑 {2 * len(frozen)} 次）")
            promote_kwargs = {
                "frozen_exam_tasks": frozen,
                "config": config,
                "scorer": SCORERS[args.scorer],
                "judge": _make_judge(config) if args.judge_gate else None,
                "min_effect": args.min_effect,
            }
        elif not args.skip_frozen:
            print("晋级保持：无 frozen 考卷；先收集评测数据。人工覆盖需显式 --skip-frozen。", file=sys.stderr)
            return 1
        try:
            rel = deployer.promote(data_dir, args.promote, **promote_kwargs)
        except ValueError as exc:
            print(f"晋级被拒绝：{exc}", file=sys.stderr)
            return 1
        if rel is None:
            print("无可晋级的部署记录", file=sys.stderr)
            return 1
        print(f"已晋级 {rel.candidate_ids} → 版本 {rel.version}（stage={rel.stage}）")
        return 0

    if args.rollback:
        entry = deployer.rollback(data_dir)
        if entry is None:
            print("无可回滚的部署记录", file=sys.stderr)
            return 1
        print(f"已回滚：{entry['version_after']} → {entry['version_before']}"
              f"（撤销候选 {entry['candidate_id']}）")
        return 0

    if args.recheck:
        exam = _load_exam(args, data_dir)[: max(args.seeds, 1)]
        if not exam:
            print("错误：复测需考卷（用 --exam 提供，或 --run 指向含 task 的 run）", file=sys.stderr)
            return 2
        scorer = SCORERS[args.scorer]
        print(f"复测考卷 {len(exam)} 条 | 打分器 {args.scorer} | 真跑 {2 * len(exam)} 次")
        out = deployer.recheck(data_dir, exam, config=config, scorer=scorer,
                               workspace=workspace, min_effect=args.min_effect,
                               tolerance=args.recheck_tolerance)
        if out is None:
            print("无可复测的部署记录", file=sys.stderr)
            return 1
        need, reasons, res = out
        print(f"复测提升 mean_delta={res.mean_delta:.4f}（部署时对比 {args.recheck_tolerance} 容差）")
        if not need:
            print("健康：未见退化，保留部署。")
            return 0
        print(f"检出退化：{'; '.join(reasons)}")
        if not args.yes:
            resp = input("将回滚最近一次部署。确认? [y/N] ")
            if resp.strip().lower() not in ("y", "yes"):
                print("已取消，保留部署。")
                return 1
        entry = deployer.rollback(data_dir)
        print(f"已回滚：{entry['version_after']} → {entry['version_before']}"
              f"（撤销候选 {entry['candidate_id']}）")
        return 0

    cpath = Path(args.candidates) if args.candidates else candidates_path(data_dir)
    if not cpath.exists():
        print(f"错误：候选文件不存在 {cpath}，请先跑 evolve", file=sys.stderr)
        return 2
    candidates = [
        PatchCandidate(**json.loads(ln))
        for ln in cpath.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    if not candidates:
        print("候选为空，无可发布", file=sys.stderr)
        return 1

    exam = _load_exam(args, data_dir)[: max(args.seeds, 1)]
    if not exam:
        print("错误：无考卷任务（用 --exam 提供，或 --run 指向含 task 的 run）", file=sys.stderr)
        return 2

    scorer = SCORERS[args.scorer]
    if args.apply:
        if args.scorer == "completion" and not args.judge_gate:
            print("错误：正式部署不能使用 completion 代理分；请加 --judge-gate 或使用客观验证器",
                  file=sys.stderr)
            return 2
        if args.min_effect <= 0:
            print("错误：正式部署要求 --min-effect > 0", file=sys.stderr)
            return 2
        if len(exam) < 5 or len(set(exam)) != len(exam):
            print("错误：正式部署至少需要 5 条互不重复的考卷任务", file=sys.stderr)
            return 2
    print(f"考卷任务 {len(exam)} 条 | 打分器 {args.scorer} | gate 每候选真跑 {2 * len(exam)} 次")

    gate_judge = _make_judge(config) if args.judge_gate else None
    accepted: list[tuple] = []
    for c in candidates:
        if c.content_source == "placeholder":
            print(f"  跳过 {c.candidate_id}（占位候选不可部署）")
            continue
        if not deployer.is_applicable(c):
            print(f"  跳过 {c.candidate_id}（asset={c.target_asset_type} 无自动落地通道）")
            continue
        res = run_gate(c.content, exam, config=config, data_dir=data_dir, scorer=scorer,
                       judge=gate_judge,
                       min_effect=args.min_effect, max_steps=getattr(args, "max_steps", None),
                       min_cases=5 if args.apply else 1,
                       require_distinct_tasks=args.apply)
        print(f"  候选 {c.candidate_id} → gate {'接受' if res.accepted else '拒绝'}：{res.detail}")
        if res.accepted:
            accepted.append((c, res))

    if not args.apply:
        print(f"dry-run：{len(accepted)} 个候选过 gate（未落地）。加 --apply 部署。")
        return 0
    if not accepted:
        print("无候选过 gate，未部署", file=sys.stderr)
        return 1
    if not args.yes:
        ids = ", ".join(f"{c.candidate_id}[{c.target_asset_type}]" for c, _ in accepted)
        resp = input(f"将部署 {len(accepted)} 个候选（{ids}）。确认? [y/N] ")
        if resp.strip().lower() not in ("y", "yes"):
            print("已取消")
            return 1
    for c, res in accepted:
        rel = deployer.apply_candidate(data_dir, c, res, workspace=workspace)
        target = "SKILL.md" if c.target_asset_type == "skill" else "deployed_rules.md"
        print(f"已部署 {c.candidate_id} → {target} → 版本 {rel.base_version} → {rel.version}"
              f"（stage={rel.stage}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

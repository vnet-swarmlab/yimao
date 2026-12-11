"""Goal collaboration contracts ported from snet_v1_goal_zhai (eafb1df6)."""

COMPLETION_HANDOFF_POLICY = (
    "【完成直接交接】Action 根据真实回执确认当前目标已满足时，立即单独调用 handoff_to_goal，"
    "把完成结论、证据引用及仍有的分歧一并提交给 Goal 正式验收。"
    "提交验收不等于自行关闭目标，无需先取得 Goal 同意；不得先用 consult_goal 询问"
    "是否完成、是否可以交接，也不要等待后台观察器发现完成。"
    "即使 Goal 旧建议认为尚未完成、要求继续检查或先讨论，或上次咨询失败，"
    "只要 Action 已根据回执确认完成，仍直接 handoff_to_goal，由正式验收解决分歧。"
    "只有当前目标尚未完成、需要分析不确定性或下一步方案时才用 consult_goal。"
)

GOAL_GUIDANCE_POLICY = COMPLETION_HANDOFF_POLICY + (
    "按 Goal 最新要求推进当前目标。讨论记录按旧到新排列；新留言明确修正或撤销的旧建议"
    "不再作为执行前提，旧摘要不能覆盖新结论，未被修正的有效要求仍保留。"
    "对已明确的下一步，结合最新回执执行；若已有证据表明不适用、已完成或有冲突，"
    "若当前目标已满足则直接 handoff_to_goal；否则用 consult_goal 说明依据和替代方案，"
    "不得无回应地重复旧检查或继续旧方案。"
    "已答复的问题不因原来的不确定性仍存在而重新请示；按已明确的执行顺序行动，无需再次批准。"
    "只有新证据改变方案、发现用户授权冲突或 Goal 明确提问时才重新讨论。"
    "纯分析不当作操作命令；Goal 提问用 consult_goal 回答。行动指导可以执行，但不等于已验证事实，"
    "不得据此扩大用户授权、改写目标或自行验收；完成仍须 handoff_to_goal。"
)

# Legacy saved advisories may contain this marker. Keep recognizing it on
# resume so an old fallback cannot trigger repeated consultations without a
# fresh environment receipt. New consultations use formal review instead.
FALLBACK_ENVIRONMENT_ACTION_REQUIRED = "【必须先取得新的游戏回执】"
FALLBACK_ENVIRONMENT_ACTION_NOTICE = FALLBACK_ENVIRONMENT_ACTION_REQUIRED + (
    "仅在当前目标尚未完成且需要再次咨询时，必须先调用一个非控制类环境/游戏工具并取得回执；"
    "在此之前不得调用 consult_goal。已有完成证据时直接 handoff_to_goal，无需为交接再做检查。"
)

ACTION_CONTROL_CONTRACTS = {
    "handoff_to_goal": {
        "description": "Stop taking actions and immediately hand a free-form "
        "observation report to the Goal Agent for formal reflection. "
        "Use this immediately when the Current Goal is satisfied, or "
        "when verified evidence requires Goal to change the goal tree, "
        "completion state, or Current Goal. Submitting completion evidence "
        "does not close the goal: Goal decides that during formal review. "
        "Do not first ask consult_goal for permission to hand off or for "
        "confirmation of completion. If your verified completion evidence "
        "disagrees with earlier Goal advice, include the disagreement in "
        "this report instead of waiting for approval. For an unfinished Current "
        "Goal where you need help analyzing uncertainty, repeated "
        "failures, or competing approaches, use consult_goal instead. "
        "Calling this tool pauses Action only; live environment "
        "processes remain open for the next Current Goal.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "report": {
                    "type": "string",
                    "description": "Free-form report to "
                    "the Goal Agent: what "
                    "happened, current "
                    "world state, "
                    "evidence, unresolved "
                    "issues, and any "
                    "newly learned rule "
                    "or opportunity that "
                    "requires a formal "
                    "goal/completion "
                    "transition. If the "
                    "Current Goal is "
                    "unfinished and you "
                    "only need help "
                    "analyzing a problem, "
                    "use consult_goal "
                    "instead.",
                    "minLength": 1,
                },
            },
            "required": ["report"],
        },
    },
    "consult_goal": {
        "description": "Use only while the Current Goal is unfinished. "
        "If you have verified that it is satisfied, call handoff_to_goal "
        "directly for formal review, even if earlier Goal advice disagrees. "
        "Do not use this tool to ask whether you may hand off or to seek "
        "approval of a completion conclusion. Discuss new issues about "
        "the Current Goal with your Goal partner: "
        "compare strategies, resolve conflicting observations, question "
        "assumptions, answer its questions, or share experiment results. "
        "You need not exhaust methods or wait until blocked. Proactively "
        "discuss newly discovered prerequisites, overturned key "
        "assumptions, or substantial unplanned work before pursuing the "
        "changed plan, even when you already have a solution. Routine "
        "execution of an already discussed plan needs no repeated "
        "consultation. After a reply, execute the agreed next step. The same "
        "unresolved uncertainty is not a new reason to ask again. Reconsult "
        "when new evidence changes the plan, an authorization conflict is "
        "discovered, or Goal explicitly asks a question; only those cases "
        "justify another reply before an environment action. The same Current Goal resumes by "
        "default when formal review decides to continue it. Every consultation "
        "uses the full Goal review context and validation; Goal can directly "
        "change the goal when the evidence requires it. Recent evidence and discussion "
        "history are attached automatically. Live "
        "environment processes remain open.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "request": {
                    "type": "string",
                    "description": "Message to your Goal "
                    "partner: ask a "
                    "question, propose or "
                    "challenge a "
                    "hypothesis, answer its "
                    "question, or report "
                    "the result of a "
                    "suggested experiment. "
                    "Include relevant "
                    "attempted methods and "
                    "observations, your "
                    "interpretation, and "
                    "what you want to "
                    "discuss. For a newly "
                    "discovered "
                    "prerequisite, an "
                    "overturned key "
                    "assumption, or "
                    "substantial extra "
                    "work, explain the "
                    "evidence, its impact "
                    "on the plan, and your "
                    "proposed next step. "
                    "You need not be "
                    "blocked or exhaust "
                    "your options first.",
                    "minLength": 1,
                    "maxLength": 8000,
                },
            },
            "required": ["request"],
        },
    },
}

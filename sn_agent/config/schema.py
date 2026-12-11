"""Configuration schema using Pydantic."""

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel
from pydantic_settings import BaseSettings


class Base(BaseModel):
    """Base model that accepts both camelCase and snake_case keys."""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)

class AgentDefaults(Base):
    """Default agent configuration."""

    workspace: str = "~/.sn_agent/workspace"
    model: str = "anthropic/claude-opus-4-5"
    provider: str = (
        "auto"  # Provider name (e.g. "anthropic", "openrouter") or "auto" for auto-detection
    )
    max_tokens: int = Field(default=8192, ge=256)
    # Shared Goal output budget (planning, consultation, reflection and observation).
    # Keep the existing configuration key for compatibility; Action uses max_tokens.
    goal_reflection_max_tokens: int = Field(default=32768, ge=256)
    # Ordinary handoffs that only close the current branch and select an
    # existing next goal use a deliberately smaller review contract.  Complex
    # planning and Root completion continue to use goal_reflection_max_tokens.
    goal_fast_reflection_max_tokens: int = Field(default=4096, ge=256)
    # Goal 后台轨迹观察器（周期性看最近轨迹，给 Action 留言、请求讨论或正式复盘）。
    # 关闭后不再周期调用 Goal 模型、不向 Action 注入观察留言；完成交接由 Action
    # 自行 handoff_to_goal，咨询与正式复盘照常。
    goal_observer_enabled: bool = True
    context_window_tokens: int = Field(default=65_536, ge=4096)
    # ``None`` derives the input budget from the selected model's real context
    # window.  A fixed 40K default made 128K models compact around 29K tokens
    # and discard freshly-read details every few actions.
    context_block_limit: int | None = Field(default=None, ge=1024)
    temperature: float = 0.5
    max_tool_iterations: int | None = Field(default=200, ge=1)
    max_tool_result_chars: int = Field(default=6000, ge=256)
    provider_retry_mode: Literal["standard", "persistent"] = "standard"
    reasoning_effort: str | None = None  # low / medium / high / adaptive - enables LLM thinking mode
    timezone: str = "UTC"  # IANA timezone, e.g. "Asia/Shanghai", "America/New_York"
    disabled_skills: list[str] = Field(default_factory=list)  # Skill names to exclude from loading (e.g. ["summarize", "skill-creator"])
    data_dir: str = "./data"  # 运行数据根目录：data/runs/<session-id>/、data/transcripts/
    # 客观进度指标名（按后缀匹配文本回执里的 ``名称：数值``）。有状态环境的回执是
    # 纯文本，结构化 progress 契约拿不到信号，里程碑停滞熔断就永不武装——实证一条
    # 1808 步轨迹里熔断器全程未触发，客观指标停涨后又空跑了 473 步。留空=不启用。
    progress_metric_names: list[str] = Field(default_factory=list)
    # Text metrics are accepted only from explicitly scoped tool invocations.
    # Patterns use shell-style matching against identities such as
    # ``exec:python3 /abs/path/baseline.py``. Structured ``progress`` contracts
    # remain trusted regardless of this list.
    progress_metric_sources: list[str] = Field(default_factory=list)


class BudgetConfig(Base):
    """迭代预算策略（总预算见 agents.defaults.max_tool_iterations 与 --max-steps）。"""

    # 用掉这些比例的迭代预算仍未完成时，各强制复盘一次（通用兜底）
    checkpoint_fractions: list[float] = Field(default_factory=lambda: [0.5, 0.8])
    # 预算低于此步数的短 run 不启用检查点（中途复盘易打断正常收尾）
    checkpoint_min_budget: int = 30
    # 持续成长任务收尾闸：预算用量低于该比例的 final 被拦截并注入自检提示
    continuation_gate_ratio: float = 0.7
    # 收尾闸累计触发上限（防死锁：达到后一律放行）
    max_continuation_gates: int = 3
    # token 硬上限（prompt + completion 累计）。迭代数约束不了成本：单轮上下文可达
    # 数万 token，长任务在无人值守下会烧掉远超预期的额度。None = 不限制（保持原行为）。
    max_total_tokens: int | None = Field(default=None, ge=1)


class GoalLLMConfig(Base):
    """Optional Goal-only model/transport overrides; sampling and budgets stay shared."""

    model: str | None = Field(default=None, min_length=1)
    provider: str | None = Field(default=None, min_length=1)
    api_key: str | None = None
    api_base: str | None = None
    extra_headers: dict[str, str] | None = None
    # 透传给 OpenAI 兼容网关的请求体扩展字段，主要用于网关/模型专属开关，
    # 如本网关上 deepseek 关闭思考用 ``{"reasoning_effort": "none"}``。
    # 设置后整份替换该路由所用 provider 的 extra_body。
    extra_body: dict[str, Any] | None = None


class GoalConfig(Base):
    llm: GoalLLMConfig = Field(default_factory=GoalLLMConfig)


class AgentsConfig(Base):
    """Agent configuration."""

    defaults: AgentDefaults = Field(default_factory=AgentDefaults)
    goal: GoalConfig = Field(default_factory=GoalConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)


class ProviderModelCapabilities(Base):
    """Explicit capabilities of an exact model on this provider route."""

    structured_output: Literal["text", "json_object", "json_schema"] = "text"
    disable_thinking_body: dict[str, Any] = Field(default_factory=dict)
    context_window_tokens: int | None = Field(default=None, ge=1024)

    @field_validator("disable_thinking_body")
    @classmethod
    def thinking_parameters_only(cls, value):
        if set(value) - {"thinking", "enable_thinking", "reasoning", "reasoning_effort"}:
            raise ValueError("disableThinkingBody may only contain thinking/reasoning parameters")
        return value


class ProviderConfig(Base):
    """LLM provider configuration."""

    api_key: str | None = None
    api_base: str | None = None
    extra_headers: dict[str, str] | None = None  # Custom headers (e.g. APP-Code for AiHubMix)
    extra_body: dict[str, Any] | None = None  # OpenAI-compatible request-body extensions
    model_capabilities: dict[str, ProviderModelCapabilities] = Field(default_factory=dict)


class ProvidersConfig(Base):
    """Configuration for LLM providers."""

    custom: ProviderConfig = Field(default_factory=ProviderConfig)  # Any OpenAI-compatible endpoint
    anthropic: ProviderConfig = Field(default_factory=ProviderConfig)
    openai: ProviderConfig = Field(default_factory=ProviderConfig)
    openrouter: ProviderConfig = Field(default_factory=ProviderConfig)
    deepseek: ProviderConfig = Field(default_factory=ProviderConfig)
    groq: ProviderConfig = Field(default_factory=ProviderConfig)
    zhipu: ProviderConfig = Field(default_factory=ProviderConfig)
    dashscope: ProviderConfig = Field(default_factory=ProviderConfig)
    vllm: ProviderConfig = Field(default_factory=ProviderConfig)
    ollama: ProviderConfig = Field(default_factory=ProviderConfig)  # Ollama local models
    lm_studio: ProviderConfig = Field(default_factory=ProviderConfig)  # LM Studio local models
    ovms: ProviderConfig = Field(default_factory=ProviderConfig)  # OpenVINO Model Server (OVMS)
    gemini: ProviderConfig = Field(default_factory=ProviderConfig)
    moonshot: ProviderConfig = Field(default_factory=ProviderConfig)
    minimax: ProviderConfig = Field(default_factory=ProviderConfig)
    minimax_anthropic: ProviderConfig = Field(default_factory=ProviderConfig)  # MiniMax Anthropic endpoint (thinking)
    mistral: ProviderConfig = Field(default_factory=ProviderConfig)
    stepfun: ProviderConfig = Field(default_factory=ProviderConfig)  # Step Fun (阶跃星辰)
    xiaomi_mimo: ProviderConfig = Field(default_factory=ProviderConfig)  # Xiaomi MIMO (小米)
    aihubmix: ProviderConfig = Field(default_factory=ProviderConfig)  # AiHubMix API gateway
    siliconflow: ProviderConfig = Field(default_factory=ProviderConfig)  # SiliconFlow (硅基流动)
    volcengine: ProviderConfig = Field(default_factory=ProviderConfig)  # VolcEngine (火山引擎)
    volcengine_coding_plan: ProviderConfig = Field(default_factory=ProviderConfig)  # VolcEngine Coding Plan
    byteplus: ProviderConfig = Field(default_factory=ProviderConfig)  # BytePlus (VolcEngine international)
    byteplus_coding_plan: ProviderConfig = Field(default_factory=ProviderConfig)  # BytePlus Coding Plan
    qianfan: ProviderConfig = Field(default_factory=ProviderConfig)  # Qianfan (百度千帆)


class WebSearchConfig(Base):
    """Web search tool configuration."""

    provider: str = "duckduckgo"  # brave, tavily, duckduckgo, searxng, jina, kagi
    api_key: str = ""
    base_url: str = ""  # SearXNG base URL
    max_results: int = 5
    timeout: int = 30  # Wall-clock timeout (seconds) for search operations


class WebToolsConfig(Base):
    """Web tools configuration."""

    enable: bool = False
    proxy: str | None = (
        None  # HTTP/SOCKS5 proxy URL, e.g. "http://127.0.0.1:7890" or "socks5://127.0.0.1:1080"
    )
    search: WebSearchConfig = Field(default_factory=WebSearchConfig)


class ExecToolConfig(Base):
    """Shell exec tool configuration."""

    enable: bool = True
    timeout: int | None = None  # Default total lifetime for noninteractive commands only.
    max_processes: int = 8
    path_append: str = ""
    sandbox: str = ""  # sandbox backend: "" (none) or "bwrap"
    allowed_env_keys: list[str] = Field(default_factory=list)  # Env var names to pass through to subprocess (e.g. ["GOPATH", "JAVA_HOME"])


class PythonToolConfig(Base):
    """Persistent Python interpreter tool configuration (requires the exec tool to be enabled)."""

    enable: bool = True
    mcp_code_mode: bool = False  # Fold mcp_* tools out of top-level LLM tool schemas; call via python's mcp.<server>.<tool>(...)


class MCPServerConfig(Base):
    """MCP server connection configuration (stdio or HTTP)."""

    type: Literal["stdio", "sse", "streamableHttp"] | None = None  # auto-detected if omitted
    command: str = ""  # Stdio: command to run (e.g. "npx")
    args: list[str] = Field(default_factory=list)  # Stdio: command arguments
    env: dict[str, str] = Field(default_factory=dict)  # Stdio: extra env vars
    cwd: str = ""  # Stdio: optional working directory for the MCP server process
    url: str = ""  # HTTP/SSE: endpoint URL
    headers: dict[str, str] = Field(default_factory=dict)  # HTTP/SSE: custom headers
    tool_timeout: int = 30  # seconds before a tool call is cancelled
    enabled_tools: list[str] = Field(default_factory=lambda: ["*"])  # Only register these tools; accepts raw MCP names or wrapped mcp_<server>_<tool> names; ["*"] = all tools; [] = no tools

class SubagentConfig(Base):
    """spawn 子代理工具配置：并行 fan-out + 上下文隔离的安全边界。"""

    enable: bool = True
    max_depth: int = 1  # 子代理最大嵌套深度：1=只有根 agent 能 spawn，防止 fork 炸弹
    max_parallel: int = 4  # 单次 fan-out 的最大并发子代理数
    max_children_per_call: int = 8  # 单次 spawn 调用最多派发的子任务数
    child_max_steps: int = 40  # 每个子代理的步数预算（防止子任务烧满父级 200 步）
    child_model: str | None = None  # 子代理模型覆盖；None=继承父模型


class ToolsConfig(Base):
    """Tools configuration."""

    web: WebToolsConfig = Field(default_factory=WebToolsConfig)
    exec: ExecToolConfig = Field(default_factory=ExecToolConfig)
    python: PythonToolConfig = Field(default_factory=PythonToolConfig)
    subagent: SubagentConfig = Field(default_factory=SubagentConfig)
    # Mutating file/shell operations require explicit configuration before they
    # may leave the active project directory. Read-only inspection is unrestricted.
    restrict_to_workspace: bool = True
    # restrict_to_workspace 下额外放行的写入目录锚点，支持 ~ 展开，
    # 如 ["~/.sn_agent", "~/snet/yimao"]；只读工具无需配置锚点。
    allowed_dirs: list[str] = Field(default_factory=list)
    mcp_servers: dict[str, MCPServerConfig] = Field(default_factory=dict)
    ssrf_whitelist: list[str] = Field(default_factory=list)  # CIDR ranges to exempt from SSRF blocking (e.g. ["100.64.0.0/10"] for Tailscale)


class JudgeConfig(Base):
    """判分器配置。开放任务默认走 progress（判进度不判通关）。"""

    # progress：客观进度提取器为主 + LLM 过程 rubric 兜细节；completion：旧的通关 pass/fail LLMJudge。
    mode: str = "progress"
    # 第一个为主指标，其余只作诊断。completed_subgoals 是自述，不能授权发布。
    extractors: list[str] = Field(default_factory=lambda: [
        "verified_subgoals", "objective_progress_delta", "completed_subgoals",
    ])
    @field_validator("extractors", mode="before")
    @classmethod
    def migrate_legacy_progress(cls, value):
        if value == ["objective_progress_delta", "completed_subgoals"]:
            return ["verified_subgoals", *value]
        return value

    # 归一化进度分 ≥ 此阈值判 pass。
    pass_threshold: float = Field(default=.3, ge=0, le=1)
    # 是否叠加 LLM 过程质量 rubric（有客观信号时只并入 rationale，不翻转 verdict）。
    process_llm: bool = True
    # 插件进度提取器的归一化 reference（value/reference→[0,1]）。
    progress_reference: float = Field(default=1.0, gt=0)
    primary_by_task: dict[str, str] = Field(default_factory=dict)
    reference_by_task: dict[str, float] = Field(default_factory=dict)


class SentinelConfig(Base):
    """部署后回归哨兵（乐观放行的另一半：坏资产上线后自动发现并回滚）。"""

    enable: bool = False
    # 部署前后两侧各凑满 min_runs 条 run 指标才判定（样本小噪声大，宁可慢一拍）。
    min_runs: int = 2
    # 每侧最多取最近 window 条 run。
    window: int = 5
    # 恶化容忍度（0.25 = 恶化超 25% 才触发回滚）。
    tolerance: float = 0.25
    # —— Guard 的另一半：平台期检测（防退化之外，还要防原地打转）——
    # 连续这么多次「有样本的部署」都没推进最好成绩，即判定平台期。
    stagnation_min_deploys: int = 5
    # 版本样本少于此值不参与平台期判定（没跑过 ≠ 没进步）。
    stagnation_min_runs_per_version: int = 2
    # 成绩前进超过此幅度才算真进展，低于此视为噪声。
    stagnation_epsilon: float = 0.02
    canary_max_runs: int = Field(default=20, ge=1)
    canary_max_seconds: float = Field(default=3600, gt=0)


class AutoCycleConfig(Base):
    """run 收尾生成 shadow 候选（默认关闭，不自动晋级 stable）。"""

    enable: bool = False
    # 游标里未消费的新 run 凑满此数才触发一次进化循环。
    min_new_runs: int = 3
    max_generation_calls: int = Field(default=8, ge=1)
    max_generation_seconds: float = Field(default=180, gt=0)


class EvolverLLMConfig(Base):
    """进化闭环专用 LLM（judge 判分/补丁生成/校准/replay 步进）。model 为 None 时沿用主模型。"""

    # 如 "deepseek/deepseek-chat"，前缀经自动路由从 providers 区块取凭证
    model: str | None = None
    # 语义与 agents.defaults.provider 一致；强制指定（非 auto）时剥 model 前缀发送
    provider: str = "auto"


class ReplayGateConfig(Base):
    """有状态任务 replay gate 的成本配额。

    回放成本 = Σ(参与 segment 的步数) × 2（baseline + candidate），全量录制会指数级
    膨胀：实测 12 段 418 步需 836 次 LLM 调用、约 35 分钟，远超任何合理的单候选预算，
    结果是**每个候选都必然超预算弃权**——gate 全程零信号。故限段抽样 + 基线复用。
    """

    # 参与配对检验的 segment 上限（取步数最少的若干段，确定性可复现）。
    # 符号检验 n=5 全胜 p=0.031 已达显著，是能放行的**最小**段数；平局不计入分母，
    # 实际有效 n 会被平局摊薄，故在预算容得下的前提下多取一段留余量。
    max_segments: int = 6
    # 整轮复用 baseline 回放结果：baseline 决策器不含候选内容，逐候选重算是纯浪费。
    cache_baseline: bool = True
    # 回放并发度。每步决策彼此独立（非真实 rollout），并发不损失任何统计效力。
    # 2026-08-10 实测吞吐曲线（步/秒，40 步持续负载）：
    #   并发 1→0.10  2→0.21  3→0.30  4→0.39  6→0.38  8→0.55  12→0.52  16→0.54
    # 8 路在测试网关吞吐最高，但用户级配额随 provider/model 变化；真实运行中 8 路会
    # 触发 concurrency limit 并造成同步重试。4 路仍在 20 分钟预算内，作为通用稳定默认值。
    concurrency: int = 4
    max_calls: int = 400
    # 时间配额按实测吞吐留余量：冷缓存首候选配对 356 步约 17 分钟，
    # baseline 命中缓存后每候选仅 178 步约 8.5 分钟。给 20 分钟两者都放得下。
    max_seconds: float = 1200.0


class EvolutionConfig(Base):
    """进化/评测通用配置（与具体任务无关）。"""

    # 框架自进化总开关（当前版本默认关闭：不执行收尾判分/哨兵/自动进化，也不加载历史进化资产）。
    enable: bool = False
    # 声明「有副作用/有状态」的 task_type：这类任务真跑配对 gate 不可靠（重跑会改变世界），
    # gate 改走 replay 对照或弃权。核心只识别通用任务类别，不假设具体环境。
    stateful_task_types: list[str] = Field(default_factory=lambda: ["interactive_env"])
    # 考卷规模。默认值来自实测教训：train 5 条时，因历史 run 以 interactive_env
    # （stateful，不可真跑配对）为主，实际可 gate 的只剩 1 条、frozen 剩 0 条，
    # 配对检验形同虚设。exam_min_gateable 给可 gate 任务数设下限。
    exam_train_size: int = 12
    exam_frozen_size: int = 6
    exam_min_gateable: int = 6
    replay_gate: ReplayGateConfig = Field(default_factory=lambda: ReplayGateConfig())
    judge: JudgeConfig = Field(default_factory=JudgeConfig)
    sentinel: SentinelConfig = Field(default_factory=SentinelConfig)
    auto_cycle: AutoCycleConfig = Field(default_factory=AutoCycleConfig)
    llm: EvolverLLMConfig = Field(default_factory=EvolverLLMConfig)


class OtelConfig(Base):
    """轨迹层 OpenTelemetry 导出（可选依赖，默认关闭）。

    自研 trace 格式接不进 Datadog / Langfuse / Phoenix 等现成分析生态，它们统一
    认 OTel 的 GenAI semantic conventions。启用后在落盘旁挂一路导出，自研格式
    不受影响。需另装：pip install opentelemetry-sdk opentelemetry-exporter-otlp
    """

    enabled: bool = False
    service_name: str = "sn-agent"
    # 留空则由 OTEL_EXPORTER_OTLP_ENDPOINT 等环境变量决定去向（OTel 惯例）
    endpoint: str | None = None


class LLMTraceConfig(Base):
    """LLM I/O 原始级日志（可读文本、独立隔离存储）。默认关闭，零开销。

    详见 docs/llm_io_logging_design.md。单一开关：此处 enabled。
    """

    enabled: bool = False                 # 总开关
    record_messages: bool = True          # 完整 messages（system + 历史 + 注入简报）
    record_tools: str = "ref-after-first" # full | ref-after-first | names | off
    max_field_bytes: int = 1_048_576      # 单字段安全上限（1 MiB），仅防病态巨块
    async_write: bool = True              # 后台队列异步落盘（不阻塞主链路）


class LoggingConfig(Base):
    """日志相关配置。"""

    llm_trace: LLMTraceConfig = Field(default_factory=LLMTraceConfig)
    otel: OtelConfig = Field(default_factory=OtelConfig)


class WorkingSetConfig(Base):
    min_recent_turns: int = Field(default=3, ge=1)
    # None = scale automatically with context_window_tokens (~24 turns at 64k, up to max_turns_cap
    # on 200k+ models); set an explicit int to pin a fixed cap.
    max_turns: int | None = Field(default=None, ge=1)
    max_turns_cap: int = Field(default=64, ge=1)


class GovernanceBudgetConfig(Base):
    configured_input_cap: int | None = Field(default=None, ge=1_024)
    provider_margin_ratio: float = Field(default=0.02, ge=0.0, le=0.25)
    provider_margin_min_tokens: int = Field(default=1_024, ge=0)
    effective_window_ratio: float = Field(default=0.95, ge=0.5, le=1.0)
    single_result_ratio: float = Field(default=0.10, gt=0.0, le=1.0)
    anchor_max_tokens: int = Field(default=6_000, ge=256)
    archive_index_ratio: float = Field(default=0.08, gt=0.0, le=1.0)
    # The capped archive left ~25k of headroom in run ea3c67 while the view hid 58% of global facts.
    state_view_ratio: float = Field(default=0.45, gt=0.0, le=1.0)
    focus_card_max_tokens: int = Field(default=800, ge=128)
    experience_max_tokens: int = Field(default=1_500, ge=0)


class GovernanceViewConfig(Base):
    # Upper bounds only; state_view_ratio's token budget trims the view (R-18).
    max_branch_facts: int = Field(default=100, ge=1)
    max_global_facts: int = Field(default=80, ge=1)
    max_completed_facts: int = Field(default=100, ge=0)
    max_failures: int = Field(default=40, ge=1)
    max_questions: int = Field(default=10, ge=1)


class GovernanceEventsConfig(Base):
    periodic_steps: int = Field(default=16, ge=1)
    stagnation_steps: int = Field(default=5, ge=1)
    repeated_failure_threshold: int = Field(default=2, ge=2)
    repeated_failure_window: int = Field(default=20, ge=1)
    min_interval_steps: int = Field(default=2, ge=0)


class CuratorConfig(Base):
    enabled: bool = True
    provider: str | None = None
    model: str | None = None
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    # The whole compact ledger must fit, or the curator re-records facts it cannot see.
    max_input_tokens: int = Field(default=48_000, ge=1_024)
    # Reasoning counts against this: at 3000, 24% of calls in run ea3c67 ended in "length" with no JSON.
    max_output_tokens: int = Field(default=8_000, ge=256)
    max_ops: int = Field(default=40, ge=1)
    fact_max_chars: int = Field(default=300, ge=40)


class ContextGovernanceConfig(Base):
    """Context governance v3: focus-projected task state ledger."""

    working_set: WorkingSetConfig = Field(default_factory=WorkingSetConfig)
    budget: GovernanceBudgetConfig = Field(default_factory=GovernanceBudgetConfig)
    view: GovernanceViewConfig = Field(default_factory=GovernanceViewConfig)
    events: GovernanceEventsConfig = Field(default_factory=GovernanceEventsConfig)
    curator: CuratorConfig = Field(default_factory=CuratorConfig)
    extractors: list[str] = Field(default_factory=lambda: ["core"])
    include_manifest_content: bool = False


class WorldMemoryConfig(Base):
    """Long-term world memory (docs/memory-v1/prd.md); replaces task memory when enabled."""

    enabled: bool = True
    root: str = ".world-memory"  # relative to the launch directory, so experiment worktrees stay apart
    # The environment's identity, set by its launcher (Z-machine: the game file's hash); unset, the
    # server in the task picks the store, else the task itself (docs/memory-v1/stage2-plan.md M).
    scope: str | None = None
    state_view_ratio: float = Field(default=0.08, ge=0, le=0.3)


class Config(BaseSettings):
    """Root configuration for sn_agent."""

    model_config = ConfigDict(populate_by_name=True)

    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    context_governance: ContextGovernanceConfig = Field(
        default_factory=ContextGovernanceConfig,
        alias="contextGovernance",
    )
    world_memory: WorldMemoryConfig = Field(default_factory=WorldMemoryConfig, alias="worldMemory")

    @property
    def workspace_path(self) -> Path:
        """Get expanded workspace path."""
        return Path(self.agents.defaults.workspace).expanduser()

    def _match_provider(
        self, model: str | None = None
    ) -> tuple["ProviderConfig | None", str | None]:
        """Match provider config and its registry name. Returns (config, spec_name)."""
        from sn_agent.runtime.providers.registry import PROVIDERS, find_by_name

        forced = self.agents.defaults.provider
        if forced != "auto":
            spec = find_by_name(forced)
            if spec:
                p = getattr(self.providers, spec.name, None)
                return (p, spec.name) if p else (None, None)
            return None, None

        model_lower = (model or self.agents.defaults.model).lower()
        model_normalized = model_lower.replace("-", "_")
        model_prefix = model_lower.split("/", 1)[0] if "/" in model_lower else ""
        normalized_prefix = model_prefix.replace("-", "_")

        def _kw_matches(kw: str) -> bool:
            kw = kw.lower()
            return kw in model_lower or kw.replace("-", "_") in model_normalized

        # Explicit provider prefix wins — prevents `github-copilot/...codex` matching openai_codex.
        for spec in PROVIDERS:
            p = getattr(self.providers, spec.name, None)
            if p and model_prefix and normalized_prefix == spec.name:
                if spec.is_oauth or spec.is_local or p.api_key:
                    return p, spec.name

        # Match by keyword (order follows PROVIDERS registry)
        for spec in PROVIDERS:
            p = getattr(self.providers, spec.name, None)
            if p and any(_kw_matches(kw) for kw in spec.keywords):
                if spec.is_oauth or spec.is_local or p.api_key:
                    return p, spec.name

        # Fallback: configured local providers can route models without
        # provider-specific keywords (for example plain "llama3.2" on Ollama).
        # Prefer providers whose detect_by_base_keyword matches the configured api_base
        # (e.g. Ollama's "11434" in "http://localhost:11434") over plain registry order.
        local_fallback: tuple[ProviderConfig, str] | None = None
        for spec in PROVIDERS:
            if not spec.is_local:
                continue
            p = getattr(self.providers, spec.name, None)
            if not (p and p.api_base):
                continue
            if spec.detect_by_base_keyword and spec.detect_by_base_keyword in p.api_base:
                return p, spec.name
            if local_fallback is None:
                local_fallback = (p, spec.name)
        if local_fallback:
            return local_fallback

        # Fallback: gateways first, then others (follows registry order)
        # OAuth providers are NOT valid fallbacks — they require explicit model selection
        for spec in PROVIDERS:
            if spec.is_oauth:
                continue
            p = getattr(self.providers, spec.name, None)
            if p and p.api_key:
                return p, spec.name
        return None, None

    def get_provider(self, model: str | None = None) -> ProviderConfig | None:
        """Get matched provider config (api_key, api_base, extra_headers). Falls back to first available."""
        p, _ = self._match_provider(model)
        return p

    def get_provider_name(self, model: str | None = None) -> str | None:
        """Get the registry name of the matched provider (e.g. "deepseek", "openrouter")."""
        _, name = self._match_provider(model)
        return name

    def get_api_key(self, model: str | None = None) -> str | None:
        """Get API key for the given model. Falls back to first available key."""
        p = self.get_provider(model)
        return p.api_key if p else None

    def get_api_base(self, model: str | None = None) -> str | None:
        """Get API base URL for the given model. Applies default URLs for gateway/local providers."""
        from sn_agent.runtime.providers.registry import find_by_name

        p, name = self._match_provider(model)
        if p and p.api_base:
            return p.api_base
        # Only gateways get a default api_base here. Standard providers
        # resolve their base URL from the registry in the provider constructor.
        if name:
            spec = find_by_name(name)
            if spec and (spec.is_gateway or spec.is_local) and spec.default_api_base:
                return spec.default_api_base
        return None

    def effective_model(self) -> str:
        """实际发送给端点的模型名。

        当 provider 被强制指定（``provider`` 非 "auto"）时，剥去 model 先头的
        ``<已知provider>/`` 路由前缀（如 ``--provider custom`` 配 ``zhipu/glm-5.2``
        → 发送 ``glm-5.2``）；auto 模式保持原样（前缀是自动路由的依据）。
        """
        from sn_agent.runtime.providers.registry import find_by_name

        model = self.agents.defaults.model
        if self.agents.defaults.provider == "auto":
            return model
        prefix, sep, rest = model.partition("/")
        if sep and rest and find_by_name(prefix):
            return rest
        return model

    model_config = ConfigDict(env_prefix="SN_AGENT_", env_nested_delimiter="__")

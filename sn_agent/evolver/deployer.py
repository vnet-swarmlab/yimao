"""不可变发布包、阶段指针、复检与回滚。

``apply_candidate`` 只构建新的 release bundle 并移动 ``shadow`` 指针。普通任务默认只读取
``stable``；``promote`` 通过原子更新 channel pointer 晋级，不改写已有 bundle。这样 gate、
shadow 验证和稳定流量使用的是可追溯的不同资产快照。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from sn_agent.eval.taxonomy import normalize as normalize_task_type
from sn_agent.evolver.control_store import read_document, serialized, write_document
from sn_agent.evolver.patch_generator import PatchCandidate
from sn_agent.evolver.validation_gate import DEFAULT_MIN_EFFECT, ValidationResult
from sn_agent.evolver.version_manager import Release, VersionManager, _bump

# 只有这些 asset 类型有真实 bundle 通道。
APPLICABLE_ASSET_TYPES = ("prompt_rule", "skill")
RELEASE_STAGES = ("shadow", "canary", "stable")


def release_bundles_root(data_dir: str | Path) -> Path:
    return Path(data_dir) / "evolver" / "release_bundles"


def release_bundle_path(data_dir: str | Path, version: str) -> Path:
    return release_bundles_root(data_dir) / version


def channel_pointer_path(data_dir: str | Path, stage: str) -> Path:
    if stage not in RELEASE_STAGES:
        raise ValueError(f"非法发布阶段：{stage}")
    return Path(data_dir) / "evolver" / "channels" / f"{stage}.json"


def _channel_version(data_dir: str | Path, stage: str) -> str | None:
    payload = read_document(data_dir, f"channel:{stage}", legacy=channel_pointer_path(data_dir, stage))
    return str(payload["version"]) if payload and payload.get("version") else None


def channel_version(data_dir: str | Path, stage: str) -> str | None:
    """读取阶段当前版本，供度量和运维流程绑定不可变资产版本。"""
    return _channel_version(data_dir, stage)


def _write_channel(data_dir: str | Path, stage: str, version: str | None) -> None:
    write_document(data_dir, f"channel:{stage}", {"stage": stage, "version": version},
                   export=channel_pointer_path(data_dir, stage))


def resolve_release_bundle(data_dir: str | Path, stage: str = "stable") -> Path | None:
    version = _channel_version(data_dir, stage) if stage in RELEASE_STAGES else stage
    if version == "unreleased":
        return None
    if version and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", version):
        raise ValueError(f"Invalid release version: {version}")
    if not version:
        return None
    bundle = release_bundle_path(data_dir, version)
    if not bundle.is_dir():
        raise ValueError(f"Missing release bundle: {version}")
    return bundle


def bundle_hash(data_dir: str | Path, version: str | None) -> str | None:
    bundle = resolve_release_bundle(data_dir, version or "unreleased")
    if bundle is None:
        return None
    digest = hashlib.sha256()
    for path in sorted(p for p in bundle.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(bundle)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def deployed_rules_path(data_dir: str | Path, stage: str = "stable") -> Path:
    """返回某发布阶段的规则路径；无 pointer 时返回只读兼容旧路径。"""
    bundle = resolve_release_bundle(data_dir, stage)
    if bundle is not None:
        return bundle / "deployed_rules.md"
    return Path(data_dir) / "evolver" / "deployed_rules.md"


def recipes_store_path(data_dir: str | Path, stage: str = "stable") -> Path:
    """返回某发布阶段的 Recipe 路径；无 pointer 时兼容旧路径。"""
    bundle = resolve_release_bundle(data_dir, stage)
    if bundle is not None:
        return bundle / "recipes.json"
    return Path(data_dir) / "evolver" / "recipes.json"


def rule_applicability_path(data_dir: str | Path, stage: str = "stable") -> Path:
    """Return the applicability catalog beside the release Recipe store."""
    bundle = resolve_release_bundle(data_dir, stage)
    if bundle is not None:
        return bundle / "rule_applicability.json"
    return Path(data_dir) / "evolver" / "rule_applicability.json"


def release_skills_path(data_dir: str | Path, stage: str = "stable") -> Path | None:
    bundle = resolve_release_bundle(data_dir, stage)
    if bundle is None:
        return None
    skills = bundle / "skills"
    return skills if skills.is_dir() else None


def release_prompt_assets_available(
    data_dir: str | Path,
    workspace: str | Path,
    *,
    disabled_skills: list[str] | None = None,
    stage: str = "stable",
) -> bool:
    """Check discoverable release skills or renderable recipes, not actual invocation.

    A bundled skill title in the base prompt proves nothing about a release.
    Skills are selected on demand; recipes render only for matching coordinates.
    """
    from sn_agent.runtime.fragment_store import FragmentStore
    from sn_agent.runtime.skills import SkillsLoader

    root = release_skills_path(data_dir, stage)
    loader = SkillsLoader(
        Path(workspace).expanduser(),
        disabled_skills=set(disabled_skills or []),
        additional_skill_roots=[root] if root else None,
    )
    if any(entry["source"] == "release" for entry in loader.list_skills(filter_unavailable=False)):
        return True
    store = FragmentStore.load(recipes_store_path(data_dir, stage))
    return any(store.build_system_section(recipe.coord).strip() for recipe in store.all_recipes())


# skill 去重阈值：已部署 skill 与新内容词袋余弦 ≥ 此值即视为「同类」不重复上线。
# 实测校准：同一课（复用产物/别刷屏）不同措辞 ≈0.53，不同课（复用 vs 先拆子目标）≈0.30。
_SKILL_DEDUP_THRESHOLD = 0.5


def find_similar_deployed_skill(
    data_dir: str | Path,
    content: str,
    threshold: float = _SKILL_DEDUP_THRESHOLD,
    stage: str = "stable",
) -> str | None:
    """已部署 skill 里是否有与 content 高度相似的（词袋余弦≥threshold）；有则返回其名。

    skill 目录可发现、正文按需读取；同课重复上线仍会挤占目录预算。
    用轻量文本相似度做去重，无需跨 task_type 区分。
    """
    from sn_agent.utils.text_similarity import token_cosine

    body = (content or "").strip()
    skills_root = release_skills_path(data_dir, stage)
    if not body or skills_root is None:
        return None
    for skill_dir in sorted(skills_root.iterdir()):
        md = skill_dir / "SKILL.md"
        if not md.exists():
            continue
        existing = md.read_text(encoding="utf-8").split("---", 2)[-1].strip()
        if existing and token_cosine(body, existing) >= threshold:
            return skill_dir.name
    return None


# deployed_rules.md 条数上限（DEHO 防膨胀）：超限须先跑规则度量淘汰（compact_deployed_rules）
MAX_DEPLOYED_RULES = 20
# 同一份度量证据最多驱动几次容量置换，避免一个候选批次洗掉整个规则池。
MAX_CAPACITY_REPLACEMENTS_PER_EVIDENCE = 3
# deployed_rules.md 段落标题：``## <版本> · <candidate_id>``（见 _render_rule_section）
_RULE_ID_RE = re.compile(r"(?m)^##\s+\S+\s+·\s*(.+?)\s*$")

_ANCHOR_WORD_RE = None  # 惰性编译


class RuleCapacityError(ValueError):
    """A prompt-rule candidate cannot fit without evicting a distinct rule."""


def _extract_anchors(content: str, top_n: int = 5) -> list[str]:
    """从补丁内容提取 keyword_anchors（CJK 词块 / 英文词，频次 top-N，保序去重）。"""
    global _ANCHOR_WORD_RE
    import re

    if _ANCHOR_WORD_RE is None:
        _ANCHOR_WORD_RE = re.compile(r"[一-鿿]{2,6}|[a-zA-Z]{3,}")
    counts: dict[str, int] = {}
    for w in _ANCHOR_WORD_RE.findall(content or ""):
        counts[w] = counts.get(w, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])[:top_n]
    return [w for w, _ in ranked]


def releases_path(data_dir: str | Path) -> Path:
    """版本 + 回滚快照落盘路径。"""
    return Path(data_dir) / "evolver" / "releases.json"


def is_applicable(candidate: PatchCandidate) -> bool:
    """该候选的目标资产是否有真实落地通道。"""
    return candidate.target_asset_type in APPLICABLE_ASSET_TYPES


def _safe_slug(text: str, maxlen: int = 48) -> str:
    """把任意 candidate_id 净化成文件系统安全的目录名（真实签名含 / : & 空格）。"""
    import re

    slug = re.sub(r"[^0-9A-Za-z_]+", "-", text).strip("-")[:maxlen].strip("-")
    return slug or "x"


def _skill_dir(workspace: str | Path, candidate_id: str) -> Path:
    """进化技能的落地目录：``<workspace>/skills/evolved-<slug>/``（id 净化后）。"""
    return Path(workspace) / "skills" / f"evolved-{_safe_slug(candidate_id)}"


def _read_state(
    data_dir: str | Path,
    on_version_change: Callable[[str, str], None] | None = None,
) -> tuple[VersionManager, list[dict]]:
    path = releases_path(data_dir)
    data = read_document(data_dir, "releases", legacy=path)
    if not data:
        return VersionManager(on_version_change=on_version_change), []
    vm = VersionManager.from_dict(data.get("version_manager", {}), on_version_change=on_version_change)
    return vm, list(data.get("history", []))


def _write_state(data_dir: str | Path, vm: VersionManager, history: list[dict]) -> None:
    write_document(data_dir, "releases", {"version_manager": vm.to_dict(), "history": history},
                   export=releases_path(data_dir))


def _strip_rule_section(text: str, candidate_id: str) -> str:
    """删除 deployed_rules.md 中同 candidate_id 的旧段落（重复部署 = 更新规则内容）。"""
    import re

    pattern = re.compile(rf"(?ms)^## [^\n]*·\s*{re.escape(candidate_id)}\s*$.*?(?=^## |\Z)")
    return pattern.sub("", text)


def _weakness_key(candidate_id: str) -> str | None:
    """从 candidate_id 提取弱点标识（``patch-N-wk-…`` 的 wk 尾缀）。

    同一弱点跨批次会产出 patch 序号不同的候选（patch-5-wk-X 与 patch-6-wk-X），
    仅按 candidate_id 去重挡不住——实证 20 条配额里同弱点重复占 9 条
    （code -9 ×4、CancelledError ×3、interrupted ×2）。无 wk 段（manual-*）返回 None。
    """
    import re

    match = re.search(r"wk-.+$", candidate_id)
    return match.group(0) if match else None


_WK_KEY_MIN_PREFIX = 16  # 前缀判同的最短长度，防「wk-error」这类短键误合


def _same_weakness_key(key_a: str, key_b: str) -> bool:
    """两个 wk 键是否指向同一弱点（容忍上游截断造成的长度差）。

    error_signature 用 ``detail[:60]`` 截断，边界恰好切在内容中间时会产出
    ``…code -`` 与 ``…code -9`` 两个键，精确匹配就漏掉了——实证：同一个
    ``write_stdin code -9`` 弱点因此在 stable 里堆了 5 条规则。
    """
    if key_a == key_b:
        return True
    short, long = sorted((key_a, key_b), key=len)
    return len(short) >= _WK_KEY_MIN_PREFIX and long.startswith(short)


def _strip_same_weakness_sections(text: str, wk_key: str) -> str:
    """删除同弱点（wk 尾缀相同、patch 序号任意）的旧段落——同弱点只保留最新规则。"""
    kept: list[str] = []
    for section in re.split(r"(?m)(?=^## )", text):
        header = section.split("\n", 1)[0] if section.startswith("## ") else ""
        match = re.match(r"^## \S+ ·\s*patch-\d+-(.+?)\s*$", header)
        if match is not None and _same_weakness_key(match.group(1), wk_key):
            continue
        kept.append(section)
    return "".join(kept)


def _same_weakness_slug(slug_a: str, slug_b: str) -> bool:
    """两个 ``patch-N-…`` slug 是否指向同一弱点（_safe_slug 截断语义下的比较）。

    slug 被 _safe_slug 截到 48 字符，patch 序号位数不同会让 wk 尾缀截断点错位，
    故用「较短者是较长者前缀」判定；公共尾缀 ≥16 字符防误合。
    """
    import re

    parts = []
    for slug in (slug_a, slug_b):
        m = re.match(r"^patch-\d+-(.+)$", slug)
        if m is None:
            return False
        parts.append(m.group(1))
    short, long = sorted(parts, key=len)
    return len(short) >= 16 and long.startswith(short)


# 语义合并阈值：现库 20 条规则实测标定——异弱点对词袋余弦 max=0.58，
# 同弱点对 max=0.82。0.65 高于全部异弱点对：只合并确定重复；漏合并由
# wk-key 归并兜底，误删真知识不可接受，故取保守值。
_SEMANTIC_MERGE_THRESHOLD = 0.65


def _strip_semantic_duplicates(text: str, new_content: str) -> tuple[str, list[str]]:
    """删除与新规则语义重复（词袋余弦 ≥ 阈值）的既有段落。

    返回 (清理后文本, 被删段的 candidate_id 列表)——调用方用 id 列表同步收敛
    recipes 注入通道。manual-* 人工规则不参与合并（人工 > 自动，不被自动规则顶掉）。
    """
    import re

    from sn_agent.utils.text_similarity import token_cosine

    removed: list[str] = []
    kept: list[str] = []
    for sec in re.split(r"(?m)(?=^## )", text):
        header = sec.split("\n", 1)[0] if sec.startswith("## ") else ""
        m = re.match(r"^## \S+ ·\s*(.+?)\s*$", header)
        if m is None or m.group(1).startswith("manual"):
            kept.append(sec)
            continue
        body = "\n".join(
            line for line in sec.splitlines()[1:]
            if not line.strip().startswith("<!--")
        ).strip()
        if body and token_cosine(body, new_content) >= _SEMANTIC_MERGE_THRESHOLD:
            removed.append(m.group(1))
            continue
        kept.append(sec)
    return "".join(kept), removed


def _remove_chunks_by_ids(store, chunk_ids: list[str]) -> None:
    """按 candidate_id 集合从 recipes store 删 chunk（语义合并的通道同步收敛）。"""
    wanted = set(chunk_ids)
    if not wanted:
        return
    for recipe in list(store.all_recipes()):
        chunk = recipe.chunk
        if chunk is not None and chunk.chunk_id in wanted:
            store.remove_chunk(recipe.coord, chunk.chunk_id)


def _capacity_replacement(
    data_dir: str | Path, automatic_rule_ids: list[str]
) -> tuple[str, str] | None:
    """选择有充分失活证据的自动规则，返回 ``(rule_id, metrics_version)``。

    只使用至少两轮且平均 binary Rate1 < relapse 阈值的规则。manual 和
    policy_required 永不参与容量置换；同一证据版本最多置换固定数量，限制批量抖动。
    """
    from sn_agent.runtime.fragment_store import RELAPSE_BINARY, FragmentStore

    data_dir = Path(data_dir)
    metrics_root = data_dir / "evolver" / "rule_metrics"
    if not metrics_root.exists():
        return None
    stable = _channel_version(data_dir, "stable")
    paths = list(metrics_root.glob("*.json"))
    paths = [p for p in paths if not p.name.endswith(".evidence.json")]
    paths.sort(key=lambda p: (p.stem != stable, -p.stat().st_mtime_ns))
    allowed = set(automatic_rule_ids)
    _vm, history = _read_state(data_dir)
    for path in paths:
        metrics_version = path.stem
        used = sum(
            1 for item in history
            if item.get("capacity_metrics_version") == metrics_version
        )
        if used >= MAX_CAPACITY_REPLACEMENTS_PER_EVIDENCE:
            continue
        store = FragmentStore.load(path)
        candidates: dict[str, tuple[float, int]] = {}
        for recipe in store.all_recipes():
            chunk = recipe.chunk
            if (chunk is None or chunk.chunk_id not in allowed
                    or chunk.chunk_id.startswith("manual") or chunk.policy_required
                    or len(recipe.rate1_rounds) < 2):
                continue
            exposure_ids = read_document(data_dir, f"exposures:{metrics_version}:{chunk.chunk_id}") or []
            if len(exposure_ids) < 2:
                continue
            recent = recipe.rate1_rounds[-3:]
            mean = sum(recent) / len(recent)
            if mean >= RELAPSE_BINARY:
                continue
            previous = candidates.get(chunk.chunk_id)
            score = (mean, -len(recipe.rate1_rounds))
            if previous is None or score < previous:
                candidates[chunk.chunk_id] = score
        if candidates:
            victim = min(candidates, key=lambda rule_id: (*candidates[rule_id], rule_id))
            return victim, metrics_version
    return None


def _recipe_coords(candidate: PatchCandidate) -> list[tuple[str, str]]:
    """Resolve runtime Recipe coords without treating the asset hint as taxonomy."""
    applicability = candidate.applicability or {}
    raw_coords = applicability.get("coords", [])
    coords: list[tuple[str, str]] = []
    if isinstance(raw_coords, list):
        for raw in raw_coords:
            if not isinstance(raw, dict):
                continue
            segment = str(raw.get("segment_type") or "default").strip() or "default"
            task_type = str(raw.get("task_type") or "").strip()
            phase_id = str(raw.get("phase_id") or "").strip()
            if task_type:
                coords.append((task_type, segment))
            elif phase_id:
                coords.append((f"phase:{phase_id}", segment))
            else:
                coords.append(("*", segment))
    if not coords:
        # 兜底必须过 taxonomy 归一化。target_hint 来自归因的 asset_hint，对错误型
        # 弱点就是错误签名本身（实证：23 条已部署规则里 8 条的 coord 是
        # 'tool:write_stdin:process exited with code -9'、'error:CancelledError: '
        # 这类串）。这种 coord 永远匹配不上，规则等于投递到不存在的地址——这正是
        # 平均 Rate₁ 只有 3.3% 的一个主因。归一化后未知名落到 general，规则是否
        # 该激活改由 keyword_anchors / trigger_condition 决定。
        coords.append((normalize_task_type(candidate.target_hint), "default"))
    return list(dict.fromkeys(coords))


def _remove_superseded_weakness_chunks(store, wk_key: str, current_id: str) -> None:
    """从 recipes store 删除同弱点旧 chunk——md 段落归并后注入通道同步收敛。

    不删则被归并的旧规则仍经 Goal Context 的 Coord 注入生效（md 配额修了、
    注入通道泄漏）。"""
    for recipe in list(store.all_recipes()):
        chunk = recipe.chunk
        if chunk is None or chunk.chunk_id == current_id:
            continue
        if _weakness_key(chunk.chunk_id) == wk_key:
            store.remove_chunk(recipe.coord, chunk.chunk_id)


def _render_rule_section(version: str, candidate: PatchCandidate, gate: ValidationResult) -> str:
    return (
        f"## {version} · {candidate.candidate_id}\n"
        f"<!-- 归因：{candidate.rationale} | gate：{gate.detail} -->\n"
        f"{candidate.content.strip()}\n"
    )


def _render_skill_md(candidate: PatchCandidate) -> str:
    """合成按需发现的 SKILL.md；发布不意味着获得常驻执行权限。"""
    raw = candidate.rationale or candidate.candidate_id
    desc = " ".join(raw.split())[:120].replace('"', "'")
    return f'---\ndescription: "{desc}"\n---\n{candidate.content.strip()}\n'


def _base_bundle(data_dir: str | Path) -> Path | None:
    """连续 shadow 变更叠加；首个 shadow 从 stable 快照派生。"""
    return resolve_release_bundle(data_dir, "shadow") or resolve_release_bundle(data_dir, "stable")


def rule_capacity_reject_reason(
    data_dir: str | Path, candidate: PatchCandidate
) -> str | None:
    """Return a reason when a rule would exceed the bounded automatic-rule pool.

    Capacity is evaluated after same-id, same-weakness and semantic replacement,
    so updating an existing lesson remains possible when the pool is full.
    """
    if (candidate.target_asset_type != "prompt_rule"
            or candidate.candidate_id.startswith("manual")):
        return None
    base = _base_bundle(data_dir)
    rules_file = (
        base / "deployed_rules.md"
        if base is not None
        else Path(data_dir) / "evolver" / "deployed_rules.md"
    )
    rules = rules_file.read_text(encoding="utf-8") if rules_file.exists() else ""
    rules = _strip_rule_section(rules, candidate.candidate_id)
    weakness_key = _weakness_key(candidate.candidate_id)
    if weakness_key:
        rules = _strip_same_weakness_sections(rules, weakness_key)
    rules, _removed = _strip_semantic_duplicates(rules, candidate.content.strip())
    automatic = [
        rule_id for rule_id in _RULE_ID_RE.findall(rules)
        if not rule_id.startswith("manual")
    ]
    if len(automatic) < MAX_DEPLOYED_RULES:
        return None
    if _capacity_replacement(data_dir, automatic) is not None:
        return None
    return (
        f"自动 Prompt Rule 已达上限 {MAX_DEPLOYED_RULES} 条，且候选不能替换"
        "同 ID、同弱点或语义重复规则，也没有具备两轮低激活证据的可置换规则"
    )


def _create_bundle(data_dir: str | Path, version: str, base: Path | None) -> Path:
    bundle = release_bundle_path(data_dir, version)
    if bundle.exists():
        raise FileExistsError(f"release bundle 已存在：{bundle}")
    if base is not None:
        shutil.copytree(base, bundle)
    else:
        bundle.mkdir(parents=True)
        # 一次性兼容旧布局；迁移后运行时只跟随 channel pointer。
        legacy_rules = Path(data_dir) / "evolver" / "deployed_rules.md"
        legacy_recipes = Path(data_dir) / "evolver" / "recipes.json"
        legacy_applicability = Path(data_dir) / "evolver" / "rule_applicability.json"
        if legacy_rules.exists():
            shutil.copy2(legacy_rules, bundle / "deployed_rules.md")
        if legacy_recipes.exists():
            shutil.copy2(legacy_recipes, bundle / "recipes.json")
        if legacy_applicability.exists():
            shutil.copy2(legacy_applicability, bundle / "rule_applicability.json")
    return bundle


@serialized
def apply_candidate(
    data_dir: str | Path,
    candidate: PatchCandidate,
    gate_result: ValidationResult,
    *,
    workspace: str | Path | None = None,
    operation_id: str | None = None,
) -> Release:
    """把过 gate 候选写入新 bundle，并仅发布到 shadow。"""
    if operation_id:
        previous = read_document(data_dir, "release_operation:" + operation_id)
        if previous:
            return Release(**previous)
    if gate_result.decision == "reject":
        raise ValueError("Rejected candidate cannot be staged")
    if candidate.content_source == "placeholder":
        raise ValueError(
            "placeholder candidate cannot be deployed; generate or review real content first"
        )
    if not (candidate.content or "").strip():
        raise ValueError("空内容候选不可部署（内容生成可能失败）")
    if not is_applicable(candidate):
        raise ValueError(
            f"asset 类型 {candidate.target_asset_type!r} 暂无自动落地通道，"
            f"本次仅支持 {APPLICABLE_ASSET_TYPES}"
        )
    capacity_reason = rule_capacity_reject_reason(data_dir, candidate)
    if capacity_reason:
        raise RuleCapacityError(capacity_reason)

    vm, history = _read_state(data_dir)
    version_before = vm.current_version
    new_version = vm.merge_and_rebaseline(candidate.candidate_id)
    # 版本单调不复用：rollback 只回退指针、保留旧 bundle 目录（immutable）。若下次部署
    # 的版本号撞上残留目录，继续往后跳到第一个空闲版本，避免 FileExistsError。
    while release_bundle_path(data_dir, new_version).exists():
        new_version = _bump(new_version, "patch")
    vm.current_version = new_version
    release = Release(
        version=new_version,
        base_version=version_before,
        candidate_ids=[candidate.candidate_id],
    )
    vm.deploy(release, "shadow")

    bundle = _create_bundle(data_dir, new_version, _base_bundle(data_dir))
    entry: dict = {
        "version_before": version_before,
        "version_after": new_version,
        "candidate_id": candidate.candidate_id,
        "asset_kind": candidate.target_asset_type,
        "content": candidate.content,
        # label-free 健康信号：候选部署时测得的相对提升（供 recheck 比对）
        "metrics_at_deploy": {"mean_delta": gate_result.mean_delta},
        "gate": asdict(gate_result),
        "bundle": str(bundle),
        "previous_shadow": _channel_version(data_dir, "shadow"),
        "previous_channels": {stage: _channel_version(data_dir, stage) for stage in RELEASE_STAGES},
    }

    capacity_replacement: tuple[str, str] | None = None
    if candidate.target_asset_type == "skill":
        cur_slug = _safe_slug(candidate.candidate_id)
        skills_root = bundle / "skills"
        # P1-2 同弱点归并（skill 路径）：删同弱点旧 evolved 目录，只留最新
        if skills_root.exists():
            for old in skills_root.glob("evolved-patch-*"):
                old_slug = old.name.removeprefix("evolved-")
                if old_slug != cur_slug and _same_weakness_slug(old_slug, cur_slug):
                    shutil.rmtree(old, ignore_errors=True)
        sdir = skills_root / f"evolved-{cur_slug}"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "SKILL.md").write_text(_render_skill_md(candidate), encoding="utf-8")
        entry["skill_dir"] = str(sdir.relative_to(bundle))
    else:  # prompt_rule
        rules_file = bundle / "deployed_rules.md"
        rules_before = rules_file.read_text(encoding="utf-8") if rules_file.exists() else ""
        # 同 candidate_id 重复部署时替换旧段落而非追加，上限按唯一候选数计
        rules_before = _strip_rule_section(rules_before, candidate.candidate_id)
        # P1-2 同弱点归并：跨批次的同弱点候选（patch 序号不同）也替换而非追加
        wk_key = _weakness_key(candidate.candidate_id)
        if wk_key:
            rules_before = _strip_same_weakness_sections(rules_before, wk_key)
        # 语义合并：不同弱点 id 但内容语义重复的旧段也替换（阈值实测标定）
        rules_before, semantic_removed = _strip_semantic_duplicates(
            rules_before, candidate.content.strip()
        )
        rules_before = rules_before.strip()
        if rules_before:
            rules_before += "\n"
        # 防膨胀（方案C）：超限须先跑 measure_deployed_rules 淘汰低激活率规则。
        # manual-* 人工规则豁免（人工授权入库，不占也不受配额）；其余候选一律受限。
        # 显式提取 candidate_id 再判前缀——早前用 `·\s*(?!manual)` 否定预查有 bug：
        # \s* 会回溯到零宽，使预查检查 " manual…"（带前导空格）而非 "manual"，
        # 人工规则被误计入配额（实证：16 自动 + 5 人工被数成 21，卡死自动进化）。
        auto_rule_count = sum(
            1 for rule_id in _RULE_ID_RE.findall(rules_before)
            if not rule_id.startswith("manual")
        )
        if (not candidate.candidate_id.startswith("manual")
                and auto_rule_count >= MAX_DEPLOYED_RULES):
            automatic_ids = [
                rule_id for rule_id in _RULE_ID_RE.findall(rules_before)
                if not rule_id.startswith("manual")
            ]
            capacity_replacement = _capacity_replacement(data_dir, automatic_ids)
            if capacity_replacement is None:
                raise RuleCapacityError(
                    f"deployed_rules.md 已达上限 {MAX_DEPLOYED_RULES} 条，"
                    "且没有具备两轮低激活证据的可置换规则"
                )
            victim_id, metrics_version = capacity_replacement
            rules_before = _strip_rule_section(rules_before, victim_id).strip()
            if rules_before:
                rules_before += "\n"
            entry["capacity_replaced_rule"] = victim_id
            entry["capacity_metrics_version"] = metrics_version
        section = _render_rule_section(new_version, candidate, gate_result)
        new_text = (rules_before.rstrip() + "\n\n" + section) if rules_before.strip() else section
        rules_file.write_text(new_text, encoding="utf-8")

        # 统一注入通道（方案C）：同步写 Coord 化 Recipe（过 gate 即 validated），
        # 供 Goal Context 按 Coord 注入 + 离线 Rate₁ 度量三路分流淘汰。
        from sn_agent.runtime.fragment_store import Chunk, FragmentStore
        from sn_agent.runtime.rule_applicability import (
            RuleApplicability,
            RuleApplicabilityCatalog,
        )

        store = FragmentStore.load(bundle / "recipes.json")
        # P1-2 注入通道同步收敛：md 段归并了，同弱点/语义重复的旧 chunk 也要删
        if wk_key:
            _remove_superseded_weakness_chunks(store, wk_key, candidate.candidate_id)
        _remove_chunks_by_ids(store, semantic_removed)
        if capacity_replacement is not None:
            _remove_chunks_by_ids(store, [capacity_replacement[0]])
        coords = _recipe_coords(candidate)
        for coord in coords:
            recipe = store.add_chunk(coord, Chunk(
                chunk_id=candidate.candidate_id,
                text=candidate.rationale,
                fix_text=candidate.content.strip(),
                keyword_anchors=_extract_anchors(candidate.content),
            ))
            recipe.state = "validated"
        store.save(bundle / "recipes.json")
        entry["recipe_coord"] = list(coords[0])
        entry["recipe_coords"] = [list(coord) for coord in coords]

        catalog_path = bundle / "rule_applicability.json"
        catalog = (
            RuleApplicabilityCatalog.load(catalog_path)
            if catalog_path.exists()
            else RuleApplicabilityCatalog.from_fragment_store(store)
        )
        for removed_id in [
            *semantic_removed,
            *([capacity_replacement[0]] if capacity_replacement is not None else []),
        ]:
            catalog.remove(removed_id)
        applicability_payload = dict(candidate.applicability or {})
        if applicability_payload:
            applicability_payload["rule_id"] = candidate.candidate_id
            catalog.upsert(RuleApplicability.from_dict(applicability_payload))
        else:
            derived = RuleApplicabilityCatalog.from_fragment_store(store).get(
                candidate.candidate_id
            )
            if derived is not None:
                catalog.upsert(derived)
        catalog.save(catalog_path)
        entry["rule_applicability"] = (
            catalog.get(candidate.candidate_id).to_dict()
            if catalog.get(candidate.candidate_id) is not None
            else None
        )

    manifest = {
        "version": new_version,
        "base_version": version_before,
        "candidate_ids": [candidate.candidate_id],
        "asset_kind": candidate.target_asset_type,
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    history.append(entry)
    _write_state(data_dir, vm, history)
    _write_channel(data_dir, "shadow", new_version)
    from sn_agent.evolver.control_store import candidate_record
    from sn_agent.evolver.state import EvolverState
    candidate_record(data_dir, EvolverState.candidate_key(candidate.source_weakness_id, candidate.content),
                     {"stage": "staged", "version": new_version, "gate": asdict(gate_result)})
    if operation_id:
        write_document(data_dir, "release_operation:" + operation_id, {
            "version": release.version, "base_version": release.base_version,
            "candidate_ids": release.candidate_ids, "stage": "shadow",
        })
    return release


@serialized
def rollback(data_dir: str | Path) -> dict | None:
    """撤销最近一次 shadow 发布，只回退指针与版本状态；bundle 保持不可变。"""
    vm, history = _read_state(data_dir)
    if not history:
        return None

    entry = history.pop()
    _write_channel(data_dir, "shadow", entry.get("previous_shadow"))
    for stage in ("canary", "stable"):
        if _channel_version(data_dir, stage) == entry.get("version_after"):
            previous = entry.get("previous_channels", {}).get(stage)
            if previous and release_bundle_path(data_dir, previous).exists():
                _write_channel(data_dir, stage, previous)
            else:
                _write_channel(data_dir, stage, None)

    vm.current_version = entry.get("version_before", vm.current_version)
    if vm.deployments:
        vm.deployments.pop()
    cand_id = entry.get("candidate_id")
    if cand_id in vm.accepted:
        vm.accepted.remove(cand_id)
    _write_state(data_dir, vm, history)
    return entry


@serialized
def stage_rule_retirement(
    data_dir: str | Path,
    candidate_ids: list[str],
    recipe_store: object,
) -> Release | None:
    """从 stable 派生规则淘汰 release 到 shadow，不修改 stable bundle。"""
    import re

    retired = sorted(set(candidate_ids))
    if not retired:
        return None
    base = resolve_release_bundle(data_dir, "stable")
    stable_version = _channel_version(data_dir, "stable")
    if base is None or stable_version is None:
        raise ValueError("规则淘汰要求已有 stable release")
    shadow_version = _channel_version(data_dir, "shadow")
    if shadow_version not in (None, stable_version):
        raise ValueError("已有未晋级 shadow release，拒绝覆盖")

    vm, history = _read_state(data_dir)
    version_before = vm.current_version
    maintenance_id = "retire:" + ",".join(retired)
    new_version = vm.merge_and_rebaseline(maintenance_id)
    while release_bundle_path(data_dir, new_version).exists():
        new_version = _bump(new_version, "patch")
    vm.current_version = new_version
    bundle = _create_bundle(data_dir, new_version, base)

    rules_file = bundle / "deployed_rules.md"
    if rules_file.exists():
        text = rules_file.read_text(encoding="utf-8")
        for candidate_id in retired:
            pattern = re.compile(
                rf"(?ms)^## [^\n]*·\s*{re.escape(candidate_id)}\s*$.*?(?=^## |\Z)"
            )
            text = pattern.sub("", text)
        rules_file.write_text(text.strip() + ("\n" if text.strip() else ""), encoding="utf-8")

    # Retirement is deletion-only: never copy mutable metrics/refinement text into a release.
    from sn_agent.runtime.fragment_store import FragmentStore
    from sn_agent.runtime.rule_applicability import RuleApplicabilityCatalog

    store = FragmentStore.load(bundle / "recipes.json")
    _remove_chunks_by_ids(store, retired)
    store.save(bundle / "recipes.json")
    catalog_path = bundle / "rule_applicability.json"
    if catalog_path.exists():
        catalog = RuleApplicabilityCatalog.load(catalog_path)
        for rule_id in retired:
            catalog.remove(rule_id)
        catalog.save(catalog_path)

    release = Release(
        version=new_version,
        base_version=stable_version,
        candidate_ids=[maintenance_id],
    )
    vm.deploy(release, "shadow")
    manifest = {
        "version": new_version,
        "base_version": stable_version,
        "candidate_ids": [maintenance_id],
        "asset_kind": "rule_retirement",
        "retired_candidate_ids": retired,
    }
    (bundle / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    history.append({
        "version_before": version_before,
        "version_after": new_version,
        "candidate_id": maintenance_id,
        "asset_kind": "rule_retirement",
        "retired_candidate_ids": retired,
        "content": "",
        "bundle": str(bundle),
        "previous_shadow": shadow_version,
        "previous_channels": {stage: _channel_version(data_dir, stage) for stage in RELEASE_STAGES},
        "metrics_at_deploy": {},
    })
    _write_state(data_dir, vm, history)
    _write_channel(data_dir, "shadow", new_version)
    return release


def recheck(
    data_dir: str | Path,
    exam_tasks: list[str],
    *,
    config: object,
    scorer: Callable,
    workspace: str | Path | None = None,
    min_effect: float = DEFAULT_MIN_EFFECT,
    tolerance: float = 0.0,
) -> tuple[bool, list[str], ValidationResult] | None:
    """对最近一次部署做 label-free 配对复测，喂 ``should_rollback`` 判退化。

    复用 ``run_gate`` 复跑候选：把复测得到的相对提升与部署时记录的 ``metrics_at_deploy``
    比较，提升显著下滑（``success_rate`` 走低）即建议回滚。无部署历史返回 None。

    诚实边界：这是候选提升的**配对复测**（非线上流量指标），有状态环境有噪声，多 seed 更稳。
    """
    from sn_agent.evolver.gate_runner import run_gate

    _, history = _read_state(data_dir)
    if not history:
        return None
    entry = history[-1]
    res = run_gate(
        entry["content"], exam_tasks,
        config=config, data_dir=data_dir, scorer=scorer, min_effect=min_effect,
        candidate_release_stage="shadow",
    )
    measured = entry.get("metrics_at_deploy", {})
    previous_delta = measured.get("mean_delta", measured.get("success_rate"))
    need = previous_delta is not None and res.mean_delta < previous_delta - tolerance
    reasons = [f"mean_delta decreased: {previous_delta:g} -> {res.mean_delta:g}"] if need else []
    return need, reasons, res


def promote(
    data_dir: str | Path,
    stage: str,
    *,
    on_version_change: Callable[[str, str], None] | None = None,
    frozen_exam_tasks: list[str] | None = None,
    config: object | None = None,
    scorer: Callable | None = None,
    judge: object | None = None,
    min_effect: float = DEFAULT_MIN_EFFECT,
) -> Release | None:
    """把最近一次发布人工晋级到某阶段（canary/stable），触发 C-6 版本变更事件。

    **frozen 考卷闸门（方案B）**：提供 ``frozen_exam_tasks``（+config/scorer）时，
    晋级前对最近部署的候选内容在 frozen 考卷上复跑配对 gate——frozen 永不参与补丁
    生成，专防过拟合考卷；不 accepted 则抛 ``ValueError`` 拒绝晋级。
    未提供 frozen 考卷时保持纯人工闸门（原行为）。无部署历史返回 None。
    """
    if stage not in ("canary", "stable"):
        raise ValueError("promote 仅支持 canary/stable")
    expected_target = _channel_version(data_dir, stage)
    expected_shadow = _channel_version(data_dir, "shadow")
    expected_stable = _channel_version(data_dir, "stable")
    expected_hash = bundle_hash(data_dir, expected_shadow)
    expected_baseline_hash = bundle_hash(data_dir, expected_stable)
    vm, history = _read_state(data_dir, on_version_change=on_version_change)
    if not vm.deployments:
        return None
    if frozen_exam_tasks:
        if config is None or scorer is None:
            raise ValueError("frozen 考卷复检需要 config 与 scorer")
        if not history:
            raise ValueError("无部署内容可复检")
        from sn_agent.evolver.gate_runner import run_gate

        frozen_gate = run_gate(
            history[-1]["content"], frozen_exam_tasks,
            config=config, data_dir=data_dir, scorer=scorer, judge=judge,
            min_effect=min_effect,
            candidate_release_stage=expected_shadow,
            baseline_release_stage=expected_stable or "unreleased",
            min_cases=5, require_distinct_tasks=True,
        )
        if not frozen_gate.permits_promotion:
            raise ValueError(f"frozen 考卷未通过，拒绝晋级到 {stage}：{frozen_gate.detail}")
    from sn_agent.evolver.control_store import transaction

    with transaction(data_dir):
        if (_channel_version(data_dir, "shadow") != expected_shadow
                or _channel_version(data_dir, "stable") != expected_stable
                or _channel_version(data_dir, stage) != expected_target
                or bundle_hash(data_dir, expected_shadow) != expected_hash
                or bundle_hash(data_dir, expected_stable) != expected_baseline_hash):
            raise ValueError("Release channels changed during evaluation; retry with current bundles")
        if stage not in ("canary", "stable"):
            raise ValueError("promote 仅支持 canary/stable；shadow 由 apply_candidate 管理")
        vm, history = _read_state(data_dir, on_version_change=on_version_change)
        source_version = expected_shadow
        if not source_version:
            raise ValueError("无 shadow release 可晋级")
        source = vm.deployments[-1]
        release = vm.deploy(
            Release(
                version=source_version,
                base_version=source.base_version,
                candidate_ids=list(source.candidate_ids),
            ),
            stage,
        )
        for entry in history:
            if entry.get("version_after") == source_version:
                if _channel_version(data_dir, stage) != source_version:
                    entry.setdefault("previous_channels", {})[stage] = _channel_version(data_dir, stage)
                entry.setdefault("promotions", []).append({
                    "stage": stage, "source": source_version,
                    "authorization": "frozen_gate" if frozen_exam_tasks else "manual_override",
                })
        if stage == "canary":
            from sn_agent.evolver.canary import start_trial
            cfg = getattr(getattr(config, "evolution", None), "sentinel", None)
            start_trial(data_dir, source_version, expected_stable,
                        max_runs=getattr(cfg, "canary_max_runs", 20),
                        max_seconds=getattr(cfg, "canary_max_seconds", 3600))
        _write_channel(data_dir, stage, source_version)
        _write_state(data_dir, vm, history)
        return release


@serialized
def promote_to_live(data_dir: str | Path, version: str | None = None) -> str | None:
    """Explicit manual compatibility API; records an override and rollback provenance."""
    v = version or _channel_version(data_dir, "shadow")
    if v is None:
        return None
    if not release_bundle_path(data_dir, v).is_dir():
        raise ValueError(f"Unknown release: {v}")
    vm, history = _read_state(data_dir)
    for entry in history:
        if entry.get("version_after") == v:
            if _channel_version(data_dir, "stable") != v:
                entry.setdefault("previous_channels", {})["stable"] = _channel_version(data_dir, "stable")
            entry.setdefault("promotions", []).append({"stage": "stable", "authorization": "manual_override"})
    _write_state(data_dir, vm, history)
    _write_channel(data_dir, "stable", v)
    return v


@serialized
def rollback_channel(data_dir: str | Path, stage: str, *, expected_version: str) -> str | None:
    """Rollback the evaluated channel without discarding a newer shadow draft."""
    if _channel_version(data_dir, stage) != expected_version:
        raise ValueError("Channel changed since regression assessment")
    vm, history = _read_state(data_dir)
    entry = next((item for item in reversed(history) if item.get("version_after") == expected_version), None)
    if entry is None:
        raise ValueError("Missing release provenance")
    previous = entry.get("previous_channels", {}).get(stage)
    _write_channel(data_dir, stage, previous)
    entry.setdefault("rollbacks", []).append({"stage": stage, "previous": previous})
    _write_state(data_dir, vm, history)
    return previous

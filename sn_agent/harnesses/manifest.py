"""Harness manifest 形式化（Phase 0 产物 baseline harness：设计文档 §13 / C-4）。

把原先裸 ``yaml.safe_load`` + ``manifest["system_prompt"]`` 的加载改为**类型化
schema + 校验 + 统一异常**：必填字段缺失、版本号非法、system_prompt 文件缺失都会
抛出清晰的 ``HarnessError``，而不是 KeyError / FileNotFoundError。

v0 纪律（简洁优先）：只形式化实底字段（harness_id / version / system_prompt /
tools / skills / base_model / judge_version）；decision_prompt_rules、goal_policy
等版本化资产字段待 Phase 1+ 再补。
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+")


class HarnessError(Exception):
    """harness manifest 加载或校验失败。"""


class HarnessManifest(BaseModel):
    """root/domain harness 的 manifest schema。"""

    harness_id: str
    version: str
    system_prompt: str  # 相对 harness 目录的 system prompt 路径
    tools: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    base_model: str | None = None
    judge_version: str | None = None

    @field_validator("harness_id", "version", "system_prompt")
    @classmethod
    def _non_empty(cls, value: str, info) -> str:
        if not value or not str(value).strip():
            raise ValueError(f"{info.field_name} 不能为空")
        return value.strip()

    @field_validator("version")
    @classmethod
    def _semver_like(cls, value: str) -> str:
        if not _SEMVER_RE.match(value.strip()):
            raise ValueError(f"version 需形如 X.Y.Z，实际为 {value!r}")
        return value.strip()


def load_manifest(harness_dir: Path) -> HarnessManifest:
    """读取并校验 ``<harness_dir>/manifest.yaml``。失败抛 HarnessError。"""
    import yaml

    harness_dir = Path(harness_dir)
    path = harness_dir / "manifest.yaml"
    if not path.exists():
        raise HarnessError(f"manifest.yaml 不存在：{path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise HarnessError(f"manifest.yaml 解析失败：{exc}") from exc
    if not isinstance(data, dict):
        raise HarnessError("manifest.yaml 顶层必须是映射（mapping）")
    try:
        return HarnessManifest.model_validate(data)
    except ValidationError as exc:
        raise HarnessError(f"manifest 校验失败：{exc}") from exc


def load_harness(harness_dir: Path) -> tuple[HarnessManifest, str]:
    """加载 harness：返回 (校验后的 manifest, system prompt 文本)。"""
    harness_dir = Path(harness_dir)
    manifest = load_manifest(harness_dir)
    prompt_path = harness_dir / manifest.system_prompt
    if not prompt_path.exists():
        raise HarnessError(f"system_prompt 文件不存在：{prompt_path}")
    decision_base = prompt_path.read_text(encoding="utf-8")
    return manifest, decision_base

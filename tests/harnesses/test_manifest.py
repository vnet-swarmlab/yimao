"""S0.5 harness manifest 形式化测试。"""

from pathlib import Path

import pytest

from sn_agent.harnesses.manifest import (
    HarnessError,
    HarnessManifest,
    load_harness,
    load_manifest,
)

_VALID = """\
harness_id: root
version: 0.1.0
system_prompt: prompts/system.md
tools: [read_file, exec]
skills: [memory]
base_model: null
judge_version: null
"""


def _write(dir_: Path, manifest_text: str, with_prompt: bool = True) -> Path:
    (dir_ / "manifest.yaml").write_text(manifest_text, encoding="utf-8")
    if with_prompt:
        (dir_ / "prompts").mkdir(exist_ok=True)
        (dir_ / "prompts" / "system.md").write_text("BASE PROMPT", encoding="utf-8")
    return dir_


class TestLoadManifest:
    def test_valid(self, tmp_path):
        m = load_manifest(_write(tmp_path, _VALID))
        assert isinstance(m, HarnessManifest)
        assert m.harness_id == "root" and m.version == "0.1.0"
        assert m.tools == ["read_file", "exec"] and m.skills == ["memory"]
        assert m.base_model is None and m.judge_version is None

    def test_missing_file(self, tmp_path):
        with pytest.raises(HarnessError, match="不存在"):
            load_manifest(tmp_path)

    def test_missing_required_field(self, tmp_path):
        text = "version: 0.1.0\nsystem_prompt: prompts/system.md\n"  # 缺 harness_id
        with pytest.raises(HarnessError, match="校验失败"):
            load_manifest(_write(tmp_path, text))

    def test_empty_harness_id(self, tmp_path):
        text = "harness_id: '  '\nversion: 0.1.0\nsystem_prompt: prompts/system.md\n"
        with pytest.raises(HarnessError):
            load_manifest(_write(tmp_path, text))

    def test_bad_version(self, tmp_path):
        text = "harness_id: root\nversion: v1\nsystem_prompt: prompts/system.md\n"
        with pytest.raises(HarnessError, match="校验失败"):
            load_manifest(_write(tmp_path, text))

    def test_non_mapping_top_level(self, tmp_path):
        with pytest.raises(HarnessError, match="映射"):
            load_manifest(_write(tmp_path, "- just\n- a\n- list\n"))


class TestLoadHarness:
    def test_loads_manifest_and_prompt(self, tmp_path):
        manifest, base = load_harness(_write(tmp_path, _VALID))
        assert manifest.harness_id == "root"
        assert base == "BASE PROMPT"

    def test_missing_prompt_file(self, tmp_path):
        with pytest.raises(HarnessError, match="system_prompt 文件不存在"):
            load_harness(_write(tmp_path, _VALID, with_prompt=False))


class TestRealRootHarness:
    def test_shipped_root_harness_is_valid(self):
        # 仓库内置的 root harness 必须能通过 schema 校验
        root = Path(__file__).resolve().parents[2] / "sn_agent" / "harnesses" / "root"
        manifest, base = load_harness(root)
        assert manifest.harness_id == "root"
        assert manifest.version
        assert base.strip()
        assert "所有分析、规划、工具选择、结果判断与自我检查均使用中文" in base

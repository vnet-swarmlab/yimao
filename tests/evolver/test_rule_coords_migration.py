"""存量规则 coord 迁移。"""

from __future__ import annotations

import json

from sn_agent.evolver.migrations.rule_coords import migrate_file, needs_migration


def _write(path, recipes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"recipes": recipes}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _recipe(task_type, chunk_id, segment="default"):
    return {"coord": [task_type, segment], "chunk_id": chunk_id,
            "chunk": {"chunk_id": chunk_id, "text": "因", "fix_text": "果",
                      "keyword_anchors": [], "trigger_condition": None,
                      "policy_required": False},
            "state": "validated", "rate1_rounds": []}


class TestNeedsMigration:
    def test_error_signatures_need_migration(self):
        assert needs_migration("tool:write_stdin:process exited with code -9")
        assert needs_migration("error:CancelledError: ")
        assert needs_migration("interrupted")

    def test_valid_taxonomy_untouched(self):
        assert not needs_migration("interactive_env")
        assert not needs_migration("general")

    def test_wildcard_and_phase_are_not_taxonomy(self):
        """通配与 phase coord 不是任务类型,不该被归一化成 general。"""
        assert not needs_migration("*")
        assert not needs_migration("phase:p1")


class TestMigrateFile:
    def test_rewrites_bad_coord(self, tmp_path):
        p = _write(tmp_path / "r.json", [_recipe("error:CancelledError: ", "c1")])
        changes = migrate_file(p, apply=True)
        assert changes == [("error:CancelledError: ", "general", "c1")]
        assert json.loads(p.read_text())["recipes"][0]["coord"] == ["general", "default"]

    def test_dry_run_does_not_write(self, tmp_path):
        p = _write(tmp_path / "r.json", [_recipe("interrupted", "c1")])
        before = p.read_text()
        assert migrate_file(p, apply=False)
        assert p.read_text() == before

    def test_backup_created_on_apply(self, tmp_path):
        p = _write(tmp_path / "r.json", [_recipe("interrupted", "c1")])
        migrate_file(p, apply=True)
        assert p.with_suffix(".json.pre-coord-migration").exists()

    def test_idempotent(self, tmp_path):
        p = _write(tmp_path / "r.json", [_recipe("interrupted", "c1")])
        migrate_file(p, apply=True)
        assert migrate_file(p, apply=True) == []

    def test_no_rule_lost(self, tmp_path):
        p = _write(tmp_path / "r.json", [
            _recipe("interrupted", "c1"), _recipe("interactive_env", "c2"),
            _recipe("*", "c3"),
        ])
        migrate_file(p, apply=True)
        assert len(json.loads(p.read_text())["recipes"]) == 3

    def test_collision_yields_to_existing_entry(self, tmp_path):
        """迁移目标已有同 chunk 时让位,保留原条目的状态与计数。"""
        keep = _recipe("general", "c1")
        keep["rate1_rounds"] = [0.5]
        p = _write(tmp_path / "r.json", [keep, _recipe("interrupted", "c1")])
        migrate_file(p, apply=True)
        recipes = json.loads(p.read_text())["recipes"]
        assert len(recipes) == 1
        assert recipes[0]["rate1_rounds"] == [0.5]

    def test_collision_only_still_writes_file(self, tmp_path):
        """只丢重复项时 changes 为空,但仍须写盘——否则坏 coord 留在文件里,
        每次执行都重复报告,幂等性被破坏。"""
        p = _write(tmp_path / "r.json", [
            _recipe("general", "c1"), _recipe("interrupted", "c1")])
        migrate_file(p, apply=True)
        assert migrate_file(p, apply=True) == []
        assert len(json.loads(p.read_text())["recipes"]) == 1

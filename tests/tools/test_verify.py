"""Tests for post-action verification (lint-on-edit, SWE-agent ACI style)."""

import pytest

from sn_agent.tools.implementations import file_state
from sn_agent.tools.implementations.filesystem import EditFileTool, ReadFileTool, WriteFileTool
from sn_agent.tools.implementations.verify import verify_file_syntax


@pytest.fixture(autouse=True)
def _clear_file_state():
    file_state.clear()
    yield
    file_state.clear()


# ---------------------------------------------------------------------------
# Unit: verify_file_syntax
# ---------------------------------------------------------------------------

class TestVerifyFileSyntax:
    def test_valid_python_returns_none(self, tmp_path):
        f = tmp_path / "ok.py"
        assert verify_file_syntax(f, "def f():\n    return 1\n") is None

    def test_invalid_python_reports_line(self, tmp_path):
        f = tmp_path / "bad.py"
        feedback = verify_file_syntax(f, "def f(:\n    return 1\n")
        assert feedback is not None
        assert "Python" in feedback and "line" in feedback

    def test_valid_json_returns_none(self, tmp_path):
        f = tmp_path / "ok.json"
        assert verify_file_syntax(f, '{"a": 1}') is None

    def test_invalid_json_reports_problem(self, tmp_path):
        f = tmp_path / "bad.json"
        feedback = verify_file_syntax(f, '{"a": 1,}')
        assert feedback is not None and "JSON" in feedback

    def test_unsupported_extension_is_silent(self, tmp_path):
        f = tmp_path / "notes.txt"
        assert verify_file_syntax(f, "def f(: this is not python") is None

    def test_empty_json_is_silent(self, tmp_path):
        f = tmp_path / "empty.json"
        assert verify_file_syntax(f, "   ") is None


# ---------------------------------------------------------------------------
# Integration: edit/write surface the feedback in their result
# ---------------------------------------------------------------------------

class TestVerificationInTools:
    @pytest.mark.asyncio
    async def test_edit_breaking_python_appends_warning(self, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("def f():\n    return 1\n", encoding="utf-8")
        read = ReadFileTool(workspace=tmp_path)
        await read.execute(path=str(f))  # avoid read-before-edit warning
        edit = EditFileTool(workspace=tmp_path)

        result = await edit.execute(
            path=str(f), old_text="def f():", new_text="def f(:"
        )
        assert "Successfully edited" in result
        assert "⚠" in result and "Python" in result

    @pytest.mark.asyncio
    async def test_edit_keeping_valid_python_is_clean(self, tmp_path):
        f = tmp_path / "m.py"
        f.write_text("def f():\n    return 1\n", encoding="utf-8")
        read = ReadFileTool(workspace=tmp_path)
        await read.execute(path=str(f))
        edit = EditFileTool(workspace=tmp_path)

        result = await edit.execute(path=str(f), old_text="return 1", new_text="return 2")
        assert "Successfully edited" in result
        assert "⚠" not in result

    @pytest.mark.asyncio
    async def test_write_broken_json_appends_warning(self, tmp_path):
        write = WriteFileTool(workspace=tmp_path)
        result = await write.execute(path=str(tmp_path / "c.json"), content='{"a": 1,}')
        assert "Successfully wrote" in result
        assert "⚠" in result and "JSON" in result

    @pytest.mark.asyncio
    async def test_write_valid_python_is_clean(self, tmp_path):
        write = WriteFileTool(workspace=tmp_path)
        result = await write.execute(
            path=str(tmp_path / "c.py"), content="x = 1\n"
        )
        assert "Successfully wrote" in result
        assert "⚠" not in result

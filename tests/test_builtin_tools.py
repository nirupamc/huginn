"""Tests for the three built-in tools: calculator, read_file, list_files."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from app.tools.builtin.calculator import CalculatorTool
from app.tools.builtin.list_files import ListFilesTool
from app.tools.builtin.read_file import ReadFileTool


# ===========================================================================
# Calculator
# ===========================================================================


@pytest.fixture
def calc() -> CalculatorTool:
    return CalculatorTool()


async def test_calc_simple_addition(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "2 + 2"})
    assert result.success
    assert result.output == "4"


async def test_calc_simple_subtraction(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "10 - 3"})
    assert result.success
    assert result.output == "7"


async def test_calc_multiplication(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "6 * 7"})
    assert result.success
    assert result.output == "42"


async def test_calc_division(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "10 / 4"})
    assert result.success
    assert float(result.output) == pytest.approx(2.5)


async def test_calc_modulo(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "10 % 3"})
    assert result.success
    assert result.output == "1"


async def test_calc_exponentiation(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "2 ** 8"})
    assert result.success
    assert result.output == "256"


async def test_calc_parentheses(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "(15 * 3) - 7"})
    assert result.success
    assert result.output == "38"


async def test_calc_unary_negative(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "-5 + 3"})
    assert result.success
    assert result.output == "-2"


async def test_calc_division_by_zero(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "10 / 0"})
    assert not result.success
    assert "zero" in result.error.lower()


async def test_calc_rejects_function_call(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "abs(-5)"})
    assert not result.success


async def test_calc_rejects_import(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "__import__('os')"})
    assert not result.success


async def test_calc_rejects_string_literal(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "'hello'"})
    assert not result.success


async def test_calc_rejects_attribute_access(calc: CalculatorTool) -> None:
    result = await calc.execute({"expression": "(1).bit_length()"})
    assert not result.success


async def test_calc_missing_expression(calc: CalculatorTool) -> None:
    result = await calc.execute({})
    assert not result.success


# ===========================================================================
# ReadFileTool
# ===========================================================================


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """Create a temporary workspace with a known file."""
    (tmp_path / "hello.txt").write_text("hello world", encoding="utf-8")
    (tmp_path / "numbers.txt").write_text("42\n187\n93", encoding="utf-8")
    return tmp_path


@pytest.fixture
def reader(workspace: Path) -> ReadFileTool:
    return ReadFileTool(workspace_path=workspace)


async def test_read_file_valid(reader: ReadFileTool) -> None:
    result = await reader.execute({"path": "hello.txt"})
    assert result.success
    assert result.output == "hello world"


async def test_read_file_missing_returns_error(reader: ReadFileTool) -> None:
    result = await reader.execute({"path": "doesnotexist.txt"})
    assert not result.success
    assert result.error is not None


async def test_read_file_path_traversal_rejected(reader: ReadFileTool) -> None:
    result = await reader.execute({"path": "../../secret.txt"})
    assert not result.success
    assert result.error is not None


async def test_read_file_absolute_external_path_rejected(
    reader: ReadFileTool, tmp_path: Path
) -> None:
    # Use an absolute path pointing outside the workspace.
    external = str(Path(tempfile.gettempdir()) / "external.txt")
    result = await reader.execute({"path": external})
    assert not result.success


async def test_read_file_missing_argument(reader: ReadFileTool) -> None:
    result = await reader.execute({})
    assert not result.success


# ===========================================================================
# ListFilesTool
# ===========================================================================


@pytest.fixture
def lister(workspace: Path) -> ListFilesTool:
    return ListFilesTool(workspace_path=workspace)


async def test_list_files_returns_files(lister: ListFilesTool, workspace: Path) -> None:
    result = await lister.execute({})
    assert result.success
    assert result.output is not None
    # Both files created by the workspace fixture should appear.
    assert "hello.txt" in result.output
    assert "numbers.txt" in result.output


async def test_list_files_metadata_count(lister: ListFilesTool) -> None:
    result = await lister.execute({})
    assert result.success
    assert result.metadata["count"] == 2


async def test_list_files_recursive(workspace: Path) -> None:
    sub = workspace / "sub"
    sub.mkdir()
    (sub / "deep.txt").write_text("deep", encoding="utf-8")
    lister = ListFilesTool(workspace_path=workspace)
    result = await lister.execute({"recursive": True})
    assert result.success
    assert result.metadata["count"] == 3


async def test_list_files_traversal_rejected(lister: ListFilesTool) -> None:
    result = await lister.execute({"path": "../../"})
    assert not result.success


async def test_list_files_empty_directory() -> None:
    with tempfile.TemporaryDirectory() as td:
        lister = ListFilesTool(workspace_path=Path(td))
        result = await lister.execute({})
        assert result.success
        assert result.metadata["count"] == 0

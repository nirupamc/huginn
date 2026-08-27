"""Built-in calculator tool — M1 migration.

Uses a typed ``CalculatorArgs`` Pydantic model so the executor can
validate arguments before calling ``execute()``.

Unchanged from M0:
- safe AST evaluator (only +/-*/%/** and parentheses)
- unsafe expressions remain blocked
- all existing ToolResult behavior preserved
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from pydantic import BaseModel, Field

from app.tools.base import BaseTool, ToolResult
from app.tools.errors import ToolErrorCode
from app.tools.retry import NO_RETRY, RetryPolicy

# ---------------------------------------------------------------------------
# Typed argument model
# ---------------------------------------------------------------------------


class CalculatorArgs(BaseModel):
    """Arguments for the calculator tool."""

    expression: str = Field(
        ...,
        min_length=1,
        description="Arithmetic expression to evaluate, e.g. '(15 * 3) - 7'",
    )


# ---------------------------------------------------------------------------
# Safe AST evaluator (unchanged from M0)
# ---------------------------------------------------------------------------

_BINARY_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class UnsafeExpressionError(ValueError):
    """Raised when the expression contains disallowed AST nodes."""


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise UnsafeExpressionError(f"Unsupported constant type: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Unsupported operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand))
    raise UnsafeExpressionError(f"Disallowed expression node: {type(node).__name__}")


def safe_eval(expression: str) -> float:
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise SyntaxError(f"Invalid expression syntax: {exc}") from exc
    return _eval_node(tree)


# ---------------------------------------------------------------------------
# Tool
# ---------------------------------------------------------------------------


class CalculatorTool(BaseTool):
    """Evaluate safe arithmetic expressions.

    Error classification:
        unsafe AST / bad syntax / missing arg → INVALID_ARGUMENTS
        division by zero                       → EXECUTION_ERROR
    """

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Evaluate a safe arithmetic expression and return the numeric result. "
            "Supports: + - * / % ** and parentheses. "
            "Does NOT support function calls, imports, or variable access."
        )

    @property
    def args_model(self):
        return CalculatorArgs

    @property
    def read_only(self) -> bool:
        return True

    @property
    def retry_policy(self) -> RetryPolicy:
        return NO_RETRY

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        # The executor validates arguments before calling this, but keep a
        # defensive check so the tool is safe to call directly in tests.
        expression: str = arguments.get("expression", "")
        if not expression or not expression.strip():
            return ToolResult.fail(
                "Missing required argument: 'expression'",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )

        try:
            result = safe_eval(expression)
        except UnsafeExpressionError as exc:
            return ToolResult.fail(
                f"Unsafe expression rejected: {exc}",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )
        except SyntaxError as exc:
            return ToolResult.fail(
                f"Syntax error in expression: {exc}",
                metadata={"error_code": ToolErrorCode.INVALID_ARGUMENTS},
            )
        except ZeroDivisionError:
            return ToolResult.fail(
                "Division by zero",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(
                f"Calculation error: {exc}",
                metadata={"error_code": ToolErrorCode.EXECUTION_ERROR},
            )

        formatted = int(result) if result == int(result) else result
        return ToolResult.ok(
            output=str(formatted),
            metadata={"expression": expression, "result": result},
        )

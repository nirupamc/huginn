"""Built-in calculator tool.

Evaluates safe arithmetic expressions using Python's ``ast`` module.
Only a restricted subset of AST node types is allowed, preventing
arbitrary code execution, imports, attribute access, and function calls.

Supported operations:
    +  -  *  /  %  **  ( )  unary + / -
"""

from __future__ import annotations

import ast
import operator
from typing import Any

from app.models.base import ToolSchema
from app.tools.base import BaseTool, ToolResult

# ---------------------------------------------------------------------------
# Safe AST evaluator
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
    """Recursively evaluate a safe arithmetic AST node.

    Raises:
        UnsafeExpressionError: If the expression contains anything beyond
            numbers and basic arithmetic operators.
        ZeroDivisionError: Propagated from the operator.
    """
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise UnsafeExpressionError(
            f"Unsupported constant type: {type(node.value).__name__}"
        )

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(
                f"Unsupported operator: {type(node.op).__name__}"
            )
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return op_fn(left, right)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise UnsafeExpressionError(
                f"Unsupported unary operator: {type(node.op).__name__}"
            )
        return op_fn(_eval_node(node.operand))

    raise UnsafeExpressionError(
        f"Disallowed expression node: {type(node).__name__}"
    )


def safe_eval(expression: str) -> float:
    """Parse and evaluate a safe arithmetic expression.

    Args:
        expression: A string such as ``"(15 * 3) - 7"``.

    Returns:
        The numeric result as a float.

    Raises:
        UnsafeExpressionError: If the expression contains forbidden constructs.
        SyntaxError:            If the expression cannot be parsed.
        ZeroDivisionError:      If the expression divides by zero.
    """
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

    Arguments:
        expression (str): The arithmetic expression to evaluate.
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
    def schema(self) -> ToolSchema:
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression to evaluate, e.g. '(15 * 3) - 7'",
                    }
                },
                "required": ["expression"],
            },
        )

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        expression: str = arguments.get("expression", "")
        if not expression or not expression.strip():
            return ToolResult.fail("Missing required argument: 'expression'")

        try:
            result = safe_eval(expression)
        except UnsafeExpressionError as exc:
            return ToolResult.fail(f"Unsafe expression rejected: {exc}")
        except SyntaxError as exc:
            return ToolResult.fail(f"Syntax error in expression: {exc}")
        except ZeroDivisionError:
            return ToolResult.fail("Division by zero")
        except Exception as exc:  # noqa: BLE001
            return ToolResult.fail(f"Calculation error: {exc}")

        # Format result: drop the trailing .0 for integer results.
        formatted = int(result) if result == int(result) else result
        return ToolResult.ok(
            output=str(formatted),
            metadata={"expression": expression, "result": result},
        )

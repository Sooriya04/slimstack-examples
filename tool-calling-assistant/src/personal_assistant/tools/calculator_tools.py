"""Safe AST-based calculator tool using SlimStack's @tool decorator."""

from __future__ import annotations

import ast
import math
import operator
from typing import Callable

from slimstack import Tool, tool

_MAX_EXPONENT = 1000

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST) -> int | float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal: {node.value!r}.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown name or constant: {node.id!r}.")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}.")
        return op_fn(_eval_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}.")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safe limit ({_MAX_EXPONENT}).")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only simple calls to allowed math functions are supported.")
        fn = _SAFE_FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Unsupported function: {node.func.id!r}.")
        args = [_eval_node(arg) for arg in node.args]
        return float(fn(*args))

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}.")


def _format_number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError("Result is not a finite number.")
    if value == 0:
        return "0"
    rounded = round(value, 10)
    return f"{rounded:.10f}".rstrip("0").rstrip(".")


@tool
def calculate(expression: str) -> str:
    """Safely evaluate a mathematical expression (no arbitrary code execution).

    Supports +, -, *, /, //, %, **, parentheses, constants (pi, e), and functions
    (abs, round, min, max, sqrt, sin, cos, tan, log, log10, exp, floor, ceil).

    Args:
        expression: Math expression to evaluate (e.g., '(2 + 3) * 4', 'sqrt(144) + pi').
    """
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression must not be empty.")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid math expression {expression!r}: {exc.msg}") from exc

    try:
        result = _eval_node(tree)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    return f"{cleaned} = {_format_number(result)}"


CALCULATOR_TOOLS: list[Tool] = [calculate]

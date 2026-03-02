"""Safe calculator tool: evaluates a single mathematical expression."""
from __future__ import annotations
import ast
import operator

# Only allow these binary and unary operators
BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers allowed")
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        op = BINARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("Operator not allowed")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, (ast.USub, ast.UAdd)):
            return UNARY_OPS[type(node.op)](_eval_node(node.operand))
        raise ValueError("Unary operator not allowed")
    raise ValueError("Invalid expression")


def calculator(expression: str) -> dict:
    """Evaluate a single mathematical expression and return the result.

    Use this for arithmetic: numbers, +, -, *, /, //, **, %, and parentheses.
    Only numeric expressions are allowed (no variables or function calls).

    Args:
        expression: A math expression string, e.g. "2 + 3 * 4", "(10 - 2) / 4", "2 ** 10".

    Returns:
        dict: {"result": <number>} or {"error": "..."} on invalid input or math error.
    """
    if not expression or not expression.strip():
        return {"error": "Empty expression."}
    expr = expression.strip()
    try:
        tree = ast.parse(expr, mode="eval")
        result = _eval_node(tree.body)
        if isinstance(result, float) and result == int(result):
            result = int(result)
        return {"result": result}
    except SyntaxError as e:
        return {"error": f"Invalid syntax: {e}"}
    except ValueError as e:
        return {"error": str(e)}
    except ZeroDivisionError:
        return {"error": "Division by zero."}

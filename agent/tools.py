"""
The tools the agent can call.

Three tools, each covering a different kind of work:

  search_documents(query)  -> RAG retrieval over the indexed files
  calculator(expression)   -> exact arithmetic, done by Python, not by the LLM
  list_documents()         -> what is currently indexed

They are built as a closure over the pipeline so the tools always see the
current index, and they are plain LangChain `@tool` objects, which means
`llm.bind_tools(tools)` and `tool.invoke(...)` both work.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import List

from langchain_core.tools import BaseTool, tool

from rag.pipeline import RagPipeline

# --------------------------------------------------------------------- safety
_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

_FUNCTIONS = {"sqrt": math.sqrt, "abs": abs, "round": round}
_CONSTANTS = {"pi": math.pi, "e": math.e}

MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 100


def safe_eval(expression: str) -> float:
    """
    Evaluate an arithmetic expression without `eval()`.

    The expression is parsed into an AST and only number literals, the operators
    above, a few maths functions and two constants are allowed. Anything else
    (attribute access, names, calls to unknown functions, comprehensions) raises
    ValueError. This is the standard "never pass model output to eval" pattern.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Empty expression.")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError("Expression is too long.")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Cannot parse expression: {exc.msg}") from exc

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numbers are allowed.")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise ValueError("Exponent is too large.")
            return _BINARY_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _FUNCTIONS or node.keywords:
                raise ValueError(f"Function {node.func.id!r} is not allowed.")
            return _FUNCTIONS[node.func.id](*[_eval(arg) for arg in node.args])
        raise ValueError(f"Unsupported element: {type(node).__name__}")

    result = _eval(tree)
    if isinstance(result, complex) or abs(result) > 1e15:
        raise ValueError("Result is out of range.")
    return result


# ---------------------------------------------------------------------- tools
def build_tools(pipeline: RagPipeline) -> List[BaseTool]:
    """Create the tool set bound to a specific RAG pipeline."""

    @tool("search_documents")
    def search_documents(query: str) -> str:
        """Search the indexed course documents for passages relevant to a query.

        Use this for any question about the course material, policies, dates,
        grades, models or setup steps. Input is a short search query.
        """
        if not pipeline.is_indexed():
            return (
                "The document index is empty. Tell the user to upload a file or "
                "index the sample documents first."
            )
        chunks = pipeline.retrieve(query)
        if not chunks:
            return "No relevant passages were found in the indexed documents."
        return pipeline.format_context(chunks)

    @tool("calculator")
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression exactly, e.g. '0.4 * 100' or '2**10'.

        Use this for any numeric computation instead of calculating mentally.
        Supports + - * / // % **, parentheses, sqrt(), abs(), round(), pi, e.
        """
        try:
            value = safe_eval(expression)
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            return f"Cannot evaluate {expression!r}: {exc}"
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return f"{expression.strip()} = {value}"

    @tool("list_documents")
    def list_documents() -> str:
        """List the documents currently in the index, with their chunk counts."""
        sources = pipeline.indexed_sources()
        if not sources:
            return "The index is empty; no documents are loaded."
        return "Indexed documents:\n" + "\n".join(f"- {name}" for name in sources)

    return [search_documents, calculator, list_documents]


def tool_by_name(tools: List[BaseTool], name: str) -> BaseTool:
    for item in tools:
        if item.name == name:
            return item
    raise KeyError(name)


def calculator_tool(tools: List[BaseTool]) -> BaseTool:
    return tool_by_name(tools, "calculator")

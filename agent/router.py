"""
Conditional routing: decide which path a question takes before answering.

Two layers, on purpose:

1. Deterministic guards (regex + keyword lists). Pure arithmetic always goes to
   the calculator; "what files do you have?" always goes to the listing tool.
   These are cheap, exact, and cannot be argued out of by a 3B model.

2. An LLM classifier for everything else, with a one-word answer and a
   heuristic fallback if the model replies with something unparseable.

Why not let the LLM decide everything? On a small local model the classifier is
the least reliable step, and a wrong route costs the user a wrong answer. Guards
make the common cases deterministic and keep the LLM's job small.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


class Route(str, Enum):
    DOCUMENTS = "documents"
    MATH = "math"
    LIST = "list"
    CHAT = "chat"


@dataclass
class RouteDecision:
    route: Route
    reason: str
    decided_by: str  # "guard" or "llm"
    expression: Optional[str] = None


ROUTER_PROMPT = """You classify a student's question into exactly one category.

Categories:
- documents : the answer should come from the course documents (policies,
              dates, grades, setup steps, definitions, explanations).
- list      : the student asks which documents or files are available.
- math      : the question is pure arithmetic and must be computed.
- chat      : small talk, or a question that is not about the documents.

Reply with ONE word only: documents, list, math, or chat.

Examples:
Q: What is the late submission penalty?      -> documents
Q: Which files do you have?                  -> list
Q: What is 17 times 23?                      -> math
Q: Hello, how are you?                       -> chat
Q: Explain embeddings in one line.           -> documents

Question: {question}
Category:"""

_FILLERS = [
    "what is", "what's", "whats", "how much is", "how much", "calculate",
    "compute", "please", "equals", "=", "?", "؟",
    "احسب", "كام", "يساوي", "بكام", "من فضلك",
]

_ARITHMETIC_RE = re.compile(r"^[\d\s\.\+\-\*/\(\)%]+$")

_LIST_WORDS = [
    "what documents", "which documents", "what files", "which files",
    "list the documents", "list documents", "what sources", "which sources",
    "list files", "indexed documents", "ايه المستندات", "المستندات اللي",
    "ايه الملفات", "الملفات المتاحة",
]


def extract_expression(question: str) -> Optional[str]:
    """
    Return a pure arithmetic expression contained in the question, or None.

    "What is 0.4 * 100?"  -> "0.4 * 100"
    "What is 40% of the grade?" -> None  (has words, so it is a document question)
    """
    text = question.lower().strip()
    for filler in _FILLERS:
        text = text.replace(filler, " ")
    text = re.sub(r"\s+", " ", text).strip()

    if not text or not _ARITHMETIC_RE.match(text):
        return None
    if not re.search(r"[\d]", text):
        return None
    # Require a real operator: a bare number is not a calculation.
    if not re.search(r"[\+\-\*/%]", text):
        return None

    return text.replace("%", "/100")


def _parse_label(raw: str) -> Optional[Route]:
    text = (raw or "").lower()
    # Take whichever label appears first; small models sometimes add a sentence.
    positions = {}
    for route in Route:
        position = text.find(route.value)
        if position != -1:
            positions[route] = position
    if not positions:
        return None
    return min(positions, key=positions.get)


def route_query(
    question: str,
    llm=None,
    has_documents: bool = True,
) -> RouteDecision:
    """Classify a question into one route, using guards first and the LLM second."""
    expression = extract_expression(question)

    # Guard 1: pure arithmetic.
    if expression:
        return RouteDecision(Route.MATH, "pure arithmetic expression", "guard", expression)

    # Guard 2: asking what is in the index.
    lowered = question.lower()
    if any(word in lowered for word in _LIST_WORDS):
        return RouteDecision(Route.LIST, "asks which documents are available", "guard")

    # Guard 3: nothing indexed, so a document question cannot be answered.
    if not has_documents:
        return RouteDecision(
            Route.CHAT,
            "no documents indexed, so the RAG path is not available",
            "guard",
        )

    # Everything else: ask the model, with a safe fallback.
    if llm is None:
        return RouteDecision(Route.DOCUMENTS, "default when no model is available", "guard")

    try:
        prompt = ChatPromptTemplate.from_template(ROUTER_PROMPT)
        chain = prompt | llm | StrOutputParser()
        raw = chain.invoke({"question": question})
        route = _parse_label(raw)
    except Exception:  # noqa: BLE001 - a router failure must not break the answer
        route = None

    if route is None:
        return RouteDecision(Route.DOCUMENTS, "router output unreadable, defaulting", "llm")

    if route is Route.MATH:
        # The model said "math" but there is no expression we can trust.
        return RouteDecision(Route.DOCUMENTS, "model said math without an expression", "llm")

    return RouteDecision(route, f"model classified as {route.value}", "llm")

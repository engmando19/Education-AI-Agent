"""
Offline smoke test: proves the RAG half of the project works without a model.

    python scripts/smoke_test.py

It indexes the sample documents into a temporary vector store, then checks:

  * the documents load and chunk
  * the embedding model runs
  * retrieval finds the right passage for a known question
  * the router sends each kind of question to the right place
  * the calculator computes correctly and refuses unsafe input

No Ollama and no API key are needed. The LLM answer step is the only thing that
cannot be checked here.
"""

from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.router import Route, route_query, extract_expression  # noqa: E402
from agent.tools import safe_eval  # noqa: E402
from config import settings as base_settings  # noqa: E402
from rag.pipeline import RagPipeline  # noqa: E402

PASSED = 0
FAILED = 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"[pass] {label}")
    else:
        FAILED += 1
        print(f"[FAIL] {label} {detail}")


def main() -> int:
    print("=" * 62)
    print(" AI Agents Lab - offline smoke test")
    print("=" * 62)

    tmpdir = Path(tempfile.mkdtemp(prefix="ai_lab_smoke_"))
    settings = dataclasses.replace(
        base_settings,
        persist_dir=tmpdir / "chroma",
        collection_name="smoke_test_docs",
    )

    # ---------------------------------------------------------------- index
    pipeline = RagPipeline(settings)
    stats = pipeline.index_folder(settings.data_dir, reset=True)
    print(f"\nIndexed {stats['documents']} documents -> {stats['chunks']} chunks")
    check("documents were loaded", stats["documents"] >= 3, str(stats))
    check("chunks were produced", stats["chunks"] >= 3, str(stats))
    check("store reports the chunk count", pipeline.chunk_count() == stats["chunks"])

    # ------------------------------------------------------------- retrieval
    cases = [
        ("What percentage of the grade is the project?", "course_handbook.md"),
        ("Which model should I use on an 8 GB laptop?", "ollama_and_hardware.md"),
        ("Why do we overlap chunks?", "rag_explained.md"),
    ]
    print("\nRetrieval")
    for question, expected in cases:
        chunks = pipeline.retrieve(question, k=4)
        top = chunks[0].source if chunks else "none"
        check(f"{question!r} -> {top}", top == expected, f"(expected {expected})")

    # ---------------------------------------------------------------- router
    print("\nRouter guards")
    check("pure arithmetic is detected", extract_expression("what is 12 * 8?") == "12 * 8")
    check("a percent question is not arithmetic",
          extract_expression("what percent of the grade is the project?") is None)
    decision = route_query("what is 12 * 8?", llm=None)
    check("math question routes to math", decision.route is Route.MATH, str(decision))
    decision = route_query("which documents do you have?", llm=None)
    check("list question routes to list", decision.route is Route.LIST, str(decision))
    decision = route_query("What is the late penalty?", llm=None, has_documents=True)
    check("policy question defaults to documents", decision.route is Route.DOCUMENTS)
    decision = route_query("What is the late penalty?", llm=None, has_documents=False)
    check("empty index falls back to chat", decision.route is Route.CHAT)

    # ------------------------------------------------------------ calculator
    print("\nCalculator")
    check("2 + 3 * 4 = 14", safe_eval("2 + 3 * 4") == 14)
    check("0.45 * 100 = 45.0", safe_eval("0.45 * 100") == 45.0)
    check("sqrt(144) = 12", safe_eval("sqrt(144)") == 12)
    check("2**10 = 1024", safe_eval("2**10") == 1024)
    for bad in ["__import__('os').system('dir')", "open('x')", "9**999", "1/0"]:
        try:
            safe_eval(bad)
            check(f"rejects {bad!r}", False, "(it was evaluated!)")
        except Exception:  # noqa: BLE001
            check(f"rejects {bad!r}", True)

    # ------------------------------------------------------------- formatting
    context = pipeline.format_context(pipeline.retrieve("grading", k=2))
    check("context block is numbered", context.startswith("[1]"), context[:40])

    print("\n" + "=" * 62)
    print(f" {PASSED} passed, {FAILED} failed")
    if FAILED == 0:
        print(" RAG side is working. The LLM answer needs Ollama running.")
    print("=" * 62)
    return 0 if FAILED == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

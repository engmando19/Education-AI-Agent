"""
Streamlit UI for the AI Agents Lab project.

Run it with:  streamlit run app.py

The file only does UI work: session state, widgets, rendering. All the real
logic lives in `rag/` and `agent/`, so it can be tested without a browser.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="AI Agents Lab - RAG + LangChain Agent",
    page_icon="🤖",
    layout="wide",
)

from config import settings  # noqa: E402
from agent.agent import AgentAnswer, RoutedRAGAgent, ToolCallingAgent  # noqa: E402
from agent.memory import ConversationMemory  # noqa: E402
from llm.factory import check_llm_connection  # noqa: E402
from rag.pipeline import RagPipeline  # noqa: E402


# --------------------------------------------------------------- cached pieces
@st.cache_resource(show_spinner="Loading the embedding model (first run only)...")
def get_pipeline() -> RagPipeline:
    return RagPipeline(settings)


@st.cache_data(ttl=30, show_spinner=False)
def connection_status() -> tuple[bool, str]:
    return check_llm_connection(settings)


def get_memory() -> ConversationMemory:
    if "memory" not in st.session_state:
        st.session_state.memory = ConversationMemory(settings.history_turns)
    return st.session_state.memory


def get_display() -> list:
    if "display" not in st.session_state:
        st.session_state.display = []
    return st.session_state.display


def get_agent(mode: str, pipeline: RagPipeline):
    """One agent per mode, rebuilt only when the mode changes."""
    cache = st.session_state.setdefault("agents", {})
    if mode not in cache:
        cache[mode] = (
            ToolCallingAgent(pipeline, settings)
            if mode == "tools"
            else RoutedRAGAgent(pipeline, settings)
        )
    return cache[mode]


def reset_agents() -> None:
    st.session_state.pop("agents", None)


# --------------------------------------------------------------------- sidebar
pipeline = get_pipeline()

with st.sidebar:
    st.title("AI Agents Lab")
    st.caption("RAG + LangChain agent, running on your machine")

    ok, message = connection_status()
    if ok:
        st.success(message, icon="✅")
    else:
        st.error(message, icon="⚠️")

    st.divider()
    st.subheader("Documents")
    uploads = st.file_uploader(
        "Add .txt, .md or .pdf files",
        type=["txt", "md", "markdown", "pdf"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("Index uploaded", disabled=not uploads):
            with st.spinner("Chunking and embedding..."):
                try:
                    stats = pipeline.index_uploads(uploads, reset=False)
                    reset_agents()
                    st.success(f"Added {stats['chunks']} chunks.")
                    if stats.get("skipped"):
                        st.warning("Skipped: " + ", ".join(stats["skipped"]))
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not index: {exc}")
    with col_b:
        if st.button("Index samples"):
            with st.spinner("Indexing the sample documents..."):
                try:
                    stats = pipeline.index_folder(reset=True)
                    reset_agents()
                    st.success(
                        f"Indexed {stats['documents']} documents "
                        f"into {stats['chunks']} chunks."
                    )
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not index samples: {exc}")

    if st.button("Clear index"):
        pipeline.clear()
        reset_agents()
        st.session_state.display = []
        get_memory().clear()
        st.rerun()

    sources = pipeline.indexed_sources()
    if sources:
        st.caption(f"{pipeline.chunk_count()} chunks in the index:")
        for name in sources:
            st.caption(f"• {name}")
    else:
        st.caption("The index is empty.")

    st.divider()
    st.subheader("Agent")
    mode_label = st.radio(
        "Agentic pattern",
        options=["Conditional routing (auto)", "Tool calling (model decides)"],
        help=(
            "Auto routing: a classifier sends each question to the retrieval "
            "chain, the calculator, or the file lister. Tool calling: the model "
            "itself picks the tools."
        ),
    )
    mode = "tools" if mode_label.startswith("Tool") else "auto"

    if st.button("Clear conversation"):
        get_memory().clear()
        st.session_state.display = []
        st.rerun()

    with st.expander("Configuration (from .env)"):
        for key, value in settings.describe().items():
            st.caption(f"**{key}**: `{value}`")


# ------------------------------------------------------------------ main panel
st.title("Course Assistant")
st.caption(
    f"Model: `{settings.active_model_name}` via {settings.llm_provider} · "
    f"embeddings: `{settings.embedding_model}` · "
    f"{pipeline.chunk_count()} chunks indexed"
)

if not pipeline.is_indexed():
    st.info(
        "The document index is empty. Click **Index samples** in the sidebar to "
        "load the three sample documents, or upload your own file."
    )

for entry in get_display():
    with st.chat_message(entry["role"]):
        st.markdown(entry["text"])
        if entry.get("meta"):
            st.caption(entry["meta"])
        if entry.get("sources"):
            with st.expander(f"Sources ({len(entry['sources'])})"):
                for chunk in entry["sources"]:
                    st.markdown(f"**{chunk.label}**")
                    st.text(chunk.text[:900])
                    if chunk.score is not None:
                        st.caption(f"relevance score: {chunk.score}")
        if entry.get("tools"):
            st.caption("tools: " + " → ".join(entry["tools"]))

question = st.chat_input("Ask about the course documents...")

if question:
    memory = get_memory()
    memory.add_user(question)
    get_display().append({"role": "user", "text": question})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                agent = get_agent(mode, pipeline)
                result: AgentAnswer = agent.answer(question, memory)
                text = result.text
                meta = f"route: {result.route}"
                if result.notes:
                    meta += " · " + " · ".join(result.notes)
                tools_used = result.tool_calls
                sources = result.sources
            except Exception as exc:  # noqa: BLE001 - show the real error, do not hide it
                text = (
                    "**Something went wrong while answering.**\n\n"
                    f"`{type(exc).__name__}: {exc}`\n\n"
                    "Check that Ollama is running (`ollama serve`) and that the "
                    "model is pulled (`ollama pull "
                    f"{settings.ollama_model}`), then try again."
                )
                meta = "error"
                tools_used, sources = [], []

        st.markdown(text)
        if meta:
            st.caption(meta)

    memory.add_ai(text)
    get_display().append(
        {
            "role": "assistant",
            "text": text,
            "meta": meta,
            "sources": sources,
            "tools": tools_used,
        }
    )
    st.rerun()

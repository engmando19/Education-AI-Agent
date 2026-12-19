"""
Central configuration for the AI Agents Lab project.

Every setting can be overridden with an environment variable (or a line in the
`.env` file next to this file). Nothing else in the project reads `os.environ`
directly, so this module is the single place to look when you want to know
"where does that value come from?".
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

# Load .env once, before anything reads the environment.
load_dotenv(BASE_DIR / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer, got {raw!r}")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the configuration."""

    # --- LLM provider -------------------------------------------------
    # "ollama" = local model (default, works offline and costs nothing)
    # "openai" = any OpenAI-compatible HTTP API (OpenAI, Groq, OpenRouter,
    #            Together, a university gateway, ...)
    llm_provider: str = "ollama"
    temperature: float = 0.1

    # --- Local inference (Ollama) -------------------------------------
    ollama_model: str = "qwen2.5:3b"
    ollama_base_url: str = "http://localhost:11434"

    # --- External API -------------------------------------------------
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = ""  # empty = the official OpenAI endpoint

    # --- Embeddings + vector store ------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    collection_name: str = "ai_agents_lab_docs"
    persist_dir: Path = field(default_factory=lambda: BASE_DIR / "storage" / "chroma")

    # --- Chunking + retrieval -----------------------------------------
    chunk_size: int = 800
    chunk_overlap: int = 120
    retriever_k: int = 4
    # Cosine-similarity floor. 0.0 keeps everything (a negative score means the
    # passage is unrelated or opposed); raise it to 0.2-0.3 for stricter answers.
    min_score: float = 0.0

    # --- Agent ---------------------------------------------------------
    history_turns: int = 6        # how many past turns are given to the model
    max_agent_steps: int = 4      # hard cap on the tool-calling loop

    # --- Sample data ---------------------------------------------------
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")

    @classmethod
    def from_env(cls) -> "Settings":
        provider = _env_str("AI_LAB_LLM_PROVIDER", "ollama").lower()
        if provider not in {"ollama", "openai"}:
            raise ValueError(
                "AI_LAB_LLM_PROVIDER must be 'ollama' or 'openai', "
                f"got {provider!r}"
            )

        return cls(
            llm_provider=provider,
            temperature=_env_float("AI_LAB_TEMPERATURE", 0.1),
            ollama_model=_env_str("AI_LAB_OLLAMA_MODEL", "qwen2.5:3b"),
            ollama_base_url=_env_str(
                "AI_LAB_OLLAMA_BASE_URL", "http://localhost:11434"
            ).rstrip("/"),
            openai_model=_env_str("AI_LAB_OPENAI_MODEL", "gpt-4o-mini"),
            openai_api_key=_env_str("AI_LAB_OPENAI_API_KEY", ""),
            openai_base_url=_env_str("AI_LAB_OPENAI_BASE_URL", "").rstrip("/"),
            embedding_model=_env_str(
                "AI_LAB_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            embedding_device=_env_str("AI_LAB_EMBEDDING_DEVICE", "cpu"),
            collection_name=_env_str("AI_LAB_COLLECTION", "ai_agents_lab_docs"),
            persist_dir=Path(
                _env_str("AI_LAB_PERSIST_DIR", str(BASE_DIR / "storage" / "chroma"))
            ),
            chunk_size=_env_int("AI_LAB_CHUNK_SIZE", 800),
            chunk_overlap=_env_int("AI_LAB_CHUNK_OVERLAP", 120),
            retriever_k=_env_int("AI_LAB_RETRIEVER_K", 4),
            min_score=_env_float("AI_LAB_MIN_SCORE", 0.0),
            history_turns=_env_int("AI_LAB_HISTORY_TURNS", 6),
            max_agent_steps=_env_int("AI_LAB_MAX_AGENT_STEPS", 4),
            data_dir=Path(_env_str("AI_LAB_DATA_DIR", str(BASE_DIR / "data"))),
        )

    @property
    def active_model_name(self) -> str:
        """The model the app will actually talk to, for display in the UI."""
        if self.llm_provider == "ollama":
            return self.ollama_model
        return self.openai_model

    def describe(self) -> dict:
        """Small dict used by the sidebar and the setup checker."""
        return {
            "provider": self.llm_provider,
            "model": self.active_model_name,
            "ollama_base_url": self.ollama_base_url,
            "embedding_model": self.embedding_model,
            "collection": self.collection_name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "retriever_k": self.retriever_k,
            "min_score": self.min_score,
        }


# Import this from anywhere: `from config import settings`
settings = Settings.from_env()

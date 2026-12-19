"""
Model factory.

The rest of the project never imports ChatOllama or ChatOpenAI directly; it asks
this module for "a chat model" and gets the one selected by the environment.
That is what makes the local / external switch a one-line change:

    AI_LAB_LLM_PROVIDER=ollama   ->  local model through Ollama
    AI_LAB_LLM_PROVIDER=openai   ->  any OpenAI-compatible HTTP API
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from functools import lru_cache
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

from config import Settings, settings as default_settings


class LLMConnectionError(RuntimeError):
    """Raised when the configured model cannot be reached."""


@lru_cache(maxsize=4)
def _build(provider: str, temperature: float, model: str, base_url: str,
           api_key: str, cache_tag: str) -> BaseChatModel:
    """
    Build (and cache) one chat model.

    `lru_cache` matters: creating a ChatOllama object is cheap, but Streamlit
    reruns the whole script on every click, and a cached model keeps the
    underlying HTTP connection warm.
    """
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=base_url or "http://localhost:11434",
            temperature=temperature,
            # Keep the model resident in RAM between questions; on a laptop the
            # reload cost is bigger than the generation cost for short answers.
            keep_alive="10m",
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not api_key:
            raise LLMConnectionError(
                "AI_LAB_OPENAI_API_KEY is empty. Either put a key in .env or "
                "switch back to the local model with AI_LAB_LLM_PROVIDER=ollama"
            )
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url or None,
        )

    raise LLMConnectionError(f"Unknown provider {provider!r}")


def get_chat_model(
    settings: Settings = None,
    temperature: Optional[float] = None,
) -> BaseChatModel:
    """Return the chat model configured for this run."""
    settings = settings or default_settings
    temp = settings.temperature if temperature is None else temperature

    # The API key is part of the cache key so that editing .env and restarting
    # (or switching accounts) never silently reuses an old client.
    cache_tag = f"{settings.openai_api_key[-6:]}" if settings.openai_api_key else ""

    return _build(
        settings.llm_provider,
        temp,
        settings.active_model_name,
        settings.ollama_base_url if settings.llm_provider == "ollama"
        else settings.openai_base_url,
        settings.openai_api_key,
        cache_tag,
    )


def check_llm_connection(settings: Settings = None, timeout: float = 3.0) -> tuple[bool, str]:
    """
    Cheap, dependency-free health check used by the UI and scripts/check_setup.py.

    Returns (ok, human readable message). For Ollama we call the local HTTP API
    with urllib instead of building a model object, so this works even when the
    server is down and can report exactly which models are installed.
    """
    settings = settings or default_settings

    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            return False, "AI_LAB_OPENAI_API_KEY is not set."
        return True, f"External API configured: {settings.openai_model}"

    url = f"{settings.ollama_base_url}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        return False, (
            f"Cannot reach Ollama at {settings.ollama_base_url} ({exc.reason}).\n"
            "Fix: open a terminal and run `ollama serve`, then retry."
        )
    except Exception as exc:  # noqa: BLE001 - we want to show any failure
        return False, f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}"

    installed = [m.get("name", "") for m in payload.get("models", [])]
    wanted = settings.ollama_model
    # Ollama reports "qwen2.5:3b"; a pull of "qwen2.5" shows up as "qwen2.5:latest".
    if wanted in installed or any(name.split(":")[0] == wanted.split(":")[0] for name in installed):
        return True, f"Ollama is running. Model '{wanted}' is installed."

    listed = ", ".join(installed) if installed else "none"
    return False, (
        f"Ollama is running but model '{wanted}' is not installed "
        f"(installed: {listed}).\nFix: run `ollama pull {wanted}`."
    )

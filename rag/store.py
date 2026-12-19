"""
Embeddings + vector store (Chroma, persisted on disk).

Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
  * 384 dimensions, ~90 MB download, runs on CPU in milliseconds per chunk.
  * Small enough for a modest laptop; good enough for course-sized corpora.
  * Swappable through AI_LAB_EMBEDDING_MODEL if a bigger model is wanted.

Vector store: Chroma, persisted to `storage/chroma` so the index survives a
restart and the demo works instantly the second time.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from config import Settings, settings as default_settings


@lru_cache(maxsize=2)
def _embeddings(model_name: str, device: str) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        # Cosine similarity via normalised vectors: the standard setup for
        # sentence-transformers + Chroma.
        encode_kwargs={"normalize_embeddings": True},
    )


def get_embeddings(settings: Settings = None) -> Embeddings:
    settings = settings or default_settings
    return _embeddings(settings.embedding_model, settings.embedding_device)


def _collection_name(name: str) -> str:
    """Chroma requires 3-512 chars from [a-zA-Z0-9._-]."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "-", name).strip("-.")
    if len(cleaned) < 3:
        cleaned = f"docs-{cleaned}"
    return cleaned[:512]


def _open_store(settings: Settings):
    from langchain_chroma import Chroma

    settings.persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=_collection_name(settings.collection_name),
        embedding_function=get_embeddings(settings),
        persist_directory=str(settings.persist_dir),
        # Cosine distance: the natural metric for normalised sentence
        # embeddings, and the one the relevance score in the UI assumes.
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_vectorstore(
    chunks: List[Document],
    settings: Settings = None,
    reset: bool = False,
) -> "Chroma":  # noqa: F821 - imported lazily inside
    """
    Embed chunks and write them to Chroma.

    reset=True wipes the collection first (used by "Rebuild index"); reset=False
    appends, which is what "Add documents" does.
    """
    if not chunks:
        raise ValueError("No chunks to index.")

    settings = settings or default_settings
    store = _open_store(settings)

    if reset:
        try:
            store.reset_collection()
        except Exception:  # noqa: BLE001 - older chroma builds lack the helper
            _delete_persisted_dir(settings)
            store = _open_store(settings)

    # Insert in batches: one huge add() call can blow up memory on a small
    # laptop, and a batched loop shows progress in the UI.
    batch_size = 128
    for start in range(0, len(chunks), batch_size):
        store.add_documents(chunks[start:start + batch_size])

    return store


def load_vectorstore(settings: Settings = None) -> Optional["Chroma"]:  # noqa: F821
    """Open the persisted collection, or return None when nothing is indexed."""
    settings = settings or default_settings
    try:
        store = _open_store(settings)
    except Exception:  # noqa: BLE001 - corrupt/absent store is not fatal
        return None

    try:
        if store._collection.count() == 0:  # noqa: SLF001 - public count API
            return None
    except Exception:  # noqa: BLE001
        return None
    return store


def _delete_persisted_dir(settings: Settings) -> None:
    import shutil

    path = Path(settings.persist_dir)
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)

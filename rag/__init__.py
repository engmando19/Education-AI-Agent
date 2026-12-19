"""RAG layer: load -> split -> embed -> store -> retrieve -> answer."""

from rag.loader import SUPPORTED_SUFFIXES, load_folder, load_paths, load_uploads
from rag.pipeline import Answer, RagPipeline, RetrievedChunk
from rag.splitter import split_documents
from rag.store import build_vectorstore, get_embeddings, load_vectorstore

__all__ = [
    "SUPPORTED_SUFFIXES",
    "load_folder",
    "load_paths",
    "load_uploads",
    "split_documents",
    "get_embeddings",
    "build_vectorstore",
    "load_vectorstore",
    "RagPipeline",
    "RetrievedChunk",
    "Answer",
]

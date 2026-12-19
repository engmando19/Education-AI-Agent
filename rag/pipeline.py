"""
The RAG pipeline itself: index, retrieve, and answer with citations.

This class is deliberately independent of Streamlit so it can be unit-tested
or driven from a script (see scripts/smoke_test.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import Settings, settings as default_settings
from rag import loader, splitter, store as store_module

GROUNDED_SYSTEM_PROMPT = """You are a study assistant for a university course.
You answer questions about the course documents that were given to you.

Rules you must follow:
1. Use ONLY the numbered context passages below. Do not use outside knowledge.
2. Cite the passage you used, like this: [1] or [2]. Cite every claim.
3. If the context does not contain the answer, say clearly that the answer is
   not in the indexed documents, and suggest what the user could upload.
   Never invent an answer.
4. Answer in the same language as the question (Arabic question -> Arabic answer).
5. Be short and direct. Two to five sentences unless the question needs a list.

Context passages:
{context}
"""


@dataclass
class RetrievedChunk:
    """One retrieved passage, ready to be shown in the UI."""

    index: int
    text: str
    source: str
    chunk_index: int = 0
    chunk_of: int = 0
    score: Optional[float] = None

    @property
    def label(self) -> str:
        return f"[{self.index}] {self.source} (passage {self.chunk_index}/{self.chunk_of})"


@dataclass
class Answer:
    """What the pipeline hands back to the UI or the agent."""

    text: str
    sources: List[RetrievedChunk] = field(default_factory=list)
    route: str = "documents"
    notes: List[str] = field(default_factory=list)


class RagPipeline:
    def __init__(self, settings: Settings = None):
        self.settings = settings or default_settings
        self._store = None

    # ------------------------------------------------------------------ index
    @property
    def store(self):
        """Lazily open the persisted vector store (None when empty)."""
        if self._store is None:
            self._store = store_module.load_vectorstore(self.settings)
        return self._store

    def chunk_count(self) -> int:
        store = self.store
        if store is None:
            return 0
        try:
            return store._collection.count()  # noqa: SLF001
        except Exception:  # noqa: BLE001
            return 0

    def is_indexed(self) -> bool:
        return self.chunk_count() > 0

    def indexed_sources(self) -> List[str]:
        """Distinct document names currently in the store."""
        store = self.store
        if store is None:
            return []
        try:
            payload = store._collection.get(include=["metadatas"])  # noqa: SLF001
        except Exception:  # noqa: BLE001
            return []

        seen: dict[str, int] = {}
        for meta in payload.get("metadatas") or []:
            name = (meta or {}).get("source", "unknown")
            seen[name] = seen.get(name, 0) + 1
        return [f"{name} ({count} chunks)" for name, count in sorted(seen.items())]

    def index_documents(self, documents: Sequence[Document], reset: bool = True) -> dict:
        """Chunk + embed + store. Returns a small stats dict for the UI."""
        if not documents:
            raise ValueError("No readable text found in the selected documents.")

        chunks = splitter.split_documents(
            list(documents),
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self._store = store_module.build_vectorstore(chunks, self.settings, reset=reset)
        return {
            "documents": len(documents),
            "chunks": len(chunks),
            "reset": reset,
        }

    def index_folder(self, folder: Path | str = None, reset: bool = True) -> dict:
        folder = Path(folder or self.settings.data_dir)
        documents = loader.load_folder(folder)
        if not documents:
            raise FileNotFoundError(f"No supported files found in {folder}")
        return self.index_documents(documents, reset=reset)

    def index_uploads(self, files, reset: bool = False) -> dict:
        documents, skipped = loader.load_uploads(files)
        if not documents:
            raise ValueError("None of the uploaded files contained readable text.")
        stats = self.index_documents(documents, reset=reset)
        stats["skipped"] = skipped
        return stats

    def clear(self) -> None:
        store = self.store
        if store is not None:
            try:
                store.reset_collection()
            except Exception:  # noqa: BLE001
                pass
        self._store = None

    # --------------------------------------------------------------- retrieve
    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievedChunk]:
        """Similarity search. Returns [] when nothing is indexed."""
        store = self.store
        if store is None:
            return []

        k = k or self.settings.retriever_k
        # `similarity_search_with_score` returns a *distance* (smaller = closer)
        # because the collection uses cosine space. Convert it to a similarity
        # in [-1, 1] so the UI can show "0.42 is a weak match, 0.71 is strong".
        pairs = store.similarity_search_with_score(query, k=k)

        chunks: List[RetrievedChunk] = []
        for doc, distance in pairs:
            meta = doc.metadata or {}
            score = None
            if distance is not None:
                score = round(1.0 - float(distance), 4)
            if score is not None and score < self.settings.min_score:
                # Below the threshold: drop it instead of handing the model
                # unrelated text (see "Ignoring the score" in the RAG notes).
                continue

            chunks.append(
                RetrievedChunk(
                    index=len(chunks) + 1,
                    text=doc.page_content.strip(),
                    source=meta.get("source", "unknown"),
                    chunk_index=int(meta.get("chunk_index", 0) or 0),
                    chunk_of=int(meta.get("chunk_of", 0) or 0),
                    score=score,
                )
            )
        return chunks

    @staticmethod
    def format_context(chunks: Sequence[RetrievedChunk]) -> str:
        if not chunks:
            return "(no passages retrieved)"
        blocks = []
        for chunk in chunks:
            blocks.append(
                f"[{chunk.index}] source: {chunk.source} "
                f"(passage {chunk.chunk_index}/{chunk.chunk_of})\n{chunk.text}"
            )
        return "\n\n".join(blocks)

    # ----------------------------------------------------------------- answer
    def answer(self, question: str, llm=None, k: Optional[int] = None) -> Answer:
        """One-shot grounded answer (no conversation memory)."""
        from llm.factory import get_chat_model

        if not self.is_indexed():
            return Answer(
                text="No documents are indexed yet. Add a file in the sidebar, or "
                     "click 'Index the sample documents', then ask again.",
                notes=["index is empty"],
            )

        chunks = self.retrieve(question, k=k)
        if not chunks:
            return Answer(text="I could not find anything relevant in the indexed "
                               "documents.", notes=["no retrieval hits"])

        llm = llm or get_chat_model(self.settings)
        prompt = ChatPromptTemplate.from_messages(
            [("system", GROUNDED_SYSTEM_PROMPT), ("human", "{question}")]
        )
        chain = prompt | llm | StrOutputParser()
        text = chain.invoke(
            {"context": self.format_context(chunks), "question": question}
        )
        return Answer(text=text.strip(), sources=chunks)

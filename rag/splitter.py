"""
Chunking.

Why chunk at all? Two reasons the professor will ask about:

1. The embedding model has a hard input limit (~256 word pieces for
   all-MiniLM-L6-v2). Anything past it is silently truncated.
2. Retrieval quality: we want to hand the LLM a few small, on-topic passages,
   not a whole document, because a 3B model's context window is small and its
   attention degrades quickly.

`RecursiveCharacterTextSplitter` tries to split on the largest natural
boundary first (paragraph, then line, then sentence, then word) so chunks stay
readable. We add Arabic punctuation to the separator list because the sample
corpus can contain Arabic.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SEPARATORS = [
    "\n\n",   # paragraph
    "\n",     # line
    ". ",     # English sentence
    "؟ ",     # Arabic question mark
    "! ",
    "۔ ",     # Arabic full stop
    "; ",
    "، ",     # Arabic comma
    " ",
    "",
]


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """
    Split documents into overlapping chunks and stamp each chunk with the
    metadata the retriever and the UI need (`chunk_index`, `chunk_of`).
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        length_function=len,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    # Number the chunks per source file so a citation can say "passage 2 of 5".
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        counters[source] = counters.get(source, 0) + 1
        chunk.metadata["chunk_index"] = counters[source]
        chunk.metadata["source"] = source

    totals = counters
    for chunk in chunks:
        chunk.metadata["chunk_of"] = totals.get(chunk.metadata["source"], 1)

    return chunks

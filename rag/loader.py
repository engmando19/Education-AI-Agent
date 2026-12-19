"""
Document loading.

Two entry points, both producing the same `langchain_core.documents.Document`
objects so that everything downstream is identical:

  * `load_folder(path)`  - read every supported file in a directory
  * `load_uploads(files)` - read files that the user dropped into the web UI

Files are read with `pathlib` / `pypdf` directly instead of LangChain's loader
classes. Reason: the community loaders pull in a large extra dependency tree
(langchain-community) for very little gain, and this way the student can read
exactly what happens to the bytes.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable, List, Sequence

from langchain_core.documents import Document

SUPPORTED_SUFFIXES = (".txt", ".md", ".markdown", ".pdf")


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def _read_text(data: bytes) -> str:
    # Try UTF-8 first (covers English and Arabic), fall back so a Windows
    # file saved as cp1256/cp1252 does not crash the whole indexing step.
    for encoding in ("utf-8", "utf-8-sig", "cp1256", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _document_from_bytes(name: str, data: bytes, source: str) -> List[Document]:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf(data)
    else:
        text = _read_text(data)

    text = text.strip()
    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": source,
                "file_name": name,
                "file_type": suffix.lstrip("."),
                "doc_characters": len(text),
            },
        )
    ]


def load_paths(paths: Sequence[Path | str]) -> List[Document]:
    """Load an explicit list of files, skipping unsupported or empty ones."""
    documents: List[Document] = []
    for raw in paths:
        path = Path(raw)
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        documents.extend(
            _document_from_bytes(path.name, path.read_bytes(), source=path.name)
        )
    return documents


def load_folder(folder: Path | str, recursive: bool = False) -> List[Document]:
    """Load every supported file in a folder (optionally including subfolders)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    pattern = "**/*" if recursive else "*"
    candidates = sorted(
        p for p in folder.glob(pattern)
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    return load_paths(candidates)


def load_uploads(files: Iterable) -> tuple[List[Document], List[str]]:
    """
    Load files coming from `st.file_uploader`.

    Returns (documents, skipped_names) so the UI can tell the user which
    uploads were ignored and why.
    """
    documents: List[Document] = []
    skipped: List[str] = []

    for uploaded in files or []:
        name = getattr(uploaded, "name", "upload.bin")
        if Path(name).suffix.lower() not in SUPPORTED_SUFFIXES:
            skipped.append(f"{name} (unsupported type)")
            continue

        data = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
        try:
            docs = _document_from_bytes(name, data, source=f"upload:{name}")
        except Exception as exc:  # noqa: BLE001 - one bad file must not kill the batch
            skipped.append(f"{name} (could not read: {exc})")
            continue

        if not docs:
            skipped.append(f"{name} (no extractable text)")
        documents.extend(docs)

    return documents, skipped

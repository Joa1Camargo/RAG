"""Document loading, chunking and FAISS index persistence."""

from __future__ import annotations

import json
from pathlib import Path

from .config import (
    CHUNKS_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    KNOWLEDGE_BASE_DIR,
    VECTOR_STORE_DIR,
)


def load_documents(directory: Path = KNOWLEDGE_BASE_DIR) -> list[str]:
    """Read every UTF-8 text document in a knowledge-base directory."""
    documents = [path.read_text(encoding="utf-8") for path in sorted(directory.glob("*.txt"))]
    if not documents:
        raise FileNotFoundError(f"No .txt documents were found in {directory}")
    return documents


def split_documents(
    documents: list[str], chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[str]:
    """Split documents while preserving paragraph and sentence boundaries where possible."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text("\n\n".join(documents))


def build_index(
    knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR,
    vector_store_dir: Path = VECTOR_STORE_DIR,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> int:
    """Embed all source documents and save both the FAISS index and its chunks."""
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks = split_documents(load_documents(knowledge_base_dir))
    if not chunks:
        raise ValueError("Document splitting produced no chunks.")

    embedder = SentenceTransformer(embedding_model_name)
    embeddings = np.asarray(embedder.encode(chunks), dtype="float32")
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    vector_store_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(vector_store_dir / FAISS_INDEX_PATH.name))
    (vector_store_dir / CHUNKS_PATH.name).write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return len(chunks)

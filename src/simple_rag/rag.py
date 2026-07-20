"""Retrieval-augmented question answering pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import CHUNKS_PATH, EMBEDDING_MODEL_NAME, FAISS_INDEX_PATH, GENERATION_MODEL_NAME


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    context: list[str]
    distances: list[float]


class RAGPipeline:
    """Answer questions using only chunks retrieved from a local FAISS index."""

    def __init__(
        self,
        index_path: Path = FAISS_INDEX_PATH,
        chunks_path: Path = CHUNKS_PATH,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        generation_model_name: str = GENERATION_MODEL_NAME,
    ) -> None:
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.embedding_model_name = embedding_model_name
        self.generation_model_name = generation_model_name

    def _load_resources(self) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if not self.index_path.exists() or not self.chunks_path.exists():
            raise FileNotFoundError("Index not found. Run `python -m simple_rag index` first.")
        self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(self.index_path))
        self.embedder = SentenceTransformer(self.embedding_model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.generation_model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.generation_model_name)

    def answer(self, query: str, k: int = 2) -> RAGResponse:
        """Retrieve the closest chunks and produce a grounded answer."""
        import numpy as np

        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if not hasattr(self, "index"):
            self._load_resources()

        k = min(k, len(self.chunks))
        query_embedding = np.asarray(self.embedder.encode([query]), dtype="float32")
        distances, indices = self.index.search(query_embedding, k)
        context = [self.chunks[position] for position in indices[0]]
        prompt = self._build_prompt(query, context)
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return RAGResponse(answer=answer, context=context, distances=distances[0].tolist())

    @staticmethod
    def _build_prompt(query: str, context: list[str]) -> str:
        joined_context = "\n\n".join(context)
        return f'''Answer the following question using only the provided context.
If the answer is not in the context, say "I don't have that information."

Context:
{joined_context}

Question:
{query}

Answer:'''

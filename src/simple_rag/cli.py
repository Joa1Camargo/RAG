"""Command-line interface for indexing and querying the RAG pipeline."""

from __future__ import annotations

import argparse

from .config import CHUNKS_PATH, FAISS_INDEX_PATH
from .indexer import build_index
from .rag import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple RAG from Scratch")
    subparsers = parser.add_subparsers(dest="command", required=True)
    index_parser = subparsers.add_parser("index", help="Build the FAISS index from knowledge_base/")
    index_parser.add_argument("--rebuild", action="store_true", help="Recreate an existing index")
    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("query", help="Question to answer")
    ask_parser.add_argument("--k", type=int, default=2, help="Number of chunks to retrieve")
    ask_parser.add_argument("--show-context", action="store_true", help="Print retrieved chunks")
    args = parser.parse_args()

    if args.command == "index":
        if FAISS_INDEX_PATH.exists() and CHUNKS_PATH.exists() and not args.rebuild:
            parser.error("Index already exists. Use --rebuild to recreate it.")
        print(f"FAISS index created with {build_index()} chunks.")
        return

    response = RAGPipeline().answer(args.query, k=args.k)
    if args.show_context:
        for number, chunk in enumerate(response.context, start=1):
            print(f"--- Context {number} ---\n{chunk}\n")
    print(response.answer)

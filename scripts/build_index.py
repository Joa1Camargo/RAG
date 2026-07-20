"""Convenience script to rebuild the local FAISS index."""

from simple_rag.indexer import build_index


if __name__ == "__main__":
    print(f"FAISS index created with {build_index()} chunks.")

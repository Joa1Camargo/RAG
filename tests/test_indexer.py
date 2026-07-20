from simple_rag.indexer import split_documents


def test_split_documents_returns_chunks() -> None:
    chunks = split_documents(["First paragraph.\n\nSecond paragraph."], chunk_size=20, chunk_overlap=2)

    assert len(chunks) >= 2
    assert all(chunk for chunk in chunks)

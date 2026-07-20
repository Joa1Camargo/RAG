# Simple RAG from Scratch

English | [Português](#português)

A compact *Retrieval-Augmented Generation* (RAG) implementation built on a knowledge base about Brazil's geography. The project splits source documents into chunks, creates embeddings, indexes them with FAISS, and uses `google/flan-t5-small` to answer strictly from retrieved context.

## Project structure

```text
.
├── knowledge_base/       # Source documents used by the RAG
├── data/vector_store/    # Locally generated FAISS index (Git-ignored)
├── scripts/              # Project task shortcuts
├── src/simple_rag/       # Application source code
└── tests/                # Automated tests
```

## Getting started

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Build the vector index from knowledge_base/
python -m simple_rag index

# Ask a question
python -m simple_rag ask "What is the highest peak in Brazil?"
```

On first use, the public Hugging Face models are downloaded into the local cache. A Hugging Face token is optional for these public models, but it can increase download rate limits.

## Available commands

```bash
python -m simple_rag index --rebuild
python -m simple_rag ask "Which river basin is home to the Itaipu Dam?" --show-context
```

Add or edit `.txt` files in `knowledge_base/`, then run `index --rebuild` to refresh the vector store. Do not commit `data/vector_store/`: it is a reproducible artifact that can become large.

## Pipeline

`knowledge_base/*.txt` → chunking → MiniLM embeddings → FAISS index → relevant-context retrieval → FLAN-T5 → answer.

## Português

Uma implementação enxuta de *Retrieval-Augmented Generation* (RAG) sobre uma base de conhecimento de geografia do Brasil. O projeto divide documentos em *chunks*, gera embeddings, indexa-os com FAISS e usa o `google/flan-t5-small` para responder somente com base no contexto recuperado.

### Como executar

Requer Python 3.10 ou superior. Execute os mesmos comandos da seção [Getting started](#getting-started). Para criar o índice e fazer uma pergunta:

```bash
python -m simple_rag index
python -m simple_rag ask "Qual é o ponto mais alto do Brasil?"
```

Adicione ou edite arquivos `.txt` em `knowledge_base/` e execute `python -m simple_rag index --rebuild` para atualizar a base vetorial. A pasta `data/vector_store/` é ignorada pelo Git porque contém artefatos reproduzíveis gerados localmente.

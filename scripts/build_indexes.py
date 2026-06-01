#!/usr/bin/env python3
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "indexes"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def tokenize(text: str) -> list[str]:
    """
    Simple tokenizer for BM25.
    Lowercase + keep words/numbers.
    """
    return re.findall(r"\b\w+\b", text.lower())


def load_chunks() -> list[dict]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {CHUNKS_PATH}. Run: python scripts/prepare_chunks.py"
        )

    chunks = []
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    return chunks


def main() -> None:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading chunks...")
    chunks = load_chunks()
    texts = [chunk["text"] for chunk in chunks]

    print(f"Loaded chunks: {len(chunks)}")

    print("Building BM25 index...")
    tokenized_corpus = [tokenize(text) for text in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    with (INDEX_DIR / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)

    print("Building dense embedding index...")
    print(f"Embedding model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    # e5 models expect prefixes: "passage:" for documents and "query:" for queries
    passages = [f"passage: {text}" for text in texts]

    embeddings = model.encode(
        passages,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)
    np.save(INDEX_DIR / "dense_embeddings.npy", embeddings)

    with (INDEX_DIR / "chunks_for_index.jsonl").open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "num_chunks": len(chunks),
        "bm25_index": "bm25.pkl",
        "dense_embeddings": "dense_embeddings.npy",
        "chunks": "chunks_for_index.jsonl",
    }

    with (INDEX_DIR / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print()
    print("Indexes created successfully:")
    print(f" - {INDEX_DIR / 'bm25.pkl'}")
    print(f" - {INDEX_DIR / 'dense_embeddings.npy'}")
    print(f" - {INDEX_DIR / 'chunks_for_index.jsonl'}")
    print(f" - {INDEX_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()
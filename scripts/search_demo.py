#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "indexes"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BM25_TOP_K = 40
DENSE_TOP_K = 40
RRF_K = 60
FINAL_TOP_K = 5


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def load_chunks() -> list[dict]:
    chunks_path = INDEX_DIR / "chunks_for_index.jsonl"

    if not chunks_path.exists():
        raise FileNotFoundError(
            "Missing index files. Run: python scripts/build_indexes.py"
        )

    chunks = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))

    return chunks


def load_bm25():
    with (INDEX_DIR / "bm25.pkl").open("rb") as f:
        return pickle.load(f)


def bm25_search(query: str, bm25, top_k: int) -> list[int]:
    scores = bm25.get_scores(tokenize(query))
    indices = np.argsort(scores)[::-1][:top_k]
    return indices.tolist()


def dense_search(
    query: str,
    embedding_model: SentenceTransformer,
    embeddings: np.ndarray,
    top_k: int,
) -> list[int]:
    query_embedding = embedding_model.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(query_embedding, dtype=np.float32)[0]

    # Because embeddings are normalized, dot product = cosine similarity
    scores = embeddings @ query_embedding
    indices = np.argsort(scores)[::-1][:top_k]
    return indices.tolist()


def rrf_fusion(result_lists: list[list[int]], rrf_k: int = RRF_K) -> list[int]:
    """
    Reciprocal Rank Fusion.
    It combines rankings from BM25 and dense retrieval.
    """
    fused_scores: dict[int, float] = {}

    for results in result_lists:
        for rank, chunk_index in enumerate(results, start=1):
            fused_scores[chunk_index] = fused_scores.get(chunk_index, 0.0) + (
                1.0 / (rrf_k + rank)
            )

    sorted_items = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    return [idx for idx, _score in sorted_items]


def rerank(
    query: str,
    candidate_indices: list[int],
    chunks: list[dict],
    top_k: int,
) -> list[tuple[int, float]]:
    """
    Cross-encoder reranking.
    It reads query + chunk together and gives better final ranking.
    """
    reranker = CrossEncoder(RERANKER_MODEL)

    pairs = [(query, chunks[idx]["text"]) for idx in candidate_indices]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_indices, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    return [(idx, float(score)) for idx, score in ranked[:top_k]]


def print_result(rank: int, chunk: dict, score: float | None = None) -> None:
    flags = []

    if chunk.get("is_authoritative"):
        flags.append("authoritative")
    if chunk.get("is_distractor"):
        flags.append("DISTRACTOR")
    if chunk.get("is_duplicate"):
        flags.append("duplicate")

    flag_text = ", ".join(flags) if flags else "no flags"

    print("=" * 90)
    print(f"Rank: {rank}")
    if score is not None:
        print(f"Reranker score: {score:.4f}")

    print(f"Title: {chunk['title']}")
    print(f"Doc ID: {chunk['doc_id']}")
    print(f"Chunk ID: {chunk['chunk_id']}")
    print(f"Topic: {chunk['topic']}")
    print(f"Format: {chunk['format']}")
    print(f"Flags: {flag_text}")

    if chunk.get("source_url"):
        print(f"URL: {chunk['source_url']}")

    text = chunk["text"].replace("\n", " ")
    excerpt = text[:700] + ("..." if len(text) > 700 else "")

    print()
    print(excerpt)
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="User question")
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Use only BM25 + dense + RRF, without cross-encoder reranking",
    )

    args = parser.parse_args()

    chunks = load_chunks()
    bm25 = load_bm25()
    embeddings = np.load(INDEX_DIR / "dense_embeddings.npy")

    print("Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("Running BM25 search...")
    bm25_results = bm25_search(args.query, bm25, BM25_TOP_K)

    print("Running dense search...")
    dense_results = dense_search(args.query, embedding_model, embeddings, DENSE_TOP_K)

    print("Applying RRF fusion...")
    fused_results = rrf_fusion([bm25_results, dense_results])

    if args.no_rerank:
        final_results = [(idx, None) for idx in fused_results[:FINAL_TOP_K]]
    else:
        print("Running reranker...")
        final_results = rerank(
            query=args.query,
            candidate_indices=fused_results[:20],
            chunks=chunks,
            top_k=FINAL_TOP_K,
        )

    print()
    print(f"QUERY: {args.query}")
    print()

    for rank, item in enumerate(final_results, start=1):
        idx, score = item
        print_result(rank, chunks[idx], score)


if __name__ == "__main__":
    main()
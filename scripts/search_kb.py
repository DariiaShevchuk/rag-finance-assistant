#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "indexes"

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

BM25_TOP_K = 40
DENSE_TOP_K = 40
RRF_K = 60
RERANK_CANDIDATES = 20
FINAL_TOP_K = 5


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def load_chunks() -> list[dict[str, Any]]:
    chunks_path = INDEX_DIR / "chunks_for_index.jsonl"

    if not chunks_path.exists():
        raise FileNotFoundError(
            "Missing index files. Run first: python scripts/build_indexes.py"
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
    scores = embeddings @ query_embedding
    indices = np.argsort(scores)[::-1][:top_k]
    return indices.tolist()


def rrf_fusion(result_lists: list[list[int]], rrf_k: int = RRF_K) -> list[int]:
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
    chunks: list[dict[str, Any]],
    top_k: int,
) -> list[tuple[int, float]]:
    reranker = CrossEncoder(RERANKER_MODEL)

    pairs = [(query, chunks[idx]["text"]) for idx in candidate_indices]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidate_indices, scores),
        key=lambda x: float(x[1]),
        reverse=True,
    )

    return [(idx, float(score)) for idx, score in ranked[:top_k]]


def make_result(
    rank: int,
    chunk: dict[str, Any],
    score: float,
) -> dict[str, Any]:
    text = chunk["text"].strip()

    return {
        "rank": rank,
        "doc_id": chunk.get("doc_id"),
        "chunk_id": chunk.get("chunk_id"),
        "title": chunk.get("title"),
        "source_url": chunk.get("source_url"),
        "format": chunk.get("format"),
        "topic": chunk.get("topic"),
        "is_authoritative": bool(chunk.get("is_authoritative")),
        "is_distractor": bool(chunk.get("is_distractor")),
        "is_duplicate": bool(chunk.get("is_duplicate")),
        "reranker_score": score,
        "quote": text[:800],
        "full_text": text,
    }


def search_kb(
    query: str,
    top_k: int = FINAL_TOP_K,
    allow_distractors: bool = False,
    allow_duplicates: bool = False,
    allow_guardrails: bool = False,
) -> dict[str, Any]:
    """
    Hybrid search tool:
    BM25 + dense embeddings + RRF + reranker.

    By default, distractor, duplicate and guardrail documents
    are excluded from final evidence.
    """

    chunks = load_chunks()
    bm25 = load_bm25()
    embeddings = np.load(INDEX_DIR / "dense_embeddings.npy")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    bm25_results = bm25_search(query, bm25, BM25_TOP_K)
    dense_results = dense_search(query, embedding_model, embeddings, DENSE_TOP_K)

    fused_results = rrf_fusion([bm25_results, dense_results])

    excluded_distractors = 0
    excluded_duplicates = 0
    excluded_guardrails = 0
    filtered_candidates = []

    for idx in fused_results:
        chunk = chunks[idx]

        if chunk.get("is_distractor") and not allow_distractors:
            excluded_distractors += 1
            continue

        if chunk.get("is_duplicate") and not allow_duplicates:
            excluded_duplicates += 1
            continue

        if chunk.get("topic") == "guardrails" and not allow_guardrails:
            excluded_guardrails += 1
            continue

        filtered_candidates.append(idx)

    candidate_indices = filtered_candidates[:RERANK_CANDIDATES]

    if not candidate_indices:
        return {
            "query": query,
            "results": [],
            "should_abstain": True,
            "reason": "No reliable evidence found after filtering distractor, duplicate and guardrail documents.",
            "retrieval_info": {
                "bm25_top_k": BM25_TOP_K,
                "dense_top_k": DENSE_TOP_K,
                "rrf_k": RRF_K,
                "rerank_candidates": RERANK_CANDIDATES,
                "excluded_distractors": excluded_distractors,
                "excluded_duplicates": excluded_duplicates,
                "excluded_guardrails": excluded_guardrails,
                "allow_distractors": allow_distractors,
                "allow_duplicates": allow_duplicates,
                "allow_guardrails": allow_guardrails,
            },
        }

    reranked = rerank(query, candidate_indices, chunks, top_k)

    results = [
        make_result(rank=i + 1, chunk=chunks[idx], score=score)
        for i, (idx, score) in enumerate(reranked)
    ]

    top_score = results[0]["reranker_score"] if results else None

    return {
        "query": query,
        "results": results,
        "should_abstain": len(results) == 0 or (top_score is not None and top_score < 0),
        "retrieval_info": {
            "bm25_top_k": BM25_TOP_K,
            "dense_top_k": DENSE_TOP_K,
            "rrf_k": RRF_K,
            "rerank_candidates": RERANK_CANDIDATES,
            "final_top_k": top_k,
            "excluded_distractors": excluded_distractors,
            "excluded_duplicates": excluded_duplicates,
            "excluded_guardrails": excluded_guardrails,
            "allow_distractors": allow_distractors,
            "allow_duplicates": allow_duplicates,
            "allow_guardrails": allow_guardrails,
            "embedding_model": EMBEDDING_MODEL,
            "reranker_model": RERANKER_MODEL,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    parser.add_argument("--top-k", type=int, default=FINAL_TOP_K)
    parser.add_argument(
        "--allow-distractors",
        action="store_true",
        help="Allow intentionally unreliable distractor documents in results.",
    )

    args = parser.parse_args()

    output = search_kb(
        query=args.query,
        top_k=args.top_k,
        allow_distractors=args.allow_distractors,
    )

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
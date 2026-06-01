#!/usr/bin/env python3
"""
Create text chunks from downloaded HTML, PDF, and Markdown documents.

Usage:
    python scripts/prepare_chunks.py

Output:
    data/processed/chunks.jsonl

This is the first preprocessing step for the RAG system. Later we will build:
- BM25 sparse index
- embedding vector index
- RRF fusion
- reranking
"""
from __future__ import annotations

from pathlib import Path
import csv
import json
import re
from typing import Iterable

from bs4 import BeautifulSoup
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY = PROJECT_ROOT / "data" / "docs_inventory.csv"
OUTPUT = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

# We intentionally do not use the default 512-token chunk size from many examples.
# This project starts with 260 words because finance/legal pages often need enough
# context for definitions + conditions, while overlap preserves continuity.
CHUNK_WORDS = 260
OVERLAP_WORDS = 60


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_markdown(path: Path) -> list[tuple[int | None, str]]:
    return [(None, normalize_text(path.read_text(encoding="utf-8", errors="ignore")))]


def read_html(path: Path) -> list[tuple[int | None, str]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    body = soup.get_text("\n", strip=True)
    text = normalize_text(f"{title}\n\n{body}")
    return [(None, text)]


def read_pdf(path: Path) -> list[tuple[int | None, str]]:
    reader = PdfReader(str(path))
    pages: list[tuple[int | None, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = normalize_text(text)
        if text:
            pages.append((i, text))
    return pages


def chunk_words(text: str, chunk_words: int = CHUNK_WORDS, overlap_words: int = OVERLAP_WORDS) -> Iterable[tuple[int, str]]:
    words = text.split()
    if not words:
        return

    step = max(1, chunk_words - overlap_words)
    chunk_index = 0

    for start in range(0, len(words), step):
        end = start + chunk_words
        chunk = " ".join(words[start:end]).strip()
        if len(chunk.split()) < 30:
            continue
        yield chunk_index, chunk
        chunk_index += 1

        if end >= len(words):
            break


def read_document(path: Path, fmt: str) -> list[tuple[int | None, str]]:
    fmt = fmt.lower()
    if fmt == "md":
        return read_markdown(path)
    if fmt == "html":
        return read_html(path)
    if fmt == "pdf":
        return read_pdf(path)
    raise ValueError(f"Unsupported format: {fmt}")


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with INVENTORY.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    total_chunks = 0
    missing_files = []

    with OUTPUT.open("w", encoding="utf-8") as out:
        for row in rows:
            path = PROJECT_ROOT / row["local_path"]
            if not path.exists():
                missing_files.append(row["local_path"])
                continue

            page_texts = read_document(path, row["format"])

            for page_number, text in page_texts:
                for local_chunk_index, chunk_text_value in chunk_words(text):
                    chunk_id = f"{row['doc_id']}_p{page_number or 0}_ch{local_chunk_index:04d}"
                    record = {
                        "chunk_id": chunk_id,
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "source": row["source"],
                        "source_url": row["source_url"],
                        "format": row["format"],
                        "topic": row["topic"],
                        "language": row["language"],
                        "page": page_number,
                        "is_authoritative": row["is_authoritative"].lower() == "true",
                        "is_distractor": row["is_distractor"].lower() == "true",
                        "is_duplicate": row["is_duplicate"].lower() == "true",
                        "text": chunk_text_value,
                    }
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total_chunks += 1

    print(f"Created {total_chunks} chunks -> {OUTPUT.relative_to(PROJECT_ROOT)}")

    if missing_files:
        print("\nMissing source files. Run:")
        print("    python scripts/download_sources.py")
        print("\nFirst 10 missing files:")
        for item in missing_files[:10]:
            print(f" - {item}")


if __name__ == "__main__":
    main()

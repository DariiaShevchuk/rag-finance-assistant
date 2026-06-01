#!/usr/bin/env python3
"""
Download HTML/PDF sources listed in data/docs_inventory.csv.

Usage:
    python scripts/download_sources.py

Notes:
- Project-created Markdown files are already included in data/raw/md.
- The script skips files that already exist.
- Some official websites may block automated downloads. If a download fails,
  open the source_url manually in a browser and save it to local_path.
"""
from __future__ import annotations

from pathlib import Path
import csv
import time
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY = PROJECT_ROOT / "data" / "docs_inventory.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (educational RAG project; contact: student project)"
}

def download_one(url: str, output_path: Path) -> tuple[bool, str]:
    if not url:
        return False, "no source_url"
    try:
        response = requests.get(url, headers=HEADERS, timeout=30)
        response.raise_for_status()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(response.content)
        return True, f"saved {len(response.content)} bytes"
    except Exception as exc:
        return False, str(exc)

def main() -> None:
    with INVENTORY.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    ok = 0
    failed = 0
    skipped = 0

    for row in rows:
        fmt = row["format"].lower()
        if fmt == "md":
            skipped += 1
            print(f"SKIP md: {row['doc_id']} -> {row['local_path']}")
            continue

        output_path = PROJECT_ROOT / row["local_path"]
        if output_path.exists() and output_path.stat().st_size > 0:
            skipped += 1
            print(f"SKIP exists: {row['doc_id']} -> {row['local_path']}")
            continue

        success, message = download_one(row["source_url"], output_path)
        if success:
            ok += 1
            print(f"OK   {row['doc_id']}: {message}")
        else:
            failed += 1
            print(f"FAIL {row['doc_id']}: {message}")

        time.sleep(0.5)

    print("\nSummary")
    print(f"downloaded: {ok}")
    print(f"failed:     {failed}")
    print(f"skipped:    {skipped}")

if __name__ == "__main__":
    main()

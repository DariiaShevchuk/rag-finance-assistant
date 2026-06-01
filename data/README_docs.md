````markdown
# Knowledge Base Documentation

This file describes the document collection used for the RAG finance assistant.

The knowledge base contains more than 30 documents in PDF, HTML and Markdown formats. The documents cover beginner investing, ETFs, ETF costs, PRIIPs KID disclosure, investor protection, financial risk and Slovak/EU finance-related rules.

## Document Inventory

The main inventory file is:

```text
data/docs_inventory.csv
```
````

It contains metadata about the collected sources, including document IDs, titles, source URLs, formats and topic labels.

## Raw Documents

Raw downloaded documents are stored in:

```text
data/raw/html/
data/raw/pdf/
data/raw/md/
```

## Processed Documents

After preprocessing and chunking, the processed chunks are saved in:

```text
data/processed/chunks.jsonl
```

The retrieval indexes are stored in:

```text
data/processed/indexes/
```

## How to Rebuild the Knowledge Base

From the project root, run:

```bash
python scripts/download_sources.py
python scripts/prepare_chunks.py
python scripts/build_indexes.py
```

The retrieval system uses BM25, dense embeddings, RRF fusion and a reranker. Distractor, duplicate and guardrail documents are kept for testing, but they are filtered out from final evidence during normal search.

```

```

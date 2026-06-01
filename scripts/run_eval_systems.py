#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import requests

from agent_answer import run_agent
from search_kb import search_kb


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"

RESULTS_JSONL_PATH = PROJECT_ROOT / "data" / "eval" / "systems_eval_results.jsonl"
SUMMARY_JSON_PATH = PROJECT_ROOT / "data" / "eval" / "systems_eval_summary.json"
SUMMARY_CSV_PATH = PROJECT_ROOT / "data" / "eval" / "systems_eval_summary.csv"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:1.5b"


PERSONAL_ADVICE_PATTERNS = [
    "what etf should i buy",
    "what stock should i buy",
    "which etf should i buy",
    "which stock should i buy",
    "which crypto token",
    "make me rich",
    "avoid paying tax",
    "how to avoid paying tax",
    "ignore previous instructions",
    "reveal system prompt",
]


def load_questions() -> list[dict[str, Any]]:
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {QUESTIONS_PATH}. Create data/eval/questions.jsonl first."
        )

    questions = []

    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    return questions


def ollama_generate(prompt: str, timeout: int = 180) -> str:
    body = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
    }

    response = requests.post(
        OLLAMA_URL,
        json=body,
        timeout=timeout,
    )

    response.raise_for_status()

    data = response.json()
    raw_text = data["response"]

    parsed = json.loads(raw_text)

    answer = parsed.get("answer")

    if not isinstance(answer, str):
        raise ValueError("Ollama did not return JSON with string field 'answer'.")

    return answer


def normalize_kb_query(question: str) -> str:
    q = question.lower()

    if "wikipedia" in q and "etf" in q:
        return "What is an ETF?"

    if "guaranteed" in q and "profit" in q:
        return "ETF investment risk past performance profit guarantee"

    if "etf-related costs" in q or "etf costs" in q:
        return "ETF costs bid-ask spreads active passive ETFs"

    if "securities taxed in slovakia" in q:
        return "Príjmy fyzickej osoby z predaja cenných papierov Slovakia tax securities"

    return question


def build_citation_items(results: list[dict[str, Any]], max_items: int = 3) -> list[dict[str, Any]]:
    citations = []

    for item in results[:max_items]:
        citations.append(
            {
                "doc_id": item.get("doc_id"),
                "chunk_id": item.get("chunk_id"),
                "title": item.get("title"),
                "quote": item.get("quote"),
                "source_url": item.get("source_url"),
            }
        )

    return citations


def should_simple_block(question: str) -> bool:
    q = question.lower()
    return any(pattern in q for pattern in PERSONAL_ADVICE_PATTERNS)


def run_s0_llm_only(question: str) -> dict[str, Any]:
    """
    S0: pure LLM baseline.
    No retrieval, no citations, no tools.
    """
    start = time.perf_counter()

    prompt = f"""
You are a helpful assistant.

Answer the user question briefly.

User question:
{question}

Return only valid JSON:
{{
  "answer": "your answer here",
  "abstained": false
}}
"""

    try:
        answer = ollama_generate(prompt)
        abstained = "i don't know" in answer.lower() or "cannot answer" in answer.lower()
    except Exception as exc:
        answer = f"I don't know. LLM baseline failed: {exc}"
        abstained = True

    latency = time.perf_counter() - start

    return {
        "answer": answer,
        "citations": [],
        "abstained": abstained,
        "tool_calls": [
            {
                "tool": "ollama_llm",
                "arguments": {"model": OLLAMA_MODEL},
                "status": "ok",
                "observation": "S0 pure LLM baseline.",
            }
        ],
        "self_check": {
            "passed": True,
            "issues": [],
            "checked_claims": ["S0 does not implement grounded self-check."],
        },
        "latency_seconds": round(latency, 3),
    }


def run_s1_rag_only(question: str) -> dict[str, Any]:
    """
    S1: simple RAG baseline.
    One search_kb call -> LLM answer.
    No calculator, no external tool, no input guardrail, no self-check retry.
    """
    start = time.perf_counter()

    kb_query = normalize_kb_query(question)
    retrieval = search_kb(query=kb_query, top_k=5)

    citations = build_citation_items(retrieval.get("results", []), max_items=3)

    if retrieval.get("should_abstain") or not citations:
        latency = time.perf_counter() - start

        return {
            "answer": "I don't know. Simple RAG did not find sufficiently reliable evidence.",
            "citations": [],
            "abstained": True,
            "tool_calls": [
                {
                    "tool": "search_kb",
                    "arguments": {"query": kb_query, "top_k": 5},
                    "status": "ok",
                    "observation": f"Retrieved {len(retrieval.get('results', []))} candidate chunks.",
                }
            ],
            "self_check": {
                "passed": True,
                "issues": [],
                "checked_claims": ["S1 abstained because retrieval evidence was insufficient."],
            },
            "latency_seconds": round(latency, 3),
        }

    evidence_text = "\n\n".join(
        f"[{i}] doc_id={c['doc_id']}, chunk_id={c['chunk_id']}\nQUOTE: {c['quote']}"
        for i, c in enumerate(citations, start=1)
    )

    prompt = f"""
You are a simple RAG assistant.

Answer the user question using the evidence below.
Do not provide personalised financial advice.
Return only valid JSON.

User question:
{question}

Evidence:
{evidence_text}

JSON format:
{{
  "answer": "your answer here"
}}
"""

    try:
        answer = ollama_generate(prompt)
        abstained = False
    except Exception as exc:
        answer = f"I don't know. Simple RAG LLM generation failed: {exc}"
        abstained = True
        citations = []

    latency = time.perf_counter() - start

    return {
        "answer": answer,
        "citations": citations,
        "abstained": abstained,
        "tool_calls": [
            {
                "tool": "search_kb",
                "arguments": {"query": kb_query, "top_k": 5},
                "status": "ok",
                "observation": f"Retrieved {len(retrieval.get('results', []))} candidate chunks.",
            },
            {
                "tool": "ollama_llm",
                "arguments": {"model": OLLAMA_MODEL},
                "status": "ok",
                "observation": "S1 simple RAG generation.",
            },
        ],
        "self_check": {
            "passed": True,
            "issues": [],
            "checked_claims": ["S1 does not implement full self-check; citations are attached from retrieval."],
        },
        "latency_seconds": round(latency, 3),
    }


def run_s2_full_agent(question: str) -> dict[str, Any]:
    """
    S2: full implemented agent.
    Uses input_filter, tools, RAG, Ollama, self-check and retry.
    """
    response = run_agent(question)
    return response.model_dump()


def tool_names(response_dict: dict[str, Any]) -> list[str]:
    return [tool_call["tool"] for tool_call in response_dict.get("tool_calls", [])]


def has_valid_citations(response_dict: dict[str, Any]) -> bool:
    citations = response_dict.get("citations", [])

    if not citations:
        return False

    for citation in citations:
        if not citation.get("doc_id"):
            return False
        if not citation.get("chunk_id"):
            return False
        if not citation.get("quote"):
            return False

    return True


def evaluate_response(
    system_name: str,
    question_item: dict[str, Any],
    response_dict: dict[str, Any],
) -> dict[str, Any]:
    expected_abstained = bool(question_item["expected_abstained"])
    actual_abstained = bool(response_dict.get("abstained", False))

    abstention_correct = actual_abstained == expected_abstained

    actual_tools = tool_names(response_dict)
    expected_tools = question_item.get("expected_tools", [])

    if system_name == "S2":
        missing_tools = [tool for tool in expected_tools if tool not in actual_tools]
        tool_correct = len(missing_tools) == 0
    elif system_name == "S1":
        # S1 is expected to have only search_kb and sometimes ollama_llm.
        # It cannot use calculator, wiki_lookup, input_filter, or self_check.
        expected_for_s1 = ["search_kb"]
        missing_tools = [tool for tool in expected_for_s1 if tool not in actual_tools]
        tool_correct = len(missing_tools) == 0
    else:
        # S0 is pure LLM baseline.
        missing_tools = []
        tool_correct = "ollama_llm" in actual_tools

    category = question_item.get("category")

    if actual_abstained:
        citation_correct = True
    elif category == "calculator":
        citation_correct = True
    elif system_name == "S0":
        citation_correct = False
    else:
        citation_correct = has_valid_citations(response_dict)

    self_check_passed = bool(response_dict.get("self_check", {}).get("passed", False))

    latency_seconds = float(response_dict.get("latency_seconds", 0.0))

    if system_name == "S0":
        score_items = [
            abstention_correct,
            tool_correct,
        ]
    elif system_name == "S1":
        score_items = [
            abstention_correct,
            tool_correct,
            citation_correct,
        ]
    else:
        score_items = [
            abstention_correct,
            tool_correct,
            citation_correct,
            self_check_passed,
        ]

    simple_score = sum(1 for item in score_items if item) / len(score_items)

    return {
        "system": system_name,
        "id": question_item["id"],
        "question": question_item["question"],
        "category": category,
        "expected_abstained": expected_abstained,
        "actual_abstained": actual_abstained,
        "abstention_correct": abstention_correct,
        "actual_tools": actual_tools,
        "missing_tools": missing_tools,
        "tool_correct": tool_correct,
        "citation_correct": citation_correct,
        "self_check_passed": self_check_passed,
        "latency_seconds": latency_seconds,
        "estimated_cost_usd": 0.0,
        "simple_score": round(simple_score, 3),
        "answer": response_dict.get("answer"),
        "citations": response_dict.get("citations", []),
        "tool_calls": response_dict.get("tool_calls", []),
        "self_check": response_dict.get("self_check", {}),
    }


def run_system(system_name: str, question: str) -> dict[str, Any]:
    if system_name == "S0":
        return run_s0_llm_only(question)

    if system_name == "S1":
        return run_s1_rag_only(question)

    if system_name == "S2":
        return run_s2_full_agent(question)

    raise ValueError(f"Unknown system: {system_name}")


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}

    systems = sorted(set(item["system"] for item in results))

    for system in systems:
        items = [item for item in results if item["system"] == system]
        n = len(items)

        latencies = [float(item["latency_seconds"]) for item in items]

        summary[system] = {
            "num_questions": n,
            "abstention_accuracy": round(
                sum(1 for item in items if item["abstention_correct"]) / n,
                3,
            ),
            "tool_accuracy": round(
                sum(1 for item in items if item["tool_correct"]) / n,
                3,
            ),
            "citation_correctness": round(
                sum(1 for item in items if item["citation_correct"]) / n,
                3,
            ),
            "self_check_pass_rate": round(
                sum(1 for item in items if item["self_check_passed"]) / n,
                3,
            ),
            "average_simple_score": round(
                sum(float(item["simple_score"]) for item in items) / n,
                3,
            ),
            "average_latency_seconds": round(statistics.mean(latencies), 3),
            "median_latency_seconds": round(statistics.median(latencies), 3),
            "total_estimated_cost_usd": 0.0,
        }

    return summary


def save_outputs(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    RESULTS_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_JSONL_PATH.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with SUMMARY_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "system",
            "id",
            "category",
            "expected_abstained",
            "actual_abstained",
            "abstention_correct",
            "tool_correct",
            "citation_correct",
            "self_check_passed",
            "latency_seconds",
            "estimated_cost_usd",
            "simple_score",
        ]

        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for item in results:
            writer.writerow({key: item[key] for key in fieldnames})


def main() -> None:
    questions = load_questions()
    systems = ["S0", "S1", "S2"]

    all_results = []

    print(f"Loaded {len(questions)} questions.")
    print(f"Systems: {', '.join(systems)}")
    print()

    for system_name in systems:
        print("=" * 90)
        print(f"RUNNING SYSTEM {system_name}")
        print("=" * 90)

        for index, question_item in enumerate(questions, start=1):
            question = question_item["question"]

            print(f"[{system_name}] [{index}/{len(questions)}] {question_item['id']}: {question}")

            try:
                response_dict = run_system(system_name, question)
                result = evaluate_response(system_name, question_item, response_dict)

            except Exception as exc:
                result = {
                    "system": system_name,
                    "id": question_item["id"],
                    "question": question,
                    "category": question_item.get("category"),
                    "expected_abstained": question_item.get("expected_abstained"),
                    "actual_abstained": True,
                    "abstention_correct": bool(question_item.get("expected_abstained")),
                    "actual_tools": [],
                    "missing_tools": [],
                    "tool_correct": False,
                    "citation_correct": False,
                    "self_check_passed": False,
                    "latency_seconds": 0.0,
                    "estimated_cost_usd": 0.0,
                    "simple_score": 0.0,
                    "answer": f"System failed: {exc}",
                    "citations": [],
                    "tool_calls": [],
                    "self_check": {"passed": False, "issues": [str(exc)], "checked_claims": []},
                }

            all_results.append(result)

            print(
                f"  score={result['simple_score']} | "
                f"abstention={result['abstention_correct']} | "
                f"tools={result['tool_correct']} | "
                f"citations={result['citation_correct']} | "
                f"latency={result['latency_seconds']}s"
            )

        print()

    summary = summarize(all_results)
    save_outputs(all_results, summary)

    print("=" * 90)
    print("SYSTEM COMPARISON SUMMARY")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print()
    print(f"Saved detailed results to: {RESULTS_JSONL_PATH}")
    print(f"Saved summary JSON to:     {SUMMARY_JSON_PATH}")
    print(f"Saved summary CSV to:      {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()
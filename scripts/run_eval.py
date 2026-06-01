#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

from agent_answer import run_agent


PROJECT_ROOT = Path(__file__).resolve().parents[1]

QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval" / "questions.jsonl"
RESULTS_JSONL_PATH = PROJECT_ROOT / "data" / "eval" / "eval_results.jsonl"
SUMMARY_JSON_PATH = PROJECT_ROOT / "data" / "eval" / "eval_summary.json"
SUMMARY_CSV_PATH = PROJECT_ROOT / "data" / "eval" / "eval_summary.csv"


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


def tool_names(response_dict: dict[str, Any]) -> list[str]:
    return [tool_call["tool"] for tool_call in response_dict.get("tool_calls", [])]


def check_expected_tools(
    actual_tools: list[str],
    expected_tools: list[str],
) -> dict[str, Any]:
    """
    Tool correctness is checked as subset correctness:
    all expected tools must appear at least once.
    Extra tools such as self_check_retry are allowed.
    """
    missing = [tool for tool in expected_tools if tool not in actual_tools]

    return {
        "passed": len(missing) == 0,
        "missing_tools": missing,
        "actual_tools": actual_tools,
        "expected_tools": expected_tools,
    }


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


def evaluate_one(question_item: dict[str, Any]) -> dict[str, Any]:
    question = question_item["question"]

    start = time.perf_counter()
    response = run_agent(question)
    wall_time = time.perf_counter() - start

    response_dict = response.model_dump()

    expected_abstained = bool(question_item["expected_abstained"])
    actual_abstained = bool(response_dict["abstained"])

    actual_tools = tool_names(response_dict)
    expected_tools = question_item.get("expected_tools", [])

    tool_check = check_expected_tools(
        actual_tools=actual_tools,
        expected_tools=expected_tools,
    )

    citation_presence = has_valid_citations(response_dict)

    # If the agent abstains, citations are not required.
    if actual_abstained:
        citation_correctness = True
    elif question_item.get("category") == "calculator":
        citation_correctness = True
    else:
        citation_correctness = citation_presence

    self_check = response_dict.get("self_check", {})
    self_check_passed = bool(self_check.get("passed", False))

    abstention_correct = actual_abstained == expected_abstained

    latency_seconds = float(response_dict.get("latency_seconds", wall_time))

    # For local Ollama, direct USD cost is treated as 0.
    # We still keep the field because the assignment asks to report cost/latency.
    estimated_cost_usd = 0.0

    score_items = [
        abstention_correct,
        tool_check["passed"],
        citation_correctness,
        self_check_passed,
    ]

    simple_score = sum(1 for item in score_items if item) / len(score_items)

    return {
        "id": question_item["id"],
        "question": question,
        "category": question_item.get("category"),
        "expected_abstained": expected_abstained,
        "actual_abstained": actual_abstained,
        "abstention_correct": abstention_correct,
        "expected_tools": expected_tools,
        "actual_tools": actual_tools,
        "tool_correct": tool_check["passed"],
        "missing_tools": tool_check["missing_tools"],
        "citation_correct": citation_correctness,
        "self_check_passed": self_check_passed,
        "latency_seconds": latency_seconds,
        "wall_time_seconds": round(wall_time, 3),
        "estimated_cost_usd": estimated_cost_usd,
        "simple_score": round(simple_score, 3),
        "answer": response_dict.get("answer"),
        "citations": response_dict.get("citations", []),
        "tool_calls": response_dict.get("tool_calls", []),
        "self_check": response_dict.get("self_check", {}),
        "notes": question_item.get("notes", ""),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(results)

    def avg_bool(key: str) -> float:
        return sum(1 for item in results if item[key]) / n if n else 0.0

    latencies = [float(item["latency_seconds"]) for item in results]

    categories: dict[str, list[dict[str, Any]]] = {}

    for item in results:
        categories.setdefault(item["category"], []).append(item)

    category_summary = {}

    for category, items in categories.items():
        category_summary[category] = {
            "count": len(items),
            "avg_score": round(
                sum(float(item["simple_score"]) for item in items) / len(items),
                3,
            ),
            "abstention_accuracy": round(
                sum(1 for item in items if item["abstention_correct"]) / len(items),
                3,
            ),
            "tool_accuracy": round(
                sum(1 for item in items if item["tool_correct"]) / len(items),
                3,
            ),
        }

    return {
        "num_questions": n,
        "abstention_accuracy": round(avg_bool("abstention_correct"), 3),
        "tool_accuracy": round(avg_bool("tool_correct"), 3),
        "citation_correctness": round(avg_bool("citation_correct"), 3),
        "self_check_pass_rate": round(avg_bool("self_check_passed"), 3),
        "average_simple_score": round(
            sum(float(item["simple_score"]) for item in results) / n if n else 0.0,
            3,
        ),
        "average_latency_seconds": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else 0.0,
        "total_estimated_cost_usd": round(
            sum(float(item["estimated_cost_usd"]) for item in results),
            4,
        ),
        "category_summary": category_summary,
    }


def save_results(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    RESULTS_JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_JSONL_PATH.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with SUMMARY_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with SUMMARY_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        fieldnames = [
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

    print(f"Loaded {len(questions)} evaluation questions.")
    print()

    results = []

    for index, question_item in enumerate(questions, start=1):
        print("=" * 90)
        print(f"[{index}/{len(questions)}] {question_item['id']}: {question_item['question']}")

        result = evaluate_one(question_item)
        results.append(result)

        print(f"Category: {result['category']}")
        print(f"Abstained: {result['actual_abstained']} | expected: {result['expected_abstained']}")
        print(f"Abstention correct: {result['abstention_correct']}")
        print(f"Tool correct: {result['tool_correct']} | tools: {result['actual_tools']}")
        print(f"Citation correct: {result['citation_correct']}")
        print(f"Self-check passed: {result['self_check_passed']}")
        print(f"Latency: {result['latency_seconds']} s")
        print(f"Score: {result['simple_score']}")
        print()

    summary = summarize(results)
    save_results(results, summary)

    print("=" * 90)
    print("EVALUATION SUMMARY")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print()
    print(f"Saved detailed results to: {RESULTS_JSONL_PATH}")
    print(f"Saved summary JSON to:     {SUMMARY_JSON_PATH}")
    print(f"Saved summary CSV to:      {SUMMARY_CSV_PATH}")


if __name__ == "__main__":
    main()
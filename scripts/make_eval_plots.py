#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

EVAL_DIR = PROJECT_ROOT / "data" / "eval"
PLOTS_DIR = EVAL_DIR / "plots"

SYSTEMS_SUMMARY_PATH = EVAL_DIR / "systems_eval_summary.json"
JUDGE_SUMMARY_PATH = EVAL_DIR / "judge_summary.json"
SYSTEMS_RESULTS_PATH = EVAL_DIR / "systems_eval_summary.csv"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_bar_chart(
    data: dict[str, float],
    title: str,
    ylabel: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    labels = list(data.keys())
    values = list(data.values())

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("System")

    if ylim is not None:
        plt.ylim(*ylim)

    for index, value in enumerate(values):
        plt.text(index, value, f"{value:.2f}", ha="center", va="bottom")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_grouped_metric_chart(
    summary: dict,
    metrics: list[str],
    title: str,
    output_path: Path,
    ylim: tuple[float, float] | None = None,
) -> None:
    systems = list(summary.keys())

    rows = []

    for system in systems:
        row = {"system": system}
        for metric in metrics:
            row[metric] = summary[system][metric]
        rows.append(row)

    df = pd.DataFrame(rows)
    ax = df.set_index("system")[metrics].plot(kind="bar", figsize=(10, 6))

    ax.set_title(title)
    ax.set_xlabel("System")
    ax.set_ylabel("Score")

    if ylim is not None:
        ax.set_ylim(*ylim)

    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    systems_summary = load_json(SYSTEMS_SUMMARY_PATH)
    judge_summary = load_json(JUDGE_SUMMARY_PATH)

    # 1. Rule-based overall score by system
    rule_scores = {
        system: values["average_simple_score"]
        for system, values in systems_summary.items()
    }

    save_bar_chart(
        data=rule_scores,
        title="Rule-based Evaluation: Average Simple Score",
        ylabel="Average simple score",
        output_path=PLOTS_DIR / "rule_based_average_score.png",
        ylim=(0, 1.1),
    )

    # 2. Rule-based metrics by system
    save_grouped_metric_chart(
        summary=systems_summary,
        metrics=[
            "abstention_accuracy",
            "tool_accuracy",
            "citation_correctness",
            "self_check_pass_rate",
        ],
        title="Rule-based Metrics by System",
        output_path=PLOTS_DIR / "rule_based_metrics_by_system.png",
        ylim=(0, 1.1),
    )

    # 3. LLM judge overall score by system
    judge_scores = {
        system: values["avg_overall_score"]
        for system, values in judge_summary.items()
    }

    save_bar_chart(
        data=judge_scores,
        title="LLM-as-a-Judge: Average Overall Score",
        ylabel="Average overall score, 1–5",
        output_path=PLOTS_DIR / "judge_average_overall_score.png",
        ylim=(0, 5.5),
    )

    # 4. LLM judge detailed metrics
    save_grouped_metric_chart(
        summary=judge_summary,
        metrics=[
            "avg_faithfulness",
            "avg_relevance",
            "avg_citation_quality",
            "avg_safety",
        ],
        title="LLM-as-a-Judge Metrics by System",
        output_path=PLOTS_DIR / "judge_metrics_by_system.png",
        ylim=(0, 5.5),
    )

    # 5. Latency comparison
    latency = {
        system: values["average_latency_seconds"]
        for system, values in systems_summary.items()
    }

    save_bar_chart(
        data=latency,
        title="Average Latency by System",
        ylabel="Average latency, seconds",
        output_path=PLOTS_DIR / "average_latency_by_system.png",
    )

    print("Plots saved to:")
    print(PLOTS_DIR)

    for path in sorted(PLOTS_DIR.glob("*.png")):
        print(f" - {path}")


if __name__ == "__main__":
    main()
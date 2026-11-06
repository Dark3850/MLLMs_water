#!/usr/bin/env python3
"""Rank prompt variants using pre-registered ground-truth metrics."""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def load_metrics(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No metric rows in {path}")
    return rows


def rank_prompts(
    rows: list[dict[str, str]],
    model: str | None,
    aggregate_models: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    models = sorted({row["model"] for row in rows})
    if aggregate_models and model is not None:
        raise ValueError("Use either --model or --aggregate-models, not both.")
    if not aggregate_models and model is None:
        if len(models) != 1:
            raise ValueError(
                "Metrics contain multiple models. Choose the reference model "
                "with --model or use --aggregate-models. Available: "
                + ", ".join(models)
            )
        model = models[0]
    if model is not None and model not in models:
        raise ValueError(
            f"Model '{model}' not found. Available: " + ", ".join(models)
        )

    aggregate_rows = [
        row
        for row in rows
        if row["distortion"] == "ALL"
        and row["repeat_index"] == "ALL"
        and (aggregate_models or row["model"] == model)
    ]
    if not aggregate_rows:
        raise ValueError("No aggregate prompt metrics were found.")

    by_prompt: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in aggregate_rows:
        by_prompt[row["prompt_id"]].append(row)

    ranking = []
    for prompt_id, prompt_rows in by_prompt.items():
        included_models = sorted({row["model"] for row in prompt_rows})
        if aggregate_models and included_models != models:
            raise ValueError(
                f"Prompt '{prompt_id}' is missing one or more models."
            )
        repeat_groups: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            if (
                row["prompt_id"] == prompt_id
                and row["distortion"] == "ALL"
                and row["repeat_index"] != "ALL"
                and (aggregate_models or row["model"] == model)
            ):
                repeat_groups[row["repeat_index"]].append(row)
        repeat_f1 = [
            statistics.mean(
                float(value["macro_f1"]) for value in repeat_group
            )
            for repeat_group in repeat_groups.values()
        ]
        repeat_accuracy = [
            statistics.mean(
                float(value["exact_accuracy"]) for value in repeat_group
            )
            for repeat_group in repeat_groups.values()
        ]
        macro_f1_values = [
            float(value["macro_f1"]) for value in prompt_rows
        ]
        ranking.append(
            {
                "model": (
                    "ALL_MODELS_EQUAL_WEIGHT"
                    if aggregate_models
                    else str(model)
                ),
                "model_count": len(included_models),
                "prompt_id": prompt_id,
                "n_distortion_assessments": sum(
                    int(value["n"]) for value in prompt_rows
                ),
                "macro_f1": statistics.mean(macro_f1_values),
                "worst_model_macro_f1": min(macro_f1_values),
                "exact_accuracy": statistics.mean(
                    float(value["exact_accuracy"]) for value in prompt_rows
                ),
                "within_one_accuracy": statistics.mean(
                    float(value["within_one_accuracy"])
                    for value in prompt_rows
                ),
                "mean_absolute_error": statistics.mean(
                    float(value["mean_absolute_error"])
                    for value in prompt_rows
                ),
                "repeat_count": len(repeat_f1),
                "macro_f1_repeat_sd": (
                    statistics.stdev(repeat_f1)
                    if len(repeat_f1) > 1
                    else ""
                ),
                "exact_accuracy_repeat_sd": (
                    statistics.stdev(repeat_accuracy)
                    if len(repeat_accuracy) > 1
                    else ""
                ),
            }
        )
    # Pre-registered rule: maximize class-balanced Macro-F1, then exact
    # accuracy, then minimize ordinal MAE. This avoids choosing a prompt from
    # an arbitrary weighted composite after looking at the results.
    ranking.sort(
        key=lambda row: (
            -row["macro_f1"],
            -row["worst_model_macro_f1"],
            -row["exact_accuracy"],
            row["mean_absolute_error"],
            row["prompt_id"],
        )
    )
    for index, row in enumerate(ranking, start=1):
        row["rank"] = index
    label = "ALL_MODELS_EQUAL_WEIGHT" if aggregate_models else str(model)
    return label, ranking


def save_plot(rows: list[dict[str, Any]], output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    data = pd.DataFrame(rows)
    long_data = data.melt(
        id_vars=["prompt_id"],
        value_vars=["macro_f1", "exact_accuracy", "within_one_accuracy"],
        var_name="metric",
        value_name="score",
    )
    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=long_data,
        x="prompt_id",
        y="score",
        hue="metric",
        palette="viridis",
        ax=axis,
    )
    axis.set_ylim(0, 1)
    axis.set_xlabel("Prompt")
    axis.set_ylabel("Score")
    axis.set_title(
        "Prompt-selection performance\n"
        "Primary selection metric: severity Macro-F1"
    )
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(output_path), dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--model")
    parser.add_argument(
        "--aggregate-models",
        action="store_true",
        help=(
            "Select one common prompt by equally averaging each metric "
            "across all models."
        ),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metrics_path = project_path(args.metrics)
    model, ranking = rank_prompts(
        load_metrics(metrics_path), args.model, args.aggregate_models
    )
    output_path = (
        project_path(args.output)
        if args.output
        else metrics_path.with_name(
            metrics_path.stem.replace("_gt_metrics", "")
            + "_prompt_ranking.csv"
        )
    )
    with output_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(ranking[0].keys()))
        writer.writeheader()
        writer.writerows(ranking)
    plot_path = (
        REPO_ROOT
        / "results/plots"
        / metrics_path.stem.removesuffix("_gt_metrics")
        / f"{output_path.stem}.png"
    )
    save_plot(ranking, plot_path)

    print(f"Reference model: {model}")
    print(
        f"Selected prompt: {ranking[0]['prompt_id']} "
        f"(Macro-F1={ranking[0]['macro_f1']:.3f}, "
        f"exact accuracy={ranking[0]['exact_accuracy']:.3f})"
    )
    if ranking[0]["repeat_count"] < 2:
        print(
            "Note: repeat SD is unavailable with fewer than two repeats. "
            "Use bootstrap confidence intervals over images for the primary "
            "uncertainty analysis at temperature 0."
        )
    print(f"Ranking CSV: {output_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"Ranking plot: {plot_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

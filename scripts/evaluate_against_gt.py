#!/usr/bin/env python3
"""Compare MLLM distortion predictions with manual ground truth."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from qualitative_examples import save_qualitative_grids

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GT = Path("GT_Interface_Estimation/labels/ground_truth_labels.csv")
EVALUATION_DIR = Path("results/evaluation")
PLOTS_DIR = Path("results/plots")

DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITY_ORDER = ["none", "low", "medium", "high"]
SEVERITY_SCORE = {
    severity: score for score, severity in enumerate(SEVERITY_ORDER)
}


def project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the portable repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    """Show repository paths without a machine-specific prefix."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )


def short_model(value: str) -> str:
    normalized = value.rstrip("\\/").replace("\\", "/")
    return normalized.split("/")[-1] or value


def image_key(value: Any) -> str:
    """Normalize an image path or ID to its filename stem."""
    return Path(str(value).replace("\\", "/")).stem


def load_ground_truth(
    gt_path: Path, annotator: str | None = None
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Load labels and calculate ordinal-median consensus per image."""
    labels: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    annotators: set[str] = set()
    row_count = 0

    with gt_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "image_path", "annotator"} | set(
            DISTORTION_ORDER
        )
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Ground-truth CSV is missing columns: "
                + ", ".join(sorted(missing))
            )

        for line_number, row in enumerate(reader, start=2):
            row_annotator = (row.get("annotator") or "").strip()
            if annotator is not None and row_annotator != annotator:
                continue

            key = image_key(row.get("image_path") or row.get("image_id"))
            if not key:
                raise ValueError(
                    f"Missing image ID/path in ground-truth line {line_number}."
                )

            for distortion in DISTORTION_ORDER:
                severity = (row.get(distortion) or "").strip().lower()
                if severity not in SEVERITY_SCORE:
                    raise ValueError(
                        f"Invalid {distortion} severity '{severity}' in "
                        f"ground-truth line {line_number}."
                    )
                labels[key][distortion].append(SEVERITY_SCORE[severity])

            annotators.add(row_annotator)
            row_count += 1

    if not labels:
        suffix = f" for annotator '{annotator}'" if annotator else ""
        raise ValueError(f"No ground-truth labels found{suffix}.")

    consensus: dict[str, dict[str, str]] = {}
    for key, distortion_scores in labels.items():
        consensus[key] = {}
        for distortion in DISTORTION_ORDER:
            scores = distortion_scores[distortion]
            # median_low is deterministic for an even number of annotators and
            # always maps to one of the four permitted ordinal labels.
            score = int(statistics.median_low(scores))
            consensus[key][distortion] = SEVERITY_ORDER[score]

    return consensus, {
        "rows": row_count,
        "images": len(consensus),
        "annotators": len(annotators),
    }


def load_results(result_path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with result_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Result line {line_number} is not a JSON object."
                )
            records.append(record)
    if not records:
        raise ValueError(f"No records found in {display_path(result_path)}.")
    return records


def build_comparisons(
    records: list[dict[str, Any]],
    ground_truth: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    skipped = defaultdict(int)

    for record in records:
        if record.get("error"):
            skipped["request_errors"] += 1
            continue

        parsed = record.get("parsed_response")
        distortions = (
            parsed.get("distortions") if isinstance(parsed, dict) else None
        )
        if not isinstance(distortions, dict):
            skipped["missing_response"] += 1
            continue

        key = image_key(record.get("image_path") or record.get("image_id"))
        if key not in ground_truth:
            skipped["missing_ground_truth"] += 1
            continue

        record_rows = []
        valid = True
        for distortion in DISTORTION_ORDER:
            assessment = distortions.get(distortion)
            if not isinstance(assessment, dict):
                valid = False
                break
            predicted = str(assessment.get("severity", "")).lower()
            confidence = assessment.get("confidence")
            if predicted not in SEVERITY_SCORE:
                valid = False
                break
            if not isinstance(confidence, (int, float)):
                confidence = None

            actual = ground_truth[key][distortion]
            actual_score = SEVERITY_SCORE[actual]
            predicted_score = SEVERITY_SCORE[predicted]
            difference = abs(predicted_score - actual_score)
            record_rows.append(
                {
                    "image_id": key,
                    "image_path": record.get("image_path", ""),
                    "prompt_id": str(record.get("prompt_id", "Unknown")),
                    "model": str(
                        record.get("requested_model")
                        or record.get("model")
                        or "Unknown"
                    ),
                    "repeat_index": int(record.get("repeat_index", 1)),
                    "distortion": distortion,
                    "gt_severity": actual,
                    "predicted_severity": predicted,
                    "gt_score": actual_score,
                    "predicted_score": predicted_score,
                    "absolute_error": difference,
                    "exact_match": int(difference == 0),
                    "within_one": int(difference <= 1),
                    "confidence": confidence,
                    "response_latency_seconds": record.get(
                        "response_latency_seconds"
                    ),
                    "prompt_tokens": record.get("prompt_tokens"),
                    "completion_tokens": record.get("completion_tokens"),
                    "total_tokens": record.get("total_tokens"),
                }
            )

        if valid:
            rows.extend(record_rows)
        else:
            skipped["invalid_response"] += 1

    if not rows:
        raise ValueError(
            "No valid prediction records could be matched to ground truth."
        )
    return rows, dict(skipped)


def macro_f1(rows: list[dict[str, Any]]) -> float:
    """Return unweighted F1 across the four severity classes."""
    scores = []
    for severity in SEVERITY_ORDER:
        true_positive = sum(
            row["gt_severity"] == severity
            and row["predicted_severity"] == severity
            for row in rows
        )
        false_positive = sum(
            row["gt_severity"] != severity
            and row["predicted_severity"] == severity
            for row in rows
        )
        false_negative = sum(
            row["gt_severity"] == severity
            and row["predicted_severity"] != severity
            for row in rows
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(
            (2 * true_positive / denominator) if denominator else 0.0
        )
    return sum(scores) / len(scores)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[
        tuple[str, str, str, str], list[dict[str, Any]]
    ] = defaultdict(list)
    for row in rows:
        model = row["model"]
        prompt_id = row["prompt_id"]
        repeat_index = str(row["repeat_index"])
        distortion = row["distortion"]
        groups[(model, prompt_id, repeat_index, distortion)].append(row)
        groups[(model, prompt_id, repeat_index, "ALL")].append(row)
        groups[(model, prompt_id, "ALL", distortion)].append(row)
        groups[(model, prompt_id, "ALL", "ALL")].append(row)

    summaries = []
    for (
        model,
        prompt_id,
        repeat_index,
        distortion,
    ), group in sorted(groups.items()):
        confidences = [
            float(row["confidence"])
            for row in group
            if row["confidence"] is not None
        ]
        latencies = [
            float(row["response_latency_seconds"])
            for row in group
            if isinstance(row["response_latency_seconds"], (int, float))
        ]
        prompt_tokens = [
            float(row["prompt_tokens"])
            for row in group
            if isinstance(row["prompt_tokens"], (int, float))
        ]
        completion_tokens = [
            float(row["completion_tokens"])
            for row in group
            if isinstance(row["completion_tokens"], (int, float))
        ]
        total_tokens = [
            float(row["total_tokens"])
            for row in group
            if isinstance(row["total_tokens"], (int, float))
        ]
        summaries.append(
            {
                "model": model,
                "prompt_id": prompt_id,
                "repeat_index": repeat_index,
                "distortion": distortion,
                "n": len(group),
                "exact_accuracy": sum(
                    row["exact_match"] for row in group
                )
                / len(group),
                "within_one_accuracy": sum(
                    row["within_one"] for row in group
                )
                / len(group),
                "mean_absolute_error": sum(
                    row["absolute_error"] for row in group
                )
                / len(group),
                "macro_f1": macro_f1(group),
                "mean_confidence": (
                    sum(confidences) / len(confidences)
                    if confidences
                    else ""
                ),
                "mean_response_latency_seconds": (
                    sum(latencies) / len(latencies) if latencies else ""
                ),
                "mean_prompt_tokens": (
                    sum(prompt_tokens) / len(prompt_tokens)
                    if prompt_tokens
                    else ""
                ),
                "mean_completion_tokens": (
                    sum(completion_tokens) / len(completion_tokens)
                    if completion_tokens
                    else ""
                ),
                "mean_total_tokens": (
                    sum(total_tokens) / len(total_tokens)
                    if total_tokens
                    else ""
                ),
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_summary_plot(
    metrics: list[dict[str, Any]], result_path: Path, output_path: Path
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib, pandas, and seaborn. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    data = pd.DataFrame(
        row
        for row in metrics
        if row["distortion"] != "ALL"
        and str(row.get("repeat_index")) == "ALL"
    )
    labels = [
        distortion.replace("_", " ").title()
        for distortion in DISTORTION_ORDER
    ]
    data["distortion_label"] = data["distortion"].str.replace(
        "_", " "
    ).str.title()
    data["condition"] = data["model"] + " | " + data["prompt_id"]
    accuracy = data.pivot(
        index="condition",
        columns="distortion_label",
        values="exact_accuracy",
    ).reindex(columns=labels)
    mae = data.pivot(
        index="condition",
        columns="distortion_label",
        values="mean_absolute_error",
    ).reindex(columns=labels)

    sns.set_theme(style="white", context="notebook")
    figure, axes = plt.subplots(
        2,
        1,
        figsize=(12, max(6.5, 2.4 + 1.2 * len(accuracy.index))),
    )
    sns.heatmap(
        accuracy,
        annot=True,
        fmt=".1%",
        vmin=0,
        vmax=1,
        cmap="viridis",
        linewidths=0.5,
        cbar_kws={"label": "Exact accuracy"},
        ax=axes[0],
    )
    axes[0].set_title("Exact severity agreement")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Model | Prompt")

    sns.heatmap(
        mae,
        annot=True,
        fmt=".2f",
        vmin=0,
        vmax=3,
        cmap="viridis_r",
        linewidths=0.5,
        cbar_kws={"label": "Mean ordinal error (0-3)"},
        ax=axes[1],
    )
    axes[1].set_title("Mean absolute severity error (lower is better)")
    axes[1].set_xlabel("Distortion type")
    axes[1].set_ylabel("Model | Prompt")
    figure.suptitle(
        f"MLLM predictions vs manual ground truth\nRun: {result_path.stem}",
        fontsize=15,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.93])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(output_path), dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_confusion_plots(
    rows: list[dict[str, Any]], result_path: Path, output_dir: Path
) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib, pandas, and seaborn. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    data = pd.DataFrame(rows)
    output_paths = []
    conditions = list(
        dict.fromkeys(
            zip(data["model"].tolist(), data["prompt_id"].tolist())
        )
    )
    for model, prompt_id in conditions:
        prompt_data = data[
            (data["model"] == model) & (data["prompt_id"] == prompt_id)
        ]
        figure, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes_flat = axes.flatten()
        for index, distortion in enumerate(DISTORTION_ORDER):
            axis = axes_flat[index]
            subset = prompt_data[prompt_data["distortion"] == distortion]
            matrix = pd.crosstab(
                subset["gt_severity"], subset["predicted_severity"]
            ).reindex(
                index=SEVERITY_ORDER,
                columns=SEVERITY_ORDER,
                fill_value=0,
            )
            sns.heatmap(
                matrix.astype(int),
                annot=True,
                fmt="d",
                cmap="viridis",
                cbar=False,
                square=True,
                linewidths=0.5,
                ax=axis,
            )
            axis.set_title(distortion.replace("_", " ").title())
            axis.set_xlabel("Predicted")
            axis.set_ylabel("Ground truth")
        axes_flat[-1].axis("off")
        figure.suptitle(
            f"Severity confusion matrices\nRun: {result_path.stem} | "
            f"Model: {short_model(model)} | Prompt: {prompt_id}",
            fontsize=15,
        )
        figure.tight_layout(rect=[0, 0, 1, 0.93])
        output_path = output_dir / (
            f"{result_path.stem}_{safe_filename(short_model(model))}_"
            f"{safe_filename(prompt_id)}"
            "_gt_confusion.png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(str(output_path), dpi=180, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(output_path)
    return output_paths


def evaluate(
    result_path: Path,
    gt_path: Path = DEFAULT_GT,
    annotator: str | None = None,
) -> dict[str, Any]:
    result_path = project_path(Path(result_path))
    gt_path = project_path(Path(gt_path))
    ground_truth, gt_info = load_ground_truth(gt_path, annotator)
    records = load_results(result_path)
    comparisons, skipped = build_comparisons(records, ground_truth)
    metrics = summarize(comparisons)

    evaluation_dir = project_path(EVALUATION_DIR)
    plot_dir = project_path(PLOTS_DIR) / result_path.stem
    comparison_path = evaluation_dir / (
        f"{result_path.stem}_gt_comparisons.csv"
    )
    metrics_path = evaluation_dir / f"{result_path.stem}_gt_metrics.csv"
    summary_path = plot_dir / f"{result_path.stem}_gt_summary.png"

    write_csv(comparison_path, comparisons)
    write_csv(metrics_path, metrics)
    save_summary_plot(metrics, result_path, summary_path)
    confusion_paths = save_confusion_plots(
        comparisons, result_path, plot_dir
    )
    qualitative_paths = save_qualitative_grids(
        comparisons, result_path, plot_dir, example_count=4
    )
    return {
        "records": len(records),
        "matched_predictions": len(comparisons) // len(DISTORTION_ORDER),
        "ground_truth": gt_info,
        "skipped": skipped,
        "comparison_csv": comparison_path,
        "metrics_csv": metrics_path,
        "plots": [summary_path] + confusion_paths + qualitative_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Input JSONL result file.")
    parser.add_argument(
        "--gt",
        type=Path,
        default=DEFAULT_GT,
        help=f"Ground-truth CSV (default: {DEFAULT_GT.as_posix()}).",
    )
    parser.add_argument(
        "--annotator",
        help=(
            "Use one annotator only. By default, repeated labels are combined "
            "using the ordinal median."
        ),
    )
    args = parser.parse_args()

    report = evaluate(args.result, args.gt, args.annotator)
    print(
        f"Matched {report['matched_predictions']} of "
        f"{report['records']} prediction records."
    )
    gt_info = report["ground_truth"]
    print(
        "Ground truth: "
        f"{gt_info['images']} images, {gt_info['annotators']} annotator(s), "
        f"{gt_info['rows']} label rows."
    )
    if report["skipped"]:
        print(f"Skipped: {report['skipped']}")
    print("Evaluation files:")
    print(f"  {display_path(report['comparison_csv'])}")
    print(f"  {display_path(report['metrics_csv'])}")
    for plot_path in report["plots"]:
        print(f"  {display_path(plot_path)}")


if __name__ == "__main__":
    main()

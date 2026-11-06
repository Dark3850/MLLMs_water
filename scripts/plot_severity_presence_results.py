#!/usr/bin/env python3
"""Compare ordinal severity prediction with binary distortion detection.

By default, the script discovers complete 100-image-per-prompt ground-truth
comparison tables in ``results/evaluation``. It writes per-run figures beside
the existing run plots and a combined paper-oriented summary under
``results/plots/completed_runs``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = Path("results/evaluation")
PLOTS_DIR = Path("results/plots")
COMBINED_NAME = "completed_runs_severity_presence_metrics.csv"
DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITY_ORDER = ["none", "low", "medium", "high"]


def project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    """Return a portable path for terminal output."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def short_model(value: str) -> str:
    """Shorten a model path while keeping remote model names readable."""
    normalized = value.rstrip("\\/").replace("\\", "/")
    return normalized.split("/")[-1] or value


def run_name(path: Path) -> str:
    suffix = "_gt_comparisons"
    return path.stem[: -len(suffix)] if path.stem.endswith(suffix) else path.stem


def r_squared(actual: Any, predicted: Any, np: Any) -> float:
    """Compute R-squared, returning NaN for a constant ground-truth vector."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    denominator = float(np.sum((actual_values - actual_values.mean()) ** 2))
    if denominator == 0:
        return float("nan")
    numerator = float(np.sum((actual_values - predicted_values) ** 2))
    return 1.0 - numerator / denominator


def multiclass_macro_f1(
    actual: Any, predicted: Any, labels: Iterable[int]
) -> float:
    """Compute unweighted F1, including zero for unsupported predictions."""
    scores = []
    for label in labels:
        true_positive = int(((actual == label) & (predicted == label)).sum())
        false_positive = int(((actual != label) & (predicted == label)).sum())
        false_negative = int(((actual == label) & (predicted != label)).sum())
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def binary_statistics(actual: Any, predicted: Any) -> dict[str, float | int]:
    """Return binary metrics with ``present`` (severity > none) as positive."""
    true_positive = int(((actual == 1) & (predicted == 1)).sum())
    true_negative = int(((actual == 0) & (predicted == 0)).sum())
    false_positive = int(((actual == 0) & (predicted == 1)).sum())
    false_negative = int(((actual == 1) & (predicted == 0)).sum())
    total = true_positive + true_negative + false_positive + false_negative
    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    specificity_denominator = true_negative + false_positive
    f1_denominator = 2 * true_positive + false_positive + false_negative
    recall = (
        true_positive / recall_denominator if recall_denominator else float("nan")
    )
    specificity = (
        true_negative / specificity_denominator
        if specificity_denominator
        else float("nan")
    )
    return {
        "accuracy": (true_positive + true_negative) / total,
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": (
            true_positive / precision_denominator
            if precision_denominator
            else 0.0
        ),
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * true_positive / f1_denominator if f1_denominator else 0.0,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
        "tp": true_positive,
    }


def validate_complete_run(
    data: Any, path: Path, expected_samples: int
) -> tuple[bool, str]:
    """Validate a comparison table as a complete prompt-development run."""
    required = {
        "image_id",
        "prompt_id",
        "model",
        "distortion",
        "gt_severity",
        "predicted_severity",
        "gt_score",
        "predicted_score",
    }
    missing = required - set(data.columns)
    if missing:
        return False, "missing columns: " + ", ".join(sorted(missing))
    if data.empty:
        return False, "empty comparison table"
    if "phi" in path.name.lower():
        return False, "Phi run is excluded until its queued benchmark finishes"
    invalid_distortions = set(data["distortion"].dropna()) - set(DISTORTION_ORDER)
    if invalid_distortions:
        return False, "unexpected distortion labels"
    invalid_severities = (
        set(data["gt_severity"].dropna())
        | set(data["predicted_severity"].dropna())
    ) - set(SEVERITY_ORDER)
    if invalid_severities:
        return False, "unexpected severity labels"

    conditions = data.groupby(["model", "prompt_id"], sort=False)
    if conditions.ngroups != 4:
        return False, f"expected 4 model/prompt conditions, found {conditions.ngroups}"
    expected_rows = expected_samples * len(DISTORTION_ORDER)
    for (model, prompt), group in conditions:
        image_count = int(group["image_id"].nunique())
        if image_count != expected_samples:
            return False, (
                f"{short_model(str(model))} | {prompt} has {image_count} images; "
                f"expected {expected_samples}"
            )
        if len(group) != expected_rows:
            return False, (
                f"{short_model(str(model))} | {prompt} has {len(group)} rows; "
                f"expected {expected_rows}"
            )
        counts = group.groupby("distortion")["image_id"].nunique()
        if any(int(counts.get(name, 0)) != expected_samples for name in DISTORTION_ORDER):
            return False, f"{short_model(str(model))} | {prompt} is incomplete"
    return True, "complete"


def summarize_group(
    group: Any,
    run: str,
    model: str,
    prompt: str,
    distortion: str,
    np: Any,
) -> list[dict[str, Any]]:
    """Return one ordinal row and one binary row for a condition."""
    actual = group["gt_score"].astype(int)
    predicted = group["predicted_score"].astype(int)
    severity_row = {
        "run": run,
        "model": model,
        "model_label": short_model(model),
        "prompt_id": prompt,
        "distortion": distortion,
        "task": "severity",
        "n": len(group),
        "accuracy": float((actual == predicted).mean()),
        "balanced_accuracy": float("nan"),
        "precision": float("nan"),
        "recall": float("nan"),
        "specificity": float("nan"),
        "f1": multiclass_macro_f1(actual, predicted, range(4)),
        "mae": float(np.mean(np.abs(actual - predicted))),
        "r2": r_squared(actual, predicted, np),
        "tn": float("nan"),
        "fp": float("nan"),
        "fn": float("nan"),
        "tp": float("nan"),
    }

    actual_present = (actual > 0).astype(int)
    predicted_present = (predicted > 0).astype(int)
    binary = binary_statistics(actual_present, predicted_present)
    presence_row = {
        "run": run,
        "model": model,
        "model_label": short_model(model),
        "prompt_id": prompt,
        "distortion": distortion,
        "task": "presence",
        "n": len(group),
        **binary,
        "mae": float(np.mean(np.abs(actual_present - predicted_present))),
        "r2": r_squared(actual_present, predicted_present, np),
    }
    return [severity_row, presence_row]


def calculate_metrics(data: Any, run: str, np: Any, pd: Any) -> Any:
    """Calculate per-prompt distortion and pooled metrics for one run."""
    rows: list[dict[str, Any]] = []
    for (model, prompt), prompt_data in data.groupby(
        ["model", "prompt_id"], sort=False
    ):
        for distortion in DISTORTION_ORDER:
            group = prompt_data[prompt_data["distortion"] == distortion]
            rows.extend(
                summarize_group(
                    group, run, str(model), str(prompt), distortion, np
                )
            )
        rows.extend(
            summarize_group(
                prompt_data, run, str(model), str(prompt), "ALL", np
            )
        )
    return pd.DataFrame(rows)


def metric_matrix(
    metrics: Any,
    task: str,
    metric: str,
    condition_column: str,
    pd: Any,
) -> Any:
    """Pivot a metric into ordered prompt/model rows and distortion columns."""
    subset = metrics[
        (metrics["task"] == task) & (metrics["distortion"] != "ALL")
    ].copy()
    labels = [name.replace("_", " ").title() for name in DISTORTION_ORDER]
    subset["distortion_label"] = subset["distortion"].str.replace(
        "_", " ", regex=False
    ).str.title()
    order = list(dict.fromkeys(subset[condition_column].tolist()))
    matrix = subset.pivot(
        index=condition_column, columns="distortion_label", values=metric
    )
    return matrix.reindex(index=order, columns=labels)


def heatmap(
    matrix: Any,
    axis: Any,
    title: str,
    cmap: str,
    sns: Any,
    *,
    vmin: float,
    vmax: float,
    colorbar_label: str,
) -> None:
    """Draw a consistently styled annotated heatmap."""
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": colorbar_label, "shrink": 0.82},
        ax=axis,
    )
    axis.set_title(title, fontsize=12)
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.tick_params(axis="x", rotation=25)
    axis.tick_params(axis="y", rotation=0)


def save_comparison_figure(
    metrics: Any,
    output_path: Path,
    title: str,
    condition_column: str,
    sample_note: str,
    plt: Any,
    pd: Any,
    sns: Any,
) -> Path:
    """Plot parallel ordinal-severity and binary-presence results."""
    sns.set_theme(style="white", context="notebook")
    row_count = metrics[condition_column].nunique()
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(15, max(12, 4.0 + 0.62 * row_count)),
        sharex=True,
    )
    panels = [
        ("severity", "accuracy", "Exact severity accuracy", "viridis", 0, 1),
        ("presence", "accuracy", "Presence/absence accuracy", "viridis", 0, 1),
        ("severity", "f1", "Severity macro F1", "viridis", 0, 1),
        ("presence", "f1", "Presence F1 (present = positive)", "viridis", 0, 1),
        ("severity", "r2", "Ordinal severity R-squared", "magma", -3, 1),
        ("presence", "r2", "Presence/absence R-squared", "magma", -3, 1),
    ]
    for axis, (task, metric, panel_title, cmap, vmin, vmax) in zip(
        axes.flat, panels
    ):
        matrix = metric_matrix(
            metrics, task, metric, condition_column, pd
        )
        heatmap(
            matrix,
            axis,
            panel_title,
            cmap,
            sns,
            vmin=vmin,
            vmax=vmax,
            colorbar_label=(
                "R-squared (color clipped below -3)"
                if metric == "r2"
                else panel_title
            ),
        )
    figure.suptitle(
        f"{title}\n{sample_note}; each cell is one prompt-distortion condition",
        fontsize=16,
    )
    figure.text(
        0.5,
        0.006,
        "Binary task: none = absent; low, medium, or high = present. "
        "Negative R-squared is worse than predicting the ground-truth mean.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=[0, 0.025, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_binary_diagnostic_figure(
    metrics: Any,
    output_path: Path,
    title: str,
    plt: Any,
    pd: Any,
    sns: Any,
) -> Path:
    """Plot binary metrics that remain informative under class imbalance."""
    data = metrics.copy()
    data["condition"] = data["prompt_id"]
    sns.set_theme(style="white", context="notebook")
    figure, axes = plt.subplots(2, 2, figsize=(15, 9), sharex=True)
    panels = [
        ("balanced_accuracy", "Balanced accuracy"),
        ("precision", "Precision for present"),
        ("recall", "Recall (sensitivity) for present"),
        ("specificity", "Specificity for absent"),
    ]
    for axis, (metric, panel_title) in zip(axes.flat, panels):
        matrix = metric_matrix(
            data, "presence", metric, "condition", pd
        )
        heatmap(
            matrix,
            axis,
            panel_title,
            "viridis",
            sns,
            vmin=0,
            vmax=1,
            colorbar_label=panel_title,
        )
    figure.suptitle(
        f"{title}\nBinary distortion detection (100 images per prompt and distortion)",
        fontsize=16,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def save_regression_figure(
    comparisons: Any,
    output_path: Path,
    model_label: str,
    task: str,
    expected_samples: int,
    plt: Any,
    np: Any,
    sns: Any,
) -> Path:
    """Plot jittered predictions against ground truth with prompt-wise OLS."""
    data = comparisons.copy()
    if task == "severity":
        data["actual"] = data["gt_score"].astype(float)
        data["predicted"] = data["predicted_score"].astype(float)
        tick_values = list(range(4))
        tick_labels = [label.title() for label in SEVERITY_ORDER]
        limits = (-0.35, 3.35)
        jitter = 0.09
        task_title = "Ordinal severity"
    elif task == "presence":
        data["actual"] = (data["gt_score"] > 0).astype(float)
        data["predicted"] = (data["predicted_score"] > 0).astype(float)
        tick_values = [0, 1]
        tick_labels = ["Absent", "Present"]
        limits = (-0.25, 1.25)
        jitter = 0.055
        task_title = "Distortion presence/absence"
    else:
        raise ValueError(f"Unknown regression task: {task}")

    prompts = list(dict.fromkeys(data["prompt_id"].astype(str).tolist()))
    palette = dict(
        zip(prompts, sns.color_palette("viridis", n_colors=len(prompts)))
    )
    random = np.random.default_rng(42)
    sns.set_theme(style="whitegrid", context="notebook")
    figure, axes = plt.subplots(
        1, len(DISTORTION_ORDER), figsize=(19, 4.7), sharex=True, sharey=True
    )
    for distortion_index, (axis, distortion) in enumerate(
        zip(axes, DISTORTION_ORDER)
    ):
        distortion_data = data[data["distortion"] == distortion]
        for prompt in prompts:
            subset = distortion_data[
                distortion_data["prompt_id"].astype(str) == prompt
            ]
            actual = subset["actual"].to_numpy(dtype=float)
            predicted = subset["predicted"].to_numpy(dtype=float)
            axis.scatter(
                actual + random.uniform(-jitter, jitter, len(subset)),
                predicted + random.uniform(-jitter, jitter, len(subset)),
                s=21,
                alpha=0.25,
                color=palette[prompt],
                edgecolors="none",
                label=prompt if distortion_index == 0 else None,
            )
            if len(np.unique(actual)) > 1:
                slope, intercept = np.polyfit(actual, predicted, 1)
                line_x = np.asarray([min(tick_values), max(tick_values)])
                axis.plot(
                    line_x,
                    slope * line_x + intercept,
                    color=palette[prompt],
                    linewidth=2,
                    alpha=0.95,
                )
        axis.plot(
            tick_values,
            tick_values,
            linestyle="--",
            color="black",
            linewidth=1.3,
            alpha=0.7,
        )
        axis.set_title(distortion.replace("_", " ").title())
        axis.set_xlim(*limits)
        axis.set_ylim(*limits)
        axis.set_xticks(tick_values, tick_labels, rotation=28)
        axis.set_yticks(tick_values, tick_labels)
        axis.set_xlabel("Ground truth")
        if distortion_index == 0:
            axis.set_ylabel("Predicted")
        axis.set_aspect("equal", adjustable="box")

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        title="Prompt",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        ncol=min(4, len(prompts)),
        frameon=False,
    )
    figure.suptitle(
        f"{task_title}: predicted vs ground truth | {model_label}\n"
        f"{expected_samples} images per prompt and distortion; "
        "points are jittered, fitted lines use original values",
        fontsize=15,
    )
    figure.tight_layout(rect=[0, 0.11, 1, 0.90])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def discover_inputs(input_paths: list[Path] | None) -> list[Path]:
    """Return explicit paths or all available comparison CSVs."""
    if input_paths:
        return [project_path(path) for path in input_paths]
    return sorted(project_path(EVALUATION_DIR).glob("*_gt_comparisons.csv"))


def run_analysis(
    input_paths: list[Path] | None = None,
    expected_samples: int = 100,
) -> dict[str, Any]:
    """Calculate metrics and save per-run plus combined figures."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "This analysis requires numpy, pandas, matplotlib, and seaborn. "
            "Install the repository requirements first."
        ) from exc

    inputs = discover_inputs(input_paths)
    if not inputs:
        raise ValueError("No ground-truth comparison CSVs were found.")

    accepted: list[tuple[Path, Any]] = []
    skipped: list[tuple[Path, str]] = []
    for path in inputs:
        data = pd.read_csv(path)
        complete, reason = validate_complete_run(data, path, expected_samples)
        if complete:
            accepted.append((path, data))
        else:
            skipped.append((path, reason))
    if not accepted:
        raise ValueError(
            f"No complete {expected_samples}-image-per-prompt runs were found."
        )

    metric_frames = []
    plots: list[Path] = []
    run_metric_paths: list[Path] = []
    for path, data in accepted:
        name = run_name(path)
        metrics = calculate_metrics(data, name, np, pd)
        metric_frames.append(metrics)
        run_metric_path = project_path(EVALUATION_DIR) / (
            f"{name}_severity_presence_metrics.csv"
        )
        metrics.to_csv(run_metric_path, index=False, float_format="%.6f")
        run_metric_paths.append(run_metric_path)

        model_label = str(metrics["model_label"].iloc[0])
        metrics = metrics.copy()
        metrics["condition"] = metrics["prompt_id"]
        output_dir = project_path(PLOTS_DIR) / name
        plots.append(
            save_comparison_figure(
                metrics,
                output_dir / f"{name}_severity_vs_presence.png",
                f"Severity estimation vs distortion detection | {model_label}",
                "condition",
                f"Run: {name}; n={expected_samples} images per prompt",
                plt,
                pd,
                sns,
            )
        )
        plots.append(
            save_binary_diagnostic_figure(
                metrics,
                output_dir / f"{name}_presence_diagnostics.png",
                f"Presence/absence classification | {model_label}",
                plt,
                pd,
                sns,
            )
        )
        for task in ("severity", "presence"):
            plots.append(
                save_regression_figure(
                    data,
                    output_dir / f"{name}_{task}_regression.png",
                    model_label,
                    task,
                    expected_samples,
                    plt,
                    np,
                    sns,
                )
            )

    combined = pd.concat(metric_frames, ignore_index=True)
    combined_path = project_path(EVALUATION_DIR) / COMBINED_NAME
    combined.to_csv(combined_path, index=False, float_format="%.6f")
    combined["condition"] = (
        combined["model_label"] + " | " + combined["prompt_id"]
    )
    combined_dir = project_path(PLOTS_DIR) / "completed_runs"
    plots.append(
        save_comparison_figure(
            combined,
            combined_dir / "completed_runs_severity_vs_presence.png",
            "Completed models: severity estimation vs distortion detection",
            "condition",
            f"Four completed runs; n={expected_samples} images per prompt",
            plt,
            pd,
            sns,
        )
    )
    return {
        "accepted": [path for path, _ in accepted],
        "skipped": skipped,
        "run_metric_paths": run_metric_paths,
        "combined_metrics": combined_path,
        "plots": plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help=(
            "Optional *_gt_comparisons.csv files. By default, discover all "
            "complete evaluated runs."
        ),
    )
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=100,
        help="Required unique images per prompt (default: 100).",
    )
    args = parser.parse_args()
    if args.expected_samples < 2:
        parser.error("--expected-samples must be at least 2")

    report = run_analysis(args.inputs or None, args.expected_samples)
    print("Included complete runs:")
    for path in report["accepted"]:
        print(f"  {display_path(path)}")
    if report["skipped"]:
        print("Skipped comparison tables:")
        for path, reason in report["skipped"]:
            print(f"  {display_path(path)}: {reason}")
    print("Metrics saved:")
    for path in report["run_metric_paths"]:
        print(f"  {display_path(path)}")
    print(f"  {display_path(report['combined_metrics'])}")
    print("Plots saved:")
    for path in report["plots"]:
        print(f"  {display_path(path)}")


if __name__ == "__main__":
    main()

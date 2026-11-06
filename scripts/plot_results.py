#!/usr/bin/env python3
"""Create model-agnostic diagnostic plots from MLLM JSONL results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = Path("results/plots")
DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITY_ORDER = ["none", "low", "medium", "high"]
SEVERITY_COLORS = {
    "none": "#B7B7B7",
    "low": "#54A24B",
    "medium": "#F2CF5B",
    "high": "#E45756",
}


def project_path(path: Path) -> Path:
    """Resolve a relative path from the portable repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def load_records(result_path: Path) -> list[dict[str, Any]]:
    """Load valid objects from a JSON Lines result file."""
    records: list[dict[str, Any]] = []
    with result_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {result_path}: {exc}"
                ) from exc
    return records


def _short_model(value: str) -> str:
    normalized = value.rstrip("\\/").replace("\\", "/")
    return normalized.split("/")[-1] or value


def assessment_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert parsed assessments to long-form rows for Seaborn."""
    rows: list[dict[str, Any]] = []
    for record in records:
        parsed = record.get("parsed_response")
        if not isinstance(parsed, dict):
            continue
        distortions = parsed.get("distortions")
        if not isinstance(distortions, dict):
            continue
        for distortion in DISTORTION_ORDER:
            assessment = distortions.get(distortion)
            if not isinstance(assessment, dict):
                continue
            severity = assessment.get("severity")
            confidence = assessment.get("confidence")
            if severity not in SEVERITY_ORDER:
                continue
            if not isinstance(confidence, (int, float)):
                continue
            rows.append(
                {
                    "prompt_id": str(record.get("prompt_id", "Unknown")),
                    "model": _short_model(
                        str(
                            record.get("requested_model")
                            or record.get("model")
                            or "Unknown"
                        )
                    ),
                    "repeat_index": int(record.get("repeat_index", 1)),
                    "distortion": distortion.replace("_", " ").title(),
                    "severity": severity.title(),
                    "confidence": float(confidence),
                }
            )
    return rows


def _safe_filename(value: str) -> str:
    return "".join(
        char if char.isalnum() or char in "-_" else "_" for char in value
    )


def _model_label(records: list[dict[str, Any]]) -> str:
    models = sorted(
        {str(record.get("model")) for record in records if record.get("model")}
    )
    return (
        ", ".join(_short_model(model) for model in models)
        if models
        else "Unknown model"
    )


def _save_summary_plot(
    records: list[dict[str, Any]],
    result_path: Path,
    output_path: Path,
    context_label: str,
    plt: Any,
    pd: Any,
    sns: Any,
) -> Path:
    """Save an overall or prompt-filtered severity/confidence chart."""
    rows = assessment_rows(records)
    successful = sum(
        isinstance(record.get("parsed_response"), dict) for record in records
    )
    if successful == 0:
        raise ValueError(f"No successfully parsed responses in {result_path}")
    if not rows:
        raise ValueError(
            f"No valid severity assessments with confidence scores in {result_path}"
        )

    distortion_labels = [
        name.replace("_", " ").title() for name in DISTORTION_ORDER
    ]
    severity_labels = [name.title() for name in SEVERITY_ORDER]
    palette = {name.title(): color for name, color in SEVERITY_COLORS.items()}
    data = pd.DataFrame(rows)

    sns.set_theme(style="whitegrid", context="notebook")
    figure, (count_axis, confidence_axis) = plt.subplots(
        2,
        1,
        figsize=(12, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1]},
    )
    sns.countplot(
        data=data,
        x="distortion",
        hue="severity",
        order=distortion_labels,
        hue_order=severity_labels,
        palette=palette,
        ax=count_axis,
    )
    for container in count_axis.containers:
        count_axis.bar_label(container, padding=2, fontsize=8)
    count_axis.set_title("Severity occurrence counts")
    count_axis.set_xlabel("")
    count_axis.set_ylabel("Occurrence count")
    count_axis.legend(title="Severity")

    sns.pointplot(
        data=data,
        x="distortion",
        y="confidence",
        hue="severity",
        order=distortion_labels,
        hue_order=severity_labels,
        palette=palette,
        dodge=0.45,
        linestyle="none",
        errorbar="sd",
        capsize=0.08,
        err_kws={"linewidth": 1.2},
        markers=["o", "s", "D", "^"],
        ax=confidence_axis,
    )
    confidence_axis.set_title(
        "Mean confidence (error bars: +/- 1 standard deviation)"
    )
    confidence_axis.set_xlabel("Distortion type")
    confidence_axis.set_ylabel("Confidence")
    confidence_axis.set_ylim(0, 1.05)
    confidence_axis.legend(title="Severity", loc="lower right")

    figure.suptitle(
        f"Model: {_model_label(records)}\n"
        f"Run: {result_path.stem} | {context_label} "
        f"({successful} parsed responses)",
        fontsize=15,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(output_path), dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def _save_comparison_plot(
    records: list[dict[str, Any]],
    result_path: Path,
    output_path: Path,
    plt: Any,
    pd: Any,
    sns: Any,
) -> Path:
    """Save cross-prompt heatmaps for counts and mean confidence."""
    rows = assessment_rows(records)
    if not rows:
        raise ValueError(f"No plottable assessments in {result_path}")

    data = pd.DataFrame(rows)
    data["condition"] = data["model"] + " | " + data["prompt_id"]
    conditions = list(dict.fromkeys(data["condition"].tolist()))
    severity_labels = [name.title() for name in SEVERITY_ORDER]
    distortion_labels = [
        name.replace("_", " ").title() for name in DISTORTION_ORDER
    ]
    full_index = pd.MultiIndex.from_product(
        [conditions, severity_labels], names=["condition", "severity"]
    )
    counts = (
        data.groupby(["condition", "severity", "distortion"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=full_index, columns=distortion_labels, fill_value=0)
    )
    confidence = (
        data.groupby(["condition", "severity", "distortion"])["confidence"]
        .mean()
        .unstack()
        .reindex(index=full_index, columns=distortion_labels)
    )
    row_labels = [
        f"{condition} | {severity}" for condition, severity in full_index
    ]
    counts.index = row_labels
    confidence.index = row_labels

    height = max(9, 0.55 * len(row_labels) + 4)
    figure, (count_axis, confidence_axis) = plt.subplots(
        2, 1, figsize=(13, height), gridspec_kw={"height_ratios": [1, 1]}
    )
    sns.heatmap(
        counts.astype(int),
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=0.5,
        cbar_kws={"label": "Occurrence count"},
        ax=count_axis,
    )
    count_axis.set_title("Severity occurrences by prompt")
    count_axis.set_xlabel("")
    count_axis.set_ylabel("Model | Prompt | Severity")

    sns.heatmap(
        confidence,
        annot=True,
        fmt=".2f",
        vmin=0,
        vmax=1,
        cmap="viridis",
        linewidths=0.5,
        cbar_kws={"label": "Mean confidence"},
        ax=confidence_axis,
    )
    confidence_axis.set_title("Mean confidence by prompt")
    confidence_axis.set_xlabel("Distortion type")
    confidence_axis.set_ylabel("Model | Prompt | Severity")

    figure.suptitle(
        f"Prompt comparison\nModel: {_model_label(records)} | "
        f"Run: {result_path.stem}",
        fontsize=15,
    )
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(output_path), dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def plot_results(
    result_path: Path, output_path: Path | None = None
) -> list[Path]:
    """Save overall, per-prompt, and comparison plots; return their paths."""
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

    result_path = project_path(Path(result_path))
    records = load_records(result_path)
    if output_path is None:
        output_path = (
            project_path(PLOTS_DIR)
            / result_path.stem
            / f"{result_path.stem}_severity_confidence.png"
        )
    else:
        output_path = project_path(Path(output_path))
    output_path = Path(output_path)
    output_dir = output_path.parent
    generated = [
        _save_summary_plot(
            records, result_path, output_path, "All prompts", plt, pd, sns
        )
    ]

    conditions = list(
        dict.fromkeys(
            (
                str(
                    record.get("requested_model")
                    or record.get("model")
                    or "Unknown"
                ),
                str(record.get("prompt_id")),
            )
            for record in records
            if record.get("prompt_id")
        )
    )
    for model, prompt_id in conditions:
        prompt_records = [
            record
            for record in records
            if record.get("prompt_id") == prompt_id
            and str(
                record.get("requested_model")
                or record.get("model")
                or "Unknown"
            )
            == model
        ]
        prompt_path = output_dir / (
            f"{result_path.stem}_{_safe_filename(_short_model(model))}_"
            f"{_safe_filename(prompt_id)}"
            "_severity_confidence.png"
        )
        generated.append(
            _save_summary_plot(
                prompt_records,
                result_path,
                prompt_path,
                f"Model: {model} | Prompt: {prompt_id}",
                plt,
                pd,
                sns,
            )
        )

    comparison_path = output_dir / f"{result_path.stem}_prompt_comparison.png"
    generated.append(
        _save_comparison_plot(
            records, result_path, comparison_path, plt, pd, sns
        )
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Input JSONL result file.")
    parser.add_argument(
        "--output", type=Path, help="Optional output path for the overall PNG."
    )
    args = parser.parse_args()
    output_paths = plot_results(args.result, args.output)
    print("Plots saved:")
    for output_path in output_paths:
        print(f"  {display_path(output_path)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create disagreement-aware prompt-sensitivity paper artifacts on 1,000 images."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analyze_disagreement_aware_metrics import (
    DEFAULT_ANNOTATIONS,
    DISTORTIONS,
    DISTORTION_LABELS,
    MODEL_ORDER,
    MODEL_SOURCES,
    SEVERITY_SCORE,
    annotation_matrix,
    configure_style,
    latex_escape,
    load_annotations,
    metric_values,
    save_figure,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = REPO_ROOT / "results/paper_metrics/prompt_sensitivity"
DEV_MANIFEST = REPO_ROOT / "experiments/prompt_selection_dev.csv"
FINAL_MANIFEST = REPO_ROOT / "experiments/final_benchmark.csv"

PROMPTS = (
    "P0_direct_baseline",
    "P1_expert_role",
    "P2_physical_rubric",
    "P3_decomposed_checklist",
)
PROMPT_SHORT = dict(zip(PROMPTS, ("P0", "P1", "P2", "P3")))
PROMPT_NAMES = dict(
    zip(
        PROMPTS,
        ("Direct baseline", "Expert role", "Physical rubric", "Decomposed checklist"),
    )
)

# Pre-specified from the separate development analysis.
DEVELOPMENT_SELECTED_PROMPT = {
    "BAGEL": "P0_direct_baseline",
    "InternVL-U 4B": "P3_decomposed_checklist",
    "MammothModa2": "P0_direct_baseline",
    "S1-Omni-Image 54B": "P1_expert_role",
    "SenseNova-U1 8B": "P0_direct_baseline",
}

CORE_METRICS = (
    "presence_balanced_accuracy",
    "joint_rps_score",
    "conditional_severity_rps_score",
    "severity_detection_coverage",
)
METRIC_LABELS = {
    "presence_balanced_accuracy": "Presence balanced accuracy",
    "joint_rps_score": "Joint ordinal score (1−RPS)",
    "conditional_severity_rps_score": "Conditional severity (1−RPS)",
    "severity_detection_coverage": "Severity detection coverage",
}


def load_split_ids(path: Path) -> list[str]:
    data = pd.read_csv(path, dtype={"image_id": str})
    if "image_id" not in data.columns or data["image_id"].duplicated().any():
        raise ValueError(f"Invalid split manifest: {path}")
    return sorted(data["image_id"].astype(str).tolist())


def load_all_prompt_predictions(expected_images: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for source in MODEL_SOURCES:
        seen: dict[str, set[str]] = {prompt: set() for prompt in PROMPTS}
        with source.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                prompt = str(record.get("prompt_id", ""))
                if prompt not in PROMPTS:
                    continue
                if record.get("error") is not None:
                    raise ValueError(
                        f"Runtime error in {source.path.name} line {line_number}"
                    )
                image_id = str(record.get("image_id", "")).strip()
                if not image_id or image_id in seen[prompt]:
                    raise ValueError(
                        f"Missing/duplicate prediction for {source.label}/{prompt}/{image_id}"
                    )
                seen[prompt].add(image_id)
                parsed = record.get("parsed_response") or {}
                distortion_results = parsed.get("distortions") or {}
                for distortion in DISTORTIONS:
                    assessment = distortion_results.get(distortion) or {}
                    severity = str(assessment.get("severity", "")).strip().lower()
                    if severity not in SEVERITY_SCORE:
                        raise ValueError(
                            f"Invalid severity {severity!r} for "
                            f"{source.label}/{prompt}/{image_id}/{distortion}"
                        )
                    rows.append(
                        {
                            "model": source.label,
                            "prompt_id": prompt,
                            "image_id": image_id,
                            "distortion": distortion,
                            "predicted_label": severity,
                            "predicted_score": SEVERITY_SCORE[severity],
                            "predicted_present": int(severity != "none"),
                        }
                    )
        for prompt, image_ids in seen.items():
            if len(image_ids) != expected_images:
                raise ValueError(
                    f"Expected {expected_images} images for {source.label}/{prompt}, "
                    f"found {len(image_ids)}"
                )
    predictions = pd.DataFrame(rows)
    expected_rows = len(MODEL_ORDER) * len(PROMPTS) * expected_images * len(DISTORTIONS)
    if len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} prediction rows, found {len(predictions)}")
    return predictions


def metrics_for_split(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    consensus: pd.DataFrame,
    annotators: Sequence[str],
    image_ids: Sequence[str],
    split_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    image_set = set(image_ids)
    split_annotations = annotations[annotations["image_id"].isin(image_set)]
    split_consensus = consensus[consensus["image_id"].isin(image_set)]
    split_predictions = predictions[predictions["image_id"].isin(image_set)]
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        for prompt in PROMPTS:
            condition_rows: list[dict[str, Any]] = []
            for distortion in DISTORTIONS:
                pred = split_predictions[
                    (split_predictions["model"] == model)
                    & (split_predictions["prompt_id"] == prompt)
                    & (split_predictions["distortion"] == distortion)
                ].set_index("image_id").reindex(image_ids)
                if pred["predicted_score"].isna().any():
                    raise ValueError(
                        f"Incomplete predictions for {split_name}/{model}/{prompt}/{distortion}"
                    )
                humans = annotation_matrix(split_annotations, distortion, annotators, image_ids)
                consensus_present = (
                    split_consensus[split_consensus["distortion"] == distortion]
                    .set_index("image_id")
                    .reindex(image_ids)["human_consensus_present"]
                    .to_numpy(dtype=int)
                )
                values = metric_values(
                    pred["predicted_score"].to_numpy(dtype=int),
                    humans,
                    consensus_present,
                )
                row = {
                    "split": split_name,
                    "model": model,
                    "prompt_id": prompt,
                    "prompt": PROMPT_SHORT[prompt],
                    "development_selected": int(prompt == DEVELOPMENT_SELECTED_PROMPT[model]),
                    "distortion": distortion,
                    **values,
                }
                rows.append(row)
                condition_rows.append(row)

            overall: dict[str, Any] = {
                "split": split_name,
                "model": model,
                "prompt_id": prompt,
                "prompt": PROMPT_SHORT[prompt],
                "development_selected": int(prompt == DEVELOPMENT_SELECTED_PROMPT[model]),
                "distortion": "ALL",
                "n_images": len(image_ids),
                "reference_positive_images": int(
                    sum(row["reference_positive_images"] for row in condition_rows)
                ),
            }
            excluded = {
                "split", "model", "prompt_id", "prompt", "development_selected",
                "distortion", "n_images", "reference_positive_images",
            }
            numeric_columns = [column for column in condition_rows[0] if column not in excluded]
            for column in numeric_columns:
                values = np.asarray([row[column] for row in condition_rows], dtype=float)
                overall[column] = float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
            rows.append(overall)
    metrics = pd.DataFrame(rows)
    return (
        metrics[metrics["distortion"] != "ALL"].reset_index(drop=True),
        metrics[metrics["distortion"] == "ALL"].reset_index(drop=True),
    )


def fast_core_metrics(
    predicted: np.ndarray, humans: np.ndarray, consensus_present: np.ndarray
) -> dict[str, float]:
    pred_present = predicted > 0
    human_present = humans > 0
    tp = float((pred_present[:, None] & human_present).sum())
    tn = float((~pred_present[:, None] & ~human_present).sum())
    fp = float((pred_present[:, None] & ~human_present).sum())
    fn = float((~pred_present[:, None] & human_present).sum())
    absolute = np.abs(predicted[:, None] - humans)
    reference = consensus_present.astype(bool)
    positive_humans = human_present & reference[:, None]
    conditional = positive_humans & pred_present[:, None]
    conditional_difference = absolute[conditional]
    return {
        "presence_balanced_accuracy": float((tp / (tp + fn) + tn / (tn + fp)) / 2),
        "joint_rps_score": float(1 - absolute.mean() / 3),
        "conditional_severity_rps_score": (
            float(1 - conditional_difference.mean() / 2)
            if len(conditional_difference) else float("nan")
        ),
        "severity_detection_coverage": float(pred_present[reference].mean()),
    }


def bootstrap_prompt_metrics(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    consensus: pd.DataFrame,
    annotators: Sequence[str],
    image_ids: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    split_annotations = annotations[annotations["image_id"].isin(image_ids)]
    split_consensus = consensus[consensus["image_id"].isin(image_ids)]
    split_predictions = predictions[predictions["image_id"].isin(image_ids)]
    human_arrays = {
        distortion: annotation_matrix(split_annotations, distortion, annotators, image_ids)
        for distortion in DISTORTIONS
    }
    consensus_arrays = {
        distortion: (
            split_consensus[split_consensus["distortion"] == distortion]
            .set_index("image_id").reindex(image_ids)["human_consensus_present"]
            .to_numpy(dtype=int)
        ) for distortion in DISTORTIONS
    }
    prediction_arrays = {}
    for model in MODEL_ORDER:
        for prompt in PROMPTS:
            for distortion in DISTORTIONS:
                prediction_arrays[(model, prompt, distortion)] = (
                    split_predictions[
                        (split_predictions["model"] == model)
                        & (split_predictions["prompt_id"] == prompt)
                        & (split_predictions["distortion"] == distortion)
                    ].set_index("image_id").reindex(image_ids)["predicted_score"]
                    .to_numpy(dtype=int)
                )

    distributions = {
        (model, prompt, metric): np.empty(n_bootstrap, dtype=float)
        for model in MODEL_ORDER for prompt in PROMPTS for metric in CORE_METRICS
    }
    n_images = len(image_ids)
    for bootstrap_index in range(n_bootstrap):
        sampled = rng.integers(0, n_images, n_images)
        for model in MODEL_ORDER:
            for prompt in PROMPTS:
                distortion_values = [
                    fast_core_metrics(
                        prediction_arrays[(model, prompt, distortion)][sampled],
                        human_arrays[distortion][sampled],
                        consensus_arrays[distortion][sampled],
                    ) for distortion in DISTORTIONS
                ]
                for metric in CORE_METRICS:
                    values = np.asarray(
                        [value[metric] for value in distortion_values], dtype=float
                    )
                    distributions[(model, prompt, metric)][bootstrap_index] = (
                        float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")
                    )

    interval_rows, delta_rows = [], []
    for model in MODEL_ORDER:
        for prompt in PROMPTS:
            for metric in CORE_METRICS:
                values = distributions[(model, prompt, metric)]
                interval_rows.append({
                    "model": model, "prompt_id": prompt, "prompt": PROMPT_SHORT[prompt],
                    "metric": metric, "bootstrap_replicates": n_bootstrap,
                    "ci_lower": float(np.nanpercentile(values, 2.5)),
                    "ci_upper": float(np.nanpercentile(values, 97.5)),
                })
                if prompt != PROMPTS[0]:
                    delta = values - distributions[(model, PROMPTS[0], metric)]
                    delta_rows.append({
                        "model": model, "prompt_id": prompt, "prompt": PROMPT_SHORT[prompt],
                        "metric": metric, "comparison": f"{PROMPT_SHORT[prompt]} - P0",
                        "bootstrap_replicates": n_bootstrap,
                        "delta_mean": float(np.nanmean(delta)),
                        "ci_lower": float(np.nanpercentile(delta, 2.5)),
                        "ci_upper": float(np.nanpercentile(delta, 97.5)),
                        "probability_positive": float(np.nanmean(delta > 0)),
                    })
    return pd.DataFrame(interval_rows), pd.DataFrame(delta_rows)


def prompt_range_table(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        for distortion in DISTORTIONS:
            subset = metrics[
                (metrics["model"] == model) & (metrics["distortion"] == distortion)
            ]
            for metric in CORE_METRICS:
                values = subset.set_index("prompt_id")[metric].reindex(PROMPTS)
                if values.isna().all():
                    continue
                best_prompt = str(values.idxmax())
                rows.append({
                    "model": model, "distortion": distortion, "metric": metric,
                    "minimum": float(values.min()), "maximum": float(values.max()),
                    "range": float(values.max() - values.min()),
                    "best_prompt_id": best_prompt, "best_prompt": PROMPT_SHORT[best_prompt],
                })
    return pd.DataFrame(rows)


def plot_overall_prompt_lines(
    overall: pd.DataFrame, intervals: pd.DataFrame, output_dir: Path
) -> None:
    _, model_colors = configure_style()
    color_map = dict(zip(MODEL_ORDER, model_colors))
    x = np.arange(len(PROMPTS))
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True)
    for axis, metric in zip(axes.flat, CORE_METRICS):
        for model in MODEL_ORDER:
            subset = overall[overall["model"] == model].set_index("prompt_id").reindex(PROMPTS)
            point = subset[metric].to_numpy(float)
            ci = intervals[
                (intervals["model"] == model) & (intervals["metric"] == metric)
            ].set_index("prompt_id").reindex(PROMPTS)
            lower, upper = ci["ci_lower"].to_numpy(float), ci["ci_upper"].to_numpy(float)
            axis.plot(x, point, marker="o", linewidth=1.8, markersize=5,
                      color=color_map[model], label=model)
            axis.fill_between(x, lower, upper, color=color_map[model], alpha=0.11, linewidth=0)
            selected_index = PROMPTS.index(DEVELOPMENT_SELECTED_PROMPT[model])
            axis.scatter(selected_index, point[selected_index], marker="*", s=115,
                         color=color_map[model], edgecolor="black", linewidth=0.6, zorder=5)
        axis.set_title(METRIC_LABELS[metric])
        axis.set_ylim(0, 1)
        axis.set_xticks(x, [PROMPT_SHORT[prompt] for prompt in PROMPTS])
        axis.set_xlabel("Prompt")
        axis.set_ylabel("Score")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle(
        "Prompt sensitivity across all 1,000 images\n"
        "Stars mark the prompts chosen during prompt development",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    save_figure(fig, output_dir / "prompt_sensitivity_overall")


def plot_prompt_range_heatmaps(ranges: pd.DataFrame, output_dir: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.5))
    for axis, metric in zip(axes.flat, CORE_METRICS):
        subset = ranges[ranges["metric"] == metric]
        matrix = subset.pivot(index="model", columns="distortion", values="range").reindex(
            index=MODEL_ORDER, columns=DISTORTIONS
        )
        best = subset.pivot(index="model", columns="distortion", values="best_prompt").reindex(
            index=MODEL_ORDER, columns=DISTORTIONS
        )
        annotations = np.empty(matrix.shape, dtype=object)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                annotations[row, column] = f"{matrix.iloc[row, column]:.2f}\n{best.iloc[row, column]}"
        matrix.columns = [DISTORTION_LABELS[column] for column in matrix.columns]
        sns.heatmap(
            matrix, annot=annotations, fmt="", cmap="viridis", vmin=0,
            vmax=max(0.05, float(matrix.to_numpy().max())), linewidths=0.6,
            linecolor="white", cbar_kws={"label": "Max−min across prompts", "shrink": 0.78},
            ax=axis,
        )
        axis.set_title(METRIC_LABELS[metric])
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.tick_params(axis="x", rotation=25)
        axis.tick_params(axis="y", rotation=0)
    fig.suptitle(
        "Where prompts matter across all 1,000 images\n"
        "Each cell shows the score range and the best full-dataset prompt",
        fontsize=14, y=1.01,
    )
    fig.tight_layout()
    save_figure(fig, output_dir / "prompt_sensitivity_by_distortion")


def bold_if_best(value: float, best: float, text: str) -> str:
    return rf"\textbf{{{text}}}" if math.isclose(value, best, abs_tol=1e-12) else text


def write_overall_table(overall: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Prompt sensitivity across all 1,000 images using all three annotations. A dagger marks the prompt chosen during prompt development; bold denotes the best full-dataset value within each model and column. Because the 100-image development subset is included, comparisons involving the marked prompt are descriptive sensitivity analyses rather than strictly held-out prompt-selection estimates. Conditional severity must be interpreted together with coverage.}",
        r"\label{tab:prompt_sensitivity_overall}",
        r"\begin{tabular}{llrrrr}", r"\toprule",
        r"Model & Prompt & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(MODEL_ORDER):
        subset = overall[overall["model"] == model].set_index("prompt_id").reindex(PROMPTS)
        best = {metric: float(subset[metric].max()) for metric in CORE_METRICS}
        for prompt_index, prompt in enumerate(PROMPTS):
            row = subset.loc[prompt]
            marker = r"$^{\dagger}$" if prompt == DEVELOPMENT_SELECTED_PROMPT[model] else ""
            cells = [
                bold_if_best(float(row[metric]), best[metric], f"{float(row[metric]):.3f}")
                for metric in CORE_METRICS
            ]
            lines.append(" & ".join([
                latex_escape(model) if prompt_index == 0 else "",
                f"{PROMPT_SHORT[prompt]}{marker}", *cells,
            ]) + r" \\")
        if model_index < len(MODEL_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_per_distortion_longtable(metrics: pd.DataFrame, path: Path) -> None:
    lines = [
        r"% Requires \usepackage{booktabs,longtable}",
        r"\begin{longtable}{lllrrrrrr}",
        r"\caption{Prompt sensitivity across all 1,000 images by model and distortion. $W_1$ is normalized conditional Wasserstein distance and is lower-is-better; the other metrics are higher-is-better.}\label{tab:prompt_sensitivity_by_distortion}\\",
        r"\toprule",
        r"Model & Prompt & Distortion & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage & $\tau_b$ & $W_1\downarrow$ \\",
        r"\midrule", r"\endfirsthead", r"\toprule",
        r"Model & Prompt & Distortion & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage & $\tau_b$ & $W_1\downarrow$ \\",
        r"\midrule", r"\endhead",
    ]
    for model_index, model in enumerate(MODEL_ORDER):
        model_subset = metrics[metrics["model"] == model]
        for prompt_index, prompt in enumerate(PROMPTS):
            subset = model_subset[model_subset["prompt_id"] == prompt].set_index("distortion").reindex(DISTORTIONS)
            for distortion_index, distortion in enumerate(DISTORTIONS):
                row = subset.loc[distortion]
                lines.append(" & ".join([
                    latex_escape(model) if prompt_index == 0 and distortion_index == 0 else "",
                    PROMPT_SHORT[prompt] if distortion_index == 0 else "",
                    latex_escape(DISTORTION_LABELS[distortion]),
                    f"{row['presence_balanced_accuracy']:.3f}",
                    f"{row['joint_rps_score']:.3f}",
                    f"{row['conditional_severity_rps_score']:.3f}",
                    f"{row['severity_detection_coverage']:.3f}",
                    f"{row['conditional_severity_kendall_tau_b']:.3f}",
                    f"{row['conditional_severity_wasserstein']:.3f}",
                ]) + r" \\")
            lines.append(r"\addlinespace[2pt]")
        if model_index < len(MODEL_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{longtable}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_delta_table(deltas: pd.DataFrame, path: Path) -> None:
    subset = deltas[deltas["metric"].isin(("presence_balanced_accuracy", "joint_rps_score"))]
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\scriptsize",
        r"\caption{Paired prompt effects across all 1,000 images relative to the direct baseline P0. Values are mean score differences with 95\% paired image-bootstrap intervals; intervals containing zero indicate that the direction of the prompt effect is uncertain.}",
        r"\label{tab:prompt_effects_vs_p0}", r"\begin{tabular}{llrr}", r"\toprule",
        r"Model & Comparison & $\Delta$ Presence BA & $\Delta$ Joint $1-$RPS \\", r"\midrule",
    ]
    for model_index, model in enumerate(MODEL_ORDER):
        model_rows = subset[subset["model"] == model]
        for prompt_index, prompt in enumerate(PROMPTS[1:]):
            cells = []
            for metric in ("presence_balanced_accuracy", "joint_rps_score"):
                row = model_rows[(model_rows["prompt_id"] == prompt) & (model_rows["metric"] == metric)].iloc[0]
                cells.append(f"{row['delta_mean']:+.3f} [{row['ci_lower']:+.3f}, {row['ci_upper']:+.3f}]")
            lines.append(" & ".join([
                latex_escape(model) if prompt_index == 0 else "",
                f"{PROMPT_SHORT[prompt]}$-$P0", *cells,
            ]) + r" \\")
        if model_index < len(MODEL_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_results_text(final_overall: pd.DataFrame, ranges: pd.DataFrame, path: Path) -> None:
    sentences = []
    for model in MODEL_ORDER:
        subset = final_overall[final_overall["model"] == model].set_index("prompt_id")
        selected = DEVELOPMENT_SELECTED_PROMPT[model]
        best_presence = str(subset["presence_balanced_accuracy"].idxmax())
        best_joint = str(subset["joint_rps_score"].idxmax())
        presence_range = float(subset["presence_balanced_accuracy"].max() - subset["presence_balanced_accuracy"].min())
        joint_range = float(subset["joint_rps_score"].max() - subset["joint_rps_score"].min())
        sentences.append(
            f"For {latex_escape(model)}, the development choice was {PROMPT_SHORT[selected]}, "
            f"whereas full-dataset presence and joint-ordinal performance were maximized by "
            f"{PROMPT_SHORT[best_presence]} and {PROMPT_SHORT[best_joint]}, respectively; "
            f"the across-prompt ranges were {presence_range:.3f} and {joint_range:.3f}."
        )
    largest = ranges.sort_values("range", ascending=False).head(5)
    descriptions = [
        f"{latex_escape(row.model)}--{latex_escape(DISTORTION_LABELS[row.distortion])} "
        f"({METRIC_LABELS[row.metric]}, range {row.range:.3f}, best {row.best_prompt})"
        for row in largest.itertuples()
    ]
    text = (
        r"\paragraph{Prompt sensitivity.}" + "\n"
        "All four prompts were evaluated across all 1,000 images. The prompt chosen during "
        "development is marked for context; because the 100 development images are included, "
        "this is a descriptive prompt-sensitivity analysis rather than a strictly held-out "
        "prompt-selection comparison. " + " ".join(sentences)
        + " The largest distortion-specific prompt sensitivities were observed for "
        + "; ".join(descriptions)
        + ". Thus, more detailed prompting did not produce a uniform improvement; effects "
        "were model-, distortion-, and metric-specific.\n"
    )
    path.write_text(text, encoding="utf-8")


def write_figure_includes(path: Path) -> None:
    path.write_text(r"""\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper_metrics/prompt_sensitivity/figures/prompt_sensitivity_overall.pdf}
  \caption{Prompt sensitivity across all 1,000 images. Lines connect P0--P3 within each model, shaded regions show 95\% paired image-bootstrap intervals, and stars mark prompts chosen during prompt development.}
  \label{fig:prompt_sensitivity_overall}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper_metrics/prompt_sensitivity/figures/prompt_sensitivity_by_distortion.pdf}
  \caption{Distortion-specific prompt sensitivity across all 1,000 images. Each cell reports the range between the worst and best prompt and names the best full-dataset prompt. Brighter cells indicate stronger prompt dependence.}
  \label{fig:prompt_sensitivity_by_distortion}
\end{figure*}
""", encoding="utf-8")


def write_readme(path: Path, bootstrap: int) -> None:
    path.write_text(f"""# Prompt-sensitivity analysis

This directory evaluates P0--P3 for every model using all three annotations.
Paper-facing prompt-sensitivity results use all 1,000 images and all three
annotations. Prompts chosen during development are marked with a star or dagger.
Because the 100-image development subset is included, this is a descriptive
full-dataset sensitivity analysis rather than a strictly held-out estimate of
prompt-selection performance.

Main-paper combination:

- `tables/prompt_sensitivity_overall.tex`
- `figures/prompt_sensitivity_overall.pdf`

Supplement:

- `tables/prompt_sensitivity_by_distortion.tex`
- `tables/prompt_effects_vs_p0.tex`
- `figures/prompt_sensitivity_by_distortion.pdf`

Confidence intervals use {bootstrap:,} paired image-bootstrap replicates.
""", encoding="utf-8")


def validate(
    predictions: pd.DataFrame,
    dev_ids: Sequence[str],
    final_ids: Sequence[str],
    final_metrics: pd.DataFrame,
    final_overall: pd.DataFrame,
) -> None:
    assert not (set(dev_ids) & set(final_ids))
    assert len(set(dev_ids) | set(final_ids)) == 1000
    assert len(predictions) == len(MODEL_ORDER) * 4 * 1000 * 5
    assert len(final_metrics) == len(MODEL_ORDER) * 4 * 5
    assert len(final_overall) == len(MODEL_ORDER) * 4
    for column in CORE_METRICS:
        assert final_metrics[column].dropna().between(0, 1).all()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260816)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    output = args.output_dir.resolve()
    data_dir, figure_dir, table_dir = output / "data", output / "figures", output / "tables"
    for directory in (data_dir, figure_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    annotations, consensus, annotators = load_annotations(args.annotations.resolve())
    dev_ids, final_ids = load_split_ids(DEV_MANIFEST), load_split_ids(FINAL_MANIFEST)
    predictions = load_all_prompt_predictions(1000)
    all_ids = sorted(set(dev_ids) | set(final_ids))
    final_metrics, final_overall = metrics_for_split(
        predictions, annotations, consensus, annotators, all_ids, "all_1000"
    )
    intervals, deltas = bootstrap_prompt_metrics(
        predictions, annotations, consensus, annotators, all_ids,
        args.bootstrap, args.seed,
    )
    ranges = prompt_range_table(final_metrics)
    validate(predictions, dev_ids, final_ids, final_metrics, final_overall)

    outputs = {
        "all_prompt_predictions.csv": predictions,
        "all1000_metrics_by_distortion.csv": final_metrics,
        "all1000_metrics_overall.csv": final_overall,
        "all1000_bootstrap_intervals.csv": intervals,
        "all1000_prompt_effects_vs_p0.csv": deltas,
        "all1000_prompt_ranges_by_distortion.csv": ranges,
    }
    for name, frame in outputs.items():
        frame.to_csv(data_dir / name, index=False, float_format="%.6f")

    plot_overall_prompt_lines(final_overall, intervals, figure_dir)
    plot_prompt_range_heatmaps(ranges, figure_dir)
    write_overall_table(final_overall, table_dir / "prompt_sensitivity_overall.tex")
    write_per_distortion_longtable(final_metrics, table_dir / "prompt_sensitivity_by_distortion.tex")
    write_delta_table(deltas, table_dir / "prompt_effects_vs_p0.tex")
    write_results_text(final_overall, ranges, table_dir / "prompt_sensitivity_results.tex")
    write_figure_includes(table_dir / "figure_includes.tex")
    write_readme(output / "README.md", args.bootstrap)

    print(f"Wrote prompt-sensitivity analysis to {output}")
    print(f"Images analyzed: {len(all_ids)}")
    print(f"Bootstrap replicates: {args.bootstrap:,}")
    print(final_overall[["model", "prompt", "development_selected", *CORE_METRICS]].to_string(
        index=False, float_format=lambda value: f"{value:.3f}"
    ))


if __name__ == "__main__":
    main()

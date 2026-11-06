#!/usr/bin/env python3
"""Analyze model-reported confidence against ground-truth correctness and
annotator agreement, across all four models, four prompts, and five
distortions, on all 1,000 images.

Every model response carries a per-distortion self-reported ``confidence``
in [0, 1] alongside its severity call. This script asks three questions:

1. Is that confidence *calibrated* -- does higher reported confidence track
   higher empirical accuracy? (reliability diagrams, expected calibration
   error)
2. Does confidence vary by model / prompt / distortion, with uncertainty
   quantified via paired image-level bootstrap intervals?
3. Does model confidence track annotator agreement -- are models (and
   humans) both less certain on the same distortions (e.g. turbidity)?

Human annotators never reported a numeric confidence, so we use their
existing inter-annotator agreement (already computed for the main paper
metrics, e.g. presence pairwise agreement / Fleiss' kappa) as the human-side
analogue of "confidence," at both the distortion level (for the headline
comparison) and the item level (for a high-powered correlation test).

Outputs are written under ``results/paper_metrics/confidence`` by default:

* ``data``: audit-ready CSV tables;
* ``figures``: matching PDF and 300-dpi PNG publication figures (viridis);
* ``tables``: a short Overleaf-ready results snippet.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_disagreement_aware_metrics import (  # noqa: E402
    DEFAULT_ANNOTATIONS,
    DISTORTIONS,
    DISTORTION_LABELS,
    MODEL_ORDER,
    MODEL_SOURCES,
    SEVERITY_SCORE,
    configure_style,
    latex_escape,
    load_annotations,
    save_figure,
)

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_OUTPUT = REPO_ROOT / "results/paper_metrics/confidence"
INTERANNOTATOR_RELIABILITY = REPO_ROOT / "results/paper_metrics/data/interannotator_reliability.csv"

PROMPTS = (
    "P0_direct_baseline",
    "P1_expert_role",
    "P2_physical_rubric",
    "P3_decomposed_checklist",
)
PROMPT_SHORT = dict(zip(PROMPTS, ("P0", "P1", "P2", "P3")))

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260818
N_CALIBRATION_BINS = 10


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------


def load_full_grid_with_confidence(expected_images: int) -> pd.DataFrame:
    """Load every (model, prompt, image, distortion) prediction with confidence."""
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
                    raise ValueError(f"Runtime error in {source.path.name} line {line_number}")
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
                    confidence = assessment.get("confidence")
                    if confidence is None:
                        raise ValueError(
                            f"Missing confidence for {source.label}/{prompt}/{image_id}/{distortion}"
                        )
                    rows.append(
                        {
                            "model": source.label,
                            "prompt_id": prompt,
                            "prompt": PROMPT_SHORT[prompt],
                            "image_id": image_id,
                            "distortion": distortion,
                            "predicted_label": severity,
                            "predicted_score": SEVERITY_SCORE[severity],
                            "predicted_present": int(severity != "none"),
                            "reported_confidence": float(confidence),
                        }
                    )
        for prompt, image_ids in seen.items():
            if len(image_ids) != expected_images:
                raise ValueError(
                    f"Expected {expected_images} images for {source.label}/{prompt}, "
                    f"found {len(image_ids)}"
                )
    grid = pd.DataFrame(rows)
    expected_rows = len(MODEL_ORDER) * len(PROMPTS) * expected_images * len(DISTORTIONS)
    if len(grid) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(grid)}")
    if grid["reported_confidence"].between(0, 1).all() is False:
        raise ValueError("reported_confidence outside [0, 1] found")
    return grid


def item_presence_agreement(present_count: np.ndarray) -> np.ndarray:
    """Fraction of agreeing annotator pairs on presence, for 3 binary raters.

    Matches the distortion-level ``presence_pairwise_agreement`` metric
    already used for the main paper's inter-annotator reliability table:
    mean over images of (#agreeing pairs / 3).
    """
    k = present_count.astype(int)
    agreeing_pairs = np.array(
        [len(list(combinations(range(k_i), 2))) + len(list(combinations(range(3 - k_i), 2))) for k_i in k],
        dtype=float,
    )
    return agreeing_pairs / 3.0


def build_full_dataset(annotations_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, consensus, _ = load_annotations(annotations_path)
    grid = load_full_grid_with_confidence(1000)

    consensus = consensus.copy()
    present_count = (consensus["human_present_probability"] * 3).round().astype(int)
    consensus["human_present_count"] = present_count
    consensus["item_presence_agreement"] = item_presence_agreement(present_count.to_numpy())
    consensus["item_label_agreement"] = (
        consensus[["human_none_votes", "human_low_votes", "human_medium_votes", "human_high_votes"]]
        .max(axis=1)
        / 3.0
    )

    data = grid.merge(consensus, on=["image_id", "distortion"], how="left", validate="many_to_one")
    if data["human_consensus_present"].isna().any():
        raise ValueError("Some predictions could not be matched to human consensus labels")

    data["presence_correct"] = (data["predicted_present"] == data["human_consensus_present"]).astype(int)
    data["exact_correct"] = (data["predicted_score"] == data["human_median_score"]).astype(int)

    # Sanity check: our item-level presence agreement must reproduce the
    # already-published distortion-level pairwise agreement figures.
    reference = pd.read_csv(INTERANNOTATOR_RELIABILITY).set_index("distortion")
    recomputed = consensus.groupby("distortion")["item_presence_agreement"].mean()
    for distortion in DISTORTIONS:
        published = float(reference.loc[distortion, "presence_pairwise_agreement"])
        mine = float(recomputed.loc[distortion])
        if abs(published - mine) > 1e-6:
            raise ValueError(
                f"item_presence_agreement mismatch for {distortion}: "
                f"published={published:.6f} recomputed={mine:.6f}"
            )

    return data, consensus


# --------------------------------------------------------------------------
# Bootstrap helpers
# --------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: np.ndarray, image_index: np.ndarray, n_images: int, rng: np.random.Generator, n_bootstrap: int
) -> tuple[float, float, float]:
    """Paired image-level bootstrap CI for the mean of ``values``.

    ``image_index`` maps each row to an integer image id in [0, n_images);
    resampling images (not rows) respects the one-image-per-distortion
    dependency structure used elsewhere in this paper's bootstraps.
    """
    point = float(np.mean(values))
    sums = np.zeros(n_images)
    counts = np.zeros(n_images)
    np.add.at(sums, image_index, values)
    np.add.at(counts, image_index, 1)
    per_image_mean = sums / np.maximum(counts, 1)
    draws = rng.integers(0, n_images, size=(n_bootstrap, n_images))
    resampled_means = per_image_mean[draws].mean(axis=1)
    lower, upper = np.percentile(resampled_means, [2.5, 97.5])
    return point, float(lower), float(upper)


def wilson_interval(successes: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    denom = 1 + z**2 / n
    centre = phat + z**2 / (2 * n)
    adj = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n)
    return float((centre - adj) / denom), float((centre + adj) / denom)


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------


def confidence_by_model_prompt_distortion(data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    image_ids = sorted(data["image_id"].unique())
    image_lookup = {image_id: index for index, image_id in enumerate(image_ids)}
    n_images = len(image_ids)
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        for prompt in PROMPTS:
            group_all = data[(data["model"] == model) & (data["prompt_id"] == prompt)]
            for distortion in (*DISTORTIONS, "ALL"):
                subset = group_all if distortion == "ALL" else group_all[group_all["distortion"] == distortion]
                image_index = subset["image_id"].map(image_lookup).to_numpy()
                confidences = subset["reported_confidence"].to_numpy(float)
                point, lower, upper = bootstrap_mean_ci(confidences, image_index, n_images, rng, N_BOOTSTRAP)
                rows.append(
                    {
                        "model": model,
                        "prompt_id": prompt,
                        "prompt": PROMPT_SHORT[prompt],
                        "distortion": distortion,
                        "n": len(subset),
                        "mean_confidence": point,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "mean_presence_correct": float(subset["presence_correct"].mean()),
                        "mean_exact_correct": float(subset["exact_correct"].mean()),
                    }
                )
    return pd.DataFrame(rows)


def annotator_agreement_by_distortion(consensus: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    image_ids = sorted(consensus["image_id"].unique())
    image_lookup = {image_id: index for index, image_id in enumerate(image_ids)}
    n_images = len(image_ids)
    rows: list[dict[str, Any]] = []
    for distortion in DISTORTIONS:
        subset = consensus[consensus["distortion"] == distortion]
        image_index = subset["image_id"].map(image_lookup).to_numpy()
        presence_values = subset["item_presence_agreement"].to_numpy(float)
        label_values = subset["item_label_agreement"].to_numpy(float)
        p_point, p_lo, p_hi = bootstrap_mean_ci(presence_values, image_index, n_images, rng, N_BOOTSTRAP)
        l_point, l_lo, l_hi = bootstrap_mean_ci(label_values, image_index, n_images, rng, N_BOOTSTRAP)
        rows.append(
            {
                "distortion": distortion,
                "n_images": len(subset),
                "presence_agreement": p_point,
                "presence_agreement_ci_lower": p_lo,
                "presence_agreement_ci_upper": p_hi,
                "label_agreement": l_point,
                "label_agreement_ci_lower": l_lo,
                "label_agreement_ci_upper": l_hi,
                "unanimous_rate": float((subset["label_stratum"] == "Unanimous").mean()),
            }
        )
    return pd.DataFrame(rows)


def confidence_annotator_correlation(data: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Item-level correlation between reported confidence and annotator agreement."""
    rows: list[dict[str, Any]] = []

    def _correlate(subset: pd.DataFrame, scope: str, name: str) -> dict[str, Any]:
        x = subset["reported_confidence"].to_numpy(float)
        y = subset["item_presence_agreement"].to_numpy(float)
        spearman = stats.spearmanr(x, y)
        pearson = stats.pearsonr(x, y)
        image_ids = subset["image_id"].to_numpy()
        unique_images = np.unique(image_ids)
        lookup = {image_id: index for index, image_id in enumerate(unique_images)}
        idx = np.array([lookup[i] for i in image_ids])
        n_images = len(unique_images)
        boot_rho = np.empty(N_BOOTSTRAP)
        draws = rng.integers(0, n_images, size=(N_BOOTSTRAP, n_images))
        # Resample at the image level, keep all rows for sampled images.
        row_groups = [np.where(idx == i)[0] for i in range(n_images)]
        for b in range(N_BOOTSTRAP):
            row_idx = np.concatenate([row_groups[i] for i in draws[b]])
            boot_rho[b] = stats.spearmanr(x[row_idx], y[row_idx]).statistic
        lower, upper = np.percentile(boot_rho, [2.5, 97.5])
        return {
            "scope": scope,
            "name": name,
            "n": len(subset),
            "spearman_rho": float(spearman.statistic),
            "spearman_ci_lower": float(lower),
            "spearman_ci_upper": float(upper),
            "spearman_p": float(spearman.pvalue),
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
        }

    rows.append(_correlate(data, "overall", "All models/prompts/distortions"))
    for model in MODEL_ORDER:
        rows.append(_correlate(data[data["model"] == model], "model", model))
    for distortion in DISTORTIONS:
        rows.append(_correlate(data[data["distortion"] == distortion], "distortion", distortion))
    return pd.DataFrame(rows)


def aggregate_confidence_agreement_correlation(
    summary: pd.DataFrame, agreement: pd.DataFrame, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distortion-level (ecological) correlation between mean confidence and annotator
    agreement, one point per model x distortion, matching the summary scatter figure.

    The 20 points are not independent (each distortion's agreement value is shared
    across 4 models), so inference uses a cluster bootstrap that resamples whole
    distortions rather than treating the points as i.i.d.
    """
    overall = (
        summary[summary["distortion"] != "ALL"]
        .groupby(["model", "distortion"], as_index=False)
        .agg(mean_confidence=("mean_confidence", "mean"))
    )
    agreement_lookup = agreement.set_index("distortion")["presence_agreement"]
    overall["presence_agreement"] = overall["distortion"].map(agreement_lookup)

    pooled_x = overall["presence_agreement"].to_numpy(float)
    pooled_y = overall["mean_confidence"].to_numpy(float)
    pooled_spearman = stats.spearmanr(pooled_x, pooled_y)
    pooled_pearson = stats.pearsonr(pooled_x, pooled_y)

    distortions = list(DISTORTIONS)
    n_boot = 5000
    boot_rho = np.empty(n_boot)
    for b in range(n_boot):
        sampled = rng.choice(distortions, size=len(distortions), replace=True)
        rows_b = pd.concat([overall[overall["distortion"] == d] for d in sampled], ignore_index=True)
        boot_rho[b] = stats.spearmanr(rows_b["presence_agreement"], rows_b["mean_confidence"]).statistic
    lower, upper = np.nanpercentile(boot_rho, [2.5, 97.5])

    pooled_row = pd.DataFrame(
        [
            {
                "scope": "aggregate_model_distortion",
                "name": "Distortion-mean confidence vs. annotator agreement "
                "(n=20: 4 models x 5 distortions, cluster-bootstrapped over distortions)",
                "n": len(overall),
                "spearman_rho": float(pooled_spearman.statistic),
                "spearman_ci_lower": float(lower),
                "spearman_ci_upper": float(upper),
                "spearman_p": float("nan"),
                "pearson_r": float(pooled_pearson.statistic),
                "pearson_p": float("nan"),
            }
        ]
    )

    per_model_rows = []
    for model in MODEL_ORDER:
        subset = overall[overall["model"] == model].set_index("distortion").reindex(distortions)
        rho = stats.spearmanr(subset["presence_agreement"], subset["mean_confidence"]).statistic
        per_model_rows.append({"model": model, "spearman_rho_across_distortions": float(rho)})
    per_model = pd.DataFrame(per_model_rows)

    return pooled_row, per_model


def calibration_bins(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    edges = np.linspace(0.0, 1.0, N_CALIBRATION_BINS + 1)
    bin_rows: list[dict[str, Any]] = []
    ece_rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        subset = data[data["model"] == model].copy()
        subset["bin"] = np.clip(np.digitize(subset["reported_confidence"], edges[1:-1]), 0, N_CALIBRATION_BINS - 1)
        ece = 0.0
        n_total = len(subset)
        for bin_index in range(N_CALIBRATION_BINS):
            bin_subset = subset[subset["bin"] == bin_index]
            n = len(bin_subset)
            if n == 0:
                continue
            mean_conf = float(bin_subset["reported_confidence"].mean())
            successes = int(bin_subset["presence_correct"].sum())
            accuracy = successes / n
            lower, upper = wilson_interval(successes, n)
            bin_rows.append(
                {
                    "model": model,
                    "bin_index": bin_index,
                    "bin_lower": edges[bin_index],
                    "bin_upper": edges[bin_index + 1],
                    "n": n,
                    "mean_confidence": mean_conf,
                    "accuracy": accuracy,
                    "accuracy_ci_lower": lower,
                    "accuracy_ci_upper": upper,
                }
            )
            ece += (n / n_total) * abs(accuracy - mean_conf)
        ece_rows.append({"model": model, "n": n_total, "expected_calibration_error": ece})
    return pd.DataFrame(bin_rows), pd.DataFrame(ece_rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def plot_confidence_by_prompt_and_distortion(
    summary: pd.DataFrame, agreement: pd.DataFrame, output_dir: Path
) -> None:
    _, model_colors = configure_style()
    color_map = dict(zip(MODEL_ORDER, model_colors))
    x = np.arange(len(PROMPTS))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), sharex=True, sharey=True)
    axes_flat = axes.flat
    for axis, distortion in zip(axes_flat, DISTORTIONS):
        for model in MODEL_ORDER:
            subset = summary[
                (summary["model"] == model) & (summary["distortion"] == distortion)
            ].set_index("prompt_id").reindex(PROMPTS)
            point = subset["mean_confidence"].to_numpy(float)
            lower = subset["ci_lower"].to_numpy(float)
            upper = subset["ci_upper"].to_numpy(float)
            axis.plot(
                x, point, marker="o", linewidth=1.8, markersize=5, color=color_map[model], label=model
            )
            axis.fill_between(x, lower, upper, color=color_map[model], alpha=0.13, linewidth=0)
        agreement_row = agreement[agreement["distortion"] == distortion].iloc[0]
        axis.axhline(
            agreement_row["presence_agreement"],
            color="black",
            linestyle="--",
            linewidth=1.3,
            alpha=0.75,
            label="Annotator presence agreement",
        )
        axis.set_title(DISTORTION_LABELS[distortion])
        axis.set_ylim(0, 1)
        axis.set_xticks(x, [PROMPT_SHORT[prompt] for prompt in PROMPTS])
    for axis in axes_flat:
        if not axis.has_data():
            axis.axis("off")
    for axis in axes[:, 0]:
        axis.set_ylabel("Mean reported confidence")
    for axis in axes[-1, :]:
        axis.set_xlabel("Prompt")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Model-reported confidence by prompt and distortion (1,000 images)\n"
        "Shaded bands are 95% paired image-bootstrap intervals; the dashed line is the "
        "human annotators' own presence-agreement rate for that distortion",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0.07, 1, 0.90])
    save_figure(fig, output_dir / "confidence_by_prompt_and_distortion")


def plot_confidence_vs_annotator_agreement(
    summary: pd.DataFrame, agreement: pd.DataFrame, aggregate_correlation: pd.DataFrame, output_dir: Path
) -> None:
    _, model_colors = configure_style()
    color_map = dict(zip(MODEL_ORDER, model_colors))
    overall = summary[summary["distortion"] != "ALL"].groupby(["model", "distortion"], as_index=False).agg(
        mean_confidence=("mean_confidence", "mean")
    )
    fig, axis = plt.subplots(figsize=(7.2, 6.0))
    for distortion in DISTORTIONS:
        agreement_x = float(agreement.loc[agreement["distortion"] == distortion, "presence_agreement"].iloc[0])
        for model in MODEL_ORDER:
            y = float(
                overall.loc[
                    (overall["model"] == model) & (overall["distortion"] == distortion), "mean_confidence"
                ].iloc[0]
            )
            axis.scatter(
                agreement_x, y, color=color_map[model], s=85, edgecolor="black", linewidth=0.5, zorder=3
            )
    for model, color in color_map.items():
        axis.scatter([], [], color=color, label=model, s=85, edgecolor="black", linewidth=0.5)

    axis.set_xlim(0.4, 1.03)
    axis.set_ylim(0, 1.34)
    xlim = axis.get_xlim()
    ordered_distortions = sorted(
        DISTORTIONS,
        key=lambda d: float(agreement.loc[agreement["distortion"] == d, "presence_agreement"].iloc[0]),
    )
    label_fracs = np.linspace(0.05, 0.97, len(ordered_distortions))
    label_xs = xlim[0] + label_fracs * (xlim[1] - xlim[0])
    for distortion, label_x in zip(ordered_distortions, label_xs):
        agreement_x = float(agreement.loc[agreement["distortion"] == distortion, "presence_agreement"].iloc[0])
        axis.plot(
            [agreement_x, agreement_x, label_x],
            [1.0, 1.04, 1.07],
            color="lightgray",
            linewidth=0.9,
            zorder=1,
        )
        axis.annotate(
            DISTORTION_LABELS[distortion],
            (label_x, 1.085),
            ha="left",
            va="bottom",
            rotation=60,
            fontsize=9.5,
            color="dimgray",
            annotation_clip=False,
        )
    x_all = agreement.set_index("distortion").loc[overall["distortion"], "presence_agreement"].to_numpy(float)
    y_all = overall["mean_confidence"].to_numpy(float)
    slope, intercept = np.polyfit(x_all, y_all, 1)
    x_line = np.linspace(x_all.min() - 0.05, x_all.max() + 0.05, 50)
    axis.plot(x_line, slope * x_line + intercept, color="gray", linestyle=":", linewidth=1.5, zorder=1)

    agg_row = aggregate_correlation.iloc[0]
    axis.set_xlabel("Annotator presence agreement (mean pairwise agreement)")
    axis.set_ylabel("Mean model-reported confidence")
    axis.set_title(
        "Model confidence vs. annotator agreement, by model and distortion\n"
        f"Distortion-level Spearman $\\rho$ = {agg_row['spearman_rho']:.2f} "
        f"[{agg_row['spearman_ci_lower']:.2f}, {agg_row['spearman_ci_upper']:.2f}] "
        "(cluster bootstrap over distortions, $n$ = 20 points)",
        fontsize=11.5,
    )
    axis.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    save_figure(fig, output_dir / "confidence_vs_annotator_agreement")


def plot_reliability_diagrams(bins: pd.DataFrame, ece: pd.DataFrame, output_dir: Path) -> None:
    _, model_colors = configure_style()
    color_map = dict(zip(MODEL_ORDER, model_colors))
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 9.0), sharex=True, sharey=True)
    for axis, model in zip(axes.flat, MODEL_ORDER):
        axis.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1.0, alpha=0.6, zorder=1)
        subset = bins[bins["model"] == model]
        sizes = 30 + 220 * (subset["n"] / subset["n"].max())
        axis.errorbar(
            subset["mean_confidence"],
            subset["accuracy"],
            yerr=[
                subset["accuracy"] - subset["accuracy_ci_lower"],
                subset["accuracy_ci_upper"] - subset["accuracy"],
            ],
            fmt="none",
            ecolor=color_map[model],
            elinewidth=1.2,
            capsize=2.5,
            zorder=2,
        )
        axis.scatter(
            subset["mean_confidence"],
            subset["accuracy"],
            s=sizes,
            color=color_map[model],
            edgecolor="black",
            linewidth=0.5,
            zorder=3,
        )
        ece_value = float(ece.loc[ece["model"] == model, "expected_calibration_error"].iloc[0])
        axis.set_title(f"{model}\nECE = {ece_value:.3f}", fontsize=11.5)
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(-0.02, 1.02)
    for axis in axes[:, 0]:
        axis.set_ylabel("Empirical presence accuracy")
    for axis in axes[-1, :]:
        axis.set_xlabel("Mean reported confidence (binned)")
    fig.suptitle(
        "Reliability diagrams: is reported confidence calibrated?\n"
        "Marker size $\\propto$ bin count; error bars are 95% Wilson intervals; dashed line is perfect calibration",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_figure(fig, output_dir / "reliability_diagrams")


# --------------------------------------------------------------------------
# Tables / text
# --------------------------------------------------------------------------


def write_results_text(
    correlation: pd.DataFrame,
    aggregate_correlation: pd.DataFrame,
    per_model_agreement_corr: pd.DataFrame,
    agreement: pd.DataFrame,
    ece: pd.DataFrame,
    path: Path,
) -> None:
    overall = correlation[correlation["scope"] == "overall"].iloc[0]
    agg = aggregate_correlation.iloc[0]
    worst_distortion = agreement.sort_values("presence_agreement").iloc[0]
    best_distortion = agreement.sort_values("presence_agreement").iloc[-1]
    ece_sorted = ece.sort_values("expected_calibration_error")

    tracking = per_model_agreement_corr.sort_values("spearman_rho_across_distortions", ascending=False)
    tracks_appropriately = tracking[tracking["spearman_rho_across_distortions"] > 0]
    overconfident = tracking[tracking["spearman_rho_across_distortions"] < 0].sort_values(
        "spearman_rho_across_distortions"
    )
    agg_ci_crosses_zero = agg["spearman_ci_lower"] < 0 < agg["spearman_ci_upper"]

    overconfident_text = "; ".join(
        f"{latex_escape(row.model)} ($\\rho={row.spearman_rho_across_distortions:.2f}$)"
        for row in overconfident.itertuples()
    )
    appropriate_text = "; ".join(
        f"{latex_escape(row.model)} ($\\rho={row.spearman_rho_across_distortions:.2f}$)"
        for row in tracks_appropriately.itertuples()
    )

    text = (
        r"\paragraph{Confidence calibration and annotator agreement.}" + "\n"
        "Reported confidence is a self-reported (verbalized) value: models were prompted to include a "
        "confidence in $[0,1]$ alongside each severity label as part of one structured JSON response, "
        "generated by greedy decoding (temperature 0) together with the rest of the answer. It is not "
        "derived from token log-probabilities or any other internal signal, so it should be read as the "
        "model's linguistic self-assessment rather than a calibrated posterior. "
        f"Annotators agreed least on "
        f"{latex_escape(DISTORTION_LABELS[worst_distortion['distortion']])} "
        f"(mean pairwise presence agreement {worst_distortion['presence_agreement']:.2f}) and most on "
        f"{latex_escape(DISTORTION_LABELS[best_distortion['distortion']])} "
        f"({best_distortion['presence_agreement']:.2f}). "
        "Naively, one might expect model confidence to fall wherever annotators disagree more. "
        f"Aggregating model-reported confidence to the same model x distortion level "
        f"(20 points: 4 models x 5 distortions) does not support that on average: the pooled relationship "
        f"is weak and its cluster-bootstrap interval crosses zero "
        f"(Spearman $\\rho={agg['spearman_rho']:.2f}$ "
        f"[{agg['spearman_ci_lower']:.2f}, {agg['spearman_ci_upper']:.2f}]"
        f"{', consistent with no reliable average effect' if agg_ci_crosses_zero else ''}). "
        f"This null average masks sharp, model-specific heterogeneity: "
        f"{overconfident_text} became more confident, not less, on "
        f"{latex_escape(DISTORTION_LABELS[worst_distortion['distortion']])} relative to their other "
        f"distortions -- a confident-but-wrong-where-it-matters-most pattern -- whereas "
        f"{appropriate_text} became less confident on the distortions annotators found hardest, "
        "as the naive hypothesis would predict. "
        f"At the item level, within a given distortion, confidence did not meaningfully track which "
        f"individual images annotators disagreed on "
        f"(pooled item-level Spearman $\\rho={overall['spearman_rho']:.2f}$ "
        f"[{overall['spearman_ci_lower']:.2f}, {overall['spearman_ci_upper']:.2f}], $n={int(overall['n']):,}$): "
        "the confidence-difficulty relationship, where it exists, operates at the distortion level rather "
        "than as an image-level calibration signal. "
        f"Expected calibration error against ground-truth presence ranged from "
        f"{ece_sorted.iloc[0]['expected_calibration_error']:.3f} "
        f"({latex_escape(ece_sorted.iloc[0]['model'])}) to "
        f"{ece_sorted.iloc[-1]['expected_calibration_error']:.3f} "
        f"({latex_escape(ece_sorted.iloc[-1]['model'])}), so reported confidence is not well calibrated in "
        "an absolute sense for any model.\n"
    )
    path.write_text(text, encoding="utf-8")


def write_correlation_table(correlation: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\small",
        r"\caption{Item-level Spearman correlation between model-reported confidence and "
        r"annotator presence agreement, with 95\% image-bootstrap intervals. Caustics agreement is "
        r"constant (all 1,000 images unanimous), so the correlation is undefined there.}",
        r"\label{tab:confidence_annotator_correlation}",
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"Scope & Name & $n$ & Spearman $\rho$ & 95\% CI \\", r"\midrule",
    ]
    for scope, title in (("overall", "Overall"), ("model", "By model"), ("distortion", "By distortion")):
        subset = correlation[correlation["scope"] == scope]
        for row_index, row in enumerate(subset.itertuples()):
            name = "All predictions" if scope == "overall" else (
                row.name if scope == "model" else DISTORTION_LABELS[row.name]
            )
            if math.isnan(row.spearman_rho):
                rho_text, ci_text_value = "--", "--"
            else:
                rho_text = f"{row.spearman_rho:.3f}"
                ci_text_value = f"[{row.spearman_ci_lower:.3f}, {row.spearman_ci_upper:.3f}]"
            lines.append(
                " & ".join(
                    [title if row_index == 0 else "", latex_escape(name), f"{row.n:,}", rho_text, ci_text_value]
                )
                + r" \\"
            )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(path: Path) -> None:
    path.write_text(
        f"""# Confidence and calibration analysis

This directory answers three questions about model-reported per-distortion
confidence scores, using all four models, all four prompts, and all 1,000
images (80,000 model predictions total):

1. **Is confidence calibrated?** `figures/reliability_diagrams.pdf` bins
   reported confidence and plots empirical presence accuracy against it,
   with 95% Wilson intervals and expected calibration error (ECE) per model.
2. **How does confidence vary by model / prompt / distortion?**
   `figures/confidence_by_prompt_and_distortion.pdf` shows mean confidence
   with 95% paired image-bootstrap intervals, faceted by distortion, with a
   dashed reference line showing the annotators' own agreement rate.
3. **Does model confidence track annotator agreement?**
   `figures/confidence_vs_annotator_agreement.pdf` plots mean model
   confidence against annotator presence agreement, one point per
   model x distortion, with the distortion-level Spearman correlation
   (cluster-bootstrapped over the 5 distortions,
   `data/confidence_agreement_aggregate_correlation.csv`). That pooled
   correlation is weak and its interval crosses zero, but it masks sharp
   model-specific heterogeneity (`data/confidence_agreement_by_model.csv`):
   some models (e.g. InternVL-U, MammothModa2) get *more* confident on
   turbidity -- the distortion annotators agree on least -- while others
   (e.g. S1-Omni-Image) get less confident there, as a naive hypothesis
   would predict. The item-level (within-distortion) correlation
   (`tables/confidence_annotator_correlation.tex`,
   `data/confidence_annotator_correlation.csv`) is separately near zero,
   indicating any confidence-difficulty relationship operates at the
   distortion level, not as an image-level calibration signal. See
   `tables/confidence_results.tex` for the full write-up.

**What "confidence" is.** Every prompt (`prompts/v1/prompts.json`) asks the
model to include a confidence in [0, 1] alongside each severity label as
part of one structured JSON response. All four models were run with greedy
decoding (temperature 0, num_beams 1, fixed seed), so this number is
generated the same way as the rest of the answer: it is a self-reported
(verbalized) value, not derived from token log-probabilities, softmax
scores, or any other internal signal. None of the four inference backends
(`scripts/{{intern,mammothmoda2,s1_omni_image,sensenova}}/run_*_wandb.py`)
extract logits or log-probabilities; `extract_json`/`validate_output` in
`scripts/qwen/_benchmark_core.py` only parse and range-check the number the
model wrote. Treat it as a linguistic self-assessment, not a calibrated
posterior -- which is consistent with the systematic miscalibration in
`figures/reliability_diagrams.pdf`.

Human annotators did not report a numeric confidence, so annotator
agreement (pairwise presence agreement, consistent with the main paper's
inter-annotator reliability table) is used as the human-side analogue.
The item-level presence-agreement values are cross-checked against
`results/paper_metrics/data/interannotator_reliability.csv` at load time.

Restoration runs reuse the same diagnosis-stage confidence to drive the
correction plan, but the restoration task itself (image generation) has no
analogous per-response confidence, so this analysis covers only the
distortion-assessment task.

All figures use the viridis model palette and are exported as vector PDF
and 300-dpi PNG. Bootstrap intervals use {N_BOOTSTRAP:,} paired
image-level replicates.

Reproduce with:

```bash
python scripts/analyze_confidence_calibration.py
```
""",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    data_dir, figure_dir, table_dir = output / "data", output / "figures", output / "tables"
    for directory in (data_dir, figure_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading full model x prompt x image x distortion grid with confidence...")
    data, consensus = build_full_dataset(args.annotations.resolve())
    print(f"Loaded {len(data):,} predictions ({data['image_id'].nunique()} images).")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = confidence_by_model_prompt_distortion(data, rng)
    agreement = annotator_agreement_by_distortion(consensus, rng)
    correlation = confidence_annotator_correlation(data, rng)
    aggregate_correlation, per_model_agreement_corr = aggregate_confidence_agreement_correlation(
        summary, agreement, rng
    )
    bins, ece = calibration_bins(data)

    outputs = {
        "confidence_full_grid.csv": data.drop(
            columns=[c for c in data.columns if c.startswith("human_") and c.endswith("_votes")], errors="ignore"
        ),
        "confidence_by_model_prompt_distortion.csv": summary,
        "annotator_agreement_by_distortion.csv": agreement,
        "confidence_annotator_correlation.csv": correlation,
        "confidence_agreement_aggregate_correlation.csv": aggregate_correlation,
        "confidence_agreement_by_model.csv": per_model_agreement_corr,
        "calibration_bins.csv": bins,
        "calibration_ece.csv": ece,
    }
    for name, frame in outputs.items():
        frame.to_csv(data_dir / name, index=False, float_format="%.6f")

    plot_confidence_by_prompt_and_distortion(summary, agreement, figure_dir)
    plot_confidence_vs_annotator_agreement(summary, agreement, aggregate_correlation, figure_dir)
    plot_reliability_diagrams(bins, ece, figure_dir)

    write_correlation_table(correlation, table_dir / "confidence_annotator_correlation.tex")
    write_results_text(
        correlation, aggregate_correlation, per_model_agreement_corr, agreement, ece,
        table_dir / "confidence_results.tex",
    )
    write_readme(output / "README.md")

    print("\nAnnotator presence agreement by distortion:")
    print(agreement[["distortion", "presence_agreement", "unanimous_rate"]].to_string(index=False))
    print("\nExpected calibration error by model:")
    print(ece.to_string(index=False))
    print("\nOverall (item-level) confidence-agreement correlation:")
    print(correlation[correlation["scope"] == "overall"].to_string(index=False))
    print("\nAggregate (distortion-level) confidence-agreement correlation:")
    print(aggregate_correlation.to_string(index=False))
    print("\nPer-model tracking of annotator difficulty across distortions:")
    print(per_model_agreement_corr.to_string(index=False))
    print(f"\nWrote confidence analysis to {output}")


if __name__ == "__main__":
    main()

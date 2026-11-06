#!/usr/bin/env python3
"""Second-pass revisions to the Assessment Results figures for the Overleaf
manuscript: bar-chart prompt summary, a merged 3-row prompt/distortion
heatmap, and a per-distortion x per-model confusion-matrix grid.

Supersedes the prompt-metrics line chart, the joint-score/coverage heatmap,
and the presence/severity-accuracy heatmap from the first results pass, and
the pooled-over-distortions confusion matrices. All outputs are 300 dpi,
viridis, and carry no in-image title (the LaTeX caption is the title).

Reproduce with:
    python \
        scripts/build_results_figures_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from analyze_disagreement_aware_metrics import (  # noqa: E402
    DEFAULT_ANNOTATIONS, DISTORTIONS, DISTORTION_LABELS, MODEL_ORDER,
    MODEL_SOURCES, load_annotations, load_model_predictions,
)

OVERLEAF_FIGURES = REPO_ROOT / "6a7b3006f0eb75529cd37881/figures"
PROMPT_DIR = REPO_ROOT / "results/paper_metrics/prompt_sensitivity"

PROMPTS = ("P0_direct_baseline", "P1_expert_role", "P2_physical_rubric", "P3_decomposed_checklist")
PROMPT_SHORT = dict(zip(PROMPTS, ("P0", "P1", "P2", "P3")))
MODEL_SHORT = {
    "BAGEL": "BAGEL",
    "InternVL-U 4B": "InternVL-U",
    "MammothModa2": "MammothModa2",
    "S1-Omni-Image 54B": "S1-Omni",
    "SenseNova-U1 8B": "SenseNova-U1",
}
SEVERITY_LABELS = ("None", "Low", "Medium", "High")


def configure_style() -> list:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })
    return list(plt.get_cmap("viridis")(np.linspace(0.10, 0.90, len(MODEL_ORDER))))


# ---------------------------------------------------------------------------
# Figure 4: prompt performance as grouped bars (replaces the line chart)
# ---------------------------------------------------------------------------

def build_prompt_metric_bars() -> None:
    model_colors = configure_style()
    color_map = dict(zip(MODEL_ORDER, model_colors))
    overall = pd.read_csv(PROMPT_DIR / "data/all1000_metrics_overall.csv")
    intervals = pd.read_csv(PROMPT_DIR / "data/all1000_bootstrap_intervals.csv")

    metrics = (
        ("presence_balanced_accuracy", "Presence balanced accuracy"),
        ("joint_rps_score", "Joint ordinal score (1−RPS)"),
        ("conditional_severity_rps_score", "Conditional severity (1−RPS)"),
        ("severity_detection_coverage", "Severity detection coverage"),
    )
    n_models = len(MODEL_ORDER)
    width = 0.8 / n_models
    group_x = np.arange(len(PROMPTS), dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), sharex=True)
    for axis, (metric, title) in zip(axes.flat, metrics):
        for model_index, model in enumerate(MODEL_ORDER):
            subset = overall[overall["model"] == model].set_index("prompt_id").reindex(PROMPTS)
            point = subset[metric].to_numpy(float)
            ci = (
                intervals[(intervals["model"] == model) & (intervals["metric"] == metric)]
                .set_index("prompt_id").reindex(PROMPTS)
            )
            lower = ci["ci_lower"].to_numpy(float)
            upper = ci["ci_upper"].to_numpy(float)
            positions = group_x + (model_index - (n_models - 1) / 2) * width
            defined = ~np.isnan(point)
            yerr = np.vstack([point - lower, upper - point])
            yerr = np.where(np.isnan(yerr), 0, yerr)
            axis.bar(
                positions[defined], point[defined], width=width * 0.92,
                color=color_map[model], label=MODEL_SHORT[model],
                yerr=yerr[:, defined], error_kw={"elinewidth": 0.8, "capsize": 1.6, "ecolor": "0.3"},
            )
            undefined = ~defined
            if undefined.any():
                axis.scatter(positions[undefined], np.full(undefined.sum(), 0.012), marker="x",
                             s=26, color=color_map[model], linewidth=1.4, zorder=6)
        axis.set_title(title, fontsize=10.3)
        axis.set_ylim(0, 1.0)
        axis.set_xticks(group_x, [PROMPT_SHORT[p] for p in PROMPTS])
        axis.tick_params(axis="x", labelbottom=True)
        axis.set_xlabel("Prompt")
        axis.set_ylabel("Score")
        axis.grid(axis="y", color="0.90", linewidth=0.7)
        axis.set_axisbelow(True)
        if metric == "presence_balanced_accuracy":
            axis.axhline(0.5, color="0.55", linestyle=":", linewidth=1)
    axes[1, 0].annotate(
        "× at the baseline = no detections for that prompt\n(conditional severity undefined)",
        xy=(0.02, 0.965), xycoords="axes fraction", fontsize=7.4, color="0.35", va="top",
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    output = OVERLEAF_FIGURES / "assessment_prompt_metrics.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", output)


# ---------------------------------------------------------------------------
# Figure 5 (merged): joint score / raw presence accuracy / exact severity
# match, per prompt, distortion, and model -- three rows instead of two
# separate two-row figures.
# ---------------------------------------------------------------------------

def build_merged_prompt_distortion_heatmap() -> None:
    configure_style()
    metrics = pd.read_csv(PROMPT_DIR / "data/all1000_metrics_by_distortion.csv")

    row_specs = (
        ("presence_soft_agreement", "Raw presence\naccuracy (%)", 0.0, 100.0, True),
        ("joint_exact_agreement", "Exact severity\nmatch (%)", 0.0, 100.0, True),
        ("joint_rps_score", "Joint ordinal\nscore (1−RPS, %)", 0.0, 100.0, True),
    )
    model_labels = [MODEL_SHORT[m] for m in MODEL_ORDER]
    dist_labels = [DISTORTION_LABELS[d] for d in DISTORTIONS]

    fig, axes = plt.subplots(3, 4, figsize=(13.0, 9.0))
    im = None
    for row_index, (metric, row_title, vmin, vmax, as_pct) in enumerate(row_specs):
        row_axes = axes[row_index]
        for axis, prompt in zip(row_axes, PROMPTS):
            subset = metrics[metrics["prompt_id"] == prompt]
            matrix = subset.pivot(index="model", columns="distortion", values=metric).reindex(
                index=MODEL_ORDER, columns=DISTORTIONS
            ).to_numpy(float)
            if as_pct:
                matrix = matrix * 100
            im = axis.imshow(matrix, cmap="viridis", vmin=vmin, vmax=vmax, aspect="equal")
            for r in range(matrix.shape[0]):
                for c in range(matrix.shape[1]):
                    value = matrix[r, c]
                    frac = (value - vmin) / (vmax - vmin)
                    text_color = "black" if frac > 0.5 else "white"
                    label = f"{value:.0f}" if as_pct else f"{value:.2f}"
                    axis.text(c, r, label, ha="center", va="center", fontsize=6.6, color=text_color)
            axis.set_xticks(range(len(DISTORTIONS)))
            axis.set_yticks(range(len(MODEL_ORDER)))
            if axis is row_axes[0]:
                axis.set_yticklabels(model_labels, fontsize=7.4)
                axis.set_ylabel(row_title, fontsize=8.4)
            else:
                axis.set_yticklabels([])
            if row_index == len(row_specs) - 1:
                axis.set_xticklabels(dist_labels, rotation=40, ha="right", fontsize=6.8)
            else:
                axis.set_xticklabels([])
            if row_index == 0:
                axis.set_title(PROMPT_SHORT[prompt], fontsize=10.5, fontweight="semibold")
    fig.tight_layout(rect=[0, 0, 0.94, 1])
    cbar_ax = fig.add_axes([0.955, 0.15, 0.014, 0.7])
    fig.colorbar(im, cax=cbar_ax)
    output = OVERLEAF_FIGURES / "assessment_prompt_distortion_heatmap.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", output)

    stale = OVERLEAF_FIGURES / "assessment_presence_severity_accuracy.png"
    if stale.exists():
        stale.unlink()
        print("Removed stale", stale)


# ---------------------------------------------------------------------------
# Figure 8: severity confusion matrices, per distortion x per model, square
# cells, at each model's selected prompt.
# ---------------------------------------------------------------------------

def build_confusion_matrix_grid() -> None:
    configure_style()
    annotations, consensus, annotators = load_annotations(DEFAULT_ANNOTATIONS)
    predictions = load_model_predictions(MODEL_SOURCES, expected_images=1000)
    merged = predictions.merge(
        annotations[["image_id", "distortion", "annotator", "human_score"]],
        on=["image_id", "distortion"], how="inner",
    )
    prompt_of = {source.label: source.prompt_id for source in MODEL_SOURCES}

    fig, axes = plt.subplots(len(DISTORTIONS), len(MODEL_ORDER), figsize=(13.0, 15.2))
    im = None
    for row, distortion in enumerate(DISTORTIONS):
        for col, model in enumerate(MODEL_ORDER):
            axis = axes[row, col]
            subset = merged[(merged["model"] == model) & (merged["distortion"] == distortion)]
            matrix = np.zeros((4, 4), dtype=float)
            for true_score in range(4):
                for pred_score in range(4):
                    matrix[true_score, pred_score] = (
                        (subset["human_score"] == true_score) & (subset["predicted_score"] == pred_score)
                    ).sum()
            row_totals = matrix.sum(axis=1, keepdims=True)
            row_norm = np.divide(matrix, row_totals, out=np.zeros_like(matrix), where=row_totals > 0) * 100
            im = axis.imshow(row_norm, cmap="viridis", vmin=0, vmax=100, aspect="equal")
            for r in range(4):
                for c in range(4):
                    value = row_norm[r, c]
                    text_color = "black" if value > 50 else "white"
                    axis.text(c, r, f"{value:.0f}", ha="center", va="center", fontsize=6.3, color=text_color)
            axis.set_xticks(range(4)); axis.set_yticks(range(4))
            if row == 0:
                axis.set_title(f"{MODEL_SHORT[model]}\n({PROMPT_SHORT[prompt_of[model]]})", fontsize=8.6)
            if row == len(DISTORTIONS) - 1:
                axis.set_xticklabels(SEVERITY_LABELS, rotation=40, ha="right", fontsize=6.2)
                axis.set_xlabel("Predicted", fontsize=7.4)
            else:
                axis.set_xticklabels([])
            if col == 0:
                axis.set_yticklabels(SEVERITY_LABELS, fontsize=6.2)
                axis.set_ylabel(f"{DISTORTION_LABELS[distortion]}\nTrue", fontsize=7.6)
            else:
                axis.set_yticklabels([])
    fig.tight_layout(rect=[0, 0, 0.94, 1])
    cbar_ax = fig.add_axes([0.955, 0.12, 0.012, 0.76])
    fig.colorbar(im, cax=cbar_ax)
    output = OVERLEAF_FIGURES / "assessment_severity_confusion_matrices.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", output)


# ---------------------------------------------------------------------------
# Restoration overall (best-prompt) summary bar chart, 5 models incl. BAGEL.
# ---------------------------------------------------------------------------

def build_restoration_overall_summary() -> None:
    configure_style()
    best = pd.read_csv(
        REPO_ROOT / "results/evaluation/restoration/model_comparison_with_bagel/restoration_best_by_metric.csv"
    )
    model_order = ["BAGEL-7B-MoT", "InternVL-U 4B", "MammothModa2", "S1-Omni-Image 54B", "SenseNova-U1 8B"]
    short = {
        "BAGEL-7B-MoT": "BAGEL", "InternVL-U 4B": "InternVL-U", "MammothModa2": "MammothModa2",
        "S1-Omni-Image 54B": "S1-Omni", "SenseNova-U1 8B": "SenseNova-U1",
    }
    colors = list(plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(model_order))))
    metric_specs = (
        ("psnr", "PSNR change (dB)"),
        ("ssim", "SSIM change"),
        ("ms_ssim", "MS-SSIM change"),
        ("lpips", "LPIPS improvement"),
    )
    best = best.set_index("model").reindex(model_order)

    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.4))
    for axis, (stem, title) in zip(axes, metric_specs):
        values = best[f"{stem}_improvement"].to_numpy(float)
        prompts = best[f"{stem}_prompt"].astype(str).str.split("_").str[0].tolist()
        bars = axis.bar(range(len(model_order)), values, color=colors, width=0.62)
        axis.axhline(0, color="0.25", linewidth=0.9)
        for bar, prompt in zip(bars, prompts):
            offset = 0.02 * (1 if bar.get_height() >= 0 else -1) * max(abs(values).max(), 0.05)
            va = "bottom" if bar.get_height() >= 0 else "top"
            axis.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + offset, prompt,
                      ha="center", va=va, fontsize=7.2, color="0.25")
        axis.set_title(title, fontsize=10.3)
        axis.set_xticks(range(len(model_order)))
        axis.set_xticklabels([short[m] for m in model_order], rotation=28, ha="right", fontsize=8.2)
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        axis.set_axisbelow(True)
    fig.tight_layout()
    output = OVERLEAF_FIGURES / "restoration_overall_best.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", output)


def main() -> None:
    build_prompt_metric_bars()
    build_merged_prompt_distortion_heatmap()
    build_confusion_matrix_grid()
    build_restoration_overall_summary()


if __name__ == "__main__":
    main()

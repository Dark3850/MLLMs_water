#!/usr/bin/env python3
"""Build five-model restoration comparison tables and figures including BAGEL."""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "results/evaluation/restoration/model_comparison_with_bagel"
FIGURES = OUTPUT / "figures"
OVERLEAF_FIGURES = ROOT / "6a7b3006f0eb75529cd37881/figures"

MODEL_RUNS = (
    ("InternVL-U 4B", "internvlu_4b_restoration_benchmark100x4_wandb_v1"),
    ("MammothModa2", "mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1"),
    ("S1-Omni-Image 54B", "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1"),
    ("SenseNova-U1 8B", "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1"),
    ("BAGEL-7B-MoT", "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2"),
)

PROMPTS = (
    ("R0_priority_direct", "R0 Direct"),
    ("R1_expert_optics", "R1 Expert"),
    ("R2_reasoning_guided", "R2 Reasoning"),
    ("R3_conservative_constraints", "R3 Conservative"),
)

METRICS = (
    ("psnr_mean", "PSNR", "PSNR change (dB)", 1.0),
    ("ssim_mean", "SSIM", "SSIM change", 1.0),
    ("ms_ssim_mean", "MS-SSIM", "MS-SSIM change", 1.0),
    ("lpips_mean", "LPIPS", "LPIPS improvement", -1.0),
)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_metrics() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for model, run in MODEL_RUNS:
        path = (
            ROOT
            / "results/evaluation/restoration"
            / run
            / "restoration_metrics_aggregate.csv"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(path)
        frame.insert(0, "comparison_model", model)
        frame.insert(1, "comparison_run", run)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_delta_table(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    prompt_labels = dict(PROMPTS)
    for model, run in MODEL_RUNS:
        group = data.loc[data["comparison_model"] == model]
        baseline = group.loc[group["variant_type"] == "source"].iloc[0]
        restored = group.loc[group["variant_type"] == "restored"]
        for _, record in restored.iterrows():
            row: dict[str, object] = {
                "model": model,
                "run": run,
                "prompt_id": record["prompt_id"],
                "prompt_label": prompt_labels[str(record["prompt_id"])],
                "n": int(record["n"]),
            }
            for metric, label, _, direction in METRICS:
                value = float(record[metric])
                baseline_value = float(baseline[metric])
                row[label.lower().replace("-", "_")] = value
                row[f"{label.lower().replace('-', '_')}_baseline"] = baseline_value
                row[f"{label.lower().replace('-', '_')}_improvement"] = direction * (
                    value - baseline_value
                )
            rows.append(row)
    return pd.DataFrame(rows)


def build_best_table(delta: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, _ in MODEL_RUNS:
        group = delta.loc[delta["model"] == model]
        row: dict[str, object] = {"model": model}
        for _, label, _, _ in METRICS:
            stem = label.lower().replace("-", "_")
            best = group.loc[group[f"{stem}_improvement"].idxmax()]
            row[f"{stem}_prompt"] = best["prompt_id"]
            row[f"{stem}_value"] = best[stem]
            row[f"{stem}_improvement"] = best[f"{stem}_improvement"]
        rows.append(row)
    return pd.DataFrame(rows)


def write_latex(best: pd.DataFrame, path: Path) -> None:
    def cell(row: pd.Series, stem: str) -> str:
        prompt = str(row[f"{stem}_prompt"]).split("_")[0]
        value = float(row[f"{stem}_value"])
        delta = float(row[f"{stem}_improvement"])
        precision = 3
        return f"{prompt}: {value:.{precision}f} [{delta:+.{precision}f}]"

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Best restoration prompt per model and metric. Brackets report improvement over the distorted-input baseline; positive is better for every column.}",
        r"\label{tab:restoration_metrics_with_bagel}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model & PSNR (dB) & SSIM & MS-SSIM & LPIPS \\",
        r"\midrule",
    ]
    for _, row in best.iterrows():
        model = str(row["model"]).replace("_", r"\_")
        lines.append(
            f"{model} & {cell(row, 'psnr')} & {cell(row, 'ssim')} & "
            f"{cell(row, 'ms_ssim')} & {cell(row, 'lpips')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_changes(delta: pd.DataFrame, path: Path) -> None:
    configure_style()
    colors = list(plt.get_cmap("viridis")(np.linspace(0.10, 0.90, len(PROMPTS))))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.0), constrained_layout=True)
    x = np.arange(len(MODEL_RUNS), dtype=float)
    width = 0.18
    for axis, (_, label, title, _) in zip(axes.flat, METRICS):
        stem = label.lower().replace("-", "_")
        for prompt_index, ((prompt_id, prompt_label), color) in enumerate(
            zip(PROMPTS, colors)
        ):
            subset = delta.loc[delta["prompt_id"] == prompt_id].set_index("model")
            heights = [float(subset.loc[model, f"{stem}_improvement"]) for model, _ in MODEL_RUNS]
            axis.bar(
                x + (prompt_index - 1.5) * width,
                heights,
                width=width,
                color=color,
                label=prompt_label,
                edgecolor="white",
                linewidth=0.5,
            )
        axis.axhline(0, color="0.25", linewidth=0.8)
        axis.set_title(title)
        axis.set_xticks(x)
        axis.set_xticklabels(
            ("InternVL-U", "MammothModa2", "S1-Omni", "SenseNova-U1", "BAGEL"),
            rotation=18,
            ha="right",
        )
        axis.grid(axis="y", color="0.88", linewidth=0.7)
        axis.set_axisbelow(True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def square_image(path: Path, side: int = 500) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    width, height = image.size
    crop = min(width, height)
    left = (width - crop) // 2
    top = (height - crop) // 2
    return image.crop((left, top, left + crop, top + crop)).resize(
        (side, side), Image.Resampling.LANCZOS
    )


def build_matched_panel(path: Path, image_id: str = "0720_k") -> None:
    configure_style()
    input_path = ROOT / "data/restoration_benchmark100/images" / f"{image_id}.png"
    gt_path = ROOT / "data/restoration_benchmark100/gt" / f"{image_id}.png"
    columns = ("Input", "Ground truth", *(label for _, label in PROMPTS))
    fig, axes = plt.subplots(
        len(MODEL_RUNS), len(columns), figsize=(13.2, 10.2), constrained_layout=True
    )
    for row_index, (model, run) in enumerate(MODEL_RUNS):
        restoration_dir = ROOT / "results/restoration" / run / image_id
        paths = [input_path, gt_path]
        paths.extend(
            restoration_dir / f"{image_id}_{prompt_id}.png" for prompt_id, _ in PROMPTS
        )
        for column_index, (axis, image_path) in enumerate(zip(axes[row_index], paths)):
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            axis.imshow(square_image(image_path))
            axis.set_xticks([])
            axis.set_yticks([])
            if row_index == 0:
                axis.set_title(columns[column_index], fontsize=11, fontweight="semibold")
            if column_index == 0:
                axis.set_ylabel(model, fontsize=10, fontweight="semibold")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    OVERLEAF_FIGURES.mkdir(parents=True, exist_ok=True)
    aggregate = load_metrics()
    delta = build_delta_table(aggregate)
    best = build_best_table(delta)
    aggregate.to_csv(OUTPUT / "restoration_metrics_aggregate_all_models.csv", index=False)
    delta.to_csv(OUTPUT / "restoration_prompt_deltas.csv", index=False)
    best.to_csv(OUTPUT / "restoration_best_by_metric.csv", index=False)
    write_latex(best, OUTPUT / "restoration_best_by_metric.tex")
    change_plot = FIGURES / "restoration_changes_from_input_with_bagel.png"
    panel = FIGURES / "0720_k_five_model_restoration_with_gt.png"
    plot_changes(delta, change_plot)
    build_matched_panel(panel)
    shutil.copy2(change_plot, OVERLEAF_FIGURES / "restoration_changes_from_input.png")
    shutil.copy2(panel, OVERLEAF_FIGURES / panel.name)
    print(f"Wrote five-model restoration tables and figures to {OUTPUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the seven-model restoration table, Figure 8, and common-image gallery.

Run from any directory with the project's pix2pix-turbo Python environment.
Uses completed repeat 1 metrics; audits all three new-baseline repeats first.
No model inference or metric-dependent qualitative sample selection is performed.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
FIGURES = PAPER / "figures"
GENERATED = PAPER / "generated/restoration_extension"
MODELS = (
    ("BAGEL", "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2", "deng2025bagel"),
    ("InternVL-U", "internvlu_4b_restoration_benchmark100x4_wandb_v1", "tian2026internvlu"),
    ("MammothModa2", "mammothmoda2_dev_restoration_benchmark100x4_v2_repeat1", "shen2025mammothmoda2"),
    ("S1-Omni-Image", "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1", "li2026s1omniimage"),
    ("SenseNova-U1", "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1", "sensenova2026u1"),
    ("InstructIR", "instructir_restoration_benchmark100x4_v1_repeat1", "conde2024instructir"),
    ("PromptFix", "promptfix_restoration_benchmark100x4_v1_repeat1", "yu2024promptfix"),
)
PROMPTS = ("R0_priority_direct", "R1_expert_optics", "R2_reasoning_guided", "R3_conservative_constraints")
METRICS = ("psnr", "ssim", "ms_ssim", "lpips")
DIRECTIONS = (1, 1, 1, -1)
GALLERY_PROMPT = PROMPTS[0]
# Approximately evenly spaced cohort positions, fixed without consulting results.
GALLERY_POSITIONS = (0, 5, 10, 15, 20)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_baselines() -> dict:
    audits = {}
    for model in ("instructir", "promptfix"):
        protocols, hashes = [], []
        for repeat in (1, 2, 3):
            run = f"{model}_restoration_benchmark100x4_v1_repeat{repeat}"
            records_path = ROOT / f"results/json/{run}.jsonl"
            records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
            metadata = json.loads((ROOT / f"results/metadata/{run}.json").read_text())
            completion = json.loads((ROOT / f"results/metadata/{run}.complete.json").read_text())
            assert len(records) == 400 and not any(r.get("error") for r in records), run
            assert completion["results_sha256"] == sha256(records_path), run
            protocol = dict(metadata["protocol"])
            protocol.pop("repeat_index")
            protocols.append(protocol)
            keyed = {}
            for record in records:
                key = (record["image_id"], record["prompt_id"])
                assert key not in keyed, (run, key)
                output = ROOT / record["output_path"]
                digest = sha256(output)
                assert digest == record["output_sha256"], output
                keyed[key] = digest
            assert len({key[0] for key in keyed}) == 100
            hashes.append(keyed)
        assert protocols[0] == protocols[1] == protocols[2], model
        assert hashes[0] == hashes[1] == hashes[2], model
        audits[model] = {"repeats": 3, "outputs_per_repeat": 400, "all_hashes_verified": True,
                         "all_repeats_identical": True, "frozen_protocol": protocols[0]}
    return audits


def load_results() -> tuple[pd.DataFrame, dict, list]:
    rows, per_image, provenance = [], {}, []
    for name, run, _ in MODELS:
        folder = ROOT / "results/evaluation/restoration" / run
        aggregate_path = folder / "restoration_metrics_aggregate.csv"
        frame_path = folder / "restoration_metrics_per_image.csv"
        aggregate = pd.read_csv(aggregate_path)
        frame = pd.read_csv(frame_path)
        restored = frame.loc[frame.variant_type == "restored"].copy()
        assert len(restored) == 400 and not restored.duplicated(["image_id", "prompt_id"]).any(), name
        assert set(restored.prompt_id) == set(PROMPTS), name
        assert not restored[list(METRICS)].isna().any().any(), name
        per_image[name] = restored.set_index(["image_id", "prompt_id"])
        baseline = aggregate.loc[aggregate.variant_type == "source"].iloc[0]
        for prompt in PROMPTS:
            group = restored.loc[restored.prompt_id == prompt]
            assert len(group) == 100, (name, prompt)
            record = aggregate.loc[(aggregate.variant_type == "restored") & (aggregate.prompt_id == prompt)].iloc[0]
            row = {"model": name, "run": run, "prompt_id": prompt, "n": 100}
            for metric, direction in zip(METRICS, DIRECTIONS):
                value = float(record[f"{metric}_mean"])
                assert np.isclose(value, group[metric].mean(), rtol=0, atol=1e-10)
                delta = direction * (value - float(baseline[f"{metric}_mean"]))
                assert np.isclose(delta, group[f"{metric}_improvement"].mean(), rtol=0, atol=1e-9)
                row[metric] = value
                row[f"{metric}_baseline"] = float(baseline[f"{metric}_mean"])
                row[f"{metric}_improvement"] = delta
            rows.append(row)
        provenance.append({"model": name, "aggregate": str(aggregate_path.relative_to(ROOT)),
                           "aggregate_sha256": sha256(aggregate_path),
                           "per_image_sha256": sha256(frame_path)})
    return pd.DataFrame(rows), per_image, provenance


def table(delta: pd.DataFrame) -> None:
    best_rows = []
    for name, _, _ in MODELS:
        group = delta.loc[delta.model == name]
        row = {"model": name}
        for metric in METRICS:
            best = group.loc[group[f"{metric}_improvement"].idxmax()]
            for suffix, value in (("prompt", best.prompt_id), ("value", best[metric]), ("improvement", best[f"{metric}_improvement"])):
                row[f"{metric}_{suffix}"] = value
        best_rows.append(row)
    best = pd.DataFrame(best_rows).set_index("model")
    best.to_csv(GENERATED / "best_by_metric.csv")
    winners = {metric: (best[f"{metric}_value"] * direction).idxmax() for metric, direction in zip(METRICS, DIRECTIONS)}
    lines = ["% Generated by tools/build_restoration_extension.py; do not edit by hand.",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r"\textbf{Model} & \textbf{Best PSNR (dB) $\uparrow$} & \textbf{Best SSIM $\uparrow$} & \textbf{Best MS-SSIM $\uparrow$} & \textbf{Best LPIPS $\downarrow$} \\",
             r"\midrule"]
    for index, (name, _, citation) in enumerate(MODELS):
        if index == 5:
            lines.append(r"\midrule")
        cells = []
        for metric in METRICS:
            row = best.loc[name]
            prompt = row[f"{metric}_prompt"].split("_")[0]
            change = f"{row[f'{metric}_improvement']:+.3f}".replace("-", "--")
            cell = f"{prompt}: {row[f'{metric}_value']:.3f} [{change}]"
            cells.append(r"\textbf{" + cell + "}" if winners[metric] == name else cell)
        lines.append(name + r" \cite{" + citation + "}& " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (GENERATED / "table_rows.tex").write_text("\n".join(lines) + "\n")
    print(best.to_string())


def plot_changes(delta: pd.DataFrame) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.3))
    colors = plt.get_cmap("viridis")(np.linspace(.10, .90, 4))
    labels = ["BAGEL", "InternVL-U", "MammothModa2", "S1-Omni", "SenseNova-U1", "InstructIR", "PromptFix"]
    titles = ("PSNR change (dB)", "SSIM change", "MS-SSIM change", "LPIPS improvement")
    x = np.arange(7)
    for axis, metric, title in zip(axes.flat, METRICS, titles):
        for p, (prompt, color) in enumerate(zip(PROMPTS, colors)):
            values = delta.loc[delta.prompt_id == prompt].set_index("model")
            axis.bar(x + (p - 1.5) * .18, [values.loc[name, f"{metric}_improvement"] for name, _, _ in MODELS],
                     width=.18, color=color, edgecolor="white", linewidth=.4, label=f"R{p}")
        axis.axhline(0, color=".2", linewidth=.8)
        axis.axvline(4.5, color=".5", linestyle=":", linewidth=1)
        axis.set_title(title, fontsize=14)
        axis.set_xticks(x, labels, rotation=25, ha="right", fontsize=11)
        axis.grid(axis="y", color=".88", linewidth=.7)
        axis.set_axisbelow(True)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=.065, right=.995, top=.95, bottom=.16, hspace=.62, wspace=.22)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"restoration_changes_from_input.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def gallery(per_image: dict) -> dict:
    cohort = json.loads((ROOT / "experiments/restoration_benchmark100_inference_only.json").read_text())["images"]
    ordered = sorted(cohort, key=lambda item: item["selection_rank"])
    common = set(ordered_item["image_id"] for ordered_item in ordered)
    for frame in per_image.values():
        common &= set(frame.xs(GALLERY_PROMPT, level="prompt_id").index)
    assert len(common) == 21, f"Expected the verified 21-image intersection, found {len(common)}"
    ordered = [item for item in ordered if item["image_id"] in common]
    chosen = [ordered[position] for position in GALLERY_POSITIONS]
    fig, axes = plt.subplots(5, 9, figsize=(14.4, 8.1))
    titles = ["Input", "Ground\ntruth", "BAGEL", "InternVL-U", "Mammoth\nModa2", "S1-Omni\nImage", "SenseNova\nU1", "InstructIR", "PromptFix"]
    entries = []
    for row, item in enumerate(chosen):
        image_id = item["image_id"]
        paths = [ROOT / item["image_path"], ROOT / f"data/restoration_benchmark100/gt/{image_id}.png"]
        paths.extend(ROOT / per_image[name].loc[(image_id, GALLERY_PROMPT), "image_path"] for name, _, _ in MODELS)
        for column, path in enumerate(paths):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                # Display-only resizing preserves the whole scene and aspect ratio.
                rgb.thumbnail((440, 440), Image.Resampling.LANCZOS)
                axes[row, column].imshow(rgb)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
            for spine in axes[row, column].spines.values():
                spine.set_visible(False)
            if row == 0:
                axes[row, column].set_title(titles[column], fontsize=13, pad=9)
        axes[row, 0].set_ylabel(image_id, fontsize=12, labelpad=7)
        entries.append({"image_id": image_id, "selection_rank": item["selection_rank"], "source": item["source"],
                        "paths": [str(path.relative_to(ROOT)) for path in paths],
                        "sha256": [sha256(path) for path in paths]})
    fig.subplots_adjust(left=.052, right=.998, top=.905, bottom=.008, wspace=.025, hspace=.035)
    for extension in ("png", "pdf"):
        fig.savefig(FIGURES / f"restoration_seven_models_five_images.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"prompt": GALLERY_PROMPT, "repeat": 1, "common_images": len(common),
            "selection": "Positions 1, 6, 11, 16, 21 of the common 21 images sorted by frozen cohort rank; no quality-based selection.", "rows": entries}


def main() -> None:
    GENERATED.mkdir(parents=True, exist_ok=True)
    audits = audit_baselines()
    delta, per_image, provenance = load_results()
    delta.to_csv(GENERATED / "all_prompts.csv", index=False)
    table(delta)
    plot_changes(delta)
    selection = gallery(per_image)
    (GENERATED / "provenance.json").write_text(json.dumps({"baseline_audits": audits, "metric_sources": provenance,
        "gallery": selection, "script_sha256": sha256(Path(__file__))}, indent=2) + "\n")
    print("Gallery images:", [row["image_id"] for row in selection["rows"]])


if __name__ == "__main__":
    main()

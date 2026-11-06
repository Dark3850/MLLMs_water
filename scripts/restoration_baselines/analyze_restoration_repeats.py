#!/usr/bin/env python3
"""Audit and summarize three frozen restoration repeats for one baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROMPTS = (
    "R0_priority_direct",
    "R1_expert_optics",
    "R2_reasoning_guided",
    "R3_conservative_constraints",
)
PROMPT_SHORT = dict(
    zip(PROMPTS, ("R0 Direct", "R1 Expert", "R2 Plan", "R3 Conservative"))
)
METRICS = ("psnr", "ssim", "ms_ssim", "lpips")
METRIC_LABELS = {
    "psnr": "PSNR (dB)",
    "ssim": "SSIM",
    "ms_ssim": "MS-SSIM",
    "lpips": "LPIPS",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalized_protocol(metadata: dict[str, Any]) -> str:
    protocol = dict(metadata["protocol"])
    protocol.pop("repeat_index", None)
    return json.dumps(protocol, sort_keys=True, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["promptfix", "instructir"])
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or ROOT / "results/repeat_variance_analysis_baselines" / args.model
    )
    output = output if output.is_absolute() else ROOT / output
    output.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, Any]] = []
    metric_rows: list[pd.DataFrame] = []
    protocols: list[str] = []
    audit_rows: list[dict[str, Any]] = []
    for repeat in (1, 2, 3):
        run = f"{args.model}_restoration_benchmark100x4_v1_repeat{repeat}"
        records_path = ROOT / "results/json" / f"{run}.jsonl"
        metadata_path = ROOT / "results/metadata" / f"{run}.json"
        completion_path = ROOT / "results/metadata" / f"{run}.complete.json"
        metrics_path = (
            ROOT
            / "results/evaluation/restoration"
            / run
            / "restoration_metrics_per_image.csv"
        )
        for path in (records_path, metadata_path, completion_path, metrics_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        protocols.append(normalized_protocol(metadata))
        records = read_jsonl(records_path)
        keys = {
            (str(record["image_id"]), str(record["prompt_id"])) for record in records
        }
        errors = [record for record in records if record.get("error")]
        hash_mismatches = 0
        for record in records:
            if record.get("error"):
                continue
            path = ROOT / str(record["output_path"])
            if not path.is_file() or sha256(path) != record.get("output_sha256"):
                hash_mismatches += 1
            record["repeat"] = repeat
            all_records.append(record)
        image_ids = {image_id for image_id, _ in keys}
        expected_keys = {
            (image_id, prompt_id) for image_id in image_ids for prompt_id in PROMPTS
        }
        frame = pd.read_csv(metrics_path)
        restored = frame[frame["variant_type"] == "restored"].copy()
        restored["repeat"] = repeat
        metric_rows.append(restored)
        audit_rows.append(
            {
                "model": args.label,
                "repeat": repeat,
                "records": len(records),
                "unique_keys": len(keys),
                "expected_outputs": metadata["expected_outputs"],
                "errors": len(errors),
                "hash_mismatches": hash_mismatches,
                "metric_rows": len(restored),
                "completion_matches": int(
                    completion["results_sha256"] == sha256(records_path)
                ),
                "complete": int(
                    len(records) == 400
                    and len(keys) == 400
                    and keys == expected_keys
                    and not errors
                    and not hash_mismatches
                    and len(restored) == 400
                    and completion["completed_outputs"] == 400
                ),
            }
        )
    if len(set(protocols)) != 1:
        raise RuntimeError(
            "Frozen protocol differs across repeats after removing repeat_index"
        )
    audit = pd.DataFrame(audit_rows)
    if not audit["complete"].eq(1).all():
        raise RuntimeError(f"Incomplete repeat audit:\n{audit}")

    records_frame = pd.DataFrame(all_records)
    identity_rows: list[dict[str, Any]] = []
    for (prompt_id, image_id), group in records_frame.groupby(
        ["prompt_id", "image_id"]
    ):
        if set(group["repeat"]) != {1, 2, 3}:
            raise RuntimeError(f"Incomplete repeat group: {prompt_id}/{image_id}")
        hashes = group.set_index("repeat")["output_sha256"]
        identity_rows.append(
            {
                "model": args.label,
                "prompt_id": prompt_id,
                "image_id": image_id,
                "all_three_identical": int(hashes.nunique() == 1),
                "repeat1_equals_repeat2": int(hashes[1] == hashes[2]),
                "repeat1_equals_repeat3": int(hashes[1] == hashes[3]),
                "repeat2_equals_repeat3": int(hashes[2] == hashes[3]),
            }
        )
    identity = pd.DataFrame(identity_rows)
    identity_summary = identity.groupby("prompt_id", as_index=False).agg(
        n_images=("image_id", "nunique"),
        exact_image_rate=("all_three_identical", "mean"),
    )

    metrics = pd.concat(metric_rows, ignore_index=True)
    per_repeat_rows: list[dict[str, Any]] = []
    for (repeat, prompt_id), group in metrics.groupby(["repeat", "prompt_id"]):
        for metric in METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            improvements = pd.to_numeric(
                group[f"{metric}_improvement"], errors="coerce"
            ).dropna()
            per_repeat_rows.append(
                {
                    "model": args.label,
                    "repeat": repeat,
                    "prompt_id": prompt_id,
                    "prompt": PROMPT_SHORT[prompt_id],
                    "metric": metric,
                    "n_images": group["image_id"].nunique(),
                    "value": values.mean(),
                    "improvement": improvements.mean(),
                }
            )
    per_repeat = pd.DataFrame(per_repeat_rows)
    summary = per_repeat.groupby(
        ["model", "prompt_id", "prompt", "metric"], as_index=False
    ).agg(
        value_mean=("value", "mean"),
        value_std=("value", lambda values: values.std(ddof=1)),
        improvement_mean=("improvement", "mean"),
        improvement_std=("improvement", lambda values: values.std(ddof=1)),
        n_repeats=("repeat", "nunique"),
    )

    audit.to_csv(output / "artifact_audit.csv", index=False)
    identity.to_csv(output / "output_identity_per_image.csv", index=False)
    identity_summary.to_csv(output / "output_identity_summary.csv", index=False)
    per_repeat.to_csv(output / "quality_per_repeat.csv", index=False)
    summary.to_csv(output / "quality_mean_sd_across_repeats.csv", index=False)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), squeeze=False)
    for axis, metric in zip(axes.flat, METRICS):
        subset = (
            summary[summary["metric"] == metric].set_index("prompt_id").reindex(PROMPTS)
        )
        x = np.arange(len(PROMPTS))
        axis.errorbar(
            x,
            subset["value_mean"],
            yerr=subset["value_std"].fillna(0),
            marker="o",
            capsize=4,
            linewidth=1.8,
        )
        axis.set_xticks(
            x, [PROMPT_SHORT[prompt] for prompt in PROMPTS], rotation=20, ha="right"
        )
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"{args.label}: frozen three-repeat restoration quality (mean ± SD)"
    )
    figure.tight_layout()
    figure.savefig(output / "quality_across_repeats.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / "quality_across_repeats.pdf", bbox_inches="tight")
    plt.close(figure)

    metadata = {
        "schema_version": 1,
        "model": args.label,
        "repeats": [1, 2, 3],
        "base_seed": 42,
        "frozen_protocol_equal_across_repeats": True,
        "metrics": list(METRICS),
        "notes": [
            "Repeat-level cohort means are summarized with between-repeat sample SD.",
            "All output files were re-hashed and matched to their JSONL records.",
            "Ground truth was used only by the separate metric jobs after restoration completed.",
        ],
    }
    (output / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Repeat analysis complete: {output}")


if __name__ == "__main__":
    main()

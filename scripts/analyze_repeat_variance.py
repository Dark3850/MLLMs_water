#!/usr/bin/env python3
"""Analyze three frozen repeats without modifying existing paper artifacts.

The analysis writes only beneath ``results/repeat_variance_analysis_20260826``.
It recomputes assessment metrics with the paper's disagreement-aware formulas,
summarizes run-to-run mean/sample-SD/median, checks free-text and vocabulary
stability, verifies restoration files by SHA-256, and aggregates restoration
quality per model/prompt/repeat. Existing per-image restoration metrics are
reused only after exact output-image identity has been established; this is
necessary for the two InternVL repeat jobs, whose launch file generated images
but did not invoke the quality evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_disagreement_aware_metrics import (  # noqa: E402
    DEFAULT_ANNOTATIONS,
    DISTORTIONS,
    DISTORTION_LABELS,
    MODEL_ORDER,
    SEVERITIES,
    SEVERITY_SCORE,
    configure_style,
    load_annotations,
)
from analyze_reasoning_text import (  # noqa: E402
    HEDGE_WORDS,
    PROMPT_SHORT,
    PROMPTS,
    attach_ground_truth,
    tokenize,
    word_divergence,
)
from paper_prompt_sensitivity import (  # noqa: E402
    CORE_METRICS,
    DEVELOPMENT_SELECTED_PROMPT,
    METRIC_LABELS,
    metrics_for_split,
)


DEFAULT_OUTPUT = REPO_ROOT / "results/repeat_variance_analysis_20260826"
RESTORATION_PROMPTS = (
    "R0_priority_direct",
    "R1_expert_optics",
    "R2_reasoning_guided",
    "R3_conservative_constraints",
)
RESTORATION_PROMPT_SHORT = dict(zip(RESTORATION_PROMPTS, ("R0", "R1", "R2", "R3")))
RESTORATION_METRICS = ("psnr", "ssim", "ms_ssim", "lpips")
RESTORATION_METRIC_LABELS = {
    "psnr": "PSNR change (dB)",
    "ssim": "SSIM change",
    "ms_ssim": "MS-SSIM change",
    "lpips": "LPIPS improvement",
}
MODEL_SHORT = {
    "BAGEL": "BAGEL",
    "InternVL-U 4B": "InternVL-U",
    "MammothModa2": "MammothModa2",
    "S1-Omni-Image 54B": "S1-Omni",
    "SenseNova-U1 8B": "SenseNova-U1",
}


@dataclass(frozen=True)
class RepeatConfig:
    model: str
    assessment: dict[int, tuple[str, ...]]
    restoration: dict[int, str]


CONFIGS = (
    RepeatConfig(
        "BAGEL",
        {
            1: ("bagel_7b_mot_full1000_v1",),
            2: ("bagel_7b_mot_dev100_wandb_repeat2", "bagel_7b_mot_final900_wandb_repeat2"),
            3: ("bagel_7b_mot_dev100_wandb_repeat3", "bagel_7b_mot_final900_wandb_repeat3"),
        },
        {
            1: "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2",
            2: "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2_repeat2",
            3: "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2_repeat3",
        },
    ),
    RepeatConfig(
        "InternVL-U 4B",
        {
            1: ("internvlu_4b_full1000_v1",),
            2: ("internvlu_4b_dev100_wandb_repeat2", "internvlu_4b_final900_wandb_repeat2"),
            3: ("internvlu_4b_dev100_wandb_repeat3", "internvlu_4b_final900_wandb_repeat3"),
        },
        {
            1: "internvlu_4b_restoration_benchmark100x4_wandb_v1",
            2: "internvlu_4b_restoration_benchmark100x4_wandb_offline_v1_repeat2",
            3: "internvlu_4b_restoration_benchmark100x4_wandb_offline_v1_repeat3",
        },
    ),
    RepeatConfig(
        "MammothModa2",
        {
            1: ("mammothmoda2_dev_full1000_merged_v1",),
            2: ("mammothmoda2_dev_dev100_wandb_repeat2", "mammothmoda2_dev_remaining900_wandb_repeat2"),
            3: ("mammothmoda2_dev_dev100_wandb_repeat3", "mammothmoda2_dev_remaining900_wandb_repeat3"),
        },
        {
            1: "mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1",
            2: "mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1_repeat2",
            3: "mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1_repeat3",
        },
    ),
    RepeatConfig(
        "S1-Omni-Image 54B",
        {
            1: ("s1_omni_image_54b_full1000_v1",),
            2: ("s1_omni_image_54b_dev100_wandb_repeat2", "s1_omni_image_54b_final900_chat_only_wandb_repeat2"),
            3: ("s1_omni_image_54b_dev100_wandb_repeat3", "s1_omni_image_54b_final900_chat_only_wandb_repeat3"),
        },
        {
            1: "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1",
            2: "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1_repeat2",
            3: "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1_repeat3",
        },
    ),
    RepeatConfig(
        "SenseNova-U1 8B",
        {
            1: ("sensenova_u1_8b_mot_sft_full1000_v1",),
            2: ("sensenova_u1_8b_mot_sft_dev100_wandb_repeat2", "sensenova_u1_8b_mot_sft_final900_wandb_repeat2"),
            3: ("sensenova_u1_8b_mot_sft_dev100_wandb_repeat3", "sensenova_u1_8b_mot_sft_final900_wandb_repeat3"),
        },
        {
            1: "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1",
            2: "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1_repeat2",
            3: "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1_repeat3",
        },
    ),
)


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from error
                record["_record_file"] = str(path.relative_to(REPO_ROOT))
                records.append(record)
    return records


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_figure(fig: Any, base: Path) -> None:
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summarize_long(
    frame: pd.DataFrame,
    group_columns: list[str],
    value_columns: Iterable[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(group_columns, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        prefix = dict(zip(group_columns, keys))
        for column in value_columns:
            values = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy(float)
            rows.append(
                {
                    **prefix,
                    "metric": column,
                    "n_repeats": len(values),
                    "mean": float(np.mean(values)) if len(values) else float("nan"),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                    "median": float(np.median(values)) if len(values) else float("nan"),
                    "minimum": float(np.min(values)) if len(values) else float("nan"),
                    "maximum": float(np.max(values)) if len(values) else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def assessment_paths(config: RepeatConfig, repeat: int) -> tuple[Path, ...]:
    return tuple(REPO_ROOT / "results/json" / f"{run}.jsonl" for run in config.assessment[repeat])


def load_assessment() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows: list[dict[str, Any]] = []
    record_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    invariant_fields = (
        "model",
        "requested_model",
        "model_revision",
        "temperature",
        "top_p",
        "num_beams",
        "max_new_tokens",
        "seed",
        "dtype",
        "load_4bit",
        "load_8bit",
        "use_flash_attention",
        "device_map",
        "conversation_mode",
    )
    signatures: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    for config in CONFIGS:
        for repeat in (1, 2, 3):
            records = read_jsonl(assessment_paths(config, repeat))
            seen: set[tuple[str, str]] = set()
            error_count = 0
            invalid_count = 0
            for record in records:
                image_id = str(record.get("image_id", "")).strip()
                prompt_id = str(record.get("prompt_id", "")).strip()
                key = (image_id, prompt_id)
                if key in seen:
                    raise ValueError(f"Duplicate assessment key {config.model}/r{repeat}/{key}")
                seen.add(key)
                if record.get("error") is not None:
                    error_count += 1
                parsed = record.get("parsed_response") or {}
                distortions = parsed.get("distortions") or {}
                if set(distortions) != set(DISTORTIONS):
                    invalid_count += 1
                signature = {field: record.get(field) for field in invariant_fields}
                for path_field in ("model", "requested_model"):
                    path_value = signature.get(path_field)
                    if path_value:
                        candidate = Path(str(path_value))
                        signature[path_field] = str(
                            candidate.resolve() if candidate.is_absolute()
                            else (REPO_ROOT / candidate).resolve()
                        )
                signatures[(config.model, repeat, image_id, prompt_id)] = signature
                record_rows.append(
                    {
                        "model": config.model,
                        "repeat": repeat,
                        "image_id": image_id,
                        "prompt_id": prompt_id,
                        "parsed_response": stable_json(parsed),
                        "raw_response": str(record.get("raw_response") or ""),
                        "dominant_distortion": str(parsed.get("dominant_distortion") or ""),
                        "overall_restoration_need": str(parsed.get("overall_restoration_need") or ""),
                        "total_tokens": record.get("total_tokens"),
                        "response_latency_seconds": record.get("response_latency_seconds"),
                        "total_elapsed_seconds": record.get("total_elapsed_seconds"),
                        "peak_gpu_memory_gib": record.get("peak_gpu_memory_gib"),
                    }
                )
                for distortion in DISTORTIONS:
                    result = distortions.get(distortion) or {}
                    severity = str(result.get("severity", "")).strip().lower()
                    if severity not in SEVERITY_SCORE:
                        invalid_count += 1
                        continue
                    prediction_rows.append(
                        {
                            "model": config.model,
                            "repeat": repeat,
                            "prompt_id": prompt_id,
                            "prompt": PROMPT_SHORT.get(prompt_id, prompt_id),
                            "image_id": image_id,
                            "distortion": distortion,
                            "predicted_label": severity,
                            "predicted_score": SEVERITY_SCORE[severity],
                            "predicted_present": int(severity != "none"),
                            "reported_confidence": float(result.get("confidence", np.nan)),
                            "evidence": str(result.get("evidence") or "").strip(),
                        }
                    )
            audit_rows.append(
                {
                    "task": "assessment",
                    "model": config.model,
                    "repeat": repeat,
                    "records": len(records),
                    "unique_images": len({key[0] for key in seen}),
                    "unique_prompts": len({key[1] for key in seen}),
                    "error_records": error_count,
                    "invalid_records": invalid_count,
                    "complete": int(
                        len(records) == 4000
                        and len(seen) == 4000
                        and len({key[0] for key in seen}) == 1000
                        and len({key[1] for key in seen}) == 4
                        and not error_count
                        and not invalid_count
                    ),
                }
            )
        baseline = {
            (image_id, prompt_id): signature
            for (model, repeat, image_id, prompt_id), signature in signatures.items()
            if model == config.model and repeat == 1
        }
        for repeat in (2, 3):
            current = {
                (image_id, prompt_id): signature
                for (model, run_repeat, image_id, prompt_id), signature in signatures.items()
                if model == config.model and run_repeat == repeat
            }
            if set(current) != set(baseline):
                raise ValueError(f"Assessment key mismatch for {config.model} repeat {repeat}")
            for field in invariant_fields:
                mismatches = sum(current[key].get(field) != baseline[key].get(field) for key in baseline)
                audit_rows.append(
                    {
                        "task": "assessment_config",
                        "model": config.model,
                        "repeat": repeat,
                        "field": field,
                        "mismatches": mismatches,
                        "complete": int(mismatches == 0),
                    }
                )
    predictions = pd.DataFrame(prediction_rows)
    records = pd.DataFrame(record_rows)
    audit = pd.DataFrame(audit_rows)
    expected = len(CONFIGS) * 3 * 4 * 1000 * len(DISTORTIONS)
    if len(predictions) != expected:
        raise ValueError(f"Expected {expected} assessment prediction rows, found {len(predictions)}")
    return predictions, records, audit


def assessment_stability(predictions: pd.DataFrame, records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    per_record_rows: list[dict[str, Any]] = []
    for (model, prompt_id, image_id), group in records.groupby(["model", "prompt_id", "image_id"]):
        group = group.sort_values("repeat")
        if group["repeat"].tolist() != [1, 2, 3]:
            raise ValueError(f"Incomplete assessment repeats for {model}/{prompt_id}/{image_id}")
        per_record_rows.append(
            {
                "model": model,
                "prompt_id": prompt_id,
                "prompt": PROMPT_SHORT[prompt_id],
                "image_id": image_id,
                "parsed_response_all_equal": int(group["parsed_response"].nunique() == 1),
                "raw_response_all_equal": int(group["raw_response"].nunique() == 1),
                "dominant_distortion_all_equal": int(group["dominant_distortion"].nunique() == 1),
                "restoration_need_all_equal": int(group["overall_restoration_need"].nunique() == 1),
            }
        )
    per_record = pd.DataFrame(per_record_rows)
    distortion_rows: list[dict[str, Any]] = []
    for (model, prompt_id, image_id, distortion), group in predictions.groupby(
        ["model", "prompt_id", "image_id", "distortion"]
    ):
        distortion_rows.append(
            {
                "model": model,
                "prompt_id": prompt_id,
                "prompt": PROMPT_SHORT[prompt_id],
                "image_id": image_id,
                "distortion": distortion,
                "severity_all_equal": int(group["predicted_label"].nunique() == 1),
                "confidence_all_equal": int(group["reported_confidence"].nunique(dropna=False) == 1),
                "evidence_all_equal": int(group["evidence"].nunique(dropna=False) == 1),
            }
        )
    distortion_frame = pd.DataFrame(distortion_rows)
    record_summary = (
        per_record.groupby(["model", "prompt_id", "prompt"], as_index=False)
        .agg(
            n_images=("image_id", "size"),
            parsed_response_exact_rate=("parsed_response_all_equal", "mean"),
            raw_response_exact_rate=("raw_response_all_equal", "mean"),
            dominant_distortion_exact_rate=("dominant_distortion_all_equal", "mean"),
            restoration_need_exact_rate=("restoration_need_all_equal", "mean"),
        )
    )
    distortion_summary = (
        distortion_frame.groupby(["model", "prompt_id", "prompt", "distortion"], as_index=False)
        .agg(
            n_images=("image_id", "size"),
            severity_exact_rate=("severity_all_equal", "mean"),
            confidence_exact_rate=("confidence_all_equal", "mean"),
            evidence_exact_rate=("evidence_all_equal", "mean"),
        )
    )
    return record_summary, distortion_summary


def assessment_metrics(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    consensus: pd.DataFrame,
    annotators: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    image_ids = sorted(annotations["image_id"].unique().tolist())
    by_distortion_frames: list[pd.DataFrame] = []
    overall_frames: list[pd.DataFrame] = []
    for repeat in (1, 2, 3):
        repeat_predictions = predictions[predictions["repeat"] == repeat].copy()
        by_distortion, overall = metrics_for_split(
            repeat_predictions, annotations, consensus, annotators, image_ids, "all_1000"
        )
        by_distortion.insert(0, "repeat", repeat)
        overall.insert(0, "repeat", repeat)
        by_distortion_frames.append(by_distortion)
        overall_frames.append(overall)
    by_distortion_all = pd.concat(by_distortion_frames, ignore_index=True)
    overall_all = pd.concat(overall_frames, ignore_index=True)
    metric_columns = [
        column
        for column in overall_all.columns
        if column not in {"repeat", "split", "model", "prompt_id", "prompt", "development_selected", "distortion"}
        and pd.api.types.is_numeric_dtype(overall_all[column])
    ]
    overall_summary = summarize_long(
        overall_all,
        ["model", "prompt_id", "prompt", "development_selected"],
        metric_columns,
    )
    distortion_summary = summarize_long(
        by_distortion_all,
        ["model", "prompt_id", "prompt", "distortion"],
        metric_columns,
    )
    selected = overall_all[
        overall_all.apply(lambda row: row["prompt_id"] == DEVELOPMENT_SELECTED_PROMPT[row["model"]], axis=1)
    ].copy()
    selected_summary = summarize_long(selected, ["model", "prompt_id", "prompt"], CORE_METRICS)
    return by_distortion_all, overall_all, distortion_summary, overall_summary, selected_summary


def prompt_ranges(overall: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for (repeat, model), group in overall.groupby(["repeat", "model"]):
        for metric in ("presence_balanced_accuracy", "joint_rps_score"):
            values = group.set_index("prompt_id")[metric].reindex(PROMPTS)
            best = str(values.idxmax())
            rows.append(
                {
                    "repeat": repeat,
                    "model": model,
                    "metric": metric,
                    "range": float(values.max() - values.min()),
                    "best_prompt_id": best,
                    "best_prompt": PROMPT_SHORT[best],
                }
            )
    per_repeat = pd.DataFrame(rows)
    summary_rows = []
    for (model, metric), group in per_repeat.groupby(["model", "metric"], sort=False):
        values = group["range"].to_numpy(float)
        prompt_counts = "; ".join(
            f"{key}:{count}" for key, count in group["best_prompt"].value_counts().items()
        )
        summary_rows.append({
            "model": model, "metric": metric, "n_repeats": len(values),
            "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
            "median": float(np.median(values)), "minimum": float(np.min(values)),
            "maximum": float(np.max(values)), "best_prompt_counts": prompt_counts,
        })
    return per_repeat, pd.DataFrame(summary_rows)


def assessment_distributions(
    predictions: pd.DataFrame, consensus: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected = predictions[
        predictions.apply(lambda row: row["prompt_id"] == DEVELOPMENT_SELECTED_PROMPT[row["model"]], axis=1)
    ].copy()
    distribution = (
        selected.groupby(["repeat", "model", "distortion", "predicted_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    distribution["rate"] = distribution["count"] / 1000
    distribution_summary = summarize_long(
        distribution, ["model", "distortion", "predicted_label"], ["rate"]
    )
    selected = selected.merge(
        consensus[["image_id", "distortion", "human_median_score"]],
        on=["image_id", "distortion"],
        how="left",
        validate="many_to_one",
    )
    selected["human_label"] = selected["human_median_score"].map(dict(enumerate(SEVERITIES)))
    confusion = (
        selected.groupby(
            ["repeat", "model", "distortion", "human_label", "predicted_label"], as_index=False
        )
        .size()
        .rename(columns={"size": "count"})
    )
    confusion["row_total"] = confusion.groupby(
        ["repeat", "model", "distortion", "human_label"]
    )["count"].transform("sum")
    confusion["rate"] = confusion["count"] / confusion["row_total"]
    confusion_summary = summarize_long(
        confusion, ["model", "distortion", "human_label", "predicted_label"], ["rate"]
    )
    return distribution, distribution_summary, confusion, confusion_summary


def cramers_v(table: pd.DataFrame) -> tuple[float, float, int]:
    if table.empty or min(table.shape) < 2:
        return float("nan"), float("nan"), 0
    chi2, p_value, dof, _ = stats.chi2_contingency(table)
    n = float(table.to_numpy().sum())
    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
    return float(math.sqrt(chi2 / denominator)) if denominator else float("nan"), float(p_value), int(dof)


def confidence_ece(group: pd.DataFrame, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    indices = np.clip(np.digitize(group["reported_confidence"], edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for index in range(bins):
        subset = group[indices == index]
        if subset.empty:
            continue
        ece += len(subset) / len(group) * abs(
            float(subset["presence_correct"].mean()) - float(subset["reported_confidence"].mean())
        )
    return float(ece)


def vocabulary_analysis(
    predictions: pd.DataFrame, consensus: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    merged_frames: list[pd.DataFrame] = []
    for repeat in (1, 2, 3):
        grid = predictions[predictions["repeat"] == repeat].copy()
        merged = attach_ground_truth(grid, consensus)
        merged["presence_correct"] = (
            (merged["predicted_score"] > 0) == (merged["human_median_score"] > 0)
        ).astype(int)
        merged["repeat"] = repeat
        merged_frames.append(merged)
    merged_all = pd.concat(merged_frames, ignore_index=True)
    salient = merged_all[merged_all["salient"]].copy()

    divergence_frames: list[pd.DataFrame] = []
    top_rows: list[dict[str, Any]] = []
    for repeat in (1, 2, 3):
        subset = salient[salient["repeat"] == repeat]
        divergence = word_divergence(
            subset.loc[subset["correct"], "evidence"],
            subset.loc[~subset["correct"], "evidence"],
        )
        divergence.insert(0, "repeat", repeat)
        divergence_frames.append(divergence)
        correct_words = divergence.nsmallest(10, "diff_per_1000_incorrect_minus_correct")["word"].tolist()
        incorrect_words = divergence.nlargest(10, "diff_per_1000_incorrect_minus_correct")["word"].tolist()
        for leaning, words in (("correct", correct_words), ("incorrect", incorrect_words)):
            for rank, word in enumerate(words, start=1):
                top_rows.append({"repeat": repeat, "leaning": leaning, "rank": rank, "word": word})
    divergence_all = pd.concat(divergence_frames, ignore_index=True)
    top_words = pd.DataFrame(top_rows)
    locked_correct = tuple(
        top_words[(top_words["repeat"] == 1) & (top_words["leaning"] == "correct")]
        .sort_values("rank")["word"]
    )
    locked_incorrect = tuple(
        top_words[(top_words["repeat"] == 1) & (top_words["leaning"] == "incorrect")]
        .sort_values("rank")["word"]
    )

    vocab_rows: list[dict[str, Any]] = []
    hedge_rows: list[dict[str, Any]] = []
    word_count_rows: list[dict[str, Any]] = []
    association_rows: list[dict[str, Any]] = []
    confidence_rows: list[dict[str, Any]] = []
    for repeat in (1, 2, 3):
        repeat_salient = salient[salient["repeat"] == repeat]
        repeat_all = merged_all[merged_all["repeat"] == repeat]
        for prompt_id in PROMPTS:
            subset = repeat_salient[repeat_salient["prompt_id"] == prompt_id]
            tokens = [token for text in subset["evidence"] for token in tokenize(text)]
            counts = Counter(tokens)
            denominator = len(tokens)
            vocab_rows.append(
                {
                    "repeat": repeat,
                    "prompt_id": prompt_id,
                    "prompt": PROMPT_SHORT[prompt_id],
                    "n_evidence": len(subset),
                    "n_tokens": denominator,
                    "descriptive_rate_per_1000": 1000 * sum(counts[word] for word in locked_correct) / denominator,
                    "textbook_rate_per_1000": 1000 * sum(counts[word] for word in locked_incorrect) / denominator,
                    "locked_descriptive_words": " ".join(locked_correct),
                    "locked_textbook_words": " ".join(locked_incorrect),
                }
            )
        for model in MODEL_ORDER:
            model_salient = repeat_salient[repeat_salient["model"] == model]
            model_all = repeat_all[repeat_all["model"] == model]
            for correct in (False, True):
                group = model_salient[model_salient["correct"] == correct]
                hedge_rows.append(
                    {
                        "repeat": repeat,
                        "model": model,
                        "correct": int(correct),
                        "n": len(group),
                        "hedge_rate": float(group["has_hedge"].mean()) if len(group) else float("nan"),
                    }
                )
            word_counts = model_all["evidence_word_count"].to_numpy(float)
            word_count_rows.append(
                {
                    "repeat": repeat,
                    "model": model,
                    "n": len(word_counts),
                    "mean_words": float(np.mean(word_counts)),
                    "median_words": float(np.median(word_counts)),
                    "q1_words": float(np.percentile(word_counts, 25)),
                    "q3_words": float(np.percentile(word_counts, 75)),
                }
            )
            confidence_rows.append(
                {
                    "repeat": repeat,
                    "model": model,
                    "mean_confidence": float(model_all["reported_confidence"].mean()),
                    "presence_ece": confidence_ece(model_all),
                }
            )
        severity_table = pd.crosstab(repeat_salient["has_hedge"], repeat_salient["predicted_label"])
        correctness_table = pd.crosstab(repeat_salient["has_hedge"], repeat_salient["correct"])
        for comparison, table in (("hedge_x_severity", severity_table), ("hedge_x_correctness", correctness_table)):
            value, p_value, dof = cramers_v(table)
            association_rows.append(
                {"repeat": repeat, "comparison": comparison, "cramers_v": value, "p_value": p_value, "dof": dof}
            )

    overlap_rows: list[dict[str, Any]] = []
    for leaning in ("correct", "incorrect"):
        baseline = top_words[(top_words["repeat"] == 1) & (top_words["leaning"] == leaning)]
        baseline_words = baseline.sort_values("rank")["word"].tolist()
        for repeat in (2, 3):
            current = top_words[(top_words["repeat"] == repeat) & (top_words["leaning"] == leaning)]
            current_words = current.sort_values("rank")["word"].tolist()
            union = set(baseline_words) | set(current_words)
            intersection = set(baseline_words) & set(current_words)
            overlap_rows.append(
                {
                    "comparison": f"repeat1_vs_repeat{repeat}",
                    "leaning": leaning,
                    "intersection_count": len(intersection),
                    "jaccard": len(intersection) / len(union),
                    "identical_order": int(baseline_words == current_words),
                    "repeat1_words": " ".join(baseline_words),
                    "other_words": " ".join(current_words),
                }
            )
    vocab = pd.DataFrame(vocab_rows)
    hedge = pd.DataFrame(hedge_rows)
    word_counts = pd.DataFrame(word_count_rows)
    associations = pd.DataFrame(association_rows)
    confidence = pd.DataFrame(confidence_rows)
    return {
        "assessment_text_rows": merged_all,
        "word_divergence_per_repeat": divergence_all,
        "top_words_per_repeat": top_words,
        "top_word_overlap": pd.DataFrame(overlap_rows),
        "vocabulary_rate_per_repeat": vocab,
        "vocabulary_rate_summary": summarize_long(vocab, ["prompt_id", "prompt"], ["descriptive_rate_per_1000", "textbook_rate_per_1000"]),
        "hedge_rate_per_repeat": hedge,
        "hedge_rate_summary": summarize_long(hedge, ["model", "correct"], ["hedge_rate"]),
        "evidence_word_count_per_repeat": word_counts,
        "evidence_word_count_summary": summarize_long(word_counts, ["model"], ["mean_words", "median_words", "q1_words", "q3_words"]),
        "hedge_association_per_repeat": associations,
        "hedge_association_summary": summarize_long(associations, ["comparison"], ["cramers_v"]),
        "confidence_per_repeat": confidence,
        "confidence_summary": summarize_long(confidence, ["model"], ["mean_confidence", "presence_ece"]),
    }


def restoration_record_path(run: str) -> Path:
    return REPO_ROOT / "results/json" / f"{run}.jsonl"


def load_restoration() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for config in CONFIGS:
        for repeat, run in config.restoration.items():
            records = read_jsonl((restoration_record_path(run),))
            seen: set[tuple[str, str]] = set()
            errors = 0
            missing_outputs = 0
            for record in records:
                image_id = str(record.get("image_id", "")).strip()
                prompt_id = str(record.get("prompt_id", "")).strip()
                key = (image_id, prompt_id)
                if key in seen:
                    raise ValueError(f"Duplicate restoration key {config.model}/r{repeat}/{key}")
                seen.add(key)
                errors += int(record.get("error") is not None)
                output_path = REPO_ROOT / str(record.get("output_path", ""))
                missing_outputs += int(not output_path.is_file())
                rows.append(
                    {
                        "model": config.model,
                        "repeat": repeat,
                        "run": run,
                        "image_id": image_id,
                        "prompt_id": prompt_id,
                        "prompt": RESTORATION_PROMPT_SHORT.get(prompt_id, prompt_id),
                        "output_path": str(output_path),
                        "recorded_sha256": str(record.get("output_sha256") or ""),
                        "rendered_prompt": str(record.get("rendered_prompt") or ""),
                        "diagnosis": stable_json(record.get("diagnosis")),
                        "correction_plan": stable_json(record.get("correction_plan")),
                        "reasoning_text": str(record.get("reasoning_text") or ""),
                        "generation_mode": str(record.get("generation_mode") or ""),
                        "seed": record.get("seed"),
                        "num_inference_steps": record.get("num_inference_steps"),
                        "all_cfg_scale": record.get("all_cfg_scale"),
                        "part_cfg_scale": record.get("part_cfg_scale"),
                        "response_latency_seconds": record.get("response_latency_seconds"),
                        "total_elapsed_seconds": record.get("total_elapsed_seconds"),
                        "peak_gpu_memory_gib": record.get("peak_gpu_memory_gib"),
                        "rendered_prompt_words": len(tokenize(str(record.get("rendered_prompt") or ""))),
                        "reasoning_words": len(tokenize(str(record.get("reasoning_text") or ""))),
                    }
                )
            audit_rows.append(
                {
                    "task": "restoration",
                    "model": config.model,
                    "repeat": repeat,
                    "records": len(records),
                    "unique_images": len({key[0] for key in seen}),
                    "unique_prompts": len({key[1] for key in seen}),
                    "error_records": errors,
                    "missing_outputs": missing_outputs,
                    "complete": int(
                        len(records) == 400
                        and len(seen) == 400
                        and len({key[0] for key in seen}) == 100
                        and len({key[1] for key in seen}) == 4
                        and not errors
                        and not missing_outputs
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    print(f"Hashing {len(frame):,} restoration files for an on-disk identity audit...", flush=True)
    unique_paths = frame["output_path"].unique().tolist()
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual_hashes = dict(zip(unique_paths, pool.map(lambda value: sha256_file(Path(value)), unique_paths)))
    frame["actual_sha256"] = frame["output_path"].map(actual_hashes)
    frame["recorded_hash_matches_file"] = frame["recorded_sha256"] == frame["actual_sha256"]
    if not frame["recorded_hash_matches_file"].all():
        raise ValueError("At least one restoration output does not match its recorded SHA-256")
    return frame, pd.DataFrame(audit_rows)


def restoration_stability(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    changed_rows: list[dict[str, Any]] = []
    for (model, prompt_id, image_id), group in frame.groupby(["model", "prompt_id", "image_id"]):
        group = group.sort_values("repeat")
        if group["repeat"].tolist() != [1, 2, 3]:
            raise ValueError(f"Incomplete restoration repeats for {model}/{prompt_id}/{image_id}")
        hashes = group["actual_sha256"].tolist()
        all_equal = len(set(hashes)) == 1
        row = {
            "model": model,
            "prompt_id": prompt_id,
            "prompt": RESTORATION_PROMPT_SHORT[prompt_id],
            "image_id": image_id,
            "output_sha256_all_equal": int(all_equal),
            "rendered_prompt_all_equal": int(group["rendered_prompt"].nunique() == 1),
            "diagnosis_all_equal": int(group["diagnosis"].nunique() == 1),
            "correction_plan_all_equal": int(group["correction_plan"].nunique() == 1),
            "reasoning_text_all_equal": int(group["reasoning_text"].nunique() == 1),
            "generation_mode_all_equal": int(group["generation_mode"].nunique() == 1),
        }
        rows.append(row)
        if not all_equal:
            paths = [Path(value) for value in group["output_path"]]
            images = [np.asarray(Image.open(path).convert("RGB"), dtype=np.int16) for path in paths]
            for left, right in ((0, 1), (0, 2), (1, 2)):
                if images[left].shape != images[right].shape:
                    changed_rows.append(
                        {
                            "model": model,
                            "prompt_id": prompt_id,
                            "image_id": image_id,
                            "comparison": f"repeat{left + 1}_vs_repeat{right + 1}",
                            "same_shape": 0,
                            "pixel_mae": float("nan"),
                            "pixel_rmse": float("nan"),
                            "maximum_absolute_difference": float("nan"),
                        }
                    )
                    continue
                difference = np.abs(images[left] - images[right]).astype(float)
                changed_rows.append(
                    {
                        "model": model,
                        "prompt_id": prompt_id,
                        "image_id": image_id,
                        "comparison": f"repeat{left + 1}_vs_repeat{right + 1}",
                        "same_shape": 1,
                        "pixel_mae": float(difference.mean()),
                        "pixel_rmse": float(np.sqrt(np.mean(difference**2))),
                        "maximum_absolute_difference": float(difference.max()),
                    }
                )
    per_image = pd.DataFrame(rows)
    summary = (
        per_image.groupby(["model", "prompt_id", "prompt"], as_index=False)
        .agg(
            n_images=("image_id", "size"),
            exact_image_rate=("output_sha256_all_equal", "mean"),
            exact_image_count=("output_sha256_all_equal", "sum"),
            exact_prompt_rate=("rendered_prompt_all_equal", "mean"),
            exact_diagnosis_rate=("diagnosis_all_equal", "mean"),
            exact_plan_rate=("correction_plan_all_equal", "mean"),
            exact_reasoning_rate=("reasoning_text_all_equal", "mean"),
            exact_generation_mode_rate=("generation_mode_all_equal", "mean"),
        )
    )
    return summary, pd.DataFrame(changed_rows)


def restoration_quality(
    restoration: pd.DataFrame, stability: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for config in CONFIGS:
        baseline_run = config.restoration[1]
        baseline_path = (
            REPO_ROOT
            / "results/evaluation/restoration"
            / baseline_run
            / "restoration_metrics_per_image.csv"
        )
        if not baseline_path.is_file():
            raise FileNotFoundError(baseline_path)
        for repeat, run in config.restoration.items():
            metric_path = (
                REPO_ROOT
                / "results/evaluation/restoration"
                / run
                / "restoration_metrics_per_image.csv"
            )
            if metric_path.is_file():
                source_path = metric_path
                metric_source = "repeat_specific_evaluation"
            else:
                exact = stability[stability["model"] == config.model]["exact_image_rate"]
                if len(exact) != 4 or not np.allclose(exact, 1.0):
                    raise FileNotFoundError(
                        f"Missing {metric_path} and outputs are not all hash-identical"
                    )
                source_path = baseline_path
                metric_source = "baseline_metrics_reused_after_exact_sha256_identity"
            metrics = pd.read_csv(source_path)
            source = metrics[metrics["variant_type"] == "source"]
            restored = metrics[metrics["variant_type"] == "restored"]
            if len(source) != 100 or len(restored) != 400:
                raise ValueError(f"Unexpected restoration metric rows in {source_path}")
            for prompt_id in RESTORATION_PROMPTS:
                prompt_rows = restored[restored["prompt_id"] == prompt_id]
                if len(prompt_rows) != 100:
                    raise ValueError(f"Expected 100 metric rows for {run}/{prompt_id}")
                for metric in RESTORATION_METRICS:
                    improvement_column = f"{metric}_improvement"
                    rows.append(
                        {
                            "model": config.model,
                            "repeat": repeat,
                            "run": run,
                            "prompt_id": prompt_id,
                            "prompt": RESTORATION_PROMPT_SHORT[prompt_id],
                            "metric": metric,
                            "n_images": 100,
                            "value": float(prompt_rows[metric].mean()),
                            "improvement": float(prompt_rows[improvement_column].mean()),
                            "source_baseline": float(source[metric].mean()),
                            "metric_source": metric_source,
                            "metric_file": str(source_path.relative_to(REPO_ROOT)),
                        }
                    )
    per_repeat = pd.DataFrame(rows)
    summary_values = summarize_long(
        per_repeat, ["model", "prompt_id", "prompt", "metric"], ["value", "improvement", "source_baseline"]
    )
    best_rows: list[dict[str, Any]] = []
    for (model, repeat, metric), group in per_repeat.groupby(["model", "repeat", "metric"]):
        best = group.loc[group["improvement"].idxmax()]
        best_rows.append(
            {
                "model": model,
                "repeat": repeat,
                "metric": metric,
                "best_prompt_id": best["prompt_id"],
                "best_prompt": best["prompt"],
                "value": best["value"],
                "improvement": best["improvement"],
            }
        )
    best_per_repeat = pd.DataFrame(best_rows)
    best_summary = summarize_long(best_per_repeat, ["model", "metric"], ["value", "improvement"])
    best_counts = (
        best_per_repeat.groupby(["model", "metric"])["best_prompt"]
        .apply(lambda values: "; ".join(f"{key}:{count}" for key, count in values.value_counts().items()))
        .rename("best_prompt_counts")
        .reset_index()
    )
    best_summary = best_summary.merge(best_counts, on=["model", "metric"], how="left")
    return per_repeat, summary_values, best_per_repeat, best_summary


def efficiency_tables(assessment_records: pd.DataFrame, restoration: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for task, frame in (("assessment", assessment_records), ("restoration", restoration)):
        for (model, repeat), group in frame.groupby(["model", "repeat"]):
            row: dict[str, Any] = {
                "task": task,
                "model": model,
                "repeat": repeat,
                "outputs": len(group),
                "latency_seconds_mean": float(pd.to_numeric(group["response_latency_seconds"]).mean()),
                "latency_seconds_median": float(pd.to_numeric(group["response_latency_seconds"]).median()),
                "peak_gpu_memory_gib_mean": float(pd.to_numeric(group["peak_gpu_memory_gib"]).mean()),
                "peak_gpu_memory_gib_max": float(pd.to_numeric(group["peak_gpu_memory_gib"]).max()),
                "summed_elapsed_hours": float(pd.to_numeric(group["total_elapsed_seconds"]).sum() / 3600),
            }
            if task == "assessment":
                row["total_tokens_mean"] = float(pd.to_numeric(group["total_tokens"]).mean())
            else:
                row["rendered_prompt_words_mean"] = float(group["rendered_prompt_words"].mean())
                row["reasoning_words_mean"] = float(group["reasoning_words"].mean())
            rows.append(row)
    per_repeat = pd.DataFrame(rows)
    numeric = [
        column for column in per_repeat.columns
        if column not in {"task", "model", "repeat"} and pd.api.types.is_numeric_dtype(per_repeat[column])
    ]
    return per_repeat, summarize_long(per_repeat, ["task", "model"], numeric)


def plot_assessment_prompt_metrics(summary: pd.DataFrame, output: Path) -> None:
    configure_style()
    colors = dict(zip(MODEL_ORDER, plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(MODEL_ORDER)))))
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8), sharex=True, constrained_layout=True)
    x = np.arange(len(PROMPTS))
    for axis, metric in zip(axes.flat, CORE_METRICS):
        metric_rows = summary[(summary["metric"] == metric)]
        for model in MODEL_ORDER:
            subset = metric_rows[metric_rows["model"] == model].set_index("prompt_id").reindex(PROMPTS)
            axis.errorbar(
                x,
                subset["mean"],
                yerr=subset["std"].fillna(0),
                marker="o",
                linewidth=1.6,
                capsize=3,
                color=colors[model],
                label=MODEL_SHORT[model],
            )
        axis.set_title(METRIC_LABELS[metric])
        axis.set_xticks(x, [PROMPT_SHORT[prompt] for prompt in PROMPTS])
        axis.set_ylim(0, 1)
        axis.grid(axis="y", color="0.9")
        axis.set_ylabel("Mean across runs ± SD")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    save_figure(fig, output / "assessment_prompt_metrics_repeat_errorbars")


def plot_selected_metrics(summary: pd.DataFrame, output: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), constrained_layout=True)
    x = np.arange(len(MODEL_ORDER))
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(MODEL_ORDER)))
    for axis, metric in zip(axes.flat, CORE_METRICS):
        subset = summary[summary["metric"] == metric].set_index("model").reindex(MODEL_ORDER)
        axis.bar(x, subset["mean"], yerr=subset["std"].fillna(0), capsize=4, color=colors)
        axis.set_title(METRIC_LABELS[metric])
        axis.set_ylim(0, 1)
        axis.set_xticks(x, [MODEL_SHORT[model] for model in MODEL_ORDER], rotation=20, ha="right")
        axis.grid(axis="y", color="0.9")
        axis.set_ylabel("Mean across runs ± SD")
    save_figure(fig, output / "assessment_selected_prompt_repeat_errorbars")


def plot_assessment_identity(summary: pd.DataFrame, output: Path) -> None:
    configure_style()
    pivot = summary.pivot(index="model", columns="prompt", values="parsed_response_exact_rate").reindex(
        index=MODEL_ORDER, columns=[PROMPT_SHORT[prompt] for prompt in PROMPTS]
    )
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    image = axis.imshow(pivot.to_numpy(float), vmin=0, vmax=1, cmap="viridis")
    axis.set_xticks(range(4), pivot.columns)
    axis.set_yticks(range(5), [MODEL_SHORT[model] for model in pivot.index])
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]
            axis.text(column, row, f"{100 * value:.1f}%", ha="center", va="center", color="white" if value < 0.65 else "black")
    axis.set_title("Exact parsed-response identity across all three runs")
    fig.colorbar(image, ax=axis, label="Exact identity rate")
    save_figure(fig, output / "assessment_repeat_exact_identity")


def plot_vocabulary(vocabulary: dict[str, pd.DataFrame], output: Path) -> None:
    configure_style()
    vocab = vocabulary["vocabulary_rate_summary"]
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(4)
    width = 0.35
    for offset, (metric, label, color) in enumerate(
        (
            ("descriptive_rate_per_1000", "Descriptive / correct-leaning", plt.get_cmap("viridis")(0.25)),
            ("textbook_rate_per_1000", "Textbook / incorrect-leaning", plt.get_cmap("viridis")(0.75)),
        )
    ):
        subset = vocab[vocab["metric"] == metric].set_index("prompt").reindex(["P0", "P1", "P2", "P3"])
        axis.bar(x + (offset - 0.5) * width, subset["mean"], width, yerr=subset["std"].fillna(0), capsize=4, label=label, color=color)
    axis.set_xticks(x, ("P0", "P1", "P2", "P3"))
    axis.set_ylabel("Uses per 1,000 evidence tokens (mean ± SD)")
    axis.set_title("Vocabulary rates across three frozen runs")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="0.9")
    save_figure(fig, output / "vocabulary_rate_repeat_errorbars")

    hedge = vocabulary["hedge_rate_summary"]
    fig, axis = plt.subplots(figsize=(9.0, 4.7))
    x = np.arange(len(MODEL_ORDER))
    width = 0.36
    for offset, (correct, label, color) in enumerate(
        ((0, "Incorrect", plt.get_cmap("viridis")(0.25)), (1, "Correct", plt.get_cmap("viridis")(0.78)))
    ):
        subset = hedge[hedge["correct"] == correct].set_index("model").reindex(MODEL_ORDER)
        axis.bar(x + (offset - 0.5) * width, 100 * subset["mean"], width, yerr=100 * subset["std"].fillna(0), capsize=4, label=label, color=color)
    axis.set_xticks(x, [MODEL_SHORT[model] for model in MODEL_ORDER], rotation=18, ha="right")
    axis.set_ylabel("Evidence containing a core hedge (%)")
    axis.set_title("Hedge vocabulary by correctness across three runs")
    axis.legend(frameon=False)
    axis.grid(axis="y", color="0.9")
    save_figure(fig, output / "hedging_by_model_repeat_errorbars")

    words = vocabulary["evidence_word_count_summary"]
    subset = words[words["metric"] == "median_words"].set_index("model").reindex(MODEL_ORDER)
    fig, axis = plt.subplots(figsize=(8.2, 4.3))
    axis.bar(
        np.arange(len(MODEL_ORDER)), subset["mean"], yerr=subset["std"].fillna(0), capsize=4,
        color=plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(MODEL_ORDER))),
    )
    axis.set_xticks(np.arange(len(MODEL_ORDER)), [MODEL_SHORT[model] for model in MODEL_ORDER], rotation=18, ha="right")
    axis.set_ylabel("Run median evidence words (mean ± SD)")
    axis.set_title("Evidence-length reproducibility across three runs")
    axis.grid(axis="y", color="0.9")
    save_figure(fig, output / "evidence_word_count_repeat_errorbars")

    confidence = vocabulary["confidence_summary"]
    subset = confidence[confidence["metric"] == "presence_ece"].set_index("model").reindex(MODEL_ORDER)
    fig, axis = plt.subplots(figsize=(8.2, 4.3))
    axis.bar(
        np.arange(len(MODEL_ORDER)), subset["mean"], yerr=subset["std"].fillna(0), capsize=4,
        color=plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(MODEL_ORDER))),
    )
    axis.set_xticks(np.arange(len(MODEL_ORDER)), [MODEL_SHORT[model] for model in MODEL_ORDER], rotation=18, ha="right")
    axis.set_ylabel("Presence ECE (mean ± SD)")
    axis.set_title("Self-reported confidence calibration across three runs")
    axis.grid(axis="y", color="0.9")
    save_figure(fig, output / "confidence_ece_repeat_errorbars")


def plot_restoration(quality_summary: pd.DataFrame, stability: pd.DataFrame, output: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), constrained_layout=True)
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.90, len(RESTORATION_PROMPTS)))
    x = np.arange(len(MODEL_ORDER))
    width = 0.18
    for axis, metric in zip(axes.flat, RESTORATION_METRICS):
        subset_metric = quality_summary[
            (quality_summary["metric"] == "improvement") & (quality_summary["metric_y"] == metric)
        ] if "metric_y" in quality_summary.columns else pd.DataFrame()
        if subset_metric.empty:
            subset_metric = quality_summary[
                (quality_summary["statistic"] == "improvement") & (quality_summary["quality_metric"] == metric)
            ]
        for index, prompt_id in enumerate(RESTORATION_PROMPTS):
            subset = subset_metric[subset_metric["prompt_id"] == prompt_id].set_index("model").reindex(MODEL_ORDER)
            axis.bar(
                x + (index - 1.5) * width,
                subset["mean"],
                width,
                yerr=subset["std"].fillna(0),
                capsize=2.5,
                color=colors[index],
                label=RESTORATION_PROMPT_SHORT[prompt_id],
            )
        axis.axhline(0, color="0.25", linewidth=0.8)
        axis.set_title(RESTORATION_METRIC_LABELS[metric])
        axis.set_xticks(x, [MODEL_SHORT[model] for model in MODEL_ORDER], rotation=18, ha="right")
        axis.set_ylabel("Mean across runs ± SD")
        axis.grid(axis="y", color="0.9")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    save_figure(fig, output / "restoration_prompt_changes_repeat_errorbars")

    pivot = stability.pivot(index="model", columns="prompt", values="exact_image_rate").reindex(
        index=MODEL_ORDER, columns=["R0", "R1", "R2", "R3"]
    )
    fig, axis = plt.subplots(figsize=(7.0, 4.2))
    image = axis.imshow(pivot.to_numpy(float), vmin=0, vmax=1, cmap="viridis")
    axis.set_xticks(range(4), pivot.columns)
    axis.set_yticks(range(5), [MODEL_SHORT[model] for model in pivot.index])
    for row in range(pivot.shape[0]):
        for column in range(pivot.shape[1]):
            value = pivot.iloc[row, column]
            axis.text(column, row, f"{100 * value:.1f}%", ha="center", va="center", color="white" if value < 0.65 else "black")
    axis.set_title("Pixel-file identity across all three restoration runs")
    fig.colorbar(image, ax=axis, label="SHA-256 exact identity rate")
    save_figure(fig, output / "restoration_output_exact_identity")


def reshape_restoration_summary(summary: pd.DataFrame) -> pd.DataFrame:
    result = summary.rename(columns={"metric": "statistic"}).copy()
    # The quality metric is already part of the grouping and remains in the original
    # column named ``metric`` before summarize_long. Preserve it explicitly upstream.
    return result


def write_assessment_tex(summary: pd.DataFrame, path: Path) -> None:
    lookup = summary.set_index(["model", "metric"])
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Repeat-aware assessment performance. Values are mean $\pm$ sample standard deviation across three frozen runs; the prompt is fixed to the primary paper configuration.}",
        r"\label{tab:assessment_results_repeats}",
        r"\begin{tabular}{llcccc}", r"\toprule",
        r"Model & Prompt & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage \\", r"\midrule",
    ]
    for model in MODEL_ORDER:
        cells = []
        for metric in CORE_METRICS:
            row = lookup.loc[(model, metric)]
            cells.append(f"{row['mean']:.3f} $\\pm$ {row['std']:.3f}")
        lines.append(f"{MODEL_SHORT[model]} & {PROMPT_SHORT[DEVELOPMENT_SELECTED_PROMPT[model]]} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_prompt_range_tex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\caption{Repeat-aware prompt sensitivity. Ranges are mean $\pm$ sample standard deviation across three frozen runs; prompt counts show how often each prompt was best.}",
        r"\label{tab:prompt_sensitivity_ranges_repeats}",
        r"\begin{tabular}{lcc}", r"\toprule", r"Model & Presence BA range & Joint range \\", r"\midrule",
    ]
    for model in MODEL_ORDER:
        cells = []
        for metric in ("presence_balanced_accuracy", "joint_rps_score"):
            row = summary[(summary["model"] == model) & (summary["metric"] == metric)].iloc[0]
            cells.append(f"{row['mean']:.3f} $\\pm$ {row['std']:.3f} ({row['best_prompt_counts']})")
        lines.append(f"{MODEL_SHORT[model]} & {cells[0]} & {cells[1]}" + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_restoration_tex(best_summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{Repeat-aware best restoration results. Each cell gives best-prompt counts and mean metric value [mean improvement] $\pm$ between-run sample SD.}",
        r"\label{tab:restoration_metrics_repeats}", r"\begin{tabular}{lcccc}", r"\toprule",
        r"Model & PSNR & SSIM & MS-SSIM & LPIPS \\", r"\midrule",
    ]
    for model in MODEL_ORDER:
        cells = []
        for metric in RESTORATION_METRICS:
            group = best_summary[(best_summary["model"] == model) & (best_summary["quality_metric"] == metric)]
            value = group[group["statistic"] == "value"].iloc[0]
            improvement = group[group["statistic"] == "improvement"].iloc[0]
            cells.append(
                f"{value['best_prompt_counts']}: {value['mean']:.3f} $\\pm$ {value['std']:.3f} "
                f"[{improvement['mean']:+.3f} $\\pm$ {improvement['std']:.3f}]"
            )
        lines.append(f"{MODEL_SHORT[model]} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def applicability_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ("tab:models", "partial", "Latency, GPU memory, and inference time vary by run; checkpoint size, parameter count, and max side are fixed."),
            ("tab:prompt_design", "not_applicable", "Prompt definitions are fixed experimental inputs."),
            ("tab:distortion_priority_scoring", "not_applicable", "Severity and priority scores are fixed protocol constants."),
            ("tab:annotator_reliability", "not_applicable", "Human annotations are fixed and were not repeated."),
            ("tab:prompt_sensitivity_ranges", "recomputed", "Prompt ranges and best-prompt stability computed independently for each run."),
            ("tab:assessment_results", "recomputed", "All disagreement-aware metrics recomputed per run, then summarized by mean/SD/median."),
            ("tab:restoration_metrics", "recomputed", "Per-prompt quality and best conditions summarized across runs."),
            ("fig:annotator_agreement", "not_applicable", "Human annotations are invariant."),
            ("fig:assessment_prompt_metrics", "new_error_bars", "Mean plus/minus between-run sample SD."),
            ("fig:assessment_prompt_heatmap", "new_tables", "Per-distortion mean/SD CSV supplied; error bars are not natural in a heatmap."),
            ("fig:hedging_by_model", "new_error_bars", "Hedge rates recomputed per run and plotted as mean plus/minus SD."),
            ("fig:hedge_severity_distribution", "recomputed", "Cramer's V recomputed per run; full per-run vocabulary outputs supplied."),
            ("fig:restoration_changes", "new_error_bars", "Per-model and per-prompt changes plotted as mean plus/minus SD."),
            ("fig:matched_restoration", "identity_audit", "SHA-256 and pixel-change audit replaces a duplicate qualitative panel."),
            ("fig:word_count_by_model", "new_error_bars", "Run medians summarized as mean plus/minus SD."),
            ("fig:assessment_overall_severity", "recomputed", "Per-run and mean/SD severity distributions supplied."),
            ("fig:assessment_confusion", "recomputed", "Per-run and mean/SD row-normalized confusion data supplied."),
        ],
        columns=["paper_artifact", "repeat_variance_status", "reason"],
    )


def write_report(
    path: Path,
    assessment_audit: pd.DataFrame,
    restoration_audit: pd.DataFrame,
    assessment_identity: pd.DataFrame,
    selected_summary: pd.DataFrame,
    vocabulary: dict[str, pd.DataFrame],
    restoration_identity: pd.DataFrame,
    restoration_quality_summary: pd.DataFrame,
    changed_images: pd.DataFrame,
) -> None:
    assessment_complete = assessment_audit[assessment_audit["task"] == "assessment"]["complete"].eq(1).all()
    restoration_complete = restoration_audit["complete"].eq(1).all()
    min_assessment_identity = float(assessment_identity["parsed_response_exact_rate"].min())
    min_restoration_identity = float(restoration_identity["exact_image_rate"].min())
    max_selected_std = float(selected_summary["std"].dropna().max())
    quality_std = restoration_quality_summary[
        restoration_quality_summary["statistic"].isin(["value", "improvement"])
    ]["std"].dropna()
    max_quality_std = float(quality_std.max()) if len(quality_std) else float("nan")
    vocab_std = vocabulary["vocabulary_rate_summary"]["std"].dropna()
    max_vocab_std = float(vocab_std.max()) if len(vocab_std) else float("nan")
    overlaps = vocabulary["top_word_overlap"]
    min_overlap = float(overlaps["jaccard"].min())
    changed_case_count = int((restoration_identity["n_images"] - restoration_identity["exact_image_count"]).sum())
    nonidentical_pair_count = int((pd.to_numeric(changed_images["pixel_mae"], errors="coerce").fillna(0) > 0).sum()) if len(changed_images) else 0
    lines = [
        "# Three-run repeat-variance analysis",
        "",
        "This directory is additive. No pre-existing result, table, figure, or Overleaf file was modified.",
        "",
        "## Audit",
        "",
        f"- Assessment artifacts complete: **{assessment_complete}** (15 model-runs, 4,000 records each).",
        f"- Restoration artifacts complete: **{restoration_complete}** (15 model-runs, 400 outputs each).",
        "- Every restoration output file was re-hashed from disk and checked against the SHA-256 stored in its JSONL record.",
        "- InternVL repeat images had no repeat-specific quality CSV because its generation job does not call the evaluator. Their baseline per-image metric rows are reused only if all three output SHA-256 values are identical for every image/prompt.",
        "",
        "## Main findings",
        "",
        f"- Minimum exact parsed-assessment identity across model/prompt cells: **{100 * min_assessment_identity:.3f}%**.",
        f"- Largest between-run SD among the four selected-prompt assessment metrics: **{max_selected_std:.6f}**.",
        f"- Minimum exact restoration-image identity across model/prompt cells: **{100 * min_restoration_identity:.3f}%**.",
        f"- Changed restoration image/prompt cases: **{changed_case_count} unique cases**; **{nonidentical_pair_count} nonidentical pairwise comparisons**.",
        f"- Largest between-run SD among restoration metric values/improvements: **{max_quality_std:.6f}**.",
        f"- Largest between-run SD in locked descriptive/textbook vocabulary rate: **{max_vocab_std:.6f} uses per 1,000 words**.",
        f"- Minimum Jaccard overlap of the run-specific top-10 correct/incorrect-leaning vocabularies: **{min_overlap:.3f}**.",
        "",
        "## Statistical interpretation",
        "",
        "The `std` columns and new error bars are the **sample standard deviation across three complete runs** (`ddof=1`). They are not the image-bootstrap 95% confidence intervals already used in the paper. Because temperature, top-p, prompt text, seed, model revision, and all inference settings were deliberately frozen, these repeats measure execution reproducibility under an identical deterministic configuration. They do not estimate across-seed or sampling-temperature variability.",
        "",
        "## Output map",
        "",
        "- `audit/`: completeness, frozen-configuration, and SHA-256 checks.",
        "- `data/assessment_*`: per-run and mean/SD/median assessment results, prompt sensitivity, severity distributions, and confusion matrices.",
        "- `data/vocabulary_*`, `data/hedge_*`, `data/evidence_*`: repeated text/vocabulary analyses.",
        "- `data/restoration_*`: image identity, prompt-level metric variance, and best-prompt stability.",
        "- `tables/`: additive LaTeX tables with mean ± SD.",
        "- `figures/`: new PDF and 300-DPI PNG figures with between-run error bars.",
        "- `paper_artifact_applicability.csv`: which current paper artifacts can and cannot receive repeat variance.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    data_dir = output / "data"
    audit_dir = output / "audit"
    figure_dir = output / "figures"
    table_dir = output / "tables"
    for directory in (data_dir, audit_dir, figure_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("Loading and auditing assessment repeats...", flush=True)
    predictions, assessment_records, assessment_audit = load_assessment()
    annotations, consensus, annotators = load_annotations(DEFAULT_ANNOTATIONS)
    assessment_identity, distortion_identity = assessment_stability(predictions, assessment_records)
    by_distortion, overall, distortion_summary, overall_summary, selected_summary = assessment_metrics(
        predictions, annotations, consensus, annotators
    )
    ranges_per_repeat, ranges_summary = prompt_ranges(overall)
    severity_per_repeat, severity_summary, confusion_per_repeat, confusion_summary = assessment_distributions(
        predictions, consensus
    )
    print("Recomputing vocabulary, hedging, evidence-length, and confidence analyses...", flush=True)
    vocabulary = vocabulary_analysis(predictions, consensus)

    print("Loading, hashing, and auditing restoration repeats...", flush=True)
    restoration, restoration_audit = load_restoration()
    restoration_identity, changed_images = restoration_stability(restoration)
    quality_per_repeat, quality_summary_raw, best_per_repeat, best_summary_raw = restoration_quality(
        restoration, restoration_identity
    )
    # summarize_long needs a distinct name for the grouped quality metric and the
    # statistic being summarized. Normalize those names for downstream files/plots.
    quality_summary = quality_summary_raw.rename(columns={"metric": "statistic", "metric_y": "quality_metric"})
    if "quality_metric" not in quality_summary.columns:
        # pandas retains the grouping column as ``metric`` and summarize_long's metric
        # column as ``metric`` only when names collide. Rebuild explicitly.
        quality_parts = []
        for quality_metric in RESTORATION_METRICS:
            part = summarize_long(
                quality_per_repeat[quality_per_repeat["metric"] == quality_metric],
                ["model", "prompt_id", "prompt"],
                ["value", "improvement", "source_baseline"],
            )
            part.insert(3, "quality_metric", quality_metric)
            part = part.rename(columns={"metric": "statistic"})
            quality_parts.append(part)
        quality_summary = pd.concat(quality_parts, ignore_index=True)
    best_parts = []
    for quality_metric in RESTORATION_METRICS:
        part = summarize_long(
            best_per_repeat[best_per_repeat["metric"] == quality_metric],
            ["model"],
            ["value", "improvement"],
        )
        part.insert(1, "quality_metric", quality_metric)
        part = part.rename(columns={"metric": "statistic"})
        counts = (
            best_per_repeat[best_per_repeat["metric"] == quality_metric]
            .groupby("model")["best_prompt"]
            .apply(lambda values: "; ".join(f"{key}:{count}" for key, count in values.value_counts().items()))
            .rename("best_prompt_counts")
            .reset_index()
        )
        best_parts.append(part.merge(counts, on="model", how="left"))
    best_summary = pd.concat(best_parts, ignore_index=True)
    efficiency_per_repeat, efficiency_summary = efficiency_tables(assessment_records, restoration)

    if not assessment_audit[assessment_audit["task"] == "assessment"]["complete"].eq(1).all():
        raise ValueError("Assessment artifact audit failed")
    if not assessment_audit[assessment_audit["task"] == "assessment_config"]["complete"].eq(1).all():
        raise ValueError("Frozen assessment configuration audit failed")
    if not restoration_audit["complete"].eq(1).all():
        raise ValueError("Restoration artifact audit failed")

    assessment_audit.to_csv(audit_dir / "assessment_artifact_and_config_audit.csv", index=False)
    restoration_audit.to_csv(audit_dir / "restoration_artifact_audit.csv", index=False)
    assessment_identity.to_csv(audit_dir / "assessment_exact_identity_by_model_prompt.csv", index=False)
    distortion_identity.to_csv(audit_dir / "assessment_exact_identity_by_distortion.csv", index=False)
    restoration_identity.to_csv(audit_dir / "restoration_exact_identity_by_model_prompt.csv", index=False)
    changed_images.to_csv(audit_dir / "restoration_changed_image_pairwise_differences.csv", index=False)

    data_outputs = {
        "assessment_metrics_by_distortion_per_repeat.csv": by_distortion,
        "assessment_metrics_overall_per_repeat.csv": overall,
        "assessment_metrics_by_distortion_summary.csv": distortion_summary,
        "assessment_metrics_overall_summary.csv": overall_summary,
        "assessment_selected_prompt_summary.csv": selected_summary,
        "assessment_prompt_ranges_per_repeat.csv": ranges_per_repeat,
        "assessment_prompt_ranges_summary.csv": ranges_summary,
        "assessment_severity_distribution_per_repeat.csv": severity_per_repeat,
        "assessment_severity_distribution_summary.csv": severity_summary,
        "assessment_confusion_per_repeat.csv": confusion_per_repeat,
        "assessment_confusion_summary.csv": confusion_summary,
        "restoration_records_audit_grid.csv": restoration,
        "restoration_quality_per_repeat.csv": quality_per_repeat,
        "restoration_quality_summary.csv": quality_summary,
        "restoration_best_per_repeat.csv": best_per_repeat,
        "restoration_best_summary.csv": best_summary,
        "efficiency_per_repeat.csv": efficiency_per_repeat,
        "efficiency_summary.csv": efficiency_summary,
    }
    for name, frame in vocabulary.items():
        # The complete 300k-row text grid is useful but large; it remains audit-ready.
        data_outputs[f"{name}.csv"] = frame
    for name, frame in data_outputs.items():
        frame.to_csv(data_dir / name, index=False, float_format="%.9f")

    applicability = applicability_table()
    applicability.to_csv(output / "paper_artifact_applicability.csv", index=False)

    print("Creating additive 300-DPI figures and LaTeX tables...", flush=True)
    plot_assessment_prompt_metrics(overall_summary, figure_dir)
    plot_selected_metrics(selected_summary, figure_dir)
    plot_assessment_identity(assessment_identity, figure_dir)
    plot_vocabulary(vocabulary, figure_dir)
    plot_restoration(quality_summary, restoration_identity, figure_dir)
    write_assessment_tex(selected_summary, table_dir / "assessment_results_mean_std.tex")
    write_prompt_range_tex(ranges_summary, table_dir / "prompt_sensitivity_ranges_mean_std.tex")
    write_restoration_tex(best_summary, table_dir / "restoration_best_mean_std.tex")
    write_report(
        output / "README.md",
        assessment_audit,
        restoration_audit,
        assessment_identity,
        selected_summary,
        vocabulary,
        restoration_identity,
        quality_summary,
        changed_images,
    )
    print(f"Repeat analysis complete: {output}", flush=True)


if __name__ == "__main__":
    main()

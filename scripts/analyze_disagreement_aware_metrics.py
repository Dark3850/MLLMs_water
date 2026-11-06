#!/usr/bin/env python3
"""Create disagreement-aware model metrics, figures, and Overleaf tables.

The primary analysis uses all three annotations rather than replacing them by
a single hard gold label.  Four selected full-benchmark model/prompt pairs are
loaded from their locked JSONL records and evaluated on all 1,000 images.

Outputs are written under ``results/paper_metrics`` by default:

* ``data``: audit-ready CSV tables;
* ``figures``: matching PDF and PNG publication figures;
* ``tables``: self-contained Overleaf tables and a methods snippet.

The models currently emit hard severity categories.  For a deterministic
ordinal prediction, the ranked probability score (RPS) against a hard label is
equal to the normalized absolute category distance.  We therefore report
``1 - RPS`` as an intuitive higher-is-better ordinal agreement score.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, wasserstein_distance


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ANNOTATIONS = REPO_ROOT / "GT_Interface_Estimation/labels/ground_truth_labels_all_annotators.csv"
DEFAULT_OUTPUT = REPO_ROOT / "results/paper_metrics"

DISTORTIONS = (
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
)
DISTORTION_LABELS = {
    "caustics": "Caustics",
    "refraction": "Refraction",
    "sun_glint": "Sun glint",
    "turbidity": "Turbidity",
    "light_absorption": "Light absorption",
}
SEVERITIES = ("none", "low", "medium", "high")
SEVERITY_SCORE = {label: index for index, label in enumerate(SEVERITIES)}


@dataclass(frozen=True)
class ModelSource:
    label: str
    path: Path
    prompt_id: str


MODEL_SOURCES = (
    ModelSource(
        "BAGEL",
        REPO_ROOT / "results/json/bagel_7b_mot_full1000_v1.jsonl",
        "P0_direct_baseline",
    ),
    ModelSource(
        "InternVL-U 4B",
        REPO_ROOT / "results/json/internvlu_4b_full1000_v1.jsonl",
        "P3_decomposed_checklist",
    ),
    ModelSource(
        "MammothModa2",
        REPO_ROOT / "results/json/mammothmoda2_dev_full1000_merged_v1.jsonl",
        "P0_direct_baseline",
    ),
    ModelSource(
        "S1-Omni-Image 54B",
        REPO_ROOT / "results/json/s1_omni_image_54b_full1000_v1.jsonl",
        "P1_expert_role",
    ),
    ModelSource(
        "SenseNova-U1 8B",
        REPO_ROOT / "results/json/sensenova_u1_8b_mot_sft_full1000_v1.jsonl",
        "P0_direct_baseline",
    ),
)

MODEL_ORDER = tuple(source.label for source in MODEL_SOURCES)
LABEL_STRATA = ("Unanimous", "2--1 majority", "No majority")
PRESENCE_STRATA = ("Unanimous", "2--1 split")


def require_columns(data: pd.DataFrame, required: Iterable[str], source: Path) -> None:
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{source} is missing columns: {', '.join(sorted(missing))}")


def load_annotations(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return long annotations and one-row-per-image/distortion consensus data."""
    wide = pd.read_csv(path, dtype={"image_id": str, "annotator": str})
    require_columns(wide, {"image_id", "annotator", *DISTORTIONS}, path)
    if wide.duplicated(["image_id", "annotator"]).any():
        raise ValueError("Duplicate image/annotator rows were found in the annotation CSV")

    annotators = sorted(wide["annotator"].astype(str).unique().tolist())
    if len(annotators) != 3:
        raise ValueError(f"Expected exactly three annotators, found {len(annotators)}")
    counts = wide.groupby("image_id")["annotator"].nunique()
    if not (counts == 3).all():
        raise ValueError("Every image must have exactly one label from each annotator")

    long = wide.melt(
        id_vars=["image_id", "annotator"],
        value_vars=list(DISTORTIONS),
        var_name="distortion",
        value_name="human_label",
    )
    long["human_label"] = long["human_label"].astype(str).str.strip().str.lower()
    invalid = set(long["human_label"]) - set(SEVERITIES)
    if invalid:
        raise ValueError(f"Invalid human severity labels: {sorted(invalid)}")
    long["human_score"] = long["human_label"].map(SEVERITY_SCORE).astype(int)
    long["human_present"] = (long["human_score"] > 0).astype(int)

    consensus_rows: list[dict[str, Any]] = []
    for (image_id, distortion), group in long.groupby(
        ["image_id", "distortion"], sort=False
    ):
        values = group["human_score"].to_numpy(dtype=int)
        label_counts = np.bincount(values, minlength=4)
        max_votes = int(label_counts.max())
        if max_votes == 3:
            label_stratum = "Unanimous"
        elif max_votes == 2:
            label_stratum = "2--1 majority"
        else:
            label_stratum = "No majority"
        present_count = int((values > 0).sum())
        consensus_rows.append(
            {
                "image_id": image_id,
                "distortion": distortion,
                "human_none_votes": int(label_counts[0]),
                "human_low_votes": int(label_counts[1]),
                "human_medium_votes": int(label_counts[2]),
                "human_high_votes": int(label_counts[3]),
                "human_present_probability": present_count / 3,
                "human_consensus_present": int(present_count >= 2),
                "presence_stratum": (
                    "Unanimous" if present_count in (0, 3) else "2--1 split"
                ),
                "label_stratum": label_stratum,
                "human_median_score": int(np.median(values)),
                "human_mean_score": float(values.mean()),
            }
        )
    consensus = pd.DataFrame(consensus_rows)
    return long, consensus, annotators


def load_model_predictions(sources: Sequence[ModelSource], expected_images: int) -> pd.DataFrame:
    """Load the selected prompt from every full-benchmark JSONL source."""
    rows: list[dict[str, Any]] = []
    for source in sources:
        seen: set[str] = set()
        with source.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if str(record.get("prompt_id")) != source.prompt_id:
                    continue
                if record.get("error") is not None:
                    raise ValueError(
                        f"Runtime error in {source.path.name} line {line_number}"
                    )
                image_id = str(record.get("image_id", "")).strip()
                if not image_id:
                    raise ValueError(f"Missing image_id in {source.path.name} line {line_number}")
                if image_id in seen:
                    raise ValueError(
                        f"Duplicate {source.label}/{source.prompt_id}/{image_id} prediction"
                    )
                seen.add(image_id)
                parsed = record.get("parsed_response") or {}
                assessments = parsed.get("distortions") or {}
                for distortion in DISTORTIONS:
                    result = assessments.get(distortion) or {}
                    label = str(result.get("severity", "")).strip().lower()
                    if label not in SEVERITY_SCORE:
                        raise ValueError(
                            f"Invalid severity {label!r} for {source.label}/{image_id}/{distortion}"
                        )
                    rows.append(
                        {
                            "model": source.label,
                            "prompt_id": source.prompt_id,
                            "image_id": image_id,
                            "distortion": distortion,
                            "predicted_label": label,
                            "predicted_score": SEVERITY_SCORE[label],
                            "predicted_present": int(label != "none"),
                            "reported_confidence": result.get("confidence"),
                        }
                    )
        if len(seen) != expected_images:
            raise ValueError(
                f"Expected {expected_images} images for {source.label}/{source.prompt_id}, "
                f"found {len(seen)}"
            )
    predictions = pd.DataFrame(rows)
    expected_rows = len(sources) * expected_images * len(DISTORTIONS)
    if len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} prediction rows, found {len(predictions)}")
    return predictions


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def quadratic_weighted_kappa(a: np.ndarray, b: np.ndarray, categories: Sequence[int]) -> float:
    """Cohen's quadratic weighted kappa for two ordinal raters."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if len(a) != len(b) or not len(a):
        return float("nan")
    index = {category: idx for idx, category in enumerate(categories)}
    matrix = np.zeros((len(categories), len(categories)), dtype=float)
    for left, right in zip(a, b):
        matrix[index[int(left)], index[int(right)]] += 1
    observed = matrix / matrix.sum()
    expected = np.outer(matrix.sum(axis=1), matrix.sum(axis=0)) / matrix.sum() ** 2
    denominator_scale = max(1, len(categories) - 1) ** 2
    weights = np.fromfunction(
        lambda i, j: ((i - j) ** 2) / denominator_scale,
        (len(categories), len(categories)),
    )
    observed_disagreement = float((weights * observed).sum())
    expected_disagreement = float((weights * expected).sum())
    if expected_disagreement == 0:
        return float("nan")
    return 1 - observed_disagreement / expected_disagreement


def fleiss_kappa_binary(matrix: np.ndarray) -> float:
    """Fleiss' kappa for a complete N x 3 binary annotation matrix."""
    matrix = np.asarray(matrix, dtype=int)
    n_raters = matrix.shape[1]
    category_counts = np.stack(((matrix == 0).sum(axis=1), (matrix == 1).sum(axis=1)), axis=1)
    item_agreement = ((category_counts**2).sum(axis=1) - n_raters) / (
        n_raters * (n_raters - 1)
    )
    observed = float(item_agreement.mean())
    marginal = category_counts.sum(axis=0) / category_counts.sum()
    expected = float((marginal**2).sum())
    return safe_divide(observed - expected, 1 - expected)


def mean_kendall_tau(model_values: np.ndarray, human_matrix: np.ndarray) -> float:
    values: list[float] = []
    for column in range(human_matrix.shape[1]):
        human = human_matrix[:, column]
        if len(model_values) < 3 or len(np.unique(model_values)) < 2 or len(np.unique(human)) < 2:
            continue
        result = kendalltau(model_values, human, variant="b", nan_policy="omit")
        if not math.isnan(float(result.statistic)):
            values.append(float(result.statistic))
    return float(np.mean(values)) if values else float("nan")


def metric_values(
    predicted: np.ndarray,
    humans: np.ndarray,
    consensus_present: np.ndarray,
) -> dict[str, float]:
    """Calculate all model metrics for one model and one distortion/group."""
    pred_present = predicted > 0
    human_present = humans > 0
    presence_agreement = float((pred_present[:, None] == human_present).mean())
    true_positive = float((pred_present[:, None] & human_present).sum())
    true_negative = float((~pred_present[:, None] & ~human_present).sum())
    false_positive = float((pred_present[:, None] & ~human_present).sum())
    false_negative = float((~pred_present[:, None] & human_present).sum())
    sensitivity = safe_divide(true_positive, true_positive + false_negative)
    specificity = safe_divide(true_negative, true_negative + false_positive)
    precision = safe_divide(true_positive, true_positive + false_positive)
    presence_f1 = safe_divide(2 * true_positive, 2 * true_positive + false_positive + false_negative)

    absolute = np.abs(predicted[:, None] - humans)
    joint_score = float(1 - absolute.mean() / 3)
    joint_exact = float((absolute == 0).mean())
    joint_within_one = float((absolute <= 1).mean())
    joint_tau = mean_kendall_tau(predicted, humans)
    joint_wasserstein = float(
        wasserstein_distance(predicted.astype(float), humans.reshape(-1).astype(float)) / 3
    )

    reference_rows = consensus_present.astype(bool)
    reference_count = int(reference_rows.sum())
    coverage = float(pred_present[reference_rows].mean()) if reference_count else float("nan")
    positive_human_mask = human_present & reference_rows[:, None]
    ref_abs = absolute[positive_human_mask]
    ref_e2e = float(1 - ref_abs.mean() / 3) if len(ref_abs) else float("nan")

    conditional_mask = positive_human_mask & pred_present[:, None]
    conditional_abs = absolute[conditional_mask]
    severity_score = float(1 - conditional_abs.mean() / 2) if len(conditional_abs) else float("nan")
    severity_exact = float((conditional_abs == 0).mean()) if len(conditional_abs) else float("nan")
    severity_within_one = (
        float((conditional_abs <= 1).mean()) if len(conditional_abs) else float("nan")
    )

    conditional_taus: list[float] = []
    for column in range(humans.shape[1]):
        mask = reference_rows & pred_present & human_present[:, column]
        if mask.sum() < 3:
            continue
        pred_subset = predicted[mask]
        human_subset = humans[mask, column]
        if len(np.unique(pred_subset)) < 2 or len(np.unique(human_subset)) < 2:
            continue
        tau = kendalltau(pred_subset, human_subset, variant="b", nan_policy="omit").statistic
        if not math.isnan(float(tau)):
            conditional_taus.append(float(tau))
    severity_tau = float(np.mean(conditional_taus)) if conditional_taus else float("nan")

    model_positive_values = predicted[reference_rows & pred_present]
    human_positive_values = humans[positive_human_mask]
    severity_wasserstein = (
        float(wasserstein_distance(model_positive_values, human_positive_values) / 2)
        if len(model_positive_values) and len(human_positive_values)
        else float("nan")
    )
    return {
        "n_images": len(predicted),
        "reference_positive_images": reference_count,
        "presence_soft_agreement": presence_agreement,
        "presence_sensitivity": sensitivity,
        "presence_specificity": specificity,
        "presence_balanced_accuracy": float((sensitivity + specificity) / 2),
        "presence_precision": precision,
        "presence_f1": presence_f1,
        "joint_rps_score": joint_score,
        "joint_exact_agreement": joint_exact,
        "joint_within_one_agreement": joint_within_one,
        "joint_kendall_tau_b": joint_tau,
        "joint_wasserstein": joint_wasserstein,
        "severity_detection_coverage": coverage,
        "refpositive_e2e_ordinal_score": ref_e2e,
        "conditional_severity_rps_score": severity_score,
        "conditional_severity_exact": severity_exact,
        "conditional_severity_within_one": severity_within_one,
        "conditional_severity_kendall_tau_b": severity_tau,
        "conditional_severity_wasserstein": severity_wasserstein,
    }


def annotation_matrix(
    annotation_long: pd.DataFrame,
    distortion: str,
    annotators: Sequence[str],
    image_order: Sequence[str],
) -> np.ndarray:
    subset = annotation_long[annotation_long["distortion"] == distortion]
    pivot = subset.pivot(index="image_id", columns="annotator", values="human_score")
    pivot = pivot.reindex(index=image_order, columns=list(annotators))
    if pivot.isna().any().any():
        raise ValueError(f"Incomplete human annotation matrix for {distortion}")
    return pivot.to_numpy(dtype=int)


def build_metric_tables(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    consensus: pd.DataFrame,
    annotators: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for model in MODEL_ORDER:
        model_rows: list[dict[str, Any]] = []
        for distortion in DISTORTIONS:
            pred = predictions[
                (predictions["model"] == model) & (predictions["distortion"] == distortion)
            ].sort_values("image_id")
            image_order = pred["image_id"].tolist()
            humans = annotation_matrix(annotations, distortion, annotators, image_order)
            consensus_subset = (
                consensus[consensus["distortion"] == distortion]
                .set_index("image_id")
                .reindex(image_order)
            )
            if consensus_subset.isna().any().any():
                raise ValueError(f"Incomplete consensus data for {distortion}")
            values = metric_values(
                pred["predicted_score"].to_numpy(dtype=int),
                humans,
                consensus_subset["human_consensus_present"].to_numpy(dtype=int),
            )
            row = {"model": model, "distortion": distortion, **values}
            rows.append(row)
            model_rows.append(row)

        overall: dict[str, Any] = {"model": model, "distortion": "ALL"}
        numeric_columns = [
            column
            for column in model_rows[0]
            if column not in {"model", "distortion", "n_images", "reference_positive_images"}
        ]
        overall["n_images"] = int(model_rows[0]["n_images"])
        overall["reference_positive_images"] = int(
            sum(row["reference_positive_images"] for row in model_rows)
        )
        for column in numeric_columns:
            overall[column] = float(np.nanmean([row[column] for row in model_rows]))
        rows.append(overall)
    all_metrics = pd.DataFrame(rows)
    return (
        all_metrics[all_metrics["distortion"] != "ALL"].reset_index(drop=True),
        all_metrics[all_metrics["distortion"] == "ALL"].reset_index(drop=True),
    )


def bootstrap_intervals(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    consensus: pd.DataFrame,
    annotators: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    """Paired image-cluster bootstrap CIs, macro-averaged over distortions."""
    rng = np.random.default_rng(seed)
    image_order = sorted(annotations["image_id"].unique().tolist())
    n_images = len(image_order)
    human_arrays = {
        distortion: annotation_matrix(annotations, distortion, annotators, image_order)
        for distortion in DISTORTIONS
    }
    consensus_arrays = {
        distortion: (
            consensus[consensus["distortion"] == distortion]
            .set_index("image_id")
            .reindex(image_order)["human_consensus_present"]
            .to_numpy(dtype=int)
        )
        for distortion in DISTORTIONS
    }
    prediction_arrays: dict[tuple[str, str], np.ndarray] = {}
    for model in MODEL_ORDER:
        for distortion in DISTORTIONS:
            prediction_arrays[(model, distortion)] = (
                predictions[
                    (predictions["model"] == model)
                    & (predictions["distortion"] == distortion)
                ]
                .set_index("image_id")
                .reindex(image_order)["predicted_score"]
                .to_numpy(dtype=int)
            )

    interval_metrics = (
        "presence_soft_agreement",
        "presence_balanced_accuracy",
        "joint_rps_score",
        "severity_detection_coverage",
        "refpositive_e2e_ordinal_score",
        "conditional_severity_rps_score",
    )
    values = {
        model: {metric: np.empty(n_bootstrap, dtype=float) for metric in interval_metrics}
        for model in MODEL_ORDER
    }
    for bootstrap_index in range(n_bootstrap):
        sampled = rng.integers(0, n_images, n_images)
        for model in MODEL_ORDER:
            distortion_results = []
            for distortion in DISTORTIONS:
                distortion_results.append(
                    metric_values(
                        prediction_arrays[(model, distortion)][sampled],
                        human_arrays[distortion][sampled],
                        consensus_arrays[distortion][sampled],
                    )
                )
            for metric in interval_metrics:
                values[model][metric][bootstrap_index] = float(
                    np.nanmean([result[metric] for result in distortion_results])
                )

    rows = []
    for model in MODEL_ORDER:
        for metric in interval_metrics:
            distribution = values[model][metric]
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "bootstrap_replicates": n_bootstrap,
                    "ci_lower": float(np.nanpercentile(distribution, 2.5)),
                    "ci_upper": float(np.nanpercentile(distribution, 97.5)),
                }
            )
    return pd.DataFrame(rows)


def interannotator_reliability(
    annotations: pd.DataFrame, annotators: Sequence[str]
) -> pd.DataFrame:
    rows = []
    for distortion in DISTORTIONS:
        image_order = sorted(annotations["image_id"].unique().tolist())
        matrix = annotation_matrix(annotations, distortion, annotators, image_order)
        presence = matrix > 0
        pair_presence: list[float] = []
        pair_joint_score: list[float] = []
        pair_exact: list[float] = []
        pair_within_one: list[float] = []
        pair_conditional_score: list[float] = []
        pair_qwk_joint: list[float] = []
        pair_qwk_conditional: list[float] = []
        conditional_pair_n: list[int] = []
        for left, right in itertools.combinations(range(len(annotators)), 2):
            difference = np.abs(matrix[:, left] - matrix[:, right])
            pair_presence.append(float((presence[:, left] == presence[:, right]).mean()))
            pair_joint_score.append(float(1 - difference.mean() / 3))
            pair_exact.append(float((difference == 0).mean()))
            pair_within_one.append(float((difference <= 1).mean()))
            pair_qwk_joint.append(
                quadratic_weighted_kappa(matrix[:, left], matrix[:, right], range(4))
            )
            both_positive = presence[:, left] & presence[:, right]
            conditional_pair_n.append(int(both_positive.sum()))
            if both_positive.any():
                positive_difference = difference[both_positive]
                pair_conditional_score.append(float(1 - positive_difference.mean() / 2))
                pair_qwk_conditional.append(
                    quadratic_weighted_kappa(
                        matrix[both_positive, left], matrix[both_positive, right], (1, 2, 3)
                    )
                )
        rows.append(
            {
                "distortion": distortion,
                "n_images": len(matrix),
                "presence_pairwise_agreement": float(np.mean(pair_presence)),
                "presence_fleiss_kappa": fleiss_kappa_binary(presence.astype(int)),
                "joint_exact_agreement": float(np.mean(pair_exact)),
                "joint_within_one_agreement": float(np.mean(pair_within_one)),
                "joint_ordinal_score": float(np.mean(pair_joint_score)),
                "joint_quadratic_weighted_kappa": float(np.nanmean(pair_qwk_joint)),
                "both_positive_images_mean_per_pair": float(np.mean(conditional_pair_n)),
                "conditional_severity_score": float(np.nanmean(pair_conditional_score)),
                "conditional_severity_quadratic_weighted_kappa": float(
                    np.nanmean(pair_qwk_conditional)
                ),
            }
        )
    return pd.DataFrame(rows)


def agreement_counts(consensus: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for distortion in DISTORTIONS:
        subset = consensus[consensus["distortion"] == distortion]
        for stratum in LABEL_STRATA:
            count = int((subset["label_stratum"] == stratum).sum())
            rows.append(
                {
                    "distortion": distortion,
                    "agreement_type": "four_class_label",
                    "stratum": stratum,
                    "n": count,
                    "percentage": 100 * count / len(subset),
                }
            )
        for stratum in PRESENCE_STRATA:
            count = int((subset["presence_stratum"] == stratum).sum())
            rows.append(
                {
                    "distortion": distortion,
                    "agreement_type": "binary_presence",
                    "stratum": stratum,
                    "n": count,
                    "percentage": 100 * count / len(subset),
                }
            )
    return pd.DataFrame(rows)


def metrics_by_agreement(
    item_predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    annotators: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for model in MODEL_ORDER:
        model_items = item_predictions[item_predictions["model"] == model]
        for label_stratum in LABEL_STRATA:
            subset = model_items[model_items["label_stratum"] == label_stratum]
            merged = subset[["image_id", "distortion", "predicted_score"]].merge(
                annotations[["image_id", "distortion", "annotator", "human_score"]],
                on=["image_id", "distortion"],
                how="inner",
                validate="one_to_many",
            )
            difference = np.abs(merged["predicted_score"] - merged["human_score"])
            rows.append(
                {
                    "model": model,
                    "label_stratum": label_stratum,
                    "n_image_distortions": len(subset),
                    "joint_rps_score": float(1 - difference.mean() / 3),
                    "exact_agreement": float((difference == 0).mean()),
                    "within_one_agreement": float((difference <= 1).mean()),
                }
            )
    return pd.DataFrame(rows)


def severity_distributions(
    predictions: pd.DataFrame, annotations: pd.DataFrame
) -> pd.DataFrame:
    rows = []
    human_counts = (
        annotations.groupby(["distortion", "human_label"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    for distortion in DISTORTIONS:
        subset = human_counts[human_counts["distortion"] == distortion].set_index("human_label")
        total = int(subset["count"].sum())
        for severity in SEVERITIES:
            count = int(subset["count"].get(severity, 0))
            rows.append(
                {
                    "entity": "Human annotations",
                    "entity_type": "human",
                    "distortion": distortion,
                    "severity": severity,
                    "count": count,
                    "proportion": count / total,
                }
            )
    model_counts = (
        predictions.groupby(["model", "distortion", "predicted_label"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    for model in MODEL_ORDER:
        for distortion in DISTORTIONS:
            subset = model_counts[
                (model_counts["model"] == model) & (model_counts["distortion"] == distortion)
            ].set_index("predicted_label")
            total = int(subset["count"].sum())
            for severity in SEVERITIES:
                count = int(subset["count"].get(severity, 0))
                rows.append(
                    {
                        "entity": model,
                        "entity_type": "model",
                        "distortion": distortion,
                        "severity": severity,
                        "count": count,
                        "proportion": count / total,
                    }
                )
    return pd.DataFrame(rows)


def configure_style() -> tuple[list[Any], list[Any]]:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    severity_colors = list(plt.get_cmap("viridis")(np.linspace(0.08, 0.92, 4)))
    model_colors = list(plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(MODEL_ORDER))))
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return severity_colors, model_colors


def save_figure(fig: Any, base_path: Path) -> None:
    fig.savefig(base_path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base_path.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)


def plot_agreement_counts(counts: pd.DataFrame, output: Path) -> None:
    severity_colors, _ = configure_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    label_subset = counts[counts["agreement_type"] == "four_class_label"]
    presence_subset = counts[counts["agreement_type"] == "binary_presence"]
    for axis, subset, strata, title, colors in (
        (
            axes[0],
            label_subset,
            LABEL_STRATA,
            "Four-class label agreement",
            [severity_colors[3], severity_colors[2], severity_colors[0]],
        ),
        (
            axes[1],
            presence_subset,
            PRESENCE_STRATA,
            "Binary presence agreement",
            [severity_colors[3], severity_colors[0]],
        ),
    ):
        x = np.arange(len(DISTORTIONS))
        bottom = np.zeros(len(DISTORTIONS))
        for stratum, color in zip(strata, colors):
            values = np.array(
                [
                    float(
                        subset[
                            (subset["distortion"] == distortion)
                            & (subset["stratum"] == stratum)
                        ]["percentage"].iloc[0]
                    )
                    for distortion in DISTORTIONS
                ]
            )
            axis.bar(
                x,
                values,
                bottom=bottom,
                label=stratum,
                color=color,
                width=0.72,
                alpha=0.97,
            )
            for index, (value, start) in enumerate(zip(values, bottom)):
                if value >= 7:
                    axis.text(
                        index,
                        start + value / 2,
                        f"{value:.0f}%",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="black",
                    )
            bottom += values
        axis.set_title(title, pad=8)
        axis.set_xticks(x, [DISTORTION_LABELS[d] for d in DISTORTIONS], rotation=25, ha="right")
        axis.set_ylim(0, 100)
        axis.set_xlabel("")
        axis.legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.31),
            ncol=len(strata),
        )
    axes[0].set_ylabel("Images (%)")
    fig.subplots_adjust(bottom=0.31, top=0.95, wspace=0.12)
    save_figure(fig, output / "annotator_agreement_by_distortion")


def plot_metric_heatmaps(metrics: pd.DataFrame, output: Path) -> None:
    configure_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.8))
    panels = (
        ("presence_balanced_accuracy", "Presence balanced accuracy", "viridis", 0, 1, ".2f"),
        ("conditional_severity_rps_score", "Conditional severity score (1−RPS)", "viridis", 0, 1, ".2f"),
        ("conditional_severity_kendall_tau_b", r"Conditional severity Kendall $\tau_b$", "viridis", -1, 1, ".2f"),
        ("conditional_severity_wasserstein", "Conditional severity Wasserstein ↓", "viridis_r", 0, 1, ".2f"),
    )
    for axis, (metric, title, cmap, vmin, vmax, fmt) in zip(axes.flat, panels):
        matrix = metrics.pivot(index="model", columns="distortion", values=metric).reindex(
            index=MODEL_ORDER, columns=DISTORTIONS
        )
        matrix.columns = [DISTORTION_LABELS[column] for column in matrix.columns]
        sns.heatmap(
            matrix,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            linewidths=0.6,
            linecolor="white",
            cbar_kws={"shrink": 0.78},
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.tick_params(axis="x", rotation=25)
        axis.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    save_figure(fig, output / "model_metrics_by_distortion")


def plot_overall_forest(
    overall: pd.DataFrame, intervals: pd.DataFrame, output: Path
) -> None:
    _, model_colors = configure_style()
    metrics = (
        ("presence_balanced_accuracy", "Presence balanced accuracy"),
        ("joint_rps_score", "Joint ordinal score (1−RPS)"),
        ("conditional_severity_rps_score", "Conditional severity score (1−RPS)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), sharey=True)
    y = np.arange(len(MODEL_ORDER))
    for axis, (metric, title) in zip(axes, metrics):
        point = overall.set_index("model").reindex(MODEL_ORDER)[metric].to_numpy(float)
        interval = (
            intervals[intervals["metric"] == metric]
            .set_index("model")
            .reindex(MODEL_ORDER)
        )
        lower = interval["ci_lower"].to_numpy(float)
        upper = interval["ci_upper"].to_numpy(float)
        for index, color in enumerate(model_colors):
            axis.errorbar(
                point[index],
                y[index],
                xerr=[[point[index] - lower[index]], [upper[index] - point[index]]],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=3,
                markersize=6,
                linewidth=1.6,
            )
        axis.set_title(title, fontsize=10.5)
        axis.set_xlim(0, 1)
        axis.set_xlabel("Score")
        if metric == "presence_balanced_accuracy":
            axis.axvline(0.5, color="#777777", linestyle=":", linewidth=1)
    axes[0].set_yticks(y, MODEL_ORDER)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save_figure(fig, output / "model_overall_confidence_intervals")


def plot_distributions(distributions: pd.DataFrame, output: Path) -> None:
    severity_colors, _ = configure_style()
    entities = ("Human annotations", *MODEL_ORDER)
    fig, axes = plt.subplots(1, len(DISTORTIONS), figsize=(16.3, 4.4), sharey=True)
    for axis, distortion in zip(axes, DISTORTIONS):
        subset = distributions[distributions["distortion"] == distortion]
        bottom = np.zeros(len(entities))
        x = np.arange(len(entities))
        for severity, color in zip(SEVERITIES, severity_colors):
            values = np.array(
                [
                    float(
                        subset[
                            (subset["entity"] == entity) & (subset["severity"] == severity)
                        ]["proportion"].iloc[0]
                    )
                    for entity in entities
                ]
            )
            axis.bar(x, values, bottom=bottom, color=color, width=0.72, label=severity.title())
            bottom += values
        axis.set_title(DISTORTION_LABELS[distortion])
        axis.set_xticks(x, ["Humans", "BAGEL", "InternVL", "Mammoth", "S1-Omni", "SenseNova"], rotation=55, ha="right")
        axis.set_ylim(0, 1)
        axis.set_xlabel("")
    axes[0].set_ylabel("Label proportion")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    save_figure(fig, output / "severity_distributions_by_distortion")


def plot_strata_performance(strata: pd.DataFrame, output: Path) -> None:
    _, model_colors = configure_style()
    fig, axis = plt.subplots(figsize=(8.2, 4.8))
    x = np.arange(len(LABEL_STRATA))
    width = 0.18
    for model_index, (model, color) in enumerate(zip(MODEL_ORDER, model_colors)):
        subset = strata[strata["model"] == model].set_index("label_stratum").reindex(LABEL_STRATA)
        positions = x + (model_index - (len(MODEL_ORDER) - 1) / 2) * width
        axis.bar(
            positions,
            subset["joint_rps_score"].to_numpy(float),
            width=width,
            color=color,
            label=model,
        )
    axis.set_xticks(x, LABEL_STRATA)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Joint ordinal score (1−RPS)")
    axis.set_xlabel("Human four-class agreement")
    axis.set_title("Model performance across annotator-agreement strata")
    axis.legend(
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    fig.subplots_adjust(bottom=0.25)
    save_figure(fig, output / "performance_by_agreement_stratum")


def latex_escape(value: Any) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in text)


def ci_text(point: float, metric: str, model: str, intervals: pd.DataFrame) -> str:
    row = intervals[(intervals["model"] == model) & (intervals["metric"] == metric)].iloc[0]
    return f"{point:.3f} [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"


def write_model_summary_table(
    overall: pd.DataFrame, intervals: pd.DataFrame, path: Path
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\caption{Disagreement-aware performance on 1,000 images. Values in brackets are paired image-bootstrap 95\% confidence intervals. Severity coverage is the fraction of human-consensus-positive cases in which the model also predicted presence. $W_1$ is normalized Wasserstein distance (lower is better); all other metrics are higher-is-better.}",
        r"\label{tab:disagreement_aware_overall}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Model & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage & Kendall $\tau_b$ & $W_1\downarrow$ \\",
        r"\midrule",
    ]
    indexed = overall.set_index("model")
    for model in MODEL_ORDER:
        row = indexed.loc[model]
        lines.append(
            " & ".join(
                [
                    latex_escape(model),
                    ci_text(row["presence_balanced_accuracy"], "presence_balanced_accuracy", model, intervals),
                    ci_text(row["joint_rps_score"], "joint_rps_score", model, intervals),
                    ci_text(
                        row["conditional_severity_rps_score"],
                        "conditional_severity_rps_score",
                        model,
                        intervals,
                    ),
                    ci_text(
                        row["severity_detection_coverage"],
                        "severity_detection_coverage",
                        model,
                        intervals,
                    ),
                    f"{row['conditional_severity_kendall_tau_b']:.3f}",
                    f"{row['conditional_severity_wasserstein']:.3f}",
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_distortion_table(metrics: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Disagreement-aware results by distortion. Presence agreement compares each hard model decision with all three binary human labels. Conditional severity is evaluated only for human-consensus-positive cases detected by the model and must therefore be read together with coverage.}",
        r"\label{tab:disagreement_aware_by_distortion}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r"Model & Distortion & Presence agr. & Presence BA & Joint $1-$RPS & Conditional $1-$RPS & Coverage & $\tau_b$ \\",
        r"\midrule",
    ]
    for model_index, model in enumerate(MODEL_ORDER):
        subset = metrics[metrics["model"] == model].set_index("distortion").reindex(DISTORTIONS)
        for distortion_index, distortion in enumerate(DISTORTIONS):
            row = subset.loc[distortion]
            lines.append(
                " & ".join(
                    [
                        latex_escape(model) if distortion_index == 0 else "",
                        latex_escape(DISTORTION_LABELS[distortion]),
                        f"{row['presence_soft_agreement']:.3f}",
                        f"{row['presence_balanced_accuracy']:.3f}",
                        f"{row['joint_rps_score']:.3f}",
                        f"{row['conditional_severity_rps_score']:.3f}",
                        f"{row['severity_detection_coverage']:.3f}",
                        f"{row['conditional_severity_kendall_tau_b']:.3f}",
                    ]
                )
                + r" \\"
            )
        if model_index < len(MODEL_ORDER) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_reliability_table(
    reliability: pd.DataFrame, counts: pd.DataFrame, path: Path
) -> None:
    no_majority = (
        counts[
            (counts["agreement_type"] == "four_class_label")
            & (counts["stratum"] == "No majority")
        ]
        .set_index("distortion")["percentage"]
    )
    presence_split = (
        counts[
            (counts["agreement_type"] == "binary_presence")
            & (counts["stratum"] == "2--1 split")
        ]
        .set_index("distortion")["percentage"]
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.2pt}",
        r"\caption{Inter-annotator reliability on 1,000 images. QWK denotes mean pairwise quadratic-weighted kappa. Conditional severity uses annotator pairs for which both rated the distortion as present.}",
        r"\label{tab:annotator_reliability}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Distortion & Pres. agr. & Pres. split & Fleiss $\kappa$ & No maj. & Sev. score & QWK \\",
        r"\midrule",
    ]
    indexed = reliability.set_index("distortion")
    for distortion in DISTORTIONS:
        row = indexed.loc[distortion]
        lines.append(
            " & ".join(
                [
                    latex_escape(DISTORTION_LABELS[distortion]),
                    f"{row['presence_pairwise_agreement']:.3f}",
                    f"{presence_split[distortion]:.1f}\\%",
                    f"{row['presence_fleiss_kappa']:.3f}",
                    f"{no_majority[distortion]:.1f}\\%",
                    f"{row['conditional_severity_score']:.3f}",
                    f"{row['conditional_severity_quadratic_weighted_kappa']:.3f}",
                ]
            )
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_agreement_counts_table(counts: pd.DataFrame, path: Path) -> None:
    four = counts[counts["agreement_type"] == "four_class_label"]
    presence = counts[counts["agreement_type"] == "binary_presence"]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{Annotation agreement strata. Counts are out of 1,000 images per distortion.}",
        r"\label{tab:annotation_agreement_strata}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Distortion & Unanimous & 2--1 label & No majority & Presence split \\",
        r"\midrule",
    ]
    for distortion in DISTORTIONS:
        label_values = four[four["distortion"] == distortion].set_index("stratum")
        presence_values = presence[presence["distortion"] == distortion].set_index("stratum")
        cells = []
        for stratum in LABEL_STRATA:
            row = label_values.loc[stratum]
            cells.append(f"{int(row['n'])} ({row['percentage']:.1f}\\%)")
        split = presence_values.loc["2--1 split"]
        cells.append(f"{int(split['n'])} ({split['percentage']:.1f}\\%)")
        lines.append(
            " & ".join([latex_escape(DISTORTION_LABELS[distortion]), *cells]) + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_methods_snippet(path: Path, n_bootstrap: int) -> None:
    text = rf"""% Requires: \usepackage{{amsmath,booktabs,graphicx}}
\paragraph{{Disagreement-aware evaluation.}}
We retained all three independent annotations for every image--distortion pair.
For binary distortion detection, a hard model decision was compared with each
annotator separately; the resulting soft agreement is therefore the fraction
of human decisions matched by the model. Sensitivity and specificity were
computed from fractional human-positive and human-negative counts, and their
mean gives balanced accuracy.

For the ordered labels none, low, medium, and high, encoded as $0,1,2,3$, we
report a higher-is-better ordinal score derived from the ranked probability score
\begin{{equation}}
S_{{\mathrm{{joint}}}} = 1 - \frac{{1}}{{3N R}}
\sum_{{i=1}}^N \sum_{{r=1}}^R
\left|\hat y_i-y_{{ir}}\right|,
\end{{equation}}
where $R=3$ annotators. For deterministic predictions this is exactly
$1-\mathrm{{RPS}}$ and assigns linearly decreasing credit with ordinal
distance. We additionally report conditional low/medium/high severity using
the same construction with denominator 2 on human-consensus-positive cases
that the model detected; its coverage is always reported to prevent selective
prediction from appearing artificially strong. Kendall's $\tau_b$ measures
relative image ordering, while normalized Wasserstein distance measures the
difference between aggregate ordinal severity distributions.

Uncertainty intervals are percentile 95\% confidence intervals from
{n_bootstrap:,} paired bootstrap resamples of images. The same resampled image
indices were applied to every distortion and model, preserving within-image
dependence. Primary overall results macro-average the five distortions so that
each distortion contributes equally.
"""
    path.write_text(text, encoding="utf-8")


def write_figure_includes(path: Path) -> None:
    text = r"""% Paths assume that the contents of results/paper_metrics are uploaded
% to an Overleaf folder named paper_metrics.
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper_metrics/figures/model_metrics_by_distortion.pdf}
  \caption{Disagreement-aware model performance by distortion. Conditional severity is evaluated on human-consensus-positive cases detected by each model; Wasserstein distance is lower-is-better.}
  \label{fig:disagreement_aware_metrics}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper_metrics/figures/severity_distributions_by_distortion.pdf}
  \caption{Empirical human annotation and model prediction distributions. Human bars pool the three annotations per image. Distributional similarity is diagnostic and does not replace per-image scoring.}
  \label{fig:severity_distributions}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{paper_metrics/figures/annotator_agreement_by_distortion.pdf}
  \caption{Binary-presence and four-class severity agreement among the three annotators.}
  \label{fig:annotator_agreement}
\end{figure}
"""
    path.write_text(text, encoding="utf-8")


def write_readme(path: Path, n_images: int, n_bootstrap: int) -> None:
    path.write_text(
        f"""# Disagreement-aware paper metrics

This directory was generated by `scripts/analyze_disagreement_aware_metrics.py`.
It evaluates {len(MODEL_ORDER)} selected model/prompt pairs on {n_images:,} images,
five distortions, and all three human annotations.

## Recommended paper artifacts

- Main results: `tables/model_summary.tex`
- Per-distortion supplement: `tables/model_by_distortion.tex`
- Annotation reliability: `tables/annotator_reliability.tex`
- Agreement counts: `tables/agreement_strata.tex`
- Methods text: `tables/metrics_methods.tex`
- Ready-made figure blocks: `tables/figure_includes.tex`
- Main figure: `figures/model_metrics_by_distortion.pdf`
- Human/model distributions: `figures/severity_distributions_by_distortion.pdf`
- Confidence intervals: `figures/model_overall_confidence_intervals.pdf`

The CSV files in `data/` are the numerical source of truth for every table and
plot. Confidence intervals use {n_bootstrap:,} paired image-level bootstrap
replicates. All figures use the viridis family and are exported as both vector
PDF and 300-dpi PNG.

## Interpretation

- `presence_soft_agreement`: fraction of the three human binary decisions
  matched by the model.
- `presence_balanced_accuracy`: mean soft sensitivity and specificity.
- `joint_rps_score`: end-to-end ordinal agreement on none/low/medium/high.
- `conditional_severity_rps_score`: low/medium/high grading among detected,
  human-consensus-positive cases.
- `severity_detection_coverage`: fraction of human-consensus-positive cases
  for which the model predicted presence; always interpret this beside the
  conditional severity score.
- `conditional_severity_kendall_tau_b`: relative severity ordering.
- `conditional_severity_wasserstein`: normalized distribution distance;
  lower is better and it is diagnostic rather than an instance-level metric.

Reproduce with:

```bash
python \
  scripts/analyze_disagreement_aware_metrics.py
```
""",
        encoding="utf-8",
    )


def validate_outputs(
    predictions: pd.DataFrame,
    annotations: pd.DataFrame,
    item_predictions: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    n_images = annotations["image_id"].nunique()
    assert len(predictions) == len(MODEL_ORDER) * n_images * len(DISTORTIONS)
    assert len(item_predictions) == len(predictions)
    assert len(metrics) == len(MODEL_ORDER) * len(DISTORTIONS)
    bounded = [
        "presence_soft_agreement",
        "presence_balanced_accuracy",
        "joint_rps_score",
        "severity_detection_coverage",
        "refpositive_e2e_ordinal_score",
        "conditional_severity_rps_score",
        "conditional_severity_wasserstein",
    ]
    for column in bounded:
        values = metrics[column].dropna()
        if not values.between(0, 1).all():
            raise AssertionError(f"Metric outside [0,1]: {column}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260815)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates")
    output = args.output_dir.resolve()
    data_dir = output / "data"
    figure_dir = output / "figures"
    table_dir = output / "tables"
    for directory in (data_dir, figure_dir, table_dir):
        directory.mkdir(parents=True, exist_ok=True)

    annotations, consensus, annotators = load_annotations(args.annotations.resolve())
    n_images = annotations["image_id"].nunique()
    predictions = load_model_predictions(MODEL_SOURCES, n_images)
    item_predictions = predictions.merge(
        consensus,
        on=["image_id", "distortion"],
        how="inner",
        validate="many_to_one",
    )
    metrics, overall = build_metric_tables(
        predictions, annotations, consensus, annotators
    )
    intervals = bootstrap_intervals(
        predictions,
        annotations,
        consensus,
        annotators,
        args.bootstrap,
        args.seed,
    )
    reliability = interannotator_reliability(annotations, annotators)
    counts = agreement_counts(consensus)
    strata = metrics_by_agreement(item_predictions, annotations, annotators)
    distributions = severity_distributions(predictions, annotations)

    validate_outputs(predictions, annotations, item_predictions, metrics)

    csv_outputs = {
        "selected_model_predictions.csv": predictions,
        "item_level_human_model_data.csv": item_predictions,
        "model_metrics_by_distortion.csv": metrics,
        "model_metrics_overall.csv": overall,
        "bootstrap_confidence_intervals.csv": intervals,
        "interannotator_reliability.csv": reliability,
        "agreement_strata_counts.csv": counts,
        "model_metrics_by_agreement.csv": strata,
        "severity_distributions.csv": distributions,
    }
    for name, frame in csv_outputs.items():
        frame.to_csv(data_dir / name, index=False, float_format="%.6f")

    plot_agreement_counts(counts, figure_dir)
    plot_metric_heatmaps(metrics, figure_dir)
    plot_overall_forest(overall, intervals, figure_dir)
    plot_distributions(distributions, figure_dir)
    plot_strata_performance(strata, figure_dir)

    write_model_summary_table(overall, intervals, table_dir / "model_summary.tex")
    write_distortion_table(metrics, table_dir / "model_by_distortion.tex")
    write_reliability_table(reliability, counts, table_dir / "annotator_reliability.tex")
    write_agreement_counts_table(counts, table_dir / "agreement_strata.tex")
    write_methods_snippet(table_dir / "metrics_methods.tex", args.bootstrap)
    write_figure_includes(table_dir / "figure_includes.tex")
    write_readme(output / "README.md", n_images, args.bootstrap)

    print(f"Wrote disagreement-aware paper analysis to {output}")
    print(f"Images: {n_images:,}; annotators: {', '.join(annotators)}")
    print(f"Models: {', '.join(MODEL_ORDER)}")
    print(f"Bootstrap replicates: {args.bootstrap:,}")
    print("Overall metrics:")
    print(
        overall[
            [
                "model",
                "presence_balanced_accuracy",
                "joint_rps_score",
                "conditional_severity_rps_score",
                "severity_detection_coverage",
                "conditional_severity_kendall_tau_b",
                "conditional_severity_wasserstein",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )


if __name__ == "__main__":
    main()

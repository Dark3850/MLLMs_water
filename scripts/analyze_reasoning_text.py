#!/usr/bin/env python3
"""Analyze the free-text reasoning models write alongside their predictions.

Every distortion-assessment response carries a short per-distortion
``evidence`` string justifying its severity call, and several restoration
runs additionally carry a longer chain-of-thought ``reasoning_text``
explaining the edit plan before the image is generated. Earlier analyses
(`analyze_confidence_calibration.py`, `analyze_disagreement_aware_metrics.py`)
only look at the numbers models report (severity, confidence) -- never at
what they actually *say*. This script asks four straightforward questions:

1. Do models write longer evidence when they are right or when they are
   wrong?
2. Do models hedge (``slight``, ``possibly``, ``hard to tell`` ...) more
   often right before a mistake?
3. Which words show up disproportionately in evidence attached to correct
   vs. incorrect calls?
4. For restoration, does how much a model reasons before editing -- and
   whether its diagnosis was actually right -- relate to how much the
   edited image improved (PSNR/SSIM)?

Outputs are written under ``results/paper_metrics/reasoning`` by default:

* ``data``: CSVs (full grid, browsable samples, word-divergence table)
* ``figures``: matching PDF and 300-dpi PNG figures (viridis, paper style)
* ``README.md``: plain-language write-up of what the numbers show

Reproduce with:
    python scripts/analyze_reasoning_text.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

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
    MODEL_ORDER as CANONICAL_MODEL_ORDER,
    MODEL_SOURCES as CANONICAL_MODEL_SOURCES,
    SEVERITY_SCORE,
    configure_style,
    load_annotations,
    save_figure,
)

REPO_ROOT = SCRIPTS_DIR.parent
DEFAULT_OUTPUT = REPO_ROOT / "results/paper_metrics/reasoning"
SEVERITY_NAME = {value: key for key, value in SEVERITY_SCORE.items()}

# BAGEL is now part of the shared 5-model canonical config (MODEL_SOURCES in
# analyze_disagreement_aware_metrics.py) -- it used to be added here manually
# while still being finalized, but that would now double-count it. Use the
# canonical set as-is.
MODEL_SOURCES = CANONICAL_MODEL_SOURCES
MODEL_ORDER = CANONICAL_MODEL_ORDER

PROMPTS = (
    "P0_direct_baseline",
    "P1_expert_role",
    "P2_physical_rubric",
    "P3_decomposed_checklist",
)
PROMPT_SHORT = dict(zip(PROMPTS, ("P0", "P1", "P2", "P3")))

HEDGE_WORDS_CANDIDATES = (
    "slight", "slightly", "possibly", "possible", "appears", "appear",
    "seems", "seem", "subtle", "faint", "hard to tell", "unclear",
    "might", "may", "could be", "somewhat", "mild", "minor", "likely",
)
# Data-derived: of the 19 candidate hedge words above, only these six are
# each used at least 400 times across 72,769 salient predictions (the next
# most common, "appears", trails at 100 -- a 4x drop). Restricting the
# hedge/no-hedge analysis to exactly these six means they account for the
# full ("100%") hedge vocabulary considered from here on, rather than being
# a subset silently diluted by an unused long tail. See
# hedge_word_breakdown() / hedge_word_breakdown.csv for the full 19-word
# frequency table that justifies this cut.
HEDGE_WORDS = ("slight", "subtle", "faint", "appear", "slightly", "mild")
HEDGE_WORD_MIN_COUNT = 400
CONFIDENT_WORDS = (
    "clear", "clearly", "obvious", "obviously", "strong", "strongly",
    "significant", "definite", "definitely", "evident", "heavy", "severe",
)
CAUTION_WORDS = (
    "preserve", "conservative", "minimal", "avoid", "only", "unchanged",
    "unaffected", "carefully", "gently",
)

STOPWORDS = set(
    """
    a an the of and or to in is are was were be been being this that
    these those it its as at by from no not visible image images water
    color colour surface area region overall scene present presence has
    have shows show seen see visibly there here large small very with
    for so on into over under across around than then also most some
    any all which where when what while due can will would should
    after before between along near far both each either same
    """.split()
)

RESTORATION_RUNS = (
    ("InternVL-U 4B", "internvlu_4b_restoration_benchmark100x4_wandb_v1", "InternVL-U"),
    ("MammothModa2", "mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1", "MammothModa2-Dev"),
    ("S1-Omni-Image 54B", "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1", "S1-Omni-Image"),
    ("SenseNova-U1 8B", "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1", "SenseNova-U1-8B-MoT-SFT"),
    ("BAGEL", "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2", "BAGEL-7B-MoT"),
)
RESTORATION_PROMPTS = (
    "R0_priority_direct",
    "R1_expert_optics",
    "R2_reasoning_guided",
    "R3_conservative_constraints",
)
RESTORATION_METRICS_DIR = REPO_ROOT / "results/evaluation/restoration"

TOKEN_RE = re.compile(r"[a-zA-Z']+")
EXPECTED_IMAGES = 1000
N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20260819


# --------------------------------------------------------------------------
# Assessment (distortion-diagnosis) reasoning
# --------------------------------------------------------------------------


def load_assessment_grid(expected_images: int = EXPECTED_IMAGES) -> pd.DataFrame:
    """Load every (model, prompt, image, distortion) prediction with its evidence text."""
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
                    result = distortion_results.get(distortion) or {}
                    severity = str(result.get("severity", "")).strip().lower()
                    if severity not in SEVERITY_SCORE:
                        raise ValueError(
                            f"Invalid severity {severity!r} for "
                            f"{source.label}/{prompt}/{image_id}/{distortion}"
                        )
                    confidence = result.get("confidence")
                    evidence = str(result.get("evidence") or "").strip()
                    rows.append(
                        {
                            "model": source.label,
                            "prompt_id": prompt,
                            "prompt": PROMPT_SHORT[prompt],
                            "selected_prompt": prompt == source.prompt_id,
                            "image_id": image_id,
                            "distortion": distortion,
                            "distortion_label": DISTORTION_LABELS[distortion],
                            "predicted_label": severity,
                            "predicted_score": SEVERITY_SCORE[severity],
                            "reported_confidence": (
                                float(confidence) if confidence is not None else np.nan
                            ),
                            "evidence": evidence,
                        }
                    )
        for prompt, image_ids in seen.items():
            if len(image_ids) != expected_images:
                raise ValueError(
                    f"Expected {expected_images} images for {source.label}/{prompt}, "
                    f"found {len(image_ids)}"
                )
    grid = pd.DataFrame(rows)
    expected_rows = len(MODEL_SOURCES) * len(PROMPTS) * expected_images * len(DISTORTIONS)
    if len(grid) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, found {len(grid)}")
    return grid


def attach_ground_truth(grid: pd.DataFrame, consensus: pd.DataFrame) -> pd.DataFrame:
    merged = grid.merge(
        consensus[["image_id", "distortion", "human_median_score", "label_stratum"]],
        on=["image_id", "distortion"],
        how="left",
        validate="many_to_one",
    )
    if merged["human_median_score"].isna().any():
        raise ValueError("Missing ground truth for some assessment rows")
    merged["human_median_score"] = merged["human_median_score"].astype(int)
    merged["gt_label"] = merged["human_median_score"].map(SEVERITY_NAME)
    merged["abs_error"] = (merged["predicted_score"] - merged["human_median_score"]).abs()
    merged["correct"] = merged["abs_error"] == 0
    merged["within_one"] = merged["abs_error"] <= 1
    merged["evidence_word_count"] = (
        merged["evidence"].str.split().str.len().fillna(0).astype(int)
    )
    lowered = merged["evidence"].str.lower()
    merged["has_hedge"] = lowered.apply(lambda text: any(word in text for word in HEDGE_WORDS))
    merged["has_confident_language"] = lowered.apply(
        lambda text: any(word in text for word in CONFIDENT_WORDS)
    )
    merged["salient"] = (merged["predicted_score"] > 0) | (merged["human_median_score"] > 0)
    return merged


def tokenize(text: str) -> list[str]:
    return [
        word
        for word in TOKEN_RE.findall(text.lower())
        if word not in STOPWORDS and len(word) > 2
    ]


def word_divergence(evidence_correct: pd.Series, evidence_incorrect: pd.Series, min_count: int = 40) -> pd.DataFrame:
    correct_counts: Counter[str] = Counter()
    incorrect_counts: Counter[str] = Counter()
    for text in evidence_correct:
        correct_counts.update(tokenize(text))
    for text in evidence_incorrect:
        incorrect_counts.update(tokenize(text))
    correct_total = sum(correct_counts.values()) or 1
    incorrect_total = sum(incorrect_counts.values()) or 1
    vocabulary = set(correct_counts) | set(incorrect_counts)
    rows = []
    for word in vocabulary:
        correct_count = correct_counts.get(word, 0)
        incorrect_count = incorrect_counts.get(word, 0)
        if correct_count + incorrect_count < min_count:
            continue
        rate_correct = correct_count / correct_total * 1000
        rate_incorrect = incorrect_count / incorrect_total * 1000
        rows.append(
            {
                "word": word,
                "count_correct": correct_count,
                "count_incorrect": incorrect_count,
                "rate_per_1000_correct": rate_correct,
                "rate_per_1000_incorrect": rate_incorrect,
                "diff_per_1000_incorrect_minus_correct": rate_incorrect - rate_correct,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "diff_per_1000_incorrect_minus_correct", ascending=False
    )


def hedge_word_breakdown(
    evidence_correct: pd.Series,
    evidence_incorrect: pd.Series,
    words: tuple[str, ...] = HEDGE_WORDS_CANDIDATES,
) -> pd.DataFrame:
    """Which specific hedge words actually drive the aggregate hedge-rate gap
    in Finding 02, ranked by how often they're used? Defaults to all 19
    candidate words (the table that justifies restricting HEDGE_WORDS down
    to the core six -- see the HEDGE_WORDS comment above). Matches
    has_hedge's substring semantics, so rows are not mutually exclusive
    (e.g. 'slightly' contains 'slight')."""
    lowered_correct = evidence_correct.str.lower()
    lowered_incorrect = evidence_incorrect.str.lower()
    n_correct = len(lowered_correct) or 1
    n_incorrect = len(lowered_incorrect) or 1
    rows = []
    for word in words:
        count_correct = int(lowered_correct.str.contains(word, regex=False).sum())
        count_incorrect = int(lowered_incorrect.str.contains(word, regex=False).sum())
        if count_correct + count_incorrect == 0:
            continue
        rows.append(
            {
                "word": word,
                "count_correct": count_correct,
                "count_incorrect": count_incorrect,
                "total_count": count_correct + count_incorrect,
                "rate_pct_correct": count_correct / n_correct * 100,
                "rate_pct_incorrect": count_incorrect / n_incorrect * 100,
            }
        )
    return pd.DataFrame(rows).sort_values("total_count", ascending=False)


def plot_hedge_word_breakdown(breakdown: pd.DataFrame, output: Path, top_n: int = len(HEDGE_WORDS)) -> None:
    configure_style()
    cmap = plt.get_cmap("viridis")
    top = breakdown.sort_values("total_count", ascending=False).head(top_n).iloc[::-1]
    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    y = np.arange(len(top))
    height = 0.36
    axis.barh(y + height / 2, top["rate_pct_correct"], height=height, color=cmap(0.12), label="Correct evidence")
    axis.barh(y - height / 2, top["rate_pct_incorrect"], height=height, color=cmap(0.88), label="Incorrect evidence")
    axis.set_yticks(y, top["word"])
    axis.set_xlabel("Share of evidence texts containing this word (%)")
    axis.set_title("The core hedge vocabulary (100% of words considered), by use")
    axis.legend(frameon=False, loc="lower right")
    save_figure(fig, output)


def bootstrap_mean_diff(
    values_a: np.ndarray, values_b: np.ndarray, rng: np.random.Generator, n: int = N_BOOTSTRAP
) -> tuple[float, float, float]:
    """Return (mean_a - mean_b, ci_low, ci_high) via independent bootstrap."""
    if len(values_a) == 0 or len(values_b) == 0:
        return float("nan"), float("nan"), float("nan")
    diffs = np.empty(n)
    for i in range(n):
        sample_a = rng.choice(values_a, size=len(values_a), replace=True)
        sample_b = rng.choice(values_b, size=len(values_b), replace=True)
        diffs[i] = sample_a.mean() - sample_b.mean()
    point = float(values_a.mean() - values_b.mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    return point, float(low), float(high)


def local_model_palette() -> list[Any]:
    """A viridis ramp sized for THIS script's MODEL_ORDER (5 models), since
    the shared ``configure_style().model_colors`` is sized for the 4-model
    canonical config in analyze_disagreement_aware_metrics and silently
    truncates a zip() against a longer MODEL_ORDER here."""
    return list(plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(MODEL_ORDER))))


def hedge_gap_by_prompt(salient: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """For every model x prompt cell, is 'hedges more when correct' a robust pattern
    or an artifact of pooling across prompts?"""
    rows = []
    for model in MODEL_ORDER:
        for prompt in PROMPTS:
            subset = salient[(salient["model"] == model) & (salient["prompt_id"] == prompt)]
            correct_hedge = subset.loc[subset["correct"], "has_hedge"].to_numpy(dtype=float)
            incorrect_hedge = subset.loc[~subset["correct"], "has_hedge"].to_numpy(dtype=float)
            gap, lo, hi = bootstrap_mean_diff(correct_hedge, incorrect_hedge, rng)
            rows.append(
                {
                    "model": model,
                    "prompt_id": prompt,
                    "prompt": PROMPT_SHORT[prompt],
                    "n_correct": len(correct_hedge),
                    "n_incorrect": len(incorrect_hedge),
                    "hedge_gap_pct": gap * 100,
                    "ci_low_pct": lo * 100,
                    "ci_high_pct": hi * 100,
                }
            )
    return pd.DataFrame(rows)


def plot_hedge_gap_by_prompt(gap_table: pd.DataFrame, output: Path) -> None:
    configure_style()
    model_colors = local_model_palette()
    fig, axis = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(len(PROMPTS))
    n_models = len(MODEL_ORDER)
    width = 0.8 / n_models
    for i, (model, color) in enumerate(zip(MODEL_ORDER, model_colors)):
        subset = gap_table[gap_table["model"] == model].set_index("prompt_id").reindex(PROMPTS)
        offsets = x + (i - (n_models - 1) / 2) * width
        gaps = subset["hedge_gap_pct"].to_numpy()
        los = (subset["hedge_gap_pct"] - subset["ci_low_pct"]).to_numpy()
        his = (subset["ci_high_pct"] - subset["hedge_gap_pct"]).to_numpy()
        axis.bar(offsets, gaps, width=width, yerr=[los, his], capsize=2, color=color, label=model, edgecolor="white", linewidth=0.4)
    axis.axhline(0, color="grey", linewidth=0.8)
    axis.set_xticks(x, [PROMPT_SHORT[p] for p in PROMPTS])
    axis.set_ylabel("Hedge-rate gap, correct minus incorrect (pp)")
    axis.set_title("Is 'hedges more when correct' consistent across prompts?")
    axis.legend(frameon=False, fontsize=7.5, ncol=2)
    save_figure(fig, output)


def vocabulary_rate_by_prompt(salient: pd.DataFrame, correct_words: tuple[str, ...], incorrect_words: tuple[str, ...]) -> pd.DataFrame:
    """Do the correct-leaning ('descriptive') and incorrect-leaning ('textbook')
    vocabularies from the pooled word-divergence table concentrate in specific
    prompts? Pooled across models per prompt."""
    rows = []
    for prompt in PROMPTS:
        subset = salient[salient["prompt_id"] == prompt]
        tokens: list[str] = []
        for text in subset["evidence"]:
            tokens.extend(tokenize(text))
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        descriptive_rate = sum(counts.get(w, 0) for w in correct_words) / total * 1000
        textbook_rate = sum(counts.get(w, 0) for w in incorrect_words) / total * 1000
        rows.append(
            {
                "prompt_id": prompt,
                "prompt": PROMPT_SHORT[prompt],
                "n_evidence": len(subset),
                "n_tokens": total,
                "descriptive_rate_per_1000": descriptive_rate,
                "textbook_rate_per_1000": textbook_rate,
            }
        )
    return pd.DataFrame(rows)


def plot_vocabulary_rate_by_prompt(vocab_table: pd.DataFrame, output: Path) -> None:
    _, model_colors = configure_style()
    fig, axis = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(PROMPTS))
    width = 0.36
    ordered = vocab_table.set_index("prompt_id").reindex(PROMPTS)
    axis.bar(x - width / 2, ordered["descriptive_rate_per_1000"], width=width, color=model_colors[0], label="Descriptive words\n(slight, bright, contrast, ...)")
    axis.bar(x + width / 2, ordered["textbook_rate_per_1000"], width=width, color=model_colors[-1], label="Textbook-physics words\n(bending, attenuation, ...)")
    axis.set_xticks(x, [PROMPT_SHORT[p] for p in PROMPTS])
    axis.set_ylabel("Uses per 1,000 evidence words")
    axis.set_title("Does the prompt wording pull evidence toward textbook language?")
    axis.legend(frameon=False, fontsize=8)
    save_figure(fig, output)


def plot_length_vs_correctness(salient: pd.DataFrame, output: Path, rng: np.random.Generator) -> pd.DataFrame:
    severity_colors, model_colors = configure_style()
    fig, axis = plt.subplots(figsize=(9.0, 4.8))
    width = 0.36
    x = np.arange(len(MODEL_ORDER))
    summary_rows = []
    for offset, (correct_flag, color, label) in enumerate(
        ((True, model_colors[0], "Correct"), (False, model_colors[-1], "Incorrect"))
    ):
        means, los, his = [], [], []
        for model in MODEL_ORDER:
            subset = salient[(salient["model"] == model) & (salient["correct"] == correct_flag)]
            values = subset["evidence_word_count"].to_numpy(dtype=float)
            mean = float(values.mean()) if len(values) else float("nan")
            if len(values):
                boot = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            means.append(mean)
            los.append(mean - lo)
            his.append(hi - mean)
            summary_rows.append(
                {
                    "model": model,
                    "correct": correct_flag,
                    "n": len(values),
                    "mean_word_count": mean,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
            )
        axis.bar(
            x + (offset - 0.5) * width,
            means,
            width=width,
            yerr=[los, his],
            capsize=3,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=0.6,
        )
    axis.set_xticks(x, MODEL_ORDER, rotation=15, ha="right")
    axis.set_ylabel("Mean evidence length (words)")
    axis.set_title("Does evidence get longer right before a mistake?")
    axis.legend(frameon=False, title="Prediction was")
    save_figure(fig, output)
    return pd.DataFrame(summary_rows)


def plot_hedge_vs_correctness(salient: pd.DataFrame, output: Path, rng: np.random.Generator) -> pd.DataFrame:
    severity_colors, model_colors = configure_style()
    fig, axis = plt.subplots(figsize=(9.0, 4.8))
    width = 0.36
    x = np.arange(len(MODEL_ORDER))
    summary_rows = []
    for offset, (correct_flag, color, label) in enumerate(
        ((True, model_colors[0], "Correct"), (False, model_colors[-1], "Incorrect"))
    ):
        rates, los, his = [], [], []
        for model in MODEL_ORDER:
            subset = salient[(salient["model"] == model) & (salient["correct"] == correct_flag)]
            values = subset["has_hedge"].to_numpy(dtype=float)
            rate = float(values.mean()) if len(values) else float("nan")
            if len(values):
                boot = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
            else:
                lo = hi = float("nan")
            rates.append(rate * 100)
            los.append((rate - lo) * 100)
            his.append((hi - rate) * 100)
            summary_rows.append(
                {
                    "model": model,
                    "correct": correct_flag,
                    "n": len(values),
                    "hedge_rate_pct": rate * 100,
                    "ci_low_pct": float(lo) * 100,
                    "ci_high_pct": float(hi) * 100,
                }
            )
        axis.bar(
            x + (offset - 0.5) * width,
            rates,
            width=width,
            yerr=[los, his],
            capsize=3,
            color=color,
            label=label,
            edgecolor="white",
            linewidth=0.6,
        )
    axis.set_xticks(x, MODEL_ORDER, rotation=15, ha="right")
    axis.set_ylabel("Evidence containing a hedge word (%)")
    axis.set_title("Do models hedge more right before a mistake?")
    axis.legend(frameon=False, title="Prediction was")
    save_figure(fig, output)
    return pd.DataFrame(summary_rows)


def plot_word_divergence(divergence: pd.DataFrame, output: Path, top_n: int = 12) -> None:
    configure_style()
    wrong_leaning = divergence.head(top_n).iloc[::-1]
    right_leaning = divergence.tail(top_n)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharex=False)
    cmap = plt.get_cmap("viridis")
    axes[0].barh(right_leaning["word"], -right_leaning["diff_per_1000_incorrect_minus_correct"], color=cmap(0.25))
    axes[0].set_title("Words leaning toward CORRECT evidence")
    axes[0].set_xlabel("Extra uses per 1,000 words (correct side)")
    axes[1].barh(wrong_leaning["word"], wrong_leaning["diff_per_1000_incorrect_minus_correct"], color=cmap(0.75))
    axes[1].set_title("Words leaning toward INCORRECT evidence")
    axes[1].set_xlabel("Extra uses per 1,000 words (incorrect side)")
    for axis in axes:
        axis.spines["left"].set_visible(False)
    save_figure(fig, output)


def plot_confidence_vs_length(salient: pd.DataFrame, output: Path) -> pd.DataFrame:
    configure_style()
    model_colors = local_model_palette()
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    correlations = []
    for model, color in zip(MODEL_ORDER, model_colors):
        subset = salient[salient["model"] == model]
        rho, _ = stats.spearmanr(subset["reported_confidence"], subset["evidence_word_count"])
        correlations.append({"model": model, "spearman_rho": float(rho), "n": len(subset)})
        binned = subset.copy()
        binned["confidence_bin"] = pd.cut(binned["reported_confidence"], np.linspace(0, 1, 6))
        means = binned.groupby("confidence_bin", observed=True)["evidence_word_count"].mean()
        centers = [interval.mid for interval in means.index]
        axis.plot(centers, means.to_numpy(), marker="o", color=color, label=model)
    axis.set_xlabel("Reported confidence (binned)")
    axis.set_ylabel("Mean evidence length (words)")
    axis.set_title("Does self-reported confidence track how much a model explains itself?")
    axis.legend(frameon=False, fontsize=8)
    save_figure(fig, output)
    return pd.DataFrame(correlations)


def word_count_by_model(merged: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Is evidence length roughly constant across models, or does it vary
    significantly? Uses every prediction (not just salient ones), since
    verbosity is a property of the model's writing style, not of whether a
    distortion happened to be present. Kruskal-Wallis (non-parametric, since
    word counts are skewed count data) tests the omnibus null that all five
    models draw from the same distribution."""
    summary_rows = []
    groups = []
    for model in MODEL_ORDER:
        values = merged.loc[merged["model"] == model, "evidence_word_count"].to_numpy()
        groups.append(values)
        summary_rows.append(
            {
                "model": model,
                "n": len(values),
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "std": float(values.std()),
                "q25": float(np.percentile(values, 25)),
                "q75": float(np.percentile(values, 75)),
            }
        )
    h_statistic, p_value = stats.kruskal(*groups)
    test = {"h_statistic": float(h_statistic), "dof": len(groups) - 1, "p_value": float(p_value)}
    return pd.DataFrame(summary_rows), test


def plot_word_count_by_model(merged: pd.DataFrame, test: dict[str, float], output: Path) -> None:
    configure_style()
    model_colors = local_model_palette()
    fig, axis = plt.subplots(figsize=(7.6, 4.6))
    data = [merged.loc[merged["model"] == m, "evidence_word_count"].to_numpy() for m in MODEL_ORDER]
    box = axis.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops={"color": "white"})
    for patch, color in zip(box["boxes"], model_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.9)
    axis.set_xticks(range(1, len(MODEL_ORDER) + 1), MODEL_ORDER, rotation=15, ha="right")
    axis.set_ylabel("Evidence length (words)")
    p_display = "< 0.001" if test["p_value"] < 0.001 else f"= {test['p_value']:.3f}"
    axis.set_title(
        f"Is evidence length the same across models?\nKruskal-Wallis H={test['h_statistic']:.0f}, "
        f"df={test['dof']}, p {p_display}"
    )
    save_figure(fig, output)


def hedge_severity_association(
    salient: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Two questions: (1) overall, is using a hedge word associated with
    which severity label gets predicted, or with whether the call is
    correct, more than chance would suggest (chi-square tests of
    independence)? (2) per hedge word, does its own predicted-severity
    distribution differ from the all-salient-predictions baseline (one
    chi-square goodness-of-fit test per word, Bonferroni-corrected for the
    six words tested)? This is deliberately about the model's *predicted*
    label, not the ground truth -- it asks what the model says when it
    hedges, not whether that was right (finding 2 already covers that)."""
    severities = list(SEVERITY_SCORE.keys())

    severity_table = pd.crosstab(salient["has_hedge"], salient["predicted_label"])
    chi2_sev, p_sev, dof_sev, _ = stats.chi2_contingency(severity_table)
    n = int(severity_table.to_numpy().sum())
    cramers_v_sev = float(np.sqrt(chi2_sev / (n * (min(severity_table.shape) - 1))))

    correct_table = pd.crosstab(salient["has_hedge"], salient["correct"])
    chi2_correct, p_correct, dof_correct, _ = stats.chi2_contingency(correct_table)
    cramers_v_correct = float(np.sqrt(chi2_correct / n))

    overall = {
        "hedge_vs_predicted_severity": {
            "chi2": float(chi2_sev), "dof": int(dof_sev), "p_value": float(p_sev),
            "cramers_v": cramers_v_sev, "n": n,
        },
        "hedge_vs_correctness": {
            "chi2": float(chi2_correct), "dof": int(dof_correct), "p_value": float(p_correct),
            "cramers_v": cramers_v_correct, "n": n,
        },
    }

    baseline_counts = salient["predicted_label"].value_counts().reindex(severities).fillna(0.0)
    baseline_total = float(baseline_counts.sum())
    baseline_props = baseline_counts / baseline_total

    lowered = salient["evidence"].str.lower()
    rows = [
        {
            "word": "(baseline: all salient predictions)",
            "n": int(baseline_total),
            **{f"pct_{s}": float(baseline_props[s] * 100) for s in severities},
            "chi2": float("nan"),
            "p_value": float("nan"),
            "p_value_bonferroni": float("nan"),
        }
    ]
    for word in HEDGE_WORDS:
        subset = salient.loc[lowered.str.contains(word, regex=False)]
        if subset.empty:
            continue
        observed = subset["predicted_label"].value_counts().reindex(severities).fillna(0.0)
        expected = baseline_props * len(subset)
        chi2_word, p_word = stats.chisquare(observed.to_numpy(), expected.to_numpy())
        rows.append(
            {
                "word": word,
                "n": len(subset),
                **{f"pct_{s}": float(observed[s] / len(subset) * 100) for s in severities},
                "chi2": float(chi2_word),
                "p_value": float(p_word),
                "p_value_bonferroni": float(min(p_word * len(HEDGE_WORDS), 1.0)),
            }
        )
    return pd.DataFrame(rows), overall


def plot_hedge_severity_distribution(per_word: pd.DataFrame, output: Path) -> None:
    configure_style()
    severities = list(SEVERITY_SCORE.keys())
    colors = [plt.get_cmap("viridis")(v) for v in np.linspace(0.12, 0.88, len(severities))]
    fig, axis = plt.subplots(figsize=(8.2, 5.0))
    labels = [w if w.startswith("(") else w for w in per_word["word"]]
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for severity, color in zip(severities, colors):
        values = per_word[f"pct_{severity}"].to_numpy()
        axis.bar(x, values, bottom=bottom, color=color, label=severity.title(), width=0.62)
        bottom += values
    for xi, p in zip(x[1:], per_word["p_value_bonferroni"].iloc[1:]):
        if p < 0.05:
            axis.text(xi, 102, "*", ha="center", va="bottom", fontsize=13)
    axis.set_ylim(0, 112)
    axis.set_xticks(x, labels, rotation=20, ha="right")
    axis.set_ylabel("Predicted severity (%)")
    axis.set_title("What severity does the model predict when each hedge word is used?\n(* = differs from baseline, Bonferroni p < 0.05)")
    axis.legend(frameon=False, ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save_figure(fig, output)


def sample_for_browser(merged: pd.DataFrame, per_group: int = 60, seed: int = 7) -> pd.DataFrame:
    parts = []
    for (model, distortion), group in merged[merged["selected_prompt"]].groupby(["model", "distortion"]):
        incorrect = group[~group["correct"]]
        hedged = group[group["has_hedge"] & group["correct"]]
        take_incorrect = incorrect.sample(min(len(incorrect), per_group), random_state=seed)
        take_hedged = hedged.sample(min(len(hedged), per_group // 2), random_state=seed)
        remaining_needed = max(0, per_group - len(take_incorrect) - len(take_hedged))
        pool = group.drop(take_incorrect.index).drop(take_hedged.index, errors="ignore")
        take_rest = pool.sample(min(len(pool), remaining_needed), random_state=seed)
        parts.append(pd.concat([take_incorrect, take_hedged, take_rest]))
    return pd.concat(parts).sort_values(["model", "distortion", "image_id"])


# --------------------------------------------------------------------------
# Restoration reasoning
# --------------------------------------------------------------------------


def load_restoration_reasoning() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_label, run_name, metrics_model_label in RESTORATION_RUNS:
        path = REPO_ROOT / f"results/json/{run_name}.jsonl"
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("error") is not None:
                    continue
                prompt_id = str(record.get("prompt_id", ""))
                if prompt_id not in RESTORATION_PROMPTS:
                    continue
                native_reasoning = str(record.get("reasoning_text") or "").strip()
                diagnosis = record.get("diagnosis") or {}
                distortions = diagnosis.get("distortions") or {}
                correction_plan = record.get("correction_plan") or []
                plan_distortions = {step.get("distortion") for step in correction_plan}
                fallback = "; ".join(
                    f"{name}: {info.get('evidence', '').strip()}"
                    for name, info in distortions.items()
                    if name in plan_distortions and info.get("evidence")
                )
                if native_reasoning:
                    reasoning = native_reasoning
                    reasoning_source = "native"
                elif fallback:
                    reasoning = fallback
                    reasoning_source = "assessment_evidence_fallback"
                else:
                    reasoning = ""
                    reasoning_source = "none"
                assessment_metrics = record.get("assessment_metrics") or {}
                lowered = reasoning.lower()
                rows.append(
                    {
                        "model": model_label,
                        "metrics_model_label": metrics_model_label,
                        "run_name": run_name,
                        "prompt_id": prompt_id,
                        "image_id": record.get("image_id"),
                        "dominant_distortion": diagnosis.get("dominant_distortion"),
                        "overall_restoration_need": diagnosis.get("overall_restoration_need"),
                        "reasoning": reasoning,
                        "reasoning_source": reasoning_source,
                        "reasoning_word_count": len(reasoning.split()),
                        "has_caution_language": any(word in lowered for word in CAUTION_WORDS),
                        "diagnosis_exact_accuracy": assessment_metrics.get("exact_accuracy"),
                        "diagnosis_within_one_accuracy": assessment_metrics.get("within_one_accuracy"),
                        "diagnosis_severity_mae": assessment_metrics.get("severity_mae"),
                        "gt_active_distortions": assessment_metrics.get("gt_active_distortions"),
                    }
                )
    return pd.DataFrame(rows)


def load_restoration_quality() -> pd.DataFrame:
    frames = []
    for _, run_name, _ in RESTORATION_RUNS:
        path = RESTORATION_METRICS_DIR / run_name / "restoration_metrics_per_image.csv"
        frame = pd.read_csv(path)
        frame = frame[~frame["prompt_id"].isin(("SOURCE", "GT"))].copy()
        frame["run_name"] = run_name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def build_restoration_table() -> pd.DataFrame:
    reasoning = load_restoration_reasoning()
    quality = load_restoration_quality()[
        [
            "run_name",
            "prompt_id",
            "image_id",
            "psnr_improvement",
            "ssim_improvement",
            "ms_ssim_improvement",
            "lpips_improvement",
        ]
    ]
    merged = reasoning.merge(
        quality, on=["run_name", "prompt_id", "image_id"], how="left", validate="one_to_one"
    )
    if merged["psnr_improvement"].isna().any():
        missing = merged[merged["psnr_improvement"].isna()]
        raise ValueError(f"Missing restoration-quality rows for {len(missing)} entries")
    return merged


def plot_restoration_length_vs_psnr(table: pd.DataFrame, output: Path) -> pd.DataFrame:
    configure_style()
    color_map = dict(zip(MODEL_ORDER, local_model_palette()))
    native = table[table["reasoning_source"] == "native"]
    fig, axis = plt.subplots(figsize=(7.4, 5.0))
    correlations = []
    for model in [m for m in MODEL_ORDER if m in set(native["model"])]:
        color = color_map[model]
        subset = native[native["model"] == model]
        if len(subset) < 3:
            continue
        axis.scatter(
            subset["reasoning_word_count"], subset["psnr_improvement"], s=18, alpha=0.55, color=color, label=model
        )
        rho, p_value = stats.spearmanr(subset["reasoning_word_count"], subset["psnr_improvement"])
        correlations.append(
            {"model": model, "n": len(subset), "spearman_rho": float(rho), "p_value": float(p_value)}
        )
    axis.set_xlabel("Reasoning length before editing (words)")
    axis.set_ylabel("PSNR improvement (dB)")
    axis.set_title("Does reasoning more before editing produce a better restoration?")
    axis.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    axis.legend(frameon=False, fontsize=8)
    save_figure(fig, output)
    return pd.DataFrame(correlations)


def plot_restoration_diagnosis_accuracy(table: pd.DataFrame, output: Path, rng: np.random.Generator) -> pd.DataFrame:
    _, model_colors = configure_style()
    scored = table.dropna(subset=["diagnosis_exact_accuracy"]).copy()
    median = scored["diagnosis_exact_accuracy"].median()
    scored["diagnosis_bucket"] = np.where(
        scored["diagnosis_exact_accuracy"] >= median, "Diagnosis ≥ median accuracy", "Diagnosis < median accuracy"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), sharex=True)
    summary_rows = []
    for axis, metric, title in zip(
        axes, ("psnr_improvement", "ssim_improvement"), ("PSNR improvement (dB)", "SSIM improvement")
    ):
        buckets = ["Diagnosis < median accuracy", "Diagnosis ≥ median accuracy"]
        means, los, his = [], [], []
        for bucket in buckets:
            values = scored.loc[scored["diagnosis_bucket"] == bucket, metric].to_numpy(dtype=float)
            mean = float(values.mean())
            boot = rng.choice(values, size=(N_BOOTSTRAP, len(values)), replace=True).mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            means.append(mean)
            los.append(mean - lo)
            his.append(hi - mean)
            summary_rows.append(
                {
                    "metric": metric,
                    "bucket": bucket,
                    "n": len(values),
                    "mean": mean,
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                }
            )
        axis.bar(buckets, means, yerr=[los, his], capsize=4, color=[model_colors[0], model_colors[-1]])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=12)
    fig.suptitle("Restoring the image after a more accurate diagnosis")
    save_figure(fig, output)
    return pd.DataFrame(summary_rows)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    output = DEFAULT_OUTPUT
    data_dir = output / "data"
    figures_dir = output / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(BOOTSTRAP_SEED)

    print(f"Loading assessment grid ({len(MODEL_ORDER)} models x 4 prompts x 1,000 images x 5 distortions)...")
    grid = load_assessment_grid()
    _, consensus, _ = load_annotations(DEFAULT_ANNOTATIONS)
    merged = attach_ground_truth(grid, consensus)
    merged.to_csv(data_dir / "assessment_reasoning_full.csv", index=False)
    print(f"  wrote {len(merged):,} rows -> assessment_reasoning_full.csv")

    salient = merged[merged["salient"]].copy()
    print(f"  {len(salient):,} rows are 'salient' (model or human said something was present)")

    length_summary = plot_length_vs_correctness(salient, figures_dir / "evidence_length_vs_correctness", rng)
    length_summary.to_csv(data_dir / "evidence_length_vs_correctness.csv", index=False)

    hedge_summary = plot_hedge_vs_correctness(salient, figures_dir / "hedging_vs_correctness", rng)
    hedge_summary.to_csv(data_dir / "hedging_vs_correctness.csv", index=False)

    hedge_words_breakdown = hedge_word_breakdown(
        salient.loc[salient["correct"], "evidence"], salient.loc[~salient["correct"], "evidence"]
    )
    hedge_words_breakdown.to_csv(data_dir / "hedge_word_breakdown_all_candidates.csv", index=False)
    hedge_words_core = hedge_words_breakdown[hedge_words_breakdown["word"].isin(HEDGE_WORDS)]
    hedge_words_core.to_csv(data_dir / "hedge_word_breakdown.csv", index=False)
    plot_hedge_word_breakdown(hedge_words_core, figures_dir / "hedge_word_breakdown")
    print(
        f"  hedge vocabulary restricted to {len(HEDGE_WORDS)} core words "
        f"(>= {HEDGE_WORD_MIN_COUNT} uses each) out of {len(HEDGE_WORDS_CANDIDATES)} candidates"
    )

    divergence = word_divergence(
        salient.loc[salient["correct"], "evidence"], salient.loc[~salient["correct"], "evidence"]
    )
    divergence.to_csv(data_dir / "assessment_word_divergence.csv", index=False)
    plot_word_divergence(divergence, figures_dir / "assessment_word_divergence")

    top_n_vocab = 10
    correct_words = tuple(divergence.sort_values("diff_per_1000_incorrect_minus_correct").head(top_n_vocab)["word"])
    incorrect_words = tuple(
        divergence.sort_values("diff_per_1000_incorrect_minus_correct", ascending=False).head(top_n_vocab)["word"]
    )
    print(f"  descriptive (correct-leaning) words: {correct_words}")
    print(f"  textbook (incorrect-leaning) words: {incorrect_words}")

    confidence_corr = plot_confidence_vs_length(salient, figures_dir / "confidence_vs_evidence_length")
    confidence_corr.to_csv(data_dir / "confidence_vs_evidence_length_correlation.csv", index=False)

    print("Evidence-length-by-model test (Kruskal-Wallis, all predictions)...")
    word_count_summary, word_count_test = word_count_by_model(merged)
    word_count_summary.to_csv(data_dir / "evidence_word_count_by_model.csv", index=False)
    pd.DataFrame([word_count_test]).to_csv(data_dir / "evidence_word_count_kruskal_test.csv", index=False)
    plot_word_count_by_model(merged, word_count_test, figures_dir / "evidence_word_count_by_model")
    print(f"  H={word_count_test['h_statistic']:.1f}, df={word_count_test['dof']}, p={word_count_test['p_value']:.3g}")

    print("Hedge-word / predicted-severity association tests...")
    hedge_severity_table, hedge_severity_overall = hedge_severity_association(salient)
    hedge_severity_table.to_csv(data_dir / "hedge_severity_association.csv", index=False)
    pd.DataFrame(hedge_severity_overall).T.to_csv(data_dir / "hedge_severity_overall_tests.csv")
    plot_hedge_severity_distribution(hedge_severity_table, figures_dir / "hedge_severity_distribution")
    for name, result in hedge_severity_overall.items():
        print(
            f"  {name}: chi2={result['chi2']:.1f}, df={result['dof']}, "
            f"p={result['p_value']:.3g}, Cramer's V={result['cramers_v']:.3f}"
        )

    print("Per-prompt robustness checks...")
    hedge_gap_table = hedge_gap_by_prompt(salient, rng)
    hedge_gap_table.to_csv(data_dir / "hedge_gap_by_prompt.csv", index=False)
    plot_hedge_gap_by_prompt(hedge_gap_table, figures_dir / "hedge_gap_by_prompt")

    vocab_table = vocabulary_rate_by_prompt(salient, correct_words, incorrect_words)
    vocab_table.to_csv(data_dir / "vocabulary_rate_by_prompt.csv", index=False)
    plot_vocabulary_rate_by_prompt(vocab_table, figures_dir / "vocabulary_rate_by_prompt")

    browser_sample = sample_for_browser(merged)
    browser_sample.to_csv(data_dir / "assessment_reasoning_sample.csv", index=False)
    print(f"  wrote {len(browser_sample):,} rows -> assessment_reasoning_sample.csv (browsable subset)")

    print("Loading restoration reasoning + quality metrics...")
    restoration_table = build_restoration_table()
    restoration_table.to_csv(data_dir / "restoration_reasoning.csv", index=False)
    print(f"  wrote {len(restoration_table):,} rows -> restoration_reasoning.csv")
    print(restoration_table.groupby(["model", "reasoning_source"]).size())

    restoration_length_corr = plot_restoration_length_vs_psnr(
        restoration_table, figures_dir / "restoration_reasoning_length_vs_psnr"
    )
    restoration_length_corr.to_csv(data_dir / "restoration_reasoning_length_correlation.csv", index=False)

    restoration_bucket_summary = plot_restoration_diagnosis_accuracy(
        restoration_table, figures_dir / "restoration_diagnosis_accuracy_vs_quality", rng
    )
    restoration_bucket_summary.to_csv(data_dir / "restoration_diagnosis_accuracy_vs_quality.csv", index=False)

    print("Done. See results/paper_metrics/reasoning/ for data, figures, and README.md")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Select accurately assessed distorted images for InternVL-U restoration."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DISTORTIONS = [
    "sun_glint",
    "refraction",
    "caustics",
    "turbidity",
    "light_absorption",
]
SEVERITY_SCORES = {"none": 0, "low": 1, "medium": 2, "high": 3}
BASE_PRIORITIES = {
    "sun_glint": 5,
    "refraction": 4,
    "caustics": 3,
    "turbidity": 3,
    "light_absorption": 2,
}
DEFAULT_RESULTS = Path(
    "results/json/internvlu_4b_dev100_wandb_offline_v2.jsonl"
)
DEFAULT_COMPARISONS = Path(
    "results/evaluation/"
    "internvlu_4b_dev100_wandb_offline_v2_gt_comparisons.csv"
)
DEFAULT_OUTPUT = Path("experiments/internvlu_restoration_top10.json")


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Expected an object at {path}:{line_number}")
            records.append(value)
    return records


def load_comparisons(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build_priority_plan(
    diagnosis: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    assessments = diagnosis.get("distortions")
    if not isinstance(assessments, dict):
        raise ValueError("Assessment has no distortions object.")

    scores: dict[str, float] = {}
    plan: list[dict[str, Any]] = []
    for distortion in DISTORTIONS:
        item = assessments.get(distortion)
        if not isinstance(item, dict):
            raise ValueError(f"Assessment is missing {distortion}.")
        severity = str(item.get("severity", "")).lower()
        if severity not in SEVERITY_SCORES:
            raise ValueError(f"Invalid severity for {distortion}: {severity!r}")
        confidence = float(item.get("confidence", 0.0))
        confidence = min(1.0, max(0.0, confidence))
        score = BASE_PRIORITIES[distortion] * SEVERITY_SCORES[severity] * confidence
        scores[distortion] = round(score, 6)
        if score > 0:
            plan.append(
                {
                    "distortion": distortion,
                    "severity": severity,
                    "confidence": confidence,
                    "base_priority": BASE_PRIORITIES[distortion],
                    "severity_score": SEVERITY_SCORES[severity],
                    "correction_score": round(score, 6),
                }
            )

    plan.sort(
        key=lambda item: (
            -item["correction_score"],
            -item["base_priority"],
            DISTORTIONS.index(item["distortion"]),
        )
    )
    for rank, item in enumerate(plan, start=1):
        item["rank"] = rank
    return plan, scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--comparisons", type=Path, default=DEFAULT_COMPARISONS)
    parser.add_argument("--prompt-id", default="P3_decomposed_checklist")
    parser.add_argument("--repeat-index", type=int, default=1)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--allow-clean",
        action="store_true",
        help="Allow images with no active ground-truth distortion.",
    )
    parser.add_argument(
        "--allow-empty-plan",
        action="store_true",
        help="Allow assessments whose P*S*C restoration plan is empty.",
    )
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.repeat_index < 1:
        parser.error("--repeat-index must be positive")
    return args


def main() -> None:
    args = parse_args()
    results_path = project_path(args.results)
    comparisons_path = project_path(args.comparisons)
    output_path = project_path(args.output)
    if not results_path.is_file():
        raise FileNotFoundError(results_path)
    if not comparisons_path.is_file():
        raise FileNotFoundError(comparisons_path)

    matching_records: dict[str, dict[str, Any]] = {}
    selected_model: str | None = None
    for record in load_records(results_path):
        if record.get("prompt_id") != args.prompt_id:
            continue
        if int(record.get("repeat_index", 1)) != args.repeat_index:
            continue
        if record.get("error"):
            continue
        image_id = str(record.get("image_id", ""))
        if not image_id:
            continue
        if image_id in matching_records:
            raise ValueError(
                f"Duplicate assessment for {image_id}, prompt={args.prompt_id}, "
                f"repeat={args.repeat_index}."
            )
        matching_records[image_id] = record
        selected_model = str(record.get("model", ""))

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in load_comparisons(comparisons_path):
        if row.get("prompt_id") != args.prompt_id:
            continue
        if int(row.get("repeat_index", 1)) != args.repeat_index:
            continue
        grouped[row["image_id"]].append(row)

    candidates: list[dict[str, Any]] = []
    for image_id, rows in grouped.items():
        record = matching_records.get(image_id)
        if record is None:
            continue
        if len(rows) != len(DISTORTIONS):
            raise ValueError(
                f"Expected {len(DISTORTIONS)} comparison rows for {image_id}; "
                f"found {len(rows)}."
            )
        by_distortion = {row["distortion"]: row for row in rows}
        if set(by_distortion) != set(DISTORTIONS):
            raise ValueError(f"Unexpected distortion rows for {image_id}.")

        diagnosis = record.get("parsed_response")
        if not isinstance(diagnosis, dict):
            continue
        correction_plan, correction_scores = build_priority_plan(diagnosis)
        gt_severities = {
            distortion: by_distortion[distortion]["gt_severity"]
            for distortion in DISTORTIONS
        }
        gt_active_count = sum(
            SEVERITY_SCORES.get(severity, 0) > 0
            for severity in gt_severities.values()
        )
        if not args.allow_clean and gt_active_count == 0:
            continue
        if not args.allow_empty_plan and not correction_plan:
            continue

        exact_matches = sum(int(row["exact_match"]) for row in rows)
        within_one_matches = sum(int(row["within_one"]) for row in rows)
        severity_mae = sum(float(row["absolute_error"]) for row in rows) / len(rows)
        image_path = project_path(Path(str(record["image_path"])))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        candidates.append(
            {
                "image_id": image_id,
                "image_path": portable_path(image_path),
                "assessment_prompt_id": args.prompt_id,
                "assessment_repeat_index": args.repeat_index,
                "assessment_metrics": {
                    "exact_matches": exact_matches,
                    "exact_accuracy": round(exact_matches / len(rows), 6),
                    "within_one_matches": within_one_matches,
                    "within_one_accuracy": round(within_one_matches / len(rows), 6),
                    "severity_mae": round(severity_mae, 6),
                    "gt_active_distortions": gt_active_count,
                },
                "ground_truth_severities_selection_only": gt_severities,
                "diagnosis": diagnosis,
                "correction_scores": correction_scores,
                "correction_plan": correction_plan,
                "max_correction_score": max(correction_scores.values()),
                "total_correction_score": round(sum(correction_scores.values()), 6),
            }
        )

    candidates.sort(
        key=lambda item: (
            -item["assessment_metrics"]["exact_matches"],
            -item["assessment_metrics"]["within_one_matches"],
            item["assessment_metrics"]["severity_mae"],
            -item["max_correction_score"],
            -item["total_correction_score"],
            item["image_id"],
        )
    )
    selected = candidates[: args.limit]
    if len(selected) < args.limit:
        raise ValueError(
            f"Only {len(selected)} eligible images are available; requested {args.limit}."
        )
    for rank, item in enumerate(selected, start=1):
        item["selection_rank"] = rank

    manifest = {
        "schema_version": 1,
        "selection_name": "internvlu_restoration_top10",
        "source_results": portable_path(results_path),
        "source_gt_comparisons": portable_path(comparisons_path),
        "assessment_model": selected_model,
        "assessment_prompt_id": args.prompt_id,
        "assessment_repeat_index": args.repeat_index,
        "selection_rule": [
            "Require at least one active ground-truth distortion unless --allow-clean is set.",
            "Require at least one positive P*S*C correction score unless --allow-empty-plan is set.",
            "Rank by exact severity matches descending.",
            "Break ties by within-one matches descending, severity MAE ascending, maximum correction score descending, total correction score descending, then image_id.",
            "Ground truth is used only for image selection and is not inserted into restoration prompts.",
        ],
        "priority_scoring": {
            "formula": "correction_score = base_priority * severity_score * confidence",
            "base_priority": BASE_PRIORITIES,
            "severity_score": SEVERITY_SCORES,
        },
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "images": selected,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Selected {len(selected)} of {len(candidates)} eligible images.")
    for item in selected:
        metrics = item["assessment_metrics"]
        order = ", ".join(
            f'{entry["distortion"]}:{entry["correction_score"]:.2f}'
            for entry in item["correction_plan"]
        )
        print(
            f'{item["selection_rank"]:02d}. {item["image_id"]} | '
            f'exact={metrics["exact_matches"]}/5 | '
            f'within1={metrics["within_one_matches"]}/5 | '
            f'MAE={metrics["severity_mae"]:.3f} | {order}'
        )
    print(f"Manifest saved to: {portable_path(output_path)}")


if __name__ == "__main__":
    main()

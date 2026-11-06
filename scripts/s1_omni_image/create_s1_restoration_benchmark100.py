#!/usr/bin/env python3
"""Attach S1 diagnoses and correction plans to the shared restoration100 set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
INTERN_SCRIPTS = REPO_ROOT / "scripts" / "intern"
sys.path.insert(0, str(INTERN_SCRIPTS))

from select_restoration_images import (  # noqa: E402
    BASE_PRIORITIES,
    DISTORTIONS,
    SEVERITY_SCORES,
    build_priority_plan,
)


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_assessments(
    path: Path, prompt_id: str, repeat_index: int
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if (
                record.get("prompt_id") != prompt_id
                or int(record.get("repeat_index", 1)) != repeat_index
            ):
                continue
            if record.get("error") or not isinstance(
                record.get("parsed_response"), dict
            ):
                raise ValueError(
                    f"Invalid selected assessment at {path}:{line_number}"
                )
            image_id = str(record["image_id"])
            if image_id in selected:
                raise ValueError(f"Duplicate assessment for {image_id}/{prompt_id}")
            selected[image_id] = record
    return selected


def assessment_metrics(
    diagnosis: dict[str, Any], ground_truth: dict[str, str]
) -> dict[str, Any]:
    exact = 0
    within_one = 0
    absolute_error = 0
    for distortion in DISTORTIONS:
        predicted = str(diagnosis["distortions"][distortion]["severity"]).lower()
        actual = ground_truth[distortion].lower()
        delta = abs(SEVERITY_SCORES[predicted] - SEVERITY_SCORES[actual])
        exact += int(delta == 0)
        within_one += int(delta <= 1)
        absolute_error += delta
    return {
        "exact_matches": exact,
        "exact_accuracy": round(exact / len(DISTORTIONS), 6),
        "within_one_matches": within_one,
        "within_one_accuracy": round(within_one / len(DISTORTIONS), 6),
        "severity_mae": round(absolute_error / len(DISTORTIONS), 6),
        "gt_active_distortions": sum(
            SEVERITY_SCORES[value.lower()] > 0
            for value in ground_truth.values()
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-csv",
        type=Path,
        default=Path("experiments/restoration_benchmark100.csv"),
    )
    parser.add_argument(
        "--assessments",
        type=Path,
        default=Path("results/json/s1_omni_image_54b_full1000_v1.jsonl"),
    )
    parser.add_argument("--assessment-prompt-id", default="P1_expert_role")
    parser.add_argument("--assessment-repeat-index", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/s1_omni_image_restoration_benchmark100.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = project_path(args.benchmark_csv)
    assessment_path = project_path(args.assessments)
    output_path = project_path(args.output)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 100 or len({row["image_id"] for row in rows}) != 100:
        raise ValueError("The shared restoration benchmark must contain 100 images.")

    assessments = load_assessments(
        assessment_path,
        args.assessment_prompt_id,
        args.assessment_repeat_index,
    )
    manifest_images: list[dict[str, Any]] = []
    for row in rows:
        image_id = row["image_id"]
        if image_id not in assessments:
            raise ValueError(f"Missing S1 assessment for benchmark image {image_id}")
        input_path = project_path(Path(row["image_path"]))
        gt_path = project_path(Path(row["gt_path"]))
        if not input_path.is_file() or not gt_path.is_file():
            raise FileNotFoundError(f"Missing input/GT pair for {image_id}")
        if sha256(input_path) != row["input_sha256"]:
            raise ValueError(f"Input checksum mismatch for {image_id}")
        if sha256(gt_path) != row["gt_sha256"]:
            raise ValueError(f"GT checksum mismatch for {image_id}")

        assessment = assessments[image_id]
        diagnosis = assessment["parsed_response"]
        correction_plan, correction_scores = build_priority_plan(diagnosis)
        gt_severities = {
            distortion: row[distortion].lower() for distortion in DISTORTIONS
        }
        manifest_images.append(
            {
                "image_id": image_id,
                "image_path": portable_path(input_path),
                "ground_truth_path": portable_path(gt_path),
                "input_sha256": row["input_sha256"],
                "ground_truth_sha256": row["gt_sha256"],
                "source": row["source"],
                "source_rank": int(row["source_rank"]),
                "selection_rank": int(row["selection_rank"]),
                "assessment_prompt_id": args.assessment_prompt_id,
                "assessment_repeat_index": args.assessment_repeat_index,
                "assessment_metrics": assessment_metrics(
                    diagnosis, gt_severities
                ),
                "ground_truth_severities_selection_only": gt_severities,
                "diagnosis": diagnosis,
                "correction_scores": correction_scores,
                "correction_plan": correction_plan,
                "max_correction_score": max(correction_scores.values()),
                "total_correction_score": round(
                    sum(correction_scores.values()), 6
                ),
            }
        )

    document = {
        "schema_version": 1,
        "selection_name": "restoration_benchmark100",
        "selection_scope": "Shared fixed benchmark for all restoration models",
        "selection_method": (
            "The pre-existing source-balanced restoration_benchmark100.csv; "
            "S1 assessments affect correction plans only, never image selection."
        ),
        "shared_benchmark_csv": portable_path(csv_path),
        "shared_subset_directory": "data/restoration_benchmark100",
        "assessment_results": portable_path(assessment_path),
        "assessment_results_sha256": sha256(assessment_path),
        "assessment_model": next(iter(assessments.values())).get("model"),
        "assessment_prompt_id": args.assessment_prompt_id,
        "assessment_repeat_index": args.assessment_repeat_index,
        "assessment_prompt_selection_basis": (
            "Lowest severity MAE on the disjoint S1 dev100 split."
        ),
        "dev100_prompt_metrics": {
            "exact_accuracy": 0.384,
            "within_one_accuracy": 0.66,
            "severity_mae": 1.148,
            "macro_f1": 0.32796101832179536,
        },
        "ground_truth_usage": (
            "Stored for post-restoration metrics and selection metadata only; "
            "never inserted into restoration prompts."
        ),
        "source_counts": dict(Counter(row["source"] for row in rows)),
        "priority_scoring": {
            "formula": "correction_score = base_priority * severity_score * confidence",
            "base_priority": BASE_PRIORITIES,
            "severity_score": SEVERITY_SCORES,
        },
        "selected_count": len(manifest_images),
        "empty_correction_plan_count": sum(
            not item["correction_plan"] for item in manifest_images
        ),
        "images": manifest_images,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Images: {len(manifest_images)}")
    print(f"Sources: {document['source_counts']}")
    print(f"Empty correction plans: {document['empty_correction_plan_count']}")
    print(f"Manifest: {portable_path(output_path)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create the shared 50/50, 100-image restoration benchmark.

Selection depends only on dataset source and ground-truth severity marginals.
InternVL-U assessments are attached afterward to build its correction plans;
they do not influence which images enter the shared benchmark.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from select_restoration_images import (
    BASE_PRIORITIES,
    DISTORTIONS,
    SEVERITY_SCORES,
    build_priority_plan,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SEVERITIES = tuple(SEVERITY_SCORES)
# Preserve the canonical spelling used by experiments/*.csv.
SOURCES = ("KAUSTics", "Sea_Undistort")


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
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_csvs(paths: list[Path]) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for raw_path in paths:
        path = project_path(raw_path)
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                image_id = row["image_id"]
                if image_id in rows:
                    raise ValueError(f"Duplicate image_id across source CSVs: {image_id}")
                rows[image_id] = row
    return rows


def pilot_ids(path: Path) -> set[str]:
    document = json.loads(project_path(path).read_text(encoding="utf-8"))
    return {str(item["image_id"]) for item in document["images"]}


def load_assessments(path: Path, prompt_id: str) -> dict[str, dict[str, Any]]:
    assessments: dict[str, dict[str, Any]] = {}
    with project_path(path).open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("prompt_id") != prompt_id or int(record.get("repeat_index", 1)) != 1:
                continue
            if record.get("error"):
                continue
            image_id = str(record["image_id"])
            if image_id in assessments:
                raise ValueError(f"Duplicate assessment for {image_id}/{prompt_id}")
            if not isinstance(record.get("parsed_response"), dict):
                continue
            assessments[image_id] = record
    return assessments


def feature_vector(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(f"{distortion}={row[distortion].lower()}" for distortion in DISTORTIONS)


def stratified_greedy(
    candidates: list[dict[str, str]], count: int, seed: int
) -> list[dict[str, str]]:
    """Match source-specific marginal severity distributions deterministically."""
    if len(candidates) < count:
        raise ValueError(f"Only {len(candidates)} candidates available; need {count}")
    features = [f"{d}={s}" for d in DISTORTIONS for s in SEVERITIES]
    population = Counter(
        feature for row in candidates for feature in feature_vector(row)
    )
    desired = {feature: population[feature] * count / len(candidates) for feature in features}
    rng = random.Random(seed)
    tie_order = list(range(len(candidates)))
    rng.shuffle(tie_order)
    tie_rank = {index: rank for rank, index in enumerate(tie_order)}
    remaining = set(range(len(candidates)))
    selected: list[int] = []
    observed: Counter[str] = Counter()
    for step in range(1, count + 1):
        progress = step / count

        def score(index: int) -> tuple[float, int, str]:
            additions = set(feature_vector(candidates[index]))
            discrepancy = 0.0
            for feature in features:
                next_value = observed[feature] + int(feature in additions)
                target_now = desired[feature] * progress
                # Rare strata receive enough weight not to disappear.
                weight = 1.0 / max(desired[feature], 1.0)
                discrepancy += weight * (next_value - target_now) ** 2
            return discrepancy, tie_rank[index], candidates[index]["image_id"]

        best = min(remaining, key=score)
        remaining.remove(best)
        selected.append(best)
        observed.update(feature_vector(candidates[best]))
    return [candidates[index] for index in selected]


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
            SEVERITY_SCORES[value.lower()] > 0 for value in ground_truth.values()
        ),
    }


def distribution(rows: list[dict[str, str]]) -> dict[str, dict[str, int]]:
    return {
        distortion: dict(
            sorted(Counter(row[distortion].lower() for row in rows).items())
        )
        for distortion in DISTORTIONS
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        action="append",
        default=[
            Path("experiments/prompt_selection_dev.csv"),
            Path("experiments/final_benchmark.csv"),
        ],
    )
    parser.add_argument(
        "--assessments",
        type=Path,
        default=Path("results/json/internvlu_4b_full1000_v1.jsonl"),
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        default=Path("experiments/internvlu_restoration_top10.json"),
    )
    parser.add_argument("--assessment-prompt-id", default="P3_decomposed_checklist")
    parser.add_argument("--per-source", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--subset-dir", type=Path, default=Path("data/restoration_benchmark100")
    )
    parser.add_argument(
        "--benchmark-csv",
        type=Path,
        default=Path("experiments/restoration_benchmark100.csv"),
    )
    parser.add_argument(
        "--intern-manifest",
        type=Path,
        default=Path("experiments/internvlu_restoration_benchmark100.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows = load_csvs(args.dataset_csv)
    excluded = pilot_ids(args.exclude_manifest)
    assessments = load_assessments(args.assessments, args.assessment_prompt_id)
    subset_dir = project_path(args.subset_dir)
    input_dir = subset_dir / "images"
    gt_dir = subset_dir / "gt"
    input_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    selected_by_source: dict[str, list[dict[str, str]]] = {}
    candidate_counts: dict[str, int] = {}
    candidate_distributions: dict[str, dict[str, dict[str, int]]] = {}
    for source_index, source in enumerate(SOURCES):
        candidates = []
        for image_id, row in all_rows.items():
            if row["source"] != source or image_id in excluded:
                continue
            if image_id not in assessments:
                continue
            if not any(SEVERITY_SCORES[row[d].lower()] > 0 for d in DISTORTIONS):
                continue
            input_path = project_path(Path(row["image_path"]))
            gt_path = project_path(Path("data/merged/gt") / f"{image_id}.png")
            if not input_path.is_file() or not gt_path.is_file():
                continue
            candidates.append(row)
        candidates.sort(key=lambda row: row["image_id"])
        candidate_counts[source] = len(candidates)
        candidate_distributions[source] = distribution(candidates)
        selected_by_source[source] = stratified_greedy(
            candidates, args.per_source, args.seed + source_index
        )

    # Alternate sources so a partial/resumed run remains balanced.
    ordered: list[dict[str, str]] = []
    for position in range(args.per_source):
        for source in SOURCES:
            ordered.append(selected_by_source[source][position])

    csv_rows: list[dict[str, Any]] = []
    manifest_images: list[dict[str, Any]] = []
    source_ranks = Counter()
    for selection_rank, row in enumerate(ordered, 1):
        image_id = row["image_id"]
        source = row["source"]
        source_ranks[source] += 1
        source_input = project_path(Path(row["image_path"]))
        source_gt = project_path(Path("data/merged/gt") / f"{image_id}.png")
        copied_input = input_dir / f"{image_id}.png"
        copied_gt = gt_dir / f"{image_id}.png"
        shutil.copy2(source_input, copied_input)
        shutil.copy2(source_gt, copied_gt)
        diagnosis = assessments[image_id]["parsed_response"]
        correction_plan, correction_scores = build_priority_plan(diagnosis)
        gt_severities = {distortion: row[distortion].lower() for distortion in DISTORTIONS}
        metrics = assessment_metrics(diagnosis, gt_severities)
        csv_row: dict[str, Any] = {
            "selection_rank": selection_rank,
            "source_rank": source_ranks[source],
            "image_id": image_id,
            "source": source,
            "image_path": portable_path(copied_input),
            "gt_path": portable_path(copied_gt),
            "input_sha256": sha256(copied_input),
            "gt_sha256": sha256(copied_gt),
        }
        csv_row.update(gt_severities)
        csv_rows.append(csv_row)
        manifest_images.append(
            {
                "image_id": image_id,
                "image_path": portable_path(copied_input),
                "ground_truth_path": portable_path(copied_gt),
                "source": source,
                "source_rank": source_ranks[source],
                "selection_rank": selection_rank,
                "assessment_prompt_id": args.assessment_prompt_id,
                "assessment_repeat_index": 1,
                "assessment_metrics": metrics,
                "ground_truth_severities_selection_only": gt_severities,
                "diagnosis": diagnosis,
                "correction_scores": correction_scores,
                "correction_plan": correction_plan,
                "max_correction_score": max(correction_scores.values()),
                "total_correction_score": round(sum(correction_scores.values()), 6),
            }
        )

    benchmark_path = project_path(args.benchmark_csv)
    benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    with benchmark_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    selected_distributions = {
        source: distribution(selected_by_source[source]) for source in SOURCES
    }
    manifest = {
        "schema_version": 1,
        "selection_name": "restoration_benchmark100",
        "selection_scope": "Shared fixed benchmark for all restoration models",
        "selection_method": (
            "Deterministic source-balanced greedy matching of ground-truth severity "
            "marginals; model assessments do not affect image selection."
        ),
        "seed": args.seed,
        "source_quota": {source: args.per_source for source in SOURCES},
        "excluded_pilot_manifest": portable_path(project_path(args.exclude_manifest)),
        "excluded_pilot_image_ids": sorted(excluded),
        "source_dataset_csvs": [portable_path(project_path(path)) for path in args.dataset_csv],
        "subset_directory": portable_path(subset_dir),
        "candidate_count_by_source": candidate_counts,
        "candidate_severity_distribution": candidate_distributions,
        "selected_severity_distribution": selected_distributions,
        "assessment_results": portable_path(project_path(args.assessments)),
        "assessment_model": next(iter(assessments.values())).get("model"),
        "assessment_prompt_id": args.assessment_prompt_id,
        "assessment_repeat_index": 1,
        "priority_scoring": {
            "formula": "correction_score = base_priority * severity_score * confidence",
            "base_priority": BASE_PRIORITIES,
            "severity_score": SEVERITY_SCORES,
        },
        "selected_count": len(manifest_images),
        "images": manifest_images,
    }
    manifest_path = project_path(args.intern_manifest)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Selected: {len(manifest_images)} images")
    print(f"Source counts: {dict(Counter(row['source'] for row in csv_rows))}")
    print(f"Excluded pilot overlap: {len(excluded & {row['image_id'] for row in csv_rows})}")
    print(f"Benchmark CSV: {portable_path(benchmark_path)}")
    print(f"InternVL manifest: {portable_path(manifest_path)}")
    print(f"Inputs: {portable_path(input_dir)}")
    print(f"Ground truth: {portable_path(gt_dir)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create deterministic prompt-development and held-out benchmark manifests."""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GT = Path("GT_Interface_Estimation/labels/ground_truth_labels.csv")
DEFAULT_DATASET_MANIFEST = Path("data/merged/manifest.csv")
DEFAULT_OUTPUT_DIR = Path("experiments")
DISTORTIONS = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITIES = ["none", "low", "medium", "high"]
SEVERITY_SCORE = {
    severity: index for index, severity in enumerate(SEVERITIES)
}


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def source_from_id(image_id: str) -> str:
    if image_id.endswith("_s"):
        return "Sea_Undistort"
    if image_id.endswith("_k"):
        return "KAUSTics"
    raise ValueError(f"Cannot infer dataset source from image ID: {image_id}")


def load_consensus(gt_path: Path) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with gt_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "image_path"} | set(DISTORTIONS)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Ground-truth CSV is missing: " + ", ".join(sorted(missing))
            )
        for row in reader:
            grouped[str(row["image_id"]).strip()].append(row)

    rows = []
    for image_id, annotations in grouped.items():
        consensus = {}
        for distortion in DISTORTIONS:
            scores = []
            for annotation in annotations:
                severity = str(annotation[distortion]).strip().lower()
                if severity not in SEVERITY_SCORE:
                    raise ValueError(
                        f"Invalid {distortion} label for {image_id}: "
                        f"{severity}"
                    )
                scores.append(SEVERITY_SCORE[severity])
            consensus[distortion] = SEVERITIES[
                int(statistics.median_low(scores))
            ]
        filename = Path(str(annotations[0]["image_path"])).name
        rows.append(
            {
                "image_id": image_id,
                "image_path": (
                    Path("data/merged/images") / filename
                ).as_posix(),
                "source": source_from_id(image_id),
                **consensus,
            }
        )
    return sorted(rows, key=lambda row: row["image_id"])


def load_dataset_features(manifest_path: Path) -> dict[str, list[str]]:
    if not manifest_path.is_file():
        print(
            "Dataset manifest not found; creating the split from source and "
            "manual-label marginals only: "
            f"{manifest_path.relative_to(REPO_ROOT).as_posix()}"
        )
        return {}
    features: dict[str, list[str]] = {}
    with manifest_path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            filename = str(
                row.get("merged_name")
                or row.get("merged_filename")
                or ""
            ).strip()
            if not filename:
                continue
            image_id = Path(filename).stem
            values = []
            category = str(
                row.get("distortion_category")
                or row.get("category")
                or ""
            ).strip()
            if category:
                values.append(f"category={category}")
            for field in (
                "has_light_absorption",
                "has_sun_glint",
                "has_refraction",
            ):
                value = str(row.get(field, "")).strip().lower()
                if value:
                    values.append(f"{field}={value}")
            features[image_id] = values
    return features


def row_features(
    row: dict[str, Any], dataset_features: dict[str, list[str]]
) -> set[str]:
    features = {
        f"{distortion}={row[distortion]}" for distortion in DISTORTIONS
    }
    features.update(dataset_features.get(row["image_id"], []))
    return features


def greedy_balanced_sample(
    rows: list[dict[str, Any]],
    sample_size: int,
    dataset_features: dict[str, list[str]],
    seed: int,
) -> list[dict[str, Any]]:
    """Approximate the source-specific label/subtype marginal distributions."""
    if sample_size >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    candidates = list(rows)
    rng.shuffle(candidates)
    feature_sets = {
        row["image_id"]: row_features(row, dataset_features)
        for row in candidates
    }
    totals = Counter(
        feature
        for row in candidates
        for feature in feature_sets[row["image_id"]]
    )
    targets = {
        feature: count * sample_size / len(candidates)
        for feature, count in totals.items()
    }
    selected = []
    selected_counts: Counter[str] = Counter()

    while len(selected) < sample_size:
        best_index = None
        best_score = None
        for index, row in enumerate(candidates):
            features = feature_sets[row["image_id"]]
            score = 0.0
            for feature, target in targets.items():
                new_count = selected_counts[feature] + (
                    1 if feature in features else 0
                )
                score += ((new_count - target) ** 2) / max(target, 1.0)
            if best_score is None or score < best_score:
                best_score = score
                best_index = index
        chosen = candidates.pop(int(best_index))
        selected.append(chosen)
        selected_counts.update(feature_sets[chosen["image_id"]])
    return selected


def allocate_source_quotas(
    rows: list[dict[str, Any]], development_size: int
) -> dict[str, int]:
    source_counts = Counter(row["source"] for row in rows)
    raw = {
        source: development_size * count / len(rows)
        for source, count in source_counts.items()
    }
    quotas = {source: int(value) for source, value in raw.items()}
    remaining = development_size - sum(quotas.values())
    for source in sorted(
        raw, key=lambda value: raw[value] - quotas[value], reverse=True
    )[:remaining]:
        quotas[source] += 1
    return quotas


def write_manifest(
    path: Path, rows: list[dict[str, Any]], split: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "image_path",
        "source",
        "split",
    ] + DISTORTIONS
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: item["image_id"]):
            writer.writerow({**row, "split": split})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT)
    parser.add_argument(
        "--dataset-manifest", type=Path, default=DEFAULT_DATASET_MANIFEST
    )
    parser.add_argument(
        "--development-size",
        type=int,
        default=100,
        help="Prompt-selection set size (default: 100).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows = load_consensus(project_path(args.gt))
    if not 1 <= args.development_size < len(rows):
        parser.error("development-size must be between 1 and dataset size - 1")
    extra_features = load_dataset_features(
        project_path(args.dataset_manifest)
    )
    quotas = allocate_source_quotas(rows, args.development_size)

    development = []
    for source, quota in sorted(quotas.items()):
        source_rows = [row for row in rows if row["source"] == source]
        development.extend(
            greedy_balanced_sample(
                source_rows,
                quota,
                extra_features,
                args.seed + sum(ord(character) for character in source),
            )
        )
    development_ids = {row["image_id"] for row in development}
    benchmark = [
        row for row in rows if row["image_id"] not in development_ids
    ]

    output_dir = project_path(args.output_dir)
    development_path = output_dir / "prompt_selection_dev.csv"
    benchmark_path = output_dir / "final_benchmark.csv"
    write_manifest(development_path, development, "prompt_selection_dev")
    write_manifest(benchmark_path, benchmark, "final_benchmark")

    print(
        f"Created {len(development)}-image prompt-development and "
        f"{len(benchmark)}-image held-out benchmark manifests."
    )
    print(f"Source quotas: {dict(sorted(quotas.items()))}")
    print(f"Seed: {args.seed}")
    print(f"  {development_path.relative_to(REPO_ROOT).as_posix()}")
    print(f"  {benchmark_path.relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

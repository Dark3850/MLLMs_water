#!/usr/bin/env python3
"""Create per-image majority-vote labels and annotation uncertainty flags."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


DISTORTIONS = (
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
)
VALID_LABELS = {"none", "low", "medium", "high"}


def load_annotations(path: Path) -> tuple[dict[str, list[dict[str, str]]], list[str]]:
    annotations: dict[str, list[dict[str, str]]] = defaultdict(list)
    seen_keys: set[tuple[str, str]] = set()

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "image_path", "annotator", *DISTORTIONS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            annotator = row["annotator"].strip()
            key = (image_id, annotator)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate image/annotator pair at line {line_number}: {key}"
                )
            seen_keys.add(key)

            for distortion in DISTORTIONS:
                label = row[distortion].strip().lower()
                if label not in VALID_LABELS:
                    raise ValueError(
                        f"Invalid {distortion} label {label!r} at line {line_number}"
                    )
                row[distortion] = label
            annotations[image_id].append(row)

    annotators = sorted(
        {row["annotator"].strip() for rows in annotations.values() for row in rows}
    )
    expected_annotators = set(annotators)
    incomplete = []
    for image_id, rows in annotations.items():
        image_annotators = {row["annotator"].strip() for row in rows}
        if image_annotators != expected_annotators:
            incomplete.append(image_id)
        image_paths = {row["image_path"] for row in rows}
        if len(image_paths) != 1:
            raise ValueError(f"Inconsistent image_path values for image {image_id}")

    if incomplete:
        preview = ", ".join(incomplete[:5])
        raise ValueError(
            f"{len(incomplete)} images do not have the full annotator set; examples: {preview}"
        )
    if len(annotators) != 3:
        raise ValueError(f"Expected exactly 3 annotators, found {len(annotators)}")

    return dict(annotations), annotators


def aggregate_distortion(votes: list[str]) -> dict[str, str | int]:
    counts = Counter(votes)
    most_common_count = max(counts.values())
    no_majority = most_common_count < 2
    majority_vote = "uncertain" if no_majority else counts.most_common(1)[0][0]

    presence_states = {vote != "none" for vote in votes}
    presence_disagreement = len(presence_states) > 1
    no_majority_without_presence_disagreement = no_majority and not presence_disagreement
    no_majority_with_presence_disagreement = no_majority and presence_disagreement
    vote_error_rate = 1.0 - (most_common_count / len(votes))

    return {
        "majority_vote": majority_vote,
        "presence_disagreement": int(presence_disagreement),
        "no_majority": int(no_majority),
        "no_majority_without_presence_disagreement": int(
            no_majority_without_presence_disagreement
        ),
        "no_majority_with_presence_disagreement": int(
            no_majority_with_presence_disagreement
        ),
        "vote_error_rate": f"{vote_error_rate:.4f}",
    }


def create_majority_rows(
    annotations: dict[str, list[dict[str, str]]]
) -> list[dict[str, str | int]]:
    output_rows: list[dict[str, str | int]] = []
    for image_id in sorted(annotations):
        source_rows = annotations[image_id]
        output_row: dict[str, str | int] = {
            "image_id": image_id,
            "image_path": source_rows[0]["image_path"],
        }
        for distortion in DISTORTIONS:
            result = aggregate_distortion([row[distortion] for row in source_rows])
            for metric, value in result.items():
                output_row[f"{distortion}_{metric}"] = value
        output_rows.append(output_row)
    return output_rows


def output_fieldnames() -> list[str]:
    fields = ["image_id", "image_path"]
    for distortion in DISTORTIONS:
        fields.extend(
            [
                f"{distortion}_majority_vote",
                f"{distortion}_presence_disagreement",
                f"{distortion}_no_majority",
                f"{distortion}_no_majority_without_presence_disagreement",
                f"{distortion}_no_majority_with_presence_disagreement",
                f"{distortion}_vote_error_rate",
            ]
        )
    return fields


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_all_annotators.csv",
        help="Combined long-format annotation CSV",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_majority_vote.csv",
        help="Output per-image majority-vote CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotations, annotators = load_annotations(args.input)
    output_rows = create_majority_rows(annotations)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fieldnames())
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote {args.output}")
    print(f"Images: {len(output_rows):,}; annotators: {', '.join(annotators)}")
    for distortion in DISTORTIONS:
        presence_disagreements = sum(
            int(row[f"{distortion}_presence_disagreement"]) for row in output_rows
        )
        no_majority = sum(int(row[f"{distortion}_no_majority"]) for row in output_rows)
        no_majority_with_presence_disagreement = sum(
            int(row[f"{distortion}_no_majority"])
            and int(row[f"{distortion}_presence_disagreement"])
            for row in output_rows
        )
        print(
            f"{distortion}: presence_disagreement={presence_disagreements}, "
            f"no_majority={no_majority}, "
            f"no_majority_with_presence_disagreement="
            f"{no_majority_with_presence_disagreement}"
        )


if __name__ == "__main__":
    main()

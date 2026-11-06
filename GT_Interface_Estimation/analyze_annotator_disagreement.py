#!/usr/bin/env python3
"""Analyze binary presence disagreement and cumulative severity by annotator."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape


DISTORTIONS = (
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
)
DISPLAY_NAMES = {
    "caustics": "Caustics",
    "refraction": "Refraction",
    "sun_glint": "Sun Glint",
    "turbidity": "Turbidity",
    "light_absorption": "Light Absorption",
}
SEVERITY_SCORES = {"none": 0, "low": 1, "medium": 2, "high": 3}
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9")


def annotator_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value.casefold())


def load_annotations(path: Path) -> tuple[dict[str, dict[str, dict[str, str]]], list[str]]:
    annotations: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "annotator", *DISTORTIONS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            annotator = row["annotator"].strip()
            if annotator in annotations[image_id]:
                raise ValueError(
                    f"Duplicate image/annotator pair at line {line_number}: "
                    f"{image_id}, {annotator}"
                )
            for distortion in DISTORTIONS:
                label = row[distortion].strip().lower()
                if label not in SEVERITY_SCORES:
                    raise ValueError(
                        f"Invalid {distortion} label {label!r} at line {line_number}"
                    )
                row[distortion] = label
            annotations[image_id][annotator] = row

    annotators = sorted(
        {annotator for image_rows in annotations.values() for annotator in image_rows},
        key=annotator_sort_key,
    )
    expected = set(annotators)
    incomplete = [
        image_id
        for image_id, image_rows in annotations.items()
        if set(image_rows) != expected
    ]
    if incomplete:
        preview = ", ".join(incomplete[:5])
        raise ValueError(
            f"{len(incomplete)} images do not have the full annotator set; examples: {preview}"
        )
    return dict(annotations), annotators


def calculate_metrics(
    annotations: dict[str, dict[str, dict[str, str]]], annotators: list[str]
) -> tuple[dict[str, int], dict[str, dict[str, int]]]:
    disagreement_counts = {distortion: 0 for distortion in DISTORTIONS}
    severity_totals = {
        distortion: {annotator: 0 for annotator in annotators}
        for distortion in DISTORTIONS
    }

    for image_rows in annotations.values():
        for distortion in DISTORTIONS:
            presence = {
                image_rows[annotator][distortion] != "none" for annotator in annotators
            }
            if len(presence) > 1:
                disagreement_counts[distortion] += 1

            for annotator in annotators:
                label = image_rows[annotator][distortion]
                severity_totals[distortion][annotator] += SEVERITY_SCORES[label]

    return disagreement_counts, severity_totals


def nice_axis(max_value: int, target_ticks: int = 5) -> tuple[int, int]:
    if max_value <= 0:
        return 1, 1
    raw_step = max_value / target_ticks
    magnitude = 10 ** math.floor(math.log10(raw_step))
    normalized = raw_step / magnitude
    if normalized <= 1:
        multiplier = 1
    elif normalized <= 2:
        multiplier = 2
    elif normalized <= 5:
        multiplier = 5
    else:
        multiplier = 10
    step = max(1, int(multiplier * magnitude))
    axis_max = int(math.ceil(max_value / step) * step)
    return axis_max, step


def svg_header(width: int, height: int, title: str, description: str) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f"<title id=\"title\">{escape(title)}</title>",
        f"<desc id=\"desc\">{escape(description)}</desc>",
        "<style>",
        "text { font-family: Arial, Helvetica, sans-serif; fill: #222; }",
        ".title { font-size: 25px; font-weight: 700; }",
        ".subtitle { font-size: 14px; fill: #555; }",
        ".axis-label { font-size: 15px; font-weight: 600; }",
        ".tick { font-size: 13px; fill: #555; }",
        ".value { font-size: 13px; font-weight: 700; }",
        ".grid { stroke: #d9d9d9; stroke-width: 1; }",
        ".axis { stroke: #333; stroke-width: 1.5; }",
        "</style>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]


def add_axes(
    parts: list[str],
    *,
    left: int,
    top: int,
    plot_width: int,
    plot_height: int,
    axis_max: int,
    tick_step: int,
    y_label: str,
) -> None:
    baseline = top + plot_height
    for value in range(0, axis_max + 1, tick_step):
        y = baseline - (value / axis_max) * plot_height
        parts.append(
            f'<line class="grid" x1="{left}" y1="{y:.2f}" '
            f'x2="{left + plot_width}" y2="{y:.2f}"/>'
        )
        parts.append(
            f'<text class="tick" x="{left - 12}" y="{y + 5:.2f}" '
            f'text-anchor="end">{value}</text>'
        )
    parts.extend(
        [
            f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{baseline}"/>',
            f'<line class="axis" x1="{left}" y1="{baseline}" '
            f'x2="{left + plot_width}" y2="{baseline}"/>',
            f'<text class="axis-label" x="28" y="{top + plot_height / 2:.2f}" '
            f'text-anchor="middle" transform="rotate(-90 28 {top + plot_height / 2:.2f})">'
            f"{escape(y_label)}</text>",
        ]
    )


def write_disagreement_svg(
    path: Path, counts: dict[str, int], total_images: int
) -> None:
    width, height = 1200, 720
    left, top, right, bottom = 105, 115, 45, 120
    plot_width = width - left - right
    plot_height = height - top - bottom
    axis_max, tick_step = nice_axis(max(counts.values()))
    baseline = top + plot_height

    parts = svg_header(
        width,
        height,
        "Binary Presence Disagreement by Distortion",
        "Number of images where annotators disagree between none and present for each distortion.",
    )
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            "Binary Presence Disagreement by Distortion</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"An image counts as disagreement when at least one annotator selects none and another selects low, medium, or high (n={total_images:,})</text>",
        ]
    )
    add_axes(
        parts,
        left=left,
        top=top,
        plot_width=plot_width,
        plot_height=plot_height,
        axis_max=axis_max,
        tick_step=tick_step,
        y_label="Images with disagreement",
    )

    group_width = plot_width / len(DISTORTIONS)
    bar_width = group_width * 0.58
    for index, distortion in enumerate(DISTORTIONS):
        value = counts[distortion]
        x = left + index * group_width + (group_width - bar_width) / 2
        bar_height = value / axis_max * plot_height
        y = baseline - bar_height
        percentage = 100 * value / total_images if total_images else 0
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
            f'height="{bar_height:.2f}" rx="3" fill="#0072B2"/>'
        )
        parts.append(
            f'<text class="value" x="{x + bar_width / 2:.2f}" y="{max(top + 14, y - 10):.2f}" '
            f'text-anchor="middle">{value} ({percentage:.1f}%)</text>'
        )
        parts.append(
            f'<text class="axis-label" x="{x + bar_width / 2:.2f}" y="{baseline + 31}" '
            f'text-anchor="middle">{escape(DISPLAY_NAMES[distortion])}</text>'
        )

    parts.append(
        f'<text class="axis-label" x="{left + plot_width / 2}" y="{height - 28}" '
        'text-anchor="middle">Distortion</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_severity_svg(
    path: Path,
    totals: dict[str, dict[str, int]],
    annotators: list[str],
    total_images: int,
) -> None:
    width, height = 1300, 760
    left, top, right, bottom = 110, 145, 50, 125
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum = max(value for scores in totals.values() for value in scores.values())
    axis_max, tick_step = nice_axis(maximum)
    baseline = top + plot_height

    parts = svg_header(
        width,
        height,
        "Cumulative Severity Score by Annotator and Distortion",
        "Grouped bars compare summed ordinal severity scores for each annotator and distortion.",
    )
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            "Cumulative Severity Score by Annotator and Distortion</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Severity mapping: none=0, low=1, medium=2, high=3; summed across {total_images:,} images per annotator</text>",
        ]
    )

    legend_width = len(annotators) * 150
    legend_start = (width - legend_width) / 2
    for index, annotator in enumerate(annotators):
        x = legend_start + index * 150
        parts.append(
            f'<rect x="{x:.2f}" y="91" width="18" height="18" rx="2" '
            f'fill="{COLORS[index % len(COLORS)]}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x + 26:.2f}" y="105">Annotator {escape(annotator)}</text>'
        )

    add_axes(
        parts,
        left=left,
        top=top,
        plot_width=plot_width,
        plot_height=plot_height,
        axis_max=axis_max,
        tick_step=tick_step,
        y_label="Cumulative severity score",
    )

    group_width = plot_width / len(DISTORTIONS)
    gap = 8
    bar_width = min(58, (group_width * 0.82 - gap * (len(annotators) - 1)) / len(annotators))
    total_bar_width = len(annotators) * bar_width + (len(annotators) - 1) * gap
    for distortion_index, distortion in enumerate(DISTORTIONS):
        group_start = left + distortion_index * group_width + (group_width - total_bar_width) / 2
        for annotator_index, annotator in enumerate(annotators):
            value = totals[distortion][annotator]
            x = group_start + annotator_index * (bar_width + gap)
            bar_height = value / axis_max * plot_height
            y = baseline - bar_height
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
                f'height="{bar_height:.2f}" rx="2" '
                f'fill="{COLORS[annotator_index % len(COLORS)]}"/>'
            )
            parts.append(
                f'<text class="value" x="{x + bar_width / 2:.2f}" '
                f'y="{max(top + 14, y - 8):.2f}" text-anchor="middle">{value}</text>'
            )
        parts.append(
            f'<text class="axis-label" '
            f'x="{left + (distortion_index + 0.5) * group_width:.2f}" '
            f'y="{baseline + 31}" text-anchor="middle">'
            f"{escape(DISPLAY_NAMES[distortion])}</text>"
        )

    parts.append(
        f'<text class="axis-label" x="{left + plot_width / 2}" y="{height - 28}" '
        'text-anchor="middle">Distortion</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summaries(
    output_dir: Path,
    disagreement_counts: dict[str, int],
    severity_totals: dict[str, dict[str, int]],
    annotators: list[str],
    total_images: int,
) -> None:
    disagreement_path = output_dir / "binary_presence_disagreement.csv"
    with disagreement_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["distortion", "disagreement_images", "total_images", "disagreement_percent"]
        )
        for distortion in DISTORTIONS:
            count = disagreement_counts[distortion]
            writer.writerow(
                [distortion, count, total_images, f"{100 * count / total_images:.2f}"]
            )

    severity_path = output_dir / "cumulative_severity_scores.csv"
    with severity_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["distortion", "annotator", "cumulative_severity_score"])
        for distortion in DISTORTIONS:
            for annotator in annotators:
                writer.writerow([distortion, annotator, severity_totals[distortion][annotator]])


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
        "--output-dir",
        type=Path,
        default=project_dir / "plots",
        help="Directory for SVG plots and summary CSVs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotations, annotators = load_annotations(args.input)
    disagreement_counts, severity_totals = calculate_metrics(annotations, annotators)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_disagreement_svg(
        args.output_dir / "binary_presence_disagreement.svg",
        disagreement_counts,
        len(annotations),
    )
    write_severity_svg(
        args.output_dir / "cumulative_severity_by_annotator.svg",
        severity_totals,
        annotators,
        len(annotations),
    )
    write_summaries(
        args.output_dir,
        disagreement_counts,
        severity_totals,
        annotators,
        len(annotations),
    )

    print(f"Analyzed {len(annotations):,} images from {len(annotators)} annotators.")
    print("Binary presence disagreement:")
    for distortion in DISTORTIONS:
        count = disagreement_counts[distortion]
        print(
            f"  {DISPLAY_NAMES[distortion]:<18} {count:>4} "
            f"({100 * count / len(annotations):5.1f}%)"
        )
    print("Cumulative severity scores:")
    for distortion in DISTORTIONS:
        values = ", ".join(
            f"{annotator}={severity_totals[distortion][annotator]}"
            for annotator in annotators
        )
        print(f"  {DISPLAY_NAMES[distortion]:<18} {values}")
    print(f"Outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()

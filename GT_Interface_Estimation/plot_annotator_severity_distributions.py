#!/usr/bin/env python3
"""Plot severity-label distributions by annotator and distortion."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISPLAY_NAMES, DISTORTIONS, nice_axis, svg_header


SEVERITIES = (
    ("none", "None", "#7A7A7A"),
    ("low", "Low", "#F0C94D"),
    ("medium", "Medium", "#E69F00"),
    ("high", "High", "#D55E00"),
)


def annotator_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value.casefold())


def load_counts(
    path: Path,
) -> tuple[dict[str, dict[str, Counter[str]]], list[str], int]:
    counts: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: {distortion: Counter() for distortion in DISTORTIONS}
    )
    image_ids_by_annotator: dict[str, set[str]] = defaultdict(set)
    valid_severities = {severity for severity, _, _ in SEVERITIES}

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "annotator", *DISTORTIONS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing annotation columns: {', '.join(sorted(missing))}")

        for line_number, row in enumerate(reader, start=2):
            annotator = row["annotator"].strip()
            image_id = row["image_id"].strip()
            if image_id in image_ids_by_annotator[annotator]:
                raise ValueError(
                    f"Duplicate image {image_id} for annotator {annotator} at line {line_number}"
                )
            image_ids_by_annotator[annotator].add(image_id)
            for distortion in DISTORTIONS:
                severity = row[distortion].strip().lower()
                if severity not in valid_severities:
                    raise ValueError(
                        f"Invalid severity {severity!r} at line {line_number}, {distortion}"
                    )
                counts[annotator][distortion][severity] += 1

    annotators = sorted(counts, key=annotator_sort_key)
    image_counts = {len(image_ids_by_annotator[a]) for a in annotators}
    if len(image_counts) != 1:
        raise ValueError(f"Annotators have unequal image counts: {sorted(image_counts)}")
    total_images = image_counts.pop()
    expected_images = next(iter(image_ids_by_annotator.values()))
    for annotator in annotators:
        if image_ids_by_annotator[annotator] != expected_images:
            raise ValueError(f"Annotator {annotator} has a different image set")
        for distortion in DISTORTIONS:
            if sum(counts[annotator][distortion].values()) != total_images:
                raise ValueError(f"Incomplete counts for {annotator}/{distortion}")
    return dict(counts), annotators, total_images


def add_annotator_panel(
    parts: list[str],
    *,
    y: int,
    annotator: str,
    counts: dict[str, Counter[str]],
    axis_max: int,
    tick_step: int,
) -> None:
    left, top = 110, y + 52
    plot_width, plot_height = 1320, 225
    baseline = top + plot_height
    parts.append(
        f'<rect x="35" y="{y}" width="1410" height="330" rx="7" '
        'fill="#ffffff" stroke="#c8c8c8" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="740" y="{y + 30}" text-anchor="middle" class="panel-title">'
        f"Annotator {escape(annotator)}</text>"
    )

    for value in range(0, axis_max + 1, tick_step):
        tick_y = baseline - value / axis_max * plot_height
        parts.append(
            f'<line x1="{left}" y1="{tick_y:.2f}" x2="{left + plot_width}" '
            f'y2="{tick_y:.2f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{left - 12}" y="{tick_y + 5:.2f}" text-anchor="end" '
            f'class="tick">{value}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{baseline}" class="axis"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{baseline}" x2="{left + plot_width}" '
        f'y2="{baseline}" class="axis"/>'
    )
    axis_x = 62
    axis_y = top + plot_height / 2
    parts.append(
        f'<text x="{axis_x}" y="{axis_y}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {axis_x} {axis_y})">Images</text>'
    )

    group_width = plot_width / len(DISTORTIONS)
    gap = 6
    bar_width = 44
    total_bar_width = len(SEVERITIES) * bar_width + (len(SEVERITIES) - 1) * gap
    for distortion_index, distortion in enumerate(DISTORTIONS):
        group_start = (
            left
            + distortion_index * group_width
            + (group_width - total_bar_width) / 2
        )
        for severity_index, (severity, _, color) in enumerate(SEVERITIES):
            value = counts[distortion][severity]
            bar_x = group_start + severity_index * (bar_width + gap)
            bar_height = value / axis_max * plot_height
            bar_y = baseline - bar_height
            parts.append(
                f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width}" '
                f'height="{bar_height:.2f}" rx="2" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bar_x + bar_width / 2:.2f}" '
                f'y="{max(top + 13, bar_y - 6):.2f}" text-anchor="middle" '
                f'class="bar-value">{value}</text>'
            )
        parts.append(
            f'<text x="{left + (distortion_index + 0.5) * group_width:.2f}" '
            f'y="{baseline + 25}" text-anchor="middle" class="axis-label">'
            f"{escape(DISPLAY_NAMES[distortion])}</text>"
        )


def write_svg(
    path: Path,
    counts: dict[str, dict[str, Counter[str]]],
    annotators: list[str],
    total_images: int,
) -> None:
    width = 1480
    panel_start = 140
    panel_spacing = 355
    height = panel_start + len(annotators) * panel_spacing + 20
    maximum = max(
        counts[annotator][distortion][severity]
        for annotator in annotators
        for distortion in DISTORTIONS
        for severity, _, _ in SEVERITIES
    )
    axis_max, tick_step = nice_axis(maximum)
    title = "Severity Distributions by Annotator and Distortion"
    description = (
        "One panel per annotator shows counts of none, low, medium, and high labels "
        "for each of five distortions."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Counts across {total_images:,} images per distortion for each annotator</text>",
            '<style>.panel-title { font-size: 21px; font-weight: 700; } '
            '.bar-value { font-size: 11px; font-weight: 700; }</style>',
        ]
    )

    legend_width = len(SEVERITIES) * 145
    legend_start = (width - legend_width) / 2
    for index, (_, label, color) in enumerate(SEVERITIES):
        legend_x = legend_start + index * 145
        parts.append(
            f'<rect x="{legend_x}" y="92" width="18" height="18" rx="2" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 27}" y="106" class="tick">{escape(label)}</text>'
        )

    for index, annotator in enumerate(annotators):
        add_annotator_panel(
            parts,
            y=panel_start + index * panel_spacing,
            annotator=annotator,
            counts=counts[annotator],
            axis_max=axis_max,
            tick_step=tick_step,
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    counts: dict[str, dict[str, Counter[str]]],
    annotators: list[str],
    total_images: int,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["annotator", "distortion", "severity", "image_count", "percentage"]
        )
        for annotator in annotators:
            for distortion in DISTORTIONS:
                for severity, _, _ in SEVERITIES:
                    value = counts[annotator][distortion][severity]
                    writer.writerow(
                        [annotator, distortion, severity, value, f"{100 * value / total_images:.2f}"]
                    )


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_all_annotators.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=project_dir / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts, annotators, total_images = load_counts(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = args.output_dir / "annotator_severity_distributions.svg"
    summary_path = args.output_dir / "annotator_severity_distributions.csv"
    write_svg(plot_path, counts, annotators, total_images)
    write_summary(summary_path, counts, annotators, total_images)

    print(f"Analyzed {len(annotators)} annotators and {total_images:,} images each.")
    for annotator in annotators:
        for distortion in DISTORTIONS:
            values = ", ".join(
                f"{severity}={counts[annotator][distortion][severity]}"
                for severity, _, _ in SEVERITIES
            )
            print(f"{annotator}/{distortion}: {values}")
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

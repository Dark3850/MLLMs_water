#!/usr/bin/env python3
"""Plot overall severity-label counts across all distortions for each annotator."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISTORTIONS, nice_axis, svg_header
from plot_annotator_severity_distributions import SEVERITIES, load_counts


def aggregate_counts(
    counts: dict[str, dict[str, Counter[str]]], annotators: list[str]
) -> dict[str, Counter[str]]:
    totals = {annotator: Counter() for annotator in annotators}
    for annotator in annotators:
        for distortion in DISTORTIONS:
            totals[annotator].update(counts[annotator][distortion])
    return totals


def write_svg(
    path: Path,
    totals: dict[str, Counter[str]],
    annotators: list[str],
    decisions_per_annotator: int,
) -> None:
    width, height = 1250, 760
    left, top, right, bottom = 115, 140, 50, 130
    plot_width = width - left - right
    plot_height = height - top - bottom
    baseline = top + plot_height
    maximum = max(
        totals[annotator][severity]
        for annotator in annotators
        for severity, _, _ in SEVERITIES
    )
    axis_max, tick_step = nice_axis(maximum)
    title = "Overall Severity Assignments by Annotator"
    description = (
        "Grouped bars show each annotator's total none, low, medium, and high "
        "assignments summed across all five distortions."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Summed across five distortions and 1,000 images = "
            f"{decisions_per_annotator:,} decisions per annotator</text>",
        ]
    )

    legend_width = len(SEVERITIES) * 145
    legend_start = (width - legend_width) / 2
    for index, (_, label, color) in enumerate(SEVERITIES):
        legend_x = legend_start + index * 145
        parts.append(
            f'<rect x="{legend_x}" y="94" width="18" height="18" rx="2" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 27}" y="108" class="tick">{escape(label)}</text>'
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
    axis_x = 31
    axis_y = top + plot_height / 2
    parts.append(
        f'<text x="{axis_x}" y="{axis_y}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {axis_x} {axis_y})">Number of assignments</text>'
    )

    group_width = plot_width / len(annotators)
    gap = 11
    bar_width = 62
    total_bar_width = len(SEVERITIES) * bar_width + (len(SEVERITIES) - 1) * gap
    for annotator_index, annotator in enumerate(annotators):
        group_start = (
            left
            + annotator_index * group_width
            + (group_width - total_bar_width) / 2
        )
        for severity_index, (severity, _, color) in enumerate(SEVERITIES):
            value = totals[annotator][severity]
            bar_x = group_start + severity_index * (bar_width + gap)
            bar_height = value / axis_max * plot_height
            bar_y = baseline - bar_height
            parts.append(
                f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width}" '
                f'height="{bar_height:.2f}" rx="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bar_x + bar_width / 2:.2f}" '
                f'y="{max(top + 14, bar_y - 8):.2f}" text-anchor="middle" '
                f'class="value">{value}</text>'
            )
        group_center = left + (annotator_index + 0.5) * group_width
        parts.append(
            f'<text x="{group_center:.2f}" y="{baseline + 32}" text-anchor="middle" '
            f'class="axis-label">Annotator {escape(annotator)}</text>'
        )

    parts.append(
        f'<text x="{left + plot_width / 2}" y="{height - 30}" text-anchor="middle" '
        'class="axis-label">Annotator</text>'
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    totals: dict[str, Counter[str]],
    annotators: list[str],
    decisions_per_annotator: int,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["annotator", "severity", "assignment_count", "percentage"])
        for annotator in annotators:
            for severity, _, _ in SEVERITIES:
                value = totals[annotator][severity]
                writer.writerow(
                    [
                        annotator,
                        severity,
                        value,
                        f"{100 * value / decisions_per_annotator:.2f}",
                    ]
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
    totals = aggregate_counts(counts, annotators)
    decisions_per_annotator = total_images * len(DISTORTIONS)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "annotator_overall_severity_counts.svg"
    summary_path = args.output_dir / "annotator_overall_severity_counts.csv"
    write_svg(plot_path, totals, annotators, decisions_per_annotator)
    write_summary(summary_path, totals, annotators, decisions_per_annotator)

    for annotator in annotators:
        values = ", ".join(
            f"{severity}={totals[annotator][severity]}" for severity, _, _ in SEVERITIES
        )
        print(f"{annotator}: {values}; total={sum(totals[annotator].values())}")
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

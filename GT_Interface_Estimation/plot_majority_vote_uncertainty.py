#!/usr/bin/env python3
"""Plot vote-error and uncertainty-flag distributions by distortion."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import (
    DISPLAY_NAMES,
    DISTORTIONS,
    add_axes,
    nice_axis,
    svg_header,
)


ERROR_CATEGORIES = (
    ("0.0000", "0.00 — unanimous"),
    ("0.3333", "0.33 — 2–1 majority"),
    ("0.6667", "0.67 — no majority"),
)
FLAG_COMBINATIONS = (
    ("0,0", "(0,0) neither"),
    ("0,1", "(0,1) no majority only"),
    ("1,0", "(1,0) presence disagreement only"),
    ("1,1", "(1,1) both"),
)
ERROR_COLORS = ("#009E73", "#E69F00", "#D55E00")
FLAG_COLORS = ("#4D4D4D", "#56B4E9", "#E69F00", "#CC79A7")


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id"}
        for distortion in DISTORTIONS:
            required.update(
                {
                    f"{distortion}_vote_error_rate",
                    f"{distortion}_presence_disagreement",
                    f"{distortion}_no_majority",
                }
            )
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    image_ids = [row["image_id"] for row in rows]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("The majority-vote CSV contains duplicate image_id values")
    return rows


def calculate_counts(
    rows: list[dict[str, str]],
) -> tuple[dict[str, Counter[str]], dict[str, Counter[str]]]:
    error_counts = {distortion: Counter() for distortion in DISTORTIONS}
    flag_counts = {distortion: Counter() for distortion in DISTORTIONS}
    valid_error_values = {key for key, _ in ERROR_CATEGORIES}

    for row_number, row in enumerate(rows, start=2):
        for distortion in DISTORTIONS:
            error_value = row[f"{distortion}_vote_error_rate"]
            if error_value not in valid_error_values:
                raise ValueError(
                    f"Unexpected vote error {error_value!r} at row {row_number}"
                )
            error_counts[distortion][error_value] += 1

            disagreement = row[f"{distortion}_presence_disagreement"]
            no_majority = row[f"{distortion}_no_majority"]
            if disagreement not in {"0", "1"} or no_majority not in {"0", "1"}:
                raise ValueError(f"Flags must be 0 or 1 at row {row_number}")
            flag_counts[distortion][f"{disagreement},{no_majority}"] += 1

    return error_counts, flag_counts


def write_grouped_bar_svg(
    path: Path,
    counts: dict[str, Counter[str]],
    categories: tuple[tuple[str, str], ...],
    colors: tuple[str, ...],
    *,
    title: str,
    subtitle: str,
    description: str,
) -> None:
    width, height = 1400, 790
    left, top, right, bottom = 110, 160, 50, 135
    plot_width = width - left - right
    plot_height = height - top - bottom
    maximum = max(
        counts[distortion][key]
        for distortion in DISTORTIONS
        for key, _ in categories
    )
    axis_max, tick_step = nice_axis(maximum)
    baseline = top + plot_height

    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"{escape(subtitle)}</text>",
        ]
    )

    legend_item_width = min(300, (width - 100) / len(categories))
    legend_width = legend_item_width * len(categories)
    legend_start = (width - legend_width) / 2
    for index, (_, category_label) in enumerate(categories):
        x = legend_start + index * legend_item_width
        parts.append(
            f'<rect x="{x:.2f}" y="101" width="18" height="18" rx="2" '
            f'fill="{colors[index]}"/>'
        )
        parts.append(
            f'<text class="tick" x="{x + 27:.2f}" y="115">'
            f"{escape(category_label)}</text>"
        )

    add_axes(
        parts,
        left=left,
        top=top,
        plot_width=plot_width,
        plot_height=plot_height,
        axis_max=axis_max,
        tick_step=tick_step,
        y_label="Number of images",
    )

    group_width = plot_width / len(DISTORTIONS)
    gap = 7
    bar_width = min(
        55,
        (group_width * 0.82 - gap * (len(categories) - 1)) / len(categories),
    )
    total_bar_width = len(categories) * bar_width + (len(categories) - 1) * gap

    for distortion_index, distortion in enumerate(DISTORTIONS):
        group_start = (
            left
            + distortion_index * group_width
            + (group_width - total_bar_width) / 2
        )
        for category_index, (key, _) in enumerate(categories):
            value = counts[distortion][key]
            x = group_start + category_index * (bar_width + gap)
            bar_height = value / axis_max * plot_height
            y = baseline - bar_height
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
                f'height="{bar_height:.2f}" rx="2" fill="{colors[category_index]}"/>'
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


def write_summary_csvs(
    output_dir: Path,
    error_counts: dict[str, Counter[str]],
    flag_counts: dict[str, Counter[str]],
) -> None:
    with (output_dir / "vote_error_distribution.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["distortion", "vote_error_rate", "image_count"])
        for distortion in DISTORTIONS:
            for key, _ in ERROR_CATEGORIES:
                writer.writerow([distortion, key, error_counts[distortion][key]])

    with (output_dir / "flag_combination_distribution.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "distortion",
                "presence_disagreement",
                "no_majority",
                "image_count",
            ]
        )
        for distortion in DISTORTIONS:
            for key, _ in FLAG_COMBINATIONS:
                disagreement, no_majority = key.split(",")
                writer.writerow(
                    [
                        distortion,
                        disagreement,
                        no_majority,
                        flag_counts[distortion][key],
                    ]
                )


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_majority_vote.csv",
        help="Per-image majority-vote CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "plots",
        help="Directory for plots and summary CSVs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_rows(args.input)
    error_counts, flag_counts = calculate_counts(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_grouped_bar_svg(
        args.output_dir / "vote_error_distribution_by_distortion.svg",
        error_counts,
        ERROR_CATEGORIES,
        ERROR_COLORS,
        title="Vote-Error Distribution by Distortion",
        subtitle=(
            "0.00 = unanimous, 0.33 = two-vote majority, "
            "0.67 = three distinct votes"
        ),
        description=(
            "Grouped bars show image counts at each vote-error level for every distortion."
        ),
    )
    write_grouped_bar_svg(
        args.output_dir / "flag_combinations_by_distortion.svg",
        flag_counts,
        FLAG_COMBINATIONS,
        FLAG_COLORS,
        title="Presence-Disagreement and No-Majority Flags by Distortion",
        subtitle=(
            "Combination order: (presence_disagreement, no_majority); "
            "each distortion totals 1,000 images"
        ),
        description=(
            "Grouped bars show all four combinations of presence-disagreement and "
            "no-majority flags for each distortion."
        ),
    )
    write_summary_csvs(args.output_dir, error_counts, flag_counts)

    print(f"Analyzed {len(rows):,} images.")
    for distortion in DISTORTIONS:
        errors = ", ".join(
            f"{key}={error_counts[distortion][key]}" for key, _ in ERROR_CATEGORIES
        )
        flags = ", ".join(
            f"({key})={flag_counts[distortion][key]}" for key, _ in FLAG_COMBINATIONS
        )
        print(f"{distortion}: errors [{errors}]; flags [{flags}]")
    print(f"Outputs written to {args.output_dir}")


if __name__ == "__main__":
    main()

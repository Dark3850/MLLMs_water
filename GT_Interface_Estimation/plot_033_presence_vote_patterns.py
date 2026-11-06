#!/usr/bin/env python3
"""Plot selected three-annotator vote patterns among 0.33 vote-error cases."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISPLAY_NAMES, DISTORTIONS, nice_axis, svg_header


PATTERNS = (
    ("none_low_low", Counter({"none": 1, "low": 2}), "None / Low / Low", "#F0C94D"),
    (
        "none_medium_medium",
        Counter({"none": 1, "medium": 2}),
        "None / Medium / Medium",
        "#E69F00",
    ),
    ("none_high_high", Counter({"none": 1, "high": 2}), "None / High / High", "#D55E00"),
)


def load_annotator_votes(path: Path) -> dict[str, dict[str, list[str]]]:
    votes: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: {distortion: [] for distortion in DISTORTIONS}
    )
    seen: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", "annotator", *DISTORTIONS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing annotation columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            annotator = row["annotator"].strip()
            key = (image_id, annotator)
            if key in seen:
                raise ValueError(f"Duplicate image/annotator at line {line_number}: {key}")
            seen.add(key)
            for distortion in DISTORTIONS:
                votes[image_id][distortion].append(row[distortion].strip().lower())

    for image_id, distortion_votes in votes.items():
        for distortion, labels in distortion_votes.items():
            if len(labels) != 3:
                raise ValueError(
                    f"Expected three votes for {image_id}/{distortion}, found {len(labels)}"
                )
    return dict(votes)


def load_error_rates(path: Path) -> dict[str, dict[str, str]]:
    rates: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id", *(f"{d}_vote_error_rate" for d in DISTORTIONS)}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing majority-vote columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            if image_id in rates:
                raise ValueError(f"Duplicate majority-vote image at line {line_number}: {image_id}")
            rates[image_id] = {
                distortion: row[f"{distortion}_vote_error_rate"]
                for distortion in DISTORTIONS
            }
    return rates


def calculate_counts(
    votes: dict[str, dict[str, list[str]]],
    error_rates: dict[str, dict[str, str]],
) -> tuple[dict[str, Counter[str]], dict[str, int]]:
    if set(votes) != set(error_rates):
        raise ValueError("Combined annotations and majority-vote CSV have different image IDs")

    counts = {distortion: Counter() for distortion in DISTORTIONS}
    all_033_counts = {distortion: 0 for distortion in DISTORTIONS}
    for image_id, distortion_votes in votes.items():
        for distortion in DISTORTIONS:
            if error_rates[image_id][distortion] != "0.3333":
                continue
            all_033_counts[distortion] += 1
            vote_counter = Counter(distortion_votes[distortion])
            for key, target_counter, _, _ in PATTERNS:
                if vote_counter == target_counter:
                    counts[distortion][key] += 1
                    break
    return counts, all_033_counts


def add_panel(
    parts: list[str],
    *,
    x: int,
    y: int,
    distortion: str,
    counts: Counter[str],
    all_033_count: int,
    axis_max: int,
    tick_step: int,
) -> None:
    panel_width, panel_height = 450, 350
    left, top = x + 67, y + 77
    plot_width, plot_height = 350, 205
    baseline = top + plot_height
    selected_total = sum(counts[key] for key, _, _, _ in PATTERNS)

    parts.append(
        f'<rect x="{x}" y="{y}" width="{panel_width}" height="{panel_height}" '
        'rx="7" fill="#ffffff" stroke="#c8c8c8" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{x + panel_width / 2}" y="{y + 29}" text-anchor="middle" '
        f'class="panel-title">{escape(DISPLAY_NAMES[distortion])}</text>'
    )
    parts.append(
        f'<text x="{x + panel_width / 2}" y="{y + 53}" text-anchor="middle" '
        f'class="subtitle">selected patterns: {selected_total} of {all_033_count} error-0.33 images</text>'
    )

    for value in range(0, axis_max + 1, tick_step):
        tick_y = baseline - value / axis_max * plot_height
        parts.append(
            f'<line x1="{left}" y1="{tick_y:.2f}" x2="{left + plot_width}" '
            f'y2="{tick_y:.2f}" class="grid"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{tick_y + 5:.2f}" text-anchor="end" '
            f'class="tick">{value}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{baseline}" class="axis"/>'
    )
    parts.append(
        f'<line x1="{left}" y1="{baseline}" x2="{left + plot_width}" '
        f'y2="{baseline}" class="axis"/>'
    )
    axis_x = x + 20
    axis_y = top + plot_height / 2
    parts.append(
        f'<text x="{axis_x}" y="{axis_y}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {axis_x} {axis_y})">Images</text>'
    )

    slot_width = plot_width / len(PATTERNS)
    bar_width = 72
    for index, (key, _, label, color) in enumerate(PATTERNS):
        value = counts[key]
        bar_height = value / axis_max * plot_height
        bar_x = left + index * slot_width + (slot_width - bar_width) / 2
        bar_y = baseline - bar_height
        parts.append(
            f'<rect x="{bar_x:.2f}" y="{bar_y:.2f}" width="{bar_width}" '
            f'height="{bar_height:.2f}" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{bar_x + bar_width / 2:.2f}" '
            f'y="{max(top + 14, bar_y - 7):.2f}" text-anchor="middle" '
            f'class="value">{value}</text>'
        )
        words = label.split(" / ")
        label_x = bar_x + bar_width / 2
        parts.append(
            f'<text x="{label_x:.2f}" y="{baseline + 19}" text-anchor="middle" class="tick">'
            f'<tspan x="{label_x:.2f}" dy="0">{escape(words[0])}</tspan>'
            f'<tspan x="{label_x:.2f}" dy="15">{escape(" / ".join(words[1:]))}</tspan>'
            "</text>"
        )


def write_svg(
    path: Path,
    counts: dict[str, Counter[str]],
    all_033_counts: dict[str, int],
) -> None:
    width, height = 1480, 980
    maximum = max(
        counts[distortion][key]
        for distortion in DISTORTIONS
        for key, _, _, _ in PATTERNS
    )
    axis_max, tick_step = nice_axis(maximum)
    title = "Selected Vote Patterns Within the 0.33 Error Group"
    description = (
        "Five categorical histograms count none-low-low, none-medium-medium, "
        "and none-high-high annotator vote patterns for each distortion."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            "Only vote_error_rate = 0.3333; vote order is ignored; other 2–1 patterns are excluded</text>",
            '<style>.panel-title { font-size: 21px; font-weight: 700; }</style>',
        ]
    )
    positions = ((45, 105), (515, 105), (985, 105), (280, 555), (750, 555))
    for distortion, (x, y) in zip(DISTORTIONS, positions):
        add_panel(
            parts,
            x=x,
            y=y,
            distortion=distortion,
            counts=counts[distortion],
            all_033_count=all_033_counts[distortion],
            axis_max=axis_max,
            tick_step=tick_step,
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    counts: dict[str, Counter[str]],
    all_033_counts: dict[str, int],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "distortion",
                "vote_pattern",
                "image_count",
                "all_vote_error_0.3333_images",
            ]
        )
        for distortion in DISTORTIONS:
            for key, _, _, _ in PATTERNS:
                writer.writerow(
                    [distortion, key, counts[distortion][key], all_033_counts[distortion]]
                )


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_all_annotators.csv",
    )
    parser.add_argument(
        "--majority-votes",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_majority_vote.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=project_dir / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    votes = load_annotator_votes(args.annotations)
    error_rates = load_error_rates(args.majority_votes)
    counts, all_033_counts = calculate_counts(votes, error_rates)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "vote_error_033_selected_patterns_by_distortion.svg"
    summary_path = args.output_dir / "vote_error_033_selected_patterns.csv"
    write_svg(plot_path, counts, all_033_counts)
    write_summary(summary_path, counts, all_033_counts)

    for distortion in DISTORTIONS:
        values = ", ".join(
            f"{key}={counts[distortion][key]}" for key, _, _, _ in PATTERNS
        )
        print(f"{distortion}: {values}; all_0.3333={all_033_counts[distortion]}")
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

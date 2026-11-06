#!/usr/bin/env python3
"""Plot per-distortion severity distributions for human annotators and models."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISPLAY_NAMES, DISTORTIONS, nice_axis, svg_header
from plot_annotator_severity_distributions import SEVERITIES, load_counts
from plot_human_model_overall_severity_counts import MODEL_SOURCES


def load_model_counts(
    root_dir: Path, expected_images: int
) -> tuple[dict[str, dict[str, Counter[str]]], dict[str, str]]:
    valid_severities = {severity for severity, _, _ in SEVERITIES}
    model_counts: dict[str, dict[str, Counter[str]]] = {}
    prompts: dict[str, str] = {}

    for model_name, _, _, relative_path, prompt_id in MODEL_SOURCES:
        counts = {distortion: Counter() for distortion in DISTORTIONS}
        image_ids: set[str] = set()
        path = root_dir / relative_path
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                record = json.loads(line)
                if record.get("prompt_id") != prompt_id:
                    continue
                image_id = str(record.get("image_id", "")).strip()
                if image_id in image_ids:
                    raise ValueError(
                        f"Duplicate {model_name}/{prompt_id} prediction for {image_id}"
                    )
                image_ids.add(image_id)
                if record.get("error") is not None:
                    raise ValueError(
                        f"Runtime error in {model_name} at JSONL line {line_number}"
                    )
                parsed = record.get("parsed_response") or {}
                distortion_results = parsed.get("distortions") or {}
                for distortion in DISTORTIONS:
                    result = distortion_results.get(distortion) or {}
                    severity = str(result.get("severity", "")).strip().lower()
                    if severity not in valid_severities:
                        raise ValueError(
                            f"Invalid severity {severity!r} for "
                            f"{model_name}/{image_id}/{distortion}"
                        )
                    counts[distortion][severity] += 1

        if len(image_ids) != expected_images:
            raise ValueError(
                f"Expected {expected_images} images for {model_name}/{prompt_id}, "
                f"found {len(image_ids)}"
            )
        for distortion in DISTORTIONS:
            if sum(counts[distortion].values()) != expected_images:
                raise ValueError(f"Incomplete {model_name}/{distortion} counts")
        model_counts[model_name] = counts
        prompts[model_name] = prompt_id

    return model_counts, prompts


def add_entity_panel(
    parts: list[str],
    *,
    y: int,
    entity_name: str,
    entity_type: str,
    prompt_id: str,
    counts: dict[str, Counter[str]],
    axis_max: int,
    tick_step: int,
) -> None:
    left, top = 110, y + 57
    plot_width, plot_height = 1320, 225
    baseline = top + plot_height
    panel_title = (
        entity_name if entity_type == "human" else f"Model: {entity_name}"
    )
    parts.append(
        f'<rect x="35" y="{y}" width="1410" height="335" rx="7" '
        'fill="#ffffff" stroke="#c8c8c8" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="740" y="{y + 29}" text-anchor="middle" class="panel-title">'
        f"{escape(panel_title)}</text>"
    )
    if prompt_id:
        parts.append(
            f'<text x="740" y="{y + 49}" text-anchor="middle" class="prompt-label">'
            f"{escape(prompt_id)}</text>"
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
    entities: list[tuple[str, str, str]],
    total_images: int,
) -> None:
    width = 1480
    panel_start = 140
    panel_spacing = 360
    height = panel_start + len(entities) * panel_spacing + 15
    maximum = max(
        counts[entity_name][distortion][severity]
        for entity_name, _, _ in entities
        for distortion in DISTORTIONS
        for severity, _, _ in SEVERITIES
    )
    axis_max, tick_step = nice_axis(maximum)
    title = "Severity Distributions by Entity and Distortion"
    description = (
        "Panels compare none, low, medium, and high label counts per distortion "
        "for three human annotators and four models."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Counts across {total_images:,} images per distortion; models use their "
            "best development-set prompt</text>",
            '<style>.panel-title { font-size: 21px; font-weight: 700; } '
            '.bar-value { font-size: 11px; font-weight: 700; } '
            '.prompt-label { font-size: 11px; fill: #666; }</style>',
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

    for index, (entity_name, entity_type, prompt_id) in enumerate(entities):
        add_entity_panel(
            parts,
            y=panel_start + index * panel_spacing,
            entity_name=entity_name,
            entity_type=entity_type,
            prompt_id=prompt_id,
            counts=counts[entity_name],
            axis_max=axis_max,
            tick_step=tick_step,
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    counts: dict[str, dict[str, Counter[str]]],
    entities: list[tuple[str, str, str]],
    total_images: int,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "entity_type",
                "entity",
                "prompt_id",
                "distortion",
                "severity",
                "image_count",
                "percentage",
            ]
        )
        for entity_name, entity_type, prompt_id in entities:
            for distortion in DISTORTIONS:
                for severity, _, _ in SEVERITIES:
                    value = counts[entity_name][distortion][severity]
                    writer.writerow(
                        [
                            entity_type,
                            entity_name,
                            prompt_id,
                            distortion,
                            severity,
                            value,
                            f"{100 * value / total_images:.2f}",
                        ]
                    )


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_all_annotators.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=project_dir / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    root_dir = project_dir.parent
    human_counts, annotators, total_images = load_counts(args.annotations)
    model_counts, model_prompts = load_model_counts(root_dir, total_images)

    counts = {f"Human {annotator}": human_counts[annotator] for annotator in annotators}
    counts.update(model_counts)
    entities: list[tuple[str, str, str]] = [
        (f"Human {annotator}", "human", "") for annotator in annotators
    ]
    entities.extend(
        (model_name, "model", model_prompts[model_name])
        for model_name, _, _, _, _ in MODEL_SOURCES
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "human_model_severity_distributions_by_distortion.svg"
    summary_path = args.output_dir / "human_model_severity_distributions_by_distortion.csv"
    write_svg(plot_path, counts, entities, total_images)
    write_summary(summary_path, counts, entities, total_images)

    for entity_name, entity_type, prompt_id in entities:
        suffix = f" ({prompt_id})" if prompt_id else ""
        print(f"{entity_type}: {entity_name}{suffix}")
        for distortion in DISTORTIONS:
            values = ", ".join(
                f"{severity}={counts[entity_name][distortion][severity]}"
                for severity, _, _ in SEVERITIES
            )
            print(f"  {distortion}: {values}")
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare overall severity-label counts for human annotators and full-1000 models."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISTORTIONS, nice_axis, svg_header
from plot_annotator_overall_severity_counts import aggregate_counts
from plot_annotator_severity_distributions import SEVERITIES, load_counts


MODEL_SOURCES = (
    (
        "InternVL-U 4B",
        "InternVL-U",
        "4B",
        "results/json/internvlu_4b_full1000_v1.jsonl",
        "P3_decomposed_checklist",
    ),
    (
        "MammothModa2",
        "MammothModa2",
        "Dev",
        "results/json/mammothmoda2_dev_full1000_merged_v1.jsonl",
        "P0_direct_baseline",
    ),
    (
        "S1-Omni-Image 54B",
        "S1-Omni-Image",
        "54B",
        "results/json/s1_omni_image_54b_full1000_v1.jsonl",
        "P1_expert_role",
    ),
    (
        "SenseNova-U1 8B",
        "SenseNova-U1",
        "8B",
        "results/json/sensenova_u1_8b_mot_sft_full1000_v1.jsonl",
        "P0_direct_baseline",
    ),
)


def load_model_totals(
    root_dir: Path, expected_images: int
) -> tuple[dict[str, Counter[str]], dict[str, str]]:
    valid_severities = {severity for severity, _, _ in SEVERITIES}
    totals: dict[str, Counter[str]] = {}
    prompts: dict[str, str] = {}

    for model_name, _, _, relative_path, prompt_id in MODEL_SOURCES:
        path = root_dir / relative_path
        model_counts: Counter[str] = Counter()
        image_ids: set[str] = set()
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
                    model_counts[severity] += 1

        if len(image_ids) != expected_images:
            raise ValueError(
                f"Expected {expected_images} images for {model_name}/{prompt_id}, "
                f"found {len(image_ids)}"
            )
        expected_decisions = expected_images * len(DISTORTIONS)
        if sum(model_counts.values()) != expected_decisions:
            raise ValueError(
                f"Expected {expected_decisions} severity decisions for {model_name}, "
                f"found {sum(model_counts.values())}"
            )
        totals[model_name] = model_counts
        prompts[model_name] = prompt_id

    return totals, prompts


def write_svg(
    path: Path,
    totals: dict[str, Counter[str]],
    entities: list[tuple[str, str, str, str]],
    decisions_per_entity: int,
    model_prompts: dict[str, str],
) -> None:
    width, height = 1800, 830
    left, top, right, bottom = 120, 145, 45, 175
    plot_width = width - left - right
    plot_height = height - top - bottom
    baseline = top + plot_height
    maximum = max(
        totals[entity_name][severity]
        for entity_name, _, _, _ in entities
        for severity, _, _ in SEVERITIES
    )
    axis_max, tick_step = nice_axis(maximum)
    title = "Overall Severity Assignments: Human Annotators and Models"
    description = (
        "Grouped bars compare total none, low, medium, and high assignments across "
        "three human annotators and four full-1000 model prediction sets."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Five distortions × 1,000 images = {decisions_per_entity:,} decisions per entity; "
            "models use their best development-set prompt</text>",
        ]
    )

    legend_width = len(SEVERITIES) * 150
    legend_start = (width - legend_width) / 2
    for index, (_, label, color) in enumerate(SEVERITIES):
        legend_x = legend_start + index * 150
        parts.append(
            f'<rect x="{legend_x}" y="96" width="18" height="18" rx="2" '
            f'fill="{color}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 27}" y="110" class="tick">{escape(label)}</text>'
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
    axis_x = 32
    axis_y = top + plot_height / 2
    parts.append(
        f'<text x="{axis_x}" y="{axis_y}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {axis_x} {axis_y})">Number of assignments</text>'
    )

    group_width = plot_width / len(entities)
    gap = 6
    bar_width = 42
    total_bar_width = len(SEVERITIES) * bar_width + (len(SEVERITIES) - 1) * gap
    for entity_index, (entity_name, label_line_1, label_line_2, entity_type) in enumerate(entities):
        group_start = (
            left
            + entity_index * group_width
            + (group_width - total_bar_width) / 2
        )
        for severity_index, (severity, _, color) in enumerate(SEVERITIES):
            value = totals[entity_name][severity]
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
        center = left + (entity_index + 0.5) * group_width
        parts.append(
            f'<text x="{center:.2f}" y="{baseline + 26}" text-anchor="middle" '
            f'class="entity-label"><tspan x="{center:.2f}" dy="0">'
            f"{escape(label_line_1)}</tspan><tspan x=\"{center:.2f}\" dy=\"17\">"
            f"{escape(label_line_2)}</tspan></text>"
        )
        if entity_type == "model":
            prompt_short = model_prompts[entity_name].split("_")[0]
            parts.append(
                f'<text x="{center:.2f}" y="{baseline + 68}" text-anchor="middle" '
                f'class="prompt-label">{escape(prompt_short)}</text>'
            )

    prompt_note = "; ".join(
        f"{name}: {prompt}" for name, prompt in model_prompts.items()
    )
    parts.append(
        f'<text x="{width / 2}" y="{height - 24}" text-anchor="middle" '
        f'class="subtitle">Model prompts — {escape(prompt_note)}</text>'
    )
    parts.append(
        "<style>.bar-value { font-size: 10px; font-weight: 700; } "
        ".entity-label { font-size: 13px; font-weight: 700; } "
        ".prompt-label { font-size: 11px; fill: #666; }</style>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_summary(
    path: Path,
    totals: dict[str, Counter[str]],
    entities: list[tuple[str, str, str, str]],
    decisions_per_entity: int,
    model_prompts: dict[str, str],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "entity_type",
                "entity",
                "prompt_id",
                "severity",
                "assignment_count",
                "percentage",
            ]
        )
        for entity_name, _, _, entity_type in entities:
            prompt_id = model_prompts.get(entity_name, "")
            for severity, _, _ in SEVERITIES:
                value = totals[entity_name][severity]
                writer.writerow(
                    [
                        entity_type,
                        entity_name,
                        prompt_id,
                        severity,
                        value,
                        f"{100 * value / decisions_per_entity:.2f}",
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
    human_totals = aggregate_counts(human_counts, annotators)
    model_totals, model_prompts = load_model_totals(root_dir, total_images)

    totals = {f"Human {annotator}": human_totals[annotator] for annotator in annotators}
    totals.update(model_totals)
    entities: list[tuple[str, str, str, str]] = [
        (f"Human {annotator}", "Human", annotator, "human") for annotator in annotators
    ]
    entities.extend(
        (model_name, label_line_1, label_line_2, "model")
        for model_name, label_line_1, label_line_2, _, _ in MODEL_SOURCES
    )
    decisions_per_entity = total_images * len(DISTORTIONS)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "human_model_overall_severity_counts.svg"
    summary_path = args.output_dir / "human_model_overall_severity_counts.csv"
    write_svg(plot_path, totals, entities, decisions_per_entity, model_prompts)
    write_summary(summary_path, totals, entities, decisions_per_entity, model_prompts)

    for entity_name, _, _, _ in entities:
        values = ", ".join(
            f"{severity}={totals[entity_name][severity]}" for severity, _, _ in SEVERITIES
        )
        print(f"{entity_name}: {values}; total={sum(totals[entity_name].values())}")
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

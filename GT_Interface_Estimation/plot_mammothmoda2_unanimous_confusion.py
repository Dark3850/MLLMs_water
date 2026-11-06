#!/usr/bin/env python3
"""Compare MammothModa2 presence predictions with unanimous human labels."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from analyze_annotator_disagreement import DISPLAY_NAMES, DISTORTIONS, svg_header


VALID_SEVERITIES = {"none", "low", "medium", "high"}
CELL_KEYS = ("tn", "fp", "fn", "tp")
CELL_NAMES = {"tn": "TN", "fp": "FP", "fn": "FN", "tp": "TP"}


def load_human_votes(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image_id"}
        for distortion in DISTORTIONS:
            required.update(
                {
                    f"{distortion}_majority_vote",
                    f"{distortion}_vote_error_rate",
                }
            )
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing human-label columns: {', '.join(sorted(missing))}")

        rows: dict[str, dict[str, str]] = {}
        for line_number, row in enumerate(reader, start=2):
            image_id = row["image_id"].strip()
            if image_id in rows:
                raise ValueError(f"Duplicate human image_id at line {line_number}: {image_id}")
            rows[image_id] = row
    return rows


def load_model_predictions(
    path: Path, prompt_id: str
) -> dict[str, dict[str, str]]:
    predictions: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            if record.get("prompt_id") != prompt_id:
                continue
            if record.get("error") is not None:
                raise ValueError(
                    f"Model error for {record.get('image_id')} at JSONL line {line_number}"
                )
            image_id = str(record["image_id"]).strip()
            if image_id in predictions:
                raise ValueError(
                    f"Duplicate model prediction for {image_id}, prompt {prompt_id}"
                )
            parsed = record.get("parsed_response") or {}
            distortion_results = parsed.get("distortions") or {}
            severities: dict[str, str] = {}
            for distortion in DISTORTIONS:
                result = distortion_results.get(distortion) or {}
                severity = str(result.get("severity", "")).strip().lower()
                if severity not in VALID_SEVERITIES:
                    raise ValueError(
                        f"Invalid model severity {severity!r} for {image_id}/{distortion}"
                    )
                severities[distortion] = severity
            predictions[image_id] = severities
    if not predictions:
        raise ValueError(f"No predictions found for prompt {prompt_id!r}")
    return predictions


def calculate_confusions(
    humans: dict[str, dict[str, str]],
    predictions: dict[str, dict[str, str]],
) -> tuple[dict[str, Counter[str]], list[dict[str, str | int]]]:
    human_ids = set(humans)
    model_ids = set(predictions)
    if human_ids != model_ids:
        missing_model = sorted(human_ids - model_ids)
        missing_human = sorted(model_ids - human_ids)
        raise ValueError(
            f"Image ID mismatch: {len(missing_model)} missing model predictions, "
            f"{len(missing_human)} missing human labels"
        )

    matrices = {distortion: Counter({key: 0 for key in CELL_KEYS}) for distortion in DISTORTIONS}
    comparisons: list[dict[str, str | int]] = []
    for image_id in sorted(humans):
        human_row = humans[image_id]
        for distortion in DISTORTIONS:
            if float(human_row[f"{distortion}_vote_error_rate"]) != 0.0:
                continue
            human_severity = human_row[f"{distortion}_majority_vote"].strip().lower()
            model_severity = predictions[image_id][distortion]
            if human_severity not in VALID_SEVERITIES:
                raise ValueError(
                    f"Invalid unanimous human severity {human_severity!r} for "
                    f"{image_id}/{distortion}"
                )
            actual_present = human_severity != "none"
            predicted_present = model_severity != "none"
            if not actual_present and not predicted_present:
                cell = "tn"
            elif not actual_present and predicted_present:
                cell = "fp"
            elif actual_present and not predicted_present:
                cell = "fn"
            else:
                cell = "tp"
            matrices[distortion][cell] += 1
            comparisons.append(
                {
                    "image_id": image_id,
                    "distortion": distortion,
                    "human_unanimous_severity": human_severity,
                    "human_presence": int(actual_present),
                    "model_severity": model_severity,
                    "model_presence": int(predicted_present),
                    "confusion_cell": cell.upper(),
                }
            )
    return matrices, comparisons


def safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def metrics_for(matrix: Counter[str]) -> dict[str, float | int]:
    tn, fp, fn, tp = (matrix[key] for key in CELL_KEYS)
    total = tn + fp + fn + tp
    return {
        "unanimous_images": total,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": safe_divide(tn + tp, total),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "specificity": safe_divide(tn, tn + fp),
        "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
    }


def cell_color(value: int, maximum: int) -> tuple[str, str]:
    ratio = value / maximum if maximum else 0.0
    light = (239, 246, 255)
    dark = (8, 81, 156)
    rgb = tuple(round(light[i] + ratio * (dark[i] - light[i])) for i in range(3))
    text_color = "#ffffff" if ratio >= 0.52 else "#1a1a1a"
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})", text_color


def draw_matrix_panel(
    parts: list[str],
    *,
    x: int,
    y: int,
    distortion: str,
    matrix: Counter[str],
) -> None:
    panel_width, panel_height = 420, 380
    matrix_left, matrix_top = x + 125, y + 115
    cell_width, cell_height = 128, 100
    values = [matrix[key] for key in CELL_KEYS]
    maximum = max(values)
    total = sum(values)
    metrics = metrics_for(matrix)

    parts.append(
        f'<rect x="{x}" y="{y}" width="{panel_width}" height="{panel_height}" '
        'rx="7" fill="#ffffff" stroke="#c8c8c8" stroke-width="1.5"/>'
    )
    parts.append(
        f'<text x="{x + panel_width / 2}" y="{y + 31}" text-anchor="middle" '
        f'class="panel-title">{escape(DISPLAY_NAMES[distortion])}</text>'
    )
    parts.append(
        f'<text x="{x + panel_width / 2}" y="{y + 57}" text-anchor="middle" '
        f'class="subtitle">n={total:,} unanimous · accuracy={float(metrics["accuracy"]):.1%}</text>'
    )
    parts.append(
        f'<text x="{matrix_left + cell_width}" y="{matrix_top - 52}" '
        'text-anchor="middle" class="axis-label">Model prediction</text>'
    )
    for column, label in enumerate(("Absent", "Present")):
        parts.append(
            f'<text x="{matrix_left + (column + 0.5) * cell_width}" '
            f'y="{matrix_top - 20}" text-anchor="middle" class="tick">{label}</text>'
        )
    for row, label in enumerate(("Absent", "Present")):
        parts.append(
            f'<text x="{matrix_left - 14}" y="{matrix_top + (row + 0.5) * cell_height + 5}" '
            f'text-anchor="end" class="tick">{label}</text>'
        )
    axis_x = x + 27
    axis_y = matrix_top + cell_height
    parts.append(
        f'<text x="{axis_x}" y="{axis_y}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {axis_x} {axis_y})">Human unanimous label</text>'
    )

    cell_layout = (
        (0, 0, "tn"),
        (0, 1, "fp"),
        (1, 0, "fn"),
        (1, 1, "tp"),
    )
    for row, column, key in cell_layout:
        value = matrix[key]
        cell_x = matrix_left + column * cell_width
        cell_y = matrix_top + row * cell_height
        fill, text_color = cell_color(value, maximum)
        percentage = 100 * value / total if total else 0.0
        parts.append(
            f'<rect x="{cell_x}" y="{cell_y}" width="{cell_width}" '
            f'height="{cell_height}" fill="{fill}" stroke="#ffffff" stroke-width="2"/>'
        )
        parts.append(
            f'<text x="{cell_x + cell_width / 2}" y="{cell_y + 37}" '
            f'text-anchor="middle" font-size="14" font-weight="700" style="fill:{text_color}">'
            f"{CELL_NAMES[key]}</text>"
        )
        parts.append(
            f'<text x="{cell_x + cell_width / 2}" y="{cell_y + 65}" '
            f'text-anchor="middle" font-size="24" font-weight="700" style="fill:{text_color}">'
            f"{value}</text>"
        )
        parts.append(
            f'<text x="{cell_x + cell_width / 2}" y="{cell_y + 86}" '
            f'text-anchor="middle" font-size="12" style="fill:{text_color}">'
            f"{percentage:.1f}%</text>"
        )


def write_overview_svg(
    path: Path,
    matrices: dict[str, Counter[str]],
    *,
    model_name: str,
    prompt_id: str,
) -> None:
    width, height = 1480, 980
    title = "MammothModa2 vs Unanimous Human Labels: Binary Presence"
    description = (
        "Five 2-by-2 confusion matrices compare distortion absence and presence "
        "between unanimous human annotations and MammothModa2 predictions."
    )
    parts = svg_header(width, height, title, description)
    parts.extend(
        [
            f'<text class="title" x="{width / 2}" y="42" text-anchor="middle">'
            f"{escape(title)}</text>",
            f'<text class="subtitle" x="{width / 2}" y="70" text-anchor="middle">'
            f"Model: {escape(model_name)} · Prompt: {escape(prompt_id)} · "
            "Present = low, medium, or high</text>",
            '<style>.panel-title { font-size: 21px; font-weight: 700; }</style>',
        ]
    )

    positions = (
        (70, 105),
        (530, 105),
        (990, 105),
        (300, 555),
        (760, 555),
    )
    for distortion, (x, y) in zip(DISTORTIONS, positions):
        draw_matrix_panel(parts, x=x, y=y, distortion=distortion, matrix=matrices[distortion])

    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_outputs(
    output_dir: Path,
    matrices: dict[str, Counter[str]],
    comparisons: list[dict[str, str | int]],
    prompt_id: str,
) -> None:
    summary_path = output_dir / "mammothmoda2_p0_unanimous_presence_confusion.csv"
    summary_fields = [
        "distortion",
        "prompt_id",
        "unanimous_images",
        "tn",
        "fp",
        "fn",
        "tp",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for distortion in DISTORTIONS:
            values = metrics_for(matrices[distortion])
            row: dict[str, str | int] = {"distortion": distortion, "prompt_id": prompt_id}
            for key, value in values.items():
                row[key] = f"{value:.6f}" if isinstance(value, float) else value
            writer.writerow(row)

    detail_path = output_dir / "mammothmoda2_p0_unanimous_presence_comparisons.csv"
    with detail_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    root_dir = project_dir.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--human-labels",
        type=Path,
        default=project_dir / "labels" / "ground_truth_labels_majority_vote.csv",
    )
    parser.add_argument(
        "--model-results",
        type=Path,
        default=root_dir / "results" / "json" / "mammothmoda2_dev_full1000_merged_v1.jsonl",
    )
    parser.add_argument("--prompt-id", default="P0_direct_baseline")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "plots")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    humans = load_human_votes(args.human_labels)
    predictions = load_model_predictions(args.model_results, args.prompt_id)
    matrices, comparisons = calculate_confusions(humans, predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "mammothmoda2_p0_unanimous_presence_confusion.svg"
    write_overview_svg(
        plot_path,
        matrices,
        model_name="MammothModa2-Dev",
        prompt_id=args.prompt_id,
    )
    write_outputs(args.output_dir, matrices, comparisons, args.prompt_id)

    print(f"Human images: {len(humans):,}; model images: {len(predictions):,}")
    for distortion in DISTORTIONS:
        matrix = matrices[distortion]
        values = metrics_for(matrix)
        print(
            f"{distortion}: n={values['unanimous_images']}, "
            f"TN={matrix['tn']}, FP={matrix['fp']}, FN={matrix['fn']}, "
            f"TP={matrix['tp']}, accuracy={float(values['accuracy']):.3f}"
        )
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()

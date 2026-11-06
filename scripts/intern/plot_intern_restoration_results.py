#!/usr/bin/env python3
"""Create source-versus-restoration comparison grids for an InternVL-U run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = Path("experiments/internvlu_restoration_top10.json")
DEFAULT_PROMPTS = Path(
    "prompts/restoration/internvlu_restoration_prompts.json"
)


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    records.append(value)
    if not records:
        raise ValueError(f"No records found in {path}.")
    return records


def load_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def make_cell(
    image_path: Path,
    title: str,
    cell_size: int,
    title_height: int,
    font: ImageFont.ImageFont,
) -> Image.Image:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    fitted = ImageOps.contain(
        image,
        (cell_size, cell_size),
        method=Image.Resampling.LANCZOS,
    )
    cell = Image.new(
        "RGB", (cell_size, cell_size + title_height), (255, 255, 255)
    )
    x = (cell_size - fitted.width) // 2
    y = title_height + (cell_size - fitted.height) // 2
    cell.paste(fitted, (x, y))
    draw = ImageDraw.Draw(cell)
    box = draw.textbbox((0, 0), title, font=font)
    text_width = box[2] - box[0]
    draw.text(
        ((cell_size - text_width) // 2, 8),
        title,
        fill=(20, 20, 20),
        font=font,
    )
    return cell


def compose_grid(rows: list[list[Image.Image]], gap: int = 8) -> Image.Image:
    if not rows or not rows[0]:
        raise ValueError("Cannot compose an empty grid.")
    columns = max(len(row) for row in rows)
    cell_width = max(cell.width for row in rows for cell in row)
    cell_height = max(cell.height for row in rows for cell in row)
    canvas = Image.new(
        "RGB",
        (
            columns * cell_width + (columns + 1) * gap,
            len(rows) * cell_height + (len(rows) + 1) * gap,
        ),
        (225, 225, 225),
    )
    for row_index, row in enumerate(rows):
        for column_index, cell in enumerate(row):
            x = gap + column_index * (cell_width + gap)
            y = gap + row_index * (cell_height + gap)
            canvas.paste(cell, (x, y))
    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, help="Restoration JSONL records.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--cell-size", type=int, default=320)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    if args.cell_size < 128:
        parser.error("--cell-size must be at least 128")
    return args


def main() -> None:
    args = parse_args()
    records_path = project_path(args.records)
    manifest = load_json(project_path(args.manifest))
    prompt_document = load_json(project_path(args.prompt_file))
    prompt_ids = [
        str(prompt["prompt_id"]) for prompt in prompt_document["prompts"]
    ]
    prompt_labels = {
        "R0_priority_direct": "R0 direct",
        "R1_expert_optics": "R1 expert",
        "R2_reasoning_guided": "R2 reasoning",
        "R3_conservative_constraints": "R3 conservative",
    }
    images = sorted(
        manifest["images"], key=lambda item: int(item["selection_rank"])
    )
    records = load_records(records_path)
    run_names = {str(record["run_name"]) for record in records}
    if len(run_names) != 1:
        raise ValueError(f"Expected one run name; found {sorted(run_names)}")
    run_name = next(iter(run_names))
    output_dir = project_path(
        args.output_dir or Path("results/plots") / run_name
    )

    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        if record.get("error") or not record.get("output_path"):
            continue
        key = (str(record["image_id"]), str(record["prompt_id"]))
        by_key[key] = record

    missing = [
        (str(item["image_id"]), prompt_id)
        for item in images
        for prompt_id in prompt_ids
        if (str(item["image_id"]), prompt_id) not in by_key
    ]
    if missing and not args.allow_incomplete:
        preview = ", ".join(f"{image}/{prompt}" for image, prompt in missing[:8])
        raise ValueError(
            f"Missing {len(missing)} successful outputs ({preview}). "
            "Use --allow-incomplete to plot partial results."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    font = load_font(max(14, args.cell_size // 18))
    title_height = max(40, args.cell_size // 8)
    overview_rows: list[list[Image.Image]] = []
    saved: list[Path] = []

    for item in images:
        image_id = str(item["image_id"])
        source_path = project_path(Path(str(item["image_path"])))
        row = [
            make_cell(
                source_path,
                f"{int(item['selection_rank']):02d} {image_id} source",
                args.cell_size,
                title_height,
                font,
            )
        ]
        for prompt_id in prompt_ids:
            record = by_key.get((image_id, prompt_id))
            if record is None:
                blank = Image.new(
                    "RGB",
                    (args.cell_size, args.cell_size + title_height),
                    (245, 245, 245),
                )
                draw = ImageDraw.Draw(blank)
                draw.text((12, 12), f"{prompt_id}\nmissing", fill=(150, 0, 0), font=font)
                row.append(blank)
                continue
            row.append(
                make_cell(
                    project_path(Path(str(record["output_path"]))),
                    prompt_labels.get(prompt_id, prompt_id),
                    args.cell_size,
                    title_height,
                    font,
                )
            )
        overview_rows.append(row)
        per_image = compose_grid([row])
        path = output_dir / f"{image_id}_restoration_comparison.png"
        per_image.save(path, format="PNG", optimize=True)
        saved.append(path)

    overview = compose_grid(overview_rows)
    overview_path = output_dir / f"{run_name}_restoration_comparison_grid.png"
    overview.save(overview_path, format="PNG", optimize=True)
    saved.append(overview_path)
    print(f"Created {len(saved)} comparison figures:")
    for path in saved:
        try:
            print(f"  {path.relative_to(REPO_ROOT)}")
        except ValueError:
            print(f"  {path}")


if __name__ == "__main__":
    main()

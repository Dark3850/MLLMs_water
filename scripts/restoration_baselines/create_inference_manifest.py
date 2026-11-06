#!/usr/bin/env python3
"""Create a restoration-only manifest that contains no ground-truth fields."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "experiments/internvlu_restoration_benchmark100.json"
DEFAULT_OUTPUT = ROOT / "experiments/restoration_benchmark100_inference_only.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def clean_item(item: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "image_id",
        "image_path",
        "source",
        "source_rank",
        "selection_rank",
        "assessment_prompt_id",
        "assessment_repeat_index",
        "diagnosis",
        "correction_scores",
        "correction_plan",
        "max_correction_score",
        "total_correction_score",
    }
    cleaned = {key: item[key] for key in allowed if key in item}
    required = {
        "image_id",
        "image_path",
        "source",
        "selection_rank",
        "diagnosis",
        "correction_plan",
    }
    missing = required - set(cleaned)
    if missing:
        raise ValueError(
            f"{item.get('image_id', '<unknown>')} missing {sorted(missing)}"
        )
    forbidden = [
        key
        for key in cleaned
        if "ground_truth" in key.lower() or key.lower().startswith("gt_")
    ]
    if forbidden:
        raise ValueError(f"Ground-truth fields survived sanitization: {forbidden}")
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    source = args.source if args.source.is_absolute() else ROOT / args.source
    output = args.output if args.output.is_absolute() else ROOT / args.output
    document = json.loads(source.read_text(encoding="utf-8"))
    images = [clean_item(item) for item in document["images"]]
    if len(images) != 100 or len({item["image_id"] for item in images}) != 100:
        raise ValueError("Expected exactly 100 unique restoration images.")
    cleaned = {
        "schema_version": 1,
        "selection_name": "restoration_benchmark100_inference_only",
        "purpose": "Restoration input only; deliberately excludes paths, labels, statistics, and metrics derived from ground truth.",
        "derived_from": portable(source),
        "derived_from_sha256": sha256(source),
        "selection_method": document.get("selection_method"),
        "seed": document.get("seed"),
        "source_quota": document.get("source_quota"),
        "selected_count": len(images),
        "images": images,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Wrote {portable(output)} with {len(images)} images; sha256={sha256(output)}"
    )


if __name__ == "__main__":
    main()

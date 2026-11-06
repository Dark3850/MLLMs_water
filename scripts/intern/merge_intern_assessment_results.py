#!/usr/bin/env python3
"""Merge compatible InternVL-U assessment JSONL runs into one dataset.

The grouped JSON contains one object per image and keeps every prompt-level
estimation. The companion JSONL remains compatible with the existing plotting
and evaluation scripts. Original run names and source files are retained on
every record as provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_KEYS = {
    "image_id",
    "image_path",
    "prompt_id",
    "repeat_index",
    "parsed_response",
    "error",
}
SETTING_KEYS = (
    "model",
    "model_revision",
    "temperature",
    "top_p",
    "num_beams",
    "max_new_tokens",
    "seed",
    "dtype",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record is not an object")
            missing = sorted(REQUIRED_KEYS - record.keys())
            if missing:
                raise ValueError(
                    f"{path}:{line_number}: missing keys: {', '.join(missing)}"
                )
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return records


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(temporary, 0o600)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Source JSONL files")
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--expected-prompts", type=int)
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Allow records with a non-empty runtime error field.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source_rows: list[tuple[Path, dict[str, Any]]] = []
    source_metadata: list[dict[str, Any]] = []
    for input_path in args.inputs:
        path = input_path.resolve()
        rows = load_jsonl(path)
        source_rows.extend((path, record) for record in rows)
        source_metadata.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "records": len(rows),
                "images": len({str(record["image_id"]) for record in rows}),
                "run_names": sorted({str(record.get("run_name", "")) for record in rows}),
            }
        )

    tuple_keys: set[tuple[int, str, str]] = set()
    images: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    settings: dict[str, set[str]] = {key: set() for key in SETTING_KEYS}
    runtime_errors = 0
    validation_warning_records = 0
    validation_warning_items = 0

    for source_path, original in source_rows:
        record = dict(original)
        key = (
            int(record["repeat_index"]),
            str(record["image_id"]),
            str(record["prompt_id"]),
        )
        if key in tuple_keys:
            raise ValueError(f"Duplicate repeat/image/prompt tuple: {key}")
        tuple_keys.add(key)
        if record.get("error"):
            runtime_errors += 1
        warnings = record.get("validation_errors") or []
        if warnings:
            validation_warning_records += 1
            validation_warning_items += len(warnings)
        if not isinstance(record.get("parsed_response"), dict):
            raise ValueError(f"Missing parsed response for tuple: {key}")
        for setting in SETTING_KEYS:
            settings[setting].add(json.dumps(record.get(setting), sort_keys=True))
        record["source_run_name"] = record.get("run_name")
        record["source_result_file"] = str(source_path)
        record["run_name"] = args.run_name
        images[str(record["image_id"])].append(record)

    if runtime_errors and not args.allow_errors:
        raise ValueError(
            f"Found {runtime_errors} runtime-error record(s); use --allow-errors to retain them."
        )
    if args.expected_images is not None and len(images) != args.expected_images:
        raise ValueError(f"Expected {args.expected_images} images, found {len(images)}")

    prompt_ids = sorted({str(record["prompt_id"]) for _, record in source_rows})
    if args.expected_prompts is not None and len(prompt_ids) != args.expected_prompts:
        raise ValueError(f"Expected {args.expected_prompts} prompts, found {len(prompt_ids)}")
    expected_prompt_set = set(prompt_ids)
    repeats = sorted({int(record["repeat_index"]) for _, record in source_rows})
    for image_id, records in images.items():
        observed = {str(record["prompt_id"]) for record in records}
        if observed != expected_prompt_set:
            raise ValueError(
                f"{image_id}: prompt coverage mismatch; expected {sorted(expected_prompt_set)}, "
                f"found {sorted(observed)}"
            )

    inconsistent_settings = {
        key: sorted(values) for key, values in settings.items() if len(values) != 1
    }
    if inconsistent_settings:
        raise ValueError(f"Incompatible generation settings: {inconsistent_settings}")

    ordered_records = sorted(
        (record for records in images.values() for record in records),
        key=lambda record: (
            str(record["image_id"]),
            int(record["repeat_index"]),
            str(record["prompt_id"]),
        ),
    )
    grouped_images = []
    for image_id in sorted(images):
        records = sorted(
            images[image_id],
            key=lambda record: (int(record["repeat_index"]), str(record["prompt_id"])),
        )
        grouped_images.append(
            {
                "image_id": image_id,
                "image_path": records[0]["image_path"],
                "estimations": records,
            }
        )

    warning_counts = Counter(
        warning
        for record in ordered_records
        for warning in (record.get("validation_errors") or [])
    )
    document = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "image_count": len(grouped_images),
        "estimation_count": len(ordered_records),
        "prompt_ids": prompt_ids,
        "repeat_indices": repeats,
        "generation_settings": {
            key: json.loads(next(iter(values))) for key, values in settings.items()
        },
        "quality_summary": {
            "runtime_error_records": runtime_errors,
            "missing_parsed_response_records": 0,
            "validation_warning_records": validation_warning_records,
            "validation_warning_items": validation_warning_items,
            "validation_warning_counts": dict(sorted(warning_counts.items())),
        },
        "sources": source_metadata,
        "images": grouped_images,
    }

    jsonl_text = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in ordered_records
    )
    atomic_write_text(args.output_jsonl, jsonl_text)
    atomic_write_text(
        args.output_json,
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
    )
    print(f"Images: {len(grouped_images)}")
    print(f"Estimations: {len(ordered_records)}")
    print(f"Runtime errors: {runtime_errors}")
    print(f"Validation-warning records: {validation_warning_records}")
    print(f"Grouped JSON: {args.output_json}")
    print(f"Flat JSONL: {args.output_jsonl}")


if __name__ == "__main__":
    main()

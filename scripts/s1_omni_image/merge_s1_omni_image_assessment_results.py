#!/usr/bin/env python3
"""Merge compatible S1-Omni-Image assessment JSONL runs.

Creates a grouped JSON document (one object per image) and a flat JSONL file
compatible with the existing plotting/evaluation scripts. Source run metadata
is retained on every estimation.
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


REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_KEYS = {
    "image_id",
    "image_path",
    "prompt_id",
    "repeat_index",
    "parsed_response",
    "error",
}
GENERATION_KEYS = (
    "model_revision",
    "temperature",
    "top_p",
    "num_beams",
    "max_new_tokens",
    "seed",
    "dtype",
    "load_4bit",
    "load_8bit",
    "routing_mode",
    "thinking_mode",
    "sampling_mode",
)
EXECUTION_KEYS = (
    "backend",
    "gpu_count",
    "use_flash_attention",
    "conversation_mode",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            missing = sorted(REQUIRED_KEYS - row.keys())
            if missing:
                raise ValueError(
                    f"{path}:{line_number}: missing keys: {', '.join(missing)}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def canonical_model(value: Any) -> str:
    path = Path(str(value))
    if not path.is_absolute():
        path = REPO_ROOT / path
    return str(path.resolve())


def atomic_write(path: Path, text: str) -> None:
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
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--expected-images", type=int, default=1000)
    parser.add_argument("--expected-prompts", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source_rows: list[tuple[Path, dict[str, Any]]] = []
    sources: list[dict[str, Any]] = []
    for input_path in args.inputs:
        path = input_path.resolve()
        rows = load_jsonl(path)
        source_rows.extend((path, row) for row in rows)
        sources.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "records": len(rows),
                "images": len({str(row["image_id"]) for row in rows}),
                "run_names": sorted(
                    {str(row.get("run_name", "")) for row in rows}
                ),
            }
        )

    tuple_keys: set[tuple[int, str, str]] = set()
    images: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    settings = {key: set() for key in GENERATION_KEYS}
    models: set[str] = set()
    execution_variants = {key: set() for key in EXECUTION_KEYS}
    warning_records = 0
    warning_items = 0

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
            raise ValueError(f"Runtime error in tuple {key}: {record['error']}")
        if not isinstance(record.get("parsed_response"), dict):
            raise ValueError(f"Missing parsed response for tuple: {key}")
        parsed_image_id = str(record["parsed_response"].get("image_id", ""))
        if parsed_image_id != str(record["image_id"]):
            raise ValueError(
                f"Parsed image_id mismatch for tuple {key}: {parsed_image_id!r}"
            )

        warnings = record.get("validation_errors") or []
        if warnings:
            warning_records += 1
            warning_items += len(warnings)
        for setting in GENERATION_KEYS:
            settings[setting].add(
                json.dumps(record.get(setting), sort_keys=True)
            )
        for setting in EXECUTION_KEYS:
            execution_variants[setting].add(
                json.dumps(record.get(setting), sort_keys=True)
            )

        source_model = record.get("model")
        models.add(canonical_model(source_model))
        record["source_run_name"] = record.get("run_name")
        record["source_result_file"] = str(source_path)
        record["source_model"] = source_model
        record["model"] = canonical_model(source_model)
        record["run_name"] = args.run_name
        images[str(record["image_id"])].append(record)

    if len(models) != 1:
        raise ValueError(f"Incompatible model paths: {sorted(models)}")
    inconsistent = {
        key: sorted(values) for key, values in settings.items() if len(values) != 1
    }
    if inconsistent:
        raise ValueError(f"Incompatible generation settings: {inconsistent}")
    if len(images) != args.expected_images:
        raise ValueError(
            f"Expected {args.expected_images} images, found {len(images)}"
        )

    prompt_ids = sorted({str(row["prompt_id"]) for _, row in source_rows})
    if len(prompt_ids) != args.expected_prompts:
        raise ValueError(
            f"Expected {args.expected_prompts} prompts, found {len(prompt_ids)}"
        )
    expected_prompts = set(prompt_ids)
    for image_id, records in images.items():
        observed = {str(record["prompt_id"]) for record in records}
        if observed != expected_prompts:
            raise ValueError(
                f"{image_id}: expected prompts {sorted(expected_prompts)}, "
                f"found {sorted(observed)}"
            )

    ordered = sorted(
        (record for records in images.values() for record in records),
        key=lambda record: (
            str(record["image_id"]),
            int(record["repeat_index"]),
            str(record["prompt_id"]),
        ),
    )
    grouped = [
        {
            "image_id": image_id,
            "image_path": sorted(
                images[image_id], key=lambda row: str(row["prompt_id"])
            )[0]["image_path"],
            "estimations": sorted(
                images[image_id],
                key=lambda row: (
                    int(row["repeat_index"]), str(row["prompt_id"])
                ),
            ),
        }
        for image_id in sorted(images)
    ]
    warning_counts = Counter(
        warning
        for record in ordered
        for warning in (record.get("validation_errors") or [])
    )
    document = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "image_count": len(grouped),
        "estimation_count": len(ordered),
        "prompt_ids": prompt_ids,
        "repeat_indices": sorted(
            {int(row["repeat_index"]) for _, row in source_rows}
        ),
        "generation_settings": {
            "model": next(iter(models)),
            **{
                key: json.loads(next(iter(values)))
                for key, values in settings.items()
            },
        },
        "execution_variants": {
            key: [json.loads(value) for value in sorted(values)]
            for key, values in execution_variants.items()
        },
        "quality_summary": {
            "runtime_error_records": 0,
            "missing_parsed_response_records": 0,
            "validation_warning_records": warning_records,
            "validation_warning_items": warning_items,
            "validation_warning_counts": dict(sorted(warning_counts.items())),
        },
        "sources": sources,
        "images": grouped,
    }

    atomic_write(
        args.output_jsonl,
        "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
            + "\n"
            for record in ordered
        ),
    )
    atomic_write(
        args.output_json,
        json.dumps(document, ensure_ascii=False, indent=2) + "\n",
    )
    print(f"Images: {len(grouped)}")
    print(f"Estimations: {len(ordered)}")
    print(f"Runtime errors: 0")
    print(f"Validation-warning records: {warning_records}")
    print(f"Grouped JSON: {args.output_json}")
    print(f"Flat JSONL: {args.output_jsonl}")


if __name__ == "__main__":
    main()

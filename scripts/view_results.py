#!/usr/bin/env python3
"""Print pilot JSONL results in a compact, readable terminal format."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parent.parent
DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def iter_records(result_path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with result_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[{result_path.name}:{line_number}] Invalid JSON: {exc}")
                continue
            yield line_number, record


def format_record(record: dict[str, Any], index: int) -> str:
    image_id = record.get("image_id", "?")
    prompt_id = record.get("prompt_id", "?")
    model = record.get("model", "?")
    lines = [
        "=" * 88,
        f"[{index}] Image: {image_id} | Prompt: {prompt_id}",
        f"Model: {model}",
    ]

    if record.get("error"):
        lines.append(f"ERROR: {record['error']}")
        return "\n".join(lines)

    parsed = record.get("parsed_response") or {}
    distortions = parsed.get("distortions") or {}
    lines.extend(
        [
            "-" * 88,
            f"{'Distortion':<20} {'Severity':<10} {'Confidence':<12} Evidence",
            "-" * 88,
        ]
    )
    for name in DISTORTION_ORDER:
        assessment = distortions.get(name) or {}
        severity = str(assessment.get("severity", "?"))
        confidence = assessment.get("confidence", "?")
        evidence = str(assessment.get("evidence", ""))
        lines.append(
            f"{name.replace('_', ' ').title():<20} "
            f"{severity:<10} {str(confidence):<12} {evidence}"
        )

    lines.extend(
        [
            "-" * 88,
            f"Dominant distortion: {parsed.get('dominant_distortion', '?')}",
            f"Overall restoration need: {parsed.get('overall_restoration_need', '?')}",
        ]
    )
    validation_errors = record.get("validation_errors") or []
    if validation_errors:
        lines.append("Validation errors: " + "; ".join(validation_errors))
    usage = record.get("usage") or {}
    if usage:
        lines.append(
            f"Tokens: {usage.get('total_tokens', '?')} | Cost: {usage.get('cost', '?')}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="JSONL files to view.")
    parser.add_argument("--limit", type=int, help="Maximum matching records per file.")
    parser.add_argument("--image-id", help="Show only this image ID.")
    parser.add_argument("--prompt-id", help="Show only this prompt ID.")
    parser.add_argument(
        "--errors-only", action="store_true", help="Show only failed requests."
    )
    args = parser.parse_args()

    for requested_path in args.results:
        result_path = project_path(requested_path)
        print(f"\nFILE: {display_path(result_path)}")
        shown = 0
        for line_number, record in iter_records(result_path):
            if args.image_id and record.get("image_id") != args.image_id:
                continue
            if args.prompt_id and record.get("prompt_id") != args.prompt_id:
                continue
            if args.errors_only and not record.get("error"):
                continue
            print(format_record(record, line_number))
            shown += 1
            if args.limit is not None and shown >= args.limit:
                break
        if shown == 0:
            print("No matching records.")


if __name__ == "__main__":
    main()

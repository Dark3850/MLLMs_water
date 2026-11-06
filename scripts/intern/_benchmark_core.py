#!/usr/bin/env python3
"""Shared manifest, prompt, and structured-response utilities."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGE_LIST = Path("experiments/prompt_selection_dev.csv")
DEFAULT_IMAGE_DIR = Path("data/merged/images")
DEFAULT_PROMPTS = Path("prompts/v1/prompts.json")
RESULTS_DIR = Path("results/json")
METADATA_DIR = Path("results/metadata")
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DISTORTIONS = {
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
}
SEVERITIES = {"none", "low", "medium", "high"}


def project_path(path: Path) -> Path:
    """Resolve relative CLI paths from the repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    """Return a portable path for files inside the repository."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def portable_path(path: Path) -> str:
    """Store repository paths without a machine-specific absolute prefix."""
    return display_path(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_run_name(value: str) -> str:
    allowed = set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
    )
    if not value or any(character not in allowed for character in value):
        raise argparse.ArgumentTypeError(
            "use only letters, numbers, hyphens, and underscores"
        )
    return value


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return parsed


def probability(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("must be greater than 0 and at most 1")
    return parsed


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(path: Path) -> str | None:
    """Return the checked-out commit without failing outside a Git checkout."""
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def load_prompts(path: Path) -> dict[str, dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"No prompts found in {display_path(path)}.")
    prompts: dict[str, dict[str, str]] = {}
    for prompt_id, value in data.items():
        if not isinstance(value, dict):
            raise ValueError(f"Prompt '{prompt_id}' must be a JSON object.")
        missing = {"idea", "system", "user"} - set(value)
        if missing:
            raise ValueError(
                f"Prompt '{prompt_id}' is missing: {', '.join(sorted(missing))}"
            )
        prompts[str(prompt_id)] = {
            key: str(value[key]) for key in ("idea", "system", "user")
        }
    return prompts


def select_prompts(
    prompts: dict[str, dict[str, str]], requested: str
) -> list[str]:
    if requested.strip().lower() == "all":
        return list(prompts)
    selected = [
        value.strip() for value in requested.split(",") if value.strip()
    ]
    if not selected:
        raise ValueError("No prompt IDs were selected.")
    if len(selected) != len(set(selected)):
        raise ValueError("The prompt selection contains duplicates.")
    unknown = [value for value in selected if value not in prompts]
    if unknown:
        raise ValueError(
            "Unknown prompt IDs: "
            + ", ".join(unknown)
            + ". Available: "
            + ", ".join(prompts)
        )
    return selected


def load_image_list(path: Path) -> list[Path]:
    """Load repository-relative images from CSV or one-path-per-line text."""
    values: list[str]
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            column = (
                "image_path"
                if "image_path" in fields
                else "image_id"
                if "image_id" in fields
                else None
            )
            if column is None:
                raise ValueError(
                    f"{display_path(path)} needs an image_path or image_id "
                    "column."
                )
            values = [
                str(row.get(column, "")).strip()
                for row in reader
                if str(row.get(column, "")).strip()
            ]
    else:
        values = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]

    images: list[Path] = []
    seen: set[str] = set()
    for value in values:
        candidate = Path(value)
        if not candidate.suffix:
            candidate = candidate.with_suffix(".png")
        resolved = project_path(candidate)
        if not resolved.is_file() and len(candidate.parts) == 1:
            resolved = project_path(DEFAULT_IMAGE_DIR / candidate)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Listed image not found: {value} "
                f"(from {display_path(path)})"
            )
        if resolved.suffix.lower() not in VALID_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {display_path(resolved)}")
        key = str(resolved.resolve())
        if key in seen:
            raise ValueError(
                f"Duplicate image in {display_path(path)}: {value}"
            )
        seen.add(key)
        images.append(resolved)
    if not images:
        raise ValueError(f"No images found in {display_path(path)}.")
    return images


def collect_images(
    image: Path | None,
    image_list: Path | None,
    image_dir: Path | None,
    offset: int,
    limit: int | None,
) -> list[Path]:
    if image is not None:
        images = [project_path(image)]
        if not images[0].is_file():
            raise FileNotFoundError(images[0])
    elif image_dir is not None:
        directory = project_path(image_dir)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        images = sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
        )
    else:
        list_path = project_path(image_list or DEFAULT_IMAGE_LIST)
        if not list_path.is_file():
            raise FileNotFoundError(list_path)
        images = load_image_list(list_path)

    selected = images[offset:]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("Offset/limit selected zero images.")
    return selected


def extract_json(text: str) -> dict[str, Any]:
    """Extract the final JSON answer while preserving the raw response."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        if first_newline >= 0:
            cleaned = cleaned[first_newline + 1 :]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3].rstrip()

    # InternVL-U may emit a reasoning draft, </think>, and then its final
    # answer. Prefer the post-reasoning section but fall back to the complete
    # response if the final section contains no parseable object.
    sections = [cleaned]
    if "</think>" in cleaned:
        sections.insert(0, cleaned.rsplit("</think>", 1)[-1].strip())

    last_error: Exception | None = None
    for section in sections:
        start = section.find("{")
        if start < 0:
            continue
        json_text = section[start:]
        try:
            parsed, _ = json.JSONDecoder().raw_decode(json_text)
        except json.JSONDecodeError as original_error:
            # Tolerate Markdown-style escaped underscores in the structured
            # copy without modifying the stored raw response.
            repaired_text = json_text.replace("\\_", "_")
            if repaired_text == json_text:
                last_error = original_error
                continue
            try:
                parsed, _ = json.JSONDecoder().raw_decode(repaired_text)
            except json.JSONDecodeError:
                last_error = original_error
                continue
        if not isinstance(parsed, dict):
            last_error = ValueError("Response JSON must be an object.")
            continue
        return parsed

    if last_error is not None:
        raise last_error
    raise ValueError("Response does not contain a JSON object.")


def validate_output(
    result: dict[str, Any], expected_image_id: str
) -> list[str]:
    """Return schema violations without discarding a parseable response."""
    errors: list[str] = []
    if str(result.get("image_id", "")) != expected_image_id:
        errors.append(
            "image_id does not match the requested image "
            f"('{expected_image_id}')."
        )
    assessments = result.get("distortions")
    if not isinstance(assessments, dict):
        return errors + ["Missing or invalid 'distortions' object."]
    if set(assessments) != DISTORTIONS:
        errors.append(
            "Distortion keys do not exactly match the required five labels."
        )
    for name in sorted(DISTORTIONS):
        item = assessments.get(name)
        if not isinstance(item, dict):
            errors.append(f"{name}: assessment must be an object.")
            continue
        if item.get("severity") not in SEVERITIES:
            errors.append(f"{name}: invalid severity.")
        confidence = item.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            errors.append(f"{name}: confidence must be between 0 and 1.")
        if not isinstance(item.get("evidence"), str):
            errors.append(f"{name}: evidence must be a string.")
    if result.get("dominant_distortion") not in DISTORTIONS | {"none"}:
        errors.append("Invalid dominant_distortion.")
    if result.get("overall_restoration_need") not in SEVERITIES:
        errors.append("Invalid overall_restoration_need.")
    return errors



def completed_keys(path: Path) -> set[tuple[int, str, str]]:
    """Load completed repeat/image/prompt keys from a partial JSONL run."""
    keys: set[tuple[int, str, str]] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                keys.add(
                    (
                        int(record.get("repeat_index", 1)),
                        str(record["image_id"]),
                        str(record["prompt_id"]),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Cannot resume: invalid record on line {line_number} "
                    f"of {display_path(path)}: {exc}"
                ) from exc
    return keys

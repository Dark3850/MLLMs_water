#!/usr/bin/env python3
"""Analyze and plot latency, token usage, throughput, and GPU memory."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = Path("results/evaluation")
PLOTS_DIR = Path("results/plots")


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def load_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of "
                    f"{display_path(path)}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_number} of {display_path(path)} is not an "
                    "object."
                )
            records.append(record)
    if not records:
        raise ValueError(f"No records found in {display_path(path)}.")
    return records


def numeric_values(
    records: list[dict[str, Any]], field: str
) -> list[float]:
    values = []
    for record in records:
        value = record.get(field)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            values.append(float(value))
    return values


def mean(values: list[float]) -> float | str:
    return statistics.mean(values) if values else ""


def median(values: list[float]) -> float | str:
    return statistics.median(values) if values else ""


def sample_sd(values: list[float]) -> float | str:
    return statistics.stdev(values) if len(values) > 1 else ""


def percentile(values: list[float], probability: float) -> float | str:
    if not values:
        return ""
    ordered = sorted(values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def condition_key(record: dict[str, Any]) -> tuple[str, str, str]:
    backend = str(record.get("backend") or "unspecified")
    model = str(
        record.get("requested_model") or record.get("model") or "Unknown"
    )
    prompt_id = str(record.get("prompt_id") or "Unknown")
    return backend, model, prompt_id


def summarize(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[condition_key(record)].append(record)

    rows: list[dict[str, Any]] = []
    for (backend, model, prompt_id), group in sorted(groups.items()):
        latency = numeric_values(group, "response_latency_seconds")
        total_elapsed = numeric_values(group, "total_elapsed_seconds")
        prompt_tokens = numeric_values(group, "prompt_tokens")
        completion_tokens = numeric_values(group, "completion_tokens")
        total_tokens = numeric_values(group, "total_tokens")
        throughput = numeric_values(
            group, "observed_completion_tokens_per_second"
        )
        peak_memory = numeric_values(group, "peak_gpu_memory_gib")
        parsed = sum(
            isinstance(record.get("parsed_response"), dict)
            for record in group
        )
        valid = sum(
            isinstance(record.get("parsed_response"), dict)
            and not record.get("validation_errors")
            for record in group
        )
        errors = sum(bool(record.get("error")) for record in group)
        count = len(group)
        rows.append(
            {
                "backend": backend,
                "model": model,
                "prompt_id": prompt_id,
                "n_records": count,
                "n_errors": errors,
                "error_rate": errors / count,
                "parse_success_rate": parsed / count,
                "schema_valid_rate": valid / count,
                "latency_n": len(latency),
                "mean_response_latency_seconds": mean(latency),
                "median_response_latency_seconds": median(latency),
                "sd_response_latency_seconds": sample_sd(latency),
                "p95_response_latency_seconds": percentile(latency, 0.95),
                "mean_total_elapsed_seconds": mean(total_elapsed),
                "mean_prompt_tokens": mean(prompt_tokens),
                "mean_completion_tokens": mean(completion_tokens),
                "mean_total_tokens": mean(total_tokens),
                "total_completion_tokens": sum(completion_tokens),
                "mean_completion_tokens_per_second": mean(throughput),
                "sd_completion_tokens_per_second": sample_sd(throughput),
                "mean_peak_gpu_memory_gib": mean(peak_memory),
                "max_peak_gpu_memory_gib": max(peak_memory) if peak_memory else "",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def short_model(value: str) -> str:
    normalized = value.rstrip("/").replace("\\", "/")
    return normalized.split("/")[-1] or value


def chart_value(row: dict[str, Any], field: str) -> float:
    value = row.get(field)
    return float(value) if isinstance(value, (int, float)) else float("nan")


def save_plot(
    path: Path, rows: list[dict[str, Any]], result_name: str
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    labels = [
        f"{short_model(str(row['model']))}\n{row['prompt_id']}" for row in rows
    ]
    positions = list(range(len(rows)))
    width = max(12, 2.2 * len(rows))
    figure, axes = plt.subplots(2, 2, figsize=(width, 11))

    latency = [
        chart_value(row, "mean_response_latency_seconds") for row in rows
    ]
    latency_sd = [
        chart_value(row, "sd_response_latency_seconds") for row in rows
    ]
    latency_sd = [0.0 if math.isnan(value) else value for value in latency_sd]
    axes[0, 0].bar(positions, latency, yerr=latency_sd, capsize=4)
    axes[0, 0].set_title("Mean response latency (error bars: ±1 SD)")
    axes[0, 0].set_ylabel("Seconds per response")

    prompt_tokens = [chart_value(row, "mean_prompt_tokens") for row in rows]
    completion_tokens = [
        chart_value(row, "mean_completion_tokens") for row in rows
    ]
    axes[0, 1].bar(positions, prompt_tokens, label="Prompt tokens")
    axes[0, 1].bar(
        positions,
        completion_tokens,
        bottom=prompt_tokens,
        label="Completion tokens",
    )
    axes[0, 1].set_title("Mean token count per response")
    axes[0, 1].set_ylabel("Tokens")
    axes[0, 1].legend()

    throughput = [
        chart_value(row, "mean_completion_tokens_per_second") for row in rows
    ]
    axes[1, 0].bar(positions, throughput)
    axes[1, 0].set_title("Mean observed generation throughput")
    axes[1, 0].set_ylabel("Completion tokens per second")

    memory = [chart_value(row, "max_peak_gpu_memory_gib") for row in rows]
    axes[1, 1].bar(positions, memory)
    axes[1, 1].set_title("Maximum observed peak GPU allocation")
    axes[1, 1].set_ylabel("GiB")

    for axis in axes.flat:
        axis.set_xticks(positions, labels, rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    figure.suptitle(
        f"Local MLLM efficiency analysis\nRun: {result_name}", fontsize=15
    )
    figure.tight_layout(rect=[0, 0, 1, 0.95])
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="Input JSONL result file.")
    parser.add_argument("--csv-output", type=Path)
    parser.add_argument("--plot-output", type=Path)
    args = parser.parse_args()

    result_path = project_path(args.result)
    rows = summarize(load_records(result_path))
    csv_path = (
        project_path(args.csv_output)
        if args.csv_output
        else project_path(EVALUATION_DIR)
        / f"{result_path.stem}_efficiency_metrics.csv"
    )
    plot_path = (
        project_path(args.plot_output)
        if args.plot_output
        else project_path(PLOTS_DIR)
        / result_path.stem
        / f"{result_path.stem}_efficiency.png"
    )
    write_csv(csv_path, rows)
    save_plot(plot_path, rows, result_path.stem)

    for row in rows:
        print(
            f"{short_model(str(row['model']))} | {row['prompt_id']}: "
            f"latency={row['mean_response_latency_seconds']} s, "
            f"tokens={row['mean_total_tokens']}, "
            f"throughput={row['mean_completion_tokens_per_second']} tok/s, "
            f"peak GPU={row['max_peak_gpu_memory_gib']} GiB"
        )
    print(f"Efficiency CSV: {display_path(csv_path)}")
    print(f"Efficiency plot: {display_path(plot_path)}")


if __name__ == "__main__":
    main()

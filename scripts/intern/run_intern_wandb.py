#!/usr/bin/env python3
"""Run local InternVL-U with progressive Weights & Biases monitoring."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import _benchmark_core as core

DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITY_ORDER = ["none", "low", "medium", "high"]
SEVERITY_SCORE = {
    severity: index for index, severity in enumerate(SEVERITY_ORDER)
}
DEFAULT_WANDB_PROJECT = "water-distortion-internvlu-monitor"
INTERNVLU_SOURCE = core.REPO_ROOT / "models" / "InternVL-U"
DEFAULT_MODEL_PATH = Path("models/InternVL-U/checkpoints/InternVL-U")
CHECKPOINT_REVISION = "f012d760e69712bb47f7d3d09a24280f346cee01"


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


class InternVLUBackend:
    """Official pipeline adapter for a local InternVL-U checkpoint."""

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        source_path = str(INTERNVLU_SOURCE.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from internvlu import InternVLUPipeline

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run InternVL-U inside an allocated GPU job."
            )

        self.torch = torch
        self.args = args
        model_candidate = core.project_path(Path(args.model_path))
        model_path = (
            str(model_candidate) if model_candidate.exists() else args.model_path
        )
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype_map[args.dtype],
            "local_files_only": args.local_files_only,
        }
        if args.model_revision:
            load_kwargs["revision"] = args.model_revision

        self.pipeline = InternVLUPipeline.from_pretrained(
            model_path, **load_kwargs
        )
        self.pipeline.to(args.device)
        self.pipeline.vlm.eval()
        self.processor = self.pipeline.processor
        self.tokenizer = self.processor.tokenizer
        self.device = self.pipeline.vlm.device
        self.use_flash_attention = bool(
            getattr(self.pipeline.vlm.config.vision_config, "use_flash_attn", False)
        )
        self.resolved_model_revision = getattr(
            self.pipeline.vlm.config, "_commit_hash", None
        )
        if (
            self.resolved_model_revision is None
            and model_candidate.exists()
            and model_candidate.resolve()
            == core.project_path(DEFAULT_MODEL_PATH).resolve()
        ):
            self.resolved_model_revision = CHECKPOINT_REVISION

    def generate(
        self,
        image_path: Path,
        prompt: dict[str, str],
        image_id: str,
    ) -> tuple[str, dict[str, Any]]:
        from PIL import Image

        user_prompt = prompt["user"].replace("<IMAGE_ID>", image_id)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.args.max_new_tokens,
            "do_sample": self.args.temperature > 0,
            "num_beams": self.args.num_beams,
        }
        if self.args.temperature > 0:
            generation_kwargs.update(
                temperature=self.args.temperature,
                top_p=self.args.top_p,
            )

        with Image.open(image_path) as source_image:
            image = source_image.convert("RGB")
            tokenized = self.processor(
                prompt=user_prompt,
                image=image,
                generation_mode="text",
                padding=True,
                return_tensors="pt",
                system_prompt=prompt["system"],
            )
            input_tokens = int(tokenized.input_ids.shape[-1])
            del tokenized

            self.torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with self.torch.inference_mode():
                result = self.pipeline(
                    prompt=user_prompt,
                    image=image,
                    system_prompt=prompt["system"],
                    generation_mode="text",
                    **generation_kwargs,
                )
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        generated_ids = result.generate_output
        if not isinstance(generated_ids, self.torch.Tensor):
            generated_ids = generated_ids.sequences
        completion_tokens = int(generated_ids.shape[-1])
        output_text = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        metrics = {
            "prompt_tokens": input_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": input_tokens + completion_tokens,
            "response_latency_seconds": round(latency, 3),
            "observed_completion_tokens_per_second": (
                round(completion_tokens / latency, 3) if latency > 0 else None
            ),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
        }
        del result, generated_ids
        return output_text, metrics


class WandbMonitor:
    """Accumulate prediction summaries and periodically update W&B panels."""

    def __init__(
        self,
        args: argparse.Namespace,
        prompt_ids: list[str],
        run_config: dict[str, Any],
    ) -> None:
        self.enabled = False
        self.failed = False
        self.wandb: Any = None
        self.run: Any = None
        self.prompt_ids = prompt_ids
        self.histogram_every = args.wandb_histogram_every
        self.example_every = args.wandb_example_every
        self.recent_rows: deque[list[Any]] = deque(
            maxlen=args.wandb_table_rows
        )
        self.severity_values: dict[str, list[int]] = {
            prompt_id: [] for prompt_id in prompt_ids
        }
        self.records_by_key: dict[
            tuple[int, str, str], dict[str, Any]
        ] = {}

        if args.wandb_mode == "disabled":
            print("W&B monitoring disabled.")
            return

        try:
            import wandb

            tags = [
                tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()
            ]
            init_options: dict[str, Any] = {
                "project": args.wandb_project,
                "name": args.wandb_name or args.run_name,
                "mode": args.wandb_mode,
                "config": run_config,
                "tags": tags,
                "settings": wandb.Settings(init_timeout=60),
            }
            if args.wandb_entity:
                init_options["entity"] = args.wandb_entity
            if args.wandb_run_id:
                init_options["id"] = args.wandb_run_id
                init_options["resume"] = "allow"
            self.run = wandb.init(**init_options)
            self.wandb = wandb
            self.enabled = self.run is not None
            if self.enabled:
                self.run.define_metric("progress/images_completed")
                self.run.define_metric(
                    "progress/*", step_metric="progress/images_completed"
                )
                print(
                    f"W&B monitoring: project={args.wandb_project}, "
                    f"run={args.wandb_name or args.run_name}, "
                    f"mode={args.wandb_mode}"
                )
        except Exception as exc:
            message = f"W&B initialization failed: {type(exc).__name__}: {exc}"
            if args.wandb_strict:
                raise RuntimeError(message) from exc
            print(f"WARNING: {message}. Continuing without W&B.", file=sys.stderr)

    def add_record(self, record: dict[str, Any]) -> None:
        repeat_index = int(record.get("repeat_index", 1))
        image_id = str(record.get("image_id", "Unknown"))
        prompt_id = str(record.get("prompt_id", "Unknown"))
        self.records_by_key[(repeat_index, image_id, prompt_id)] = record

        parsed = record.get("parsed_response")
        distortions = parsed.get("distortions") if isinstance(parsed, dict) else {}
        severity_cells = []
        for distortion in DISTORTION_ORDER:
            assessment = (
                distortions.get(distortion)
                if isinstance(distortions, dict)
                else None
            )
            severity = (
                str(assessment.get("severity"))
                if isinstance(assessment, dict)
                else ""
            )
            severity_cells.append(severity)
            if severity in SEVERITY_SCORE and prompt_id in self.severity_values:
                self.severity_values[prompt_id].append(
                    SEVERITY_SCORE[severity]
                )

        raw_response = str(record.get("raw_response") or "")
        self.recent_rows.append(
            [
                image_id,
                repeat_index,
                prompt_id,
                *severity_cells,
                (
                    parsed.get("dominant_distortion", "")
                    if isinstance(parsed, dict)
                    else ""
                ),
                (
                    parsed.get("overall_restoration_need", "")
                    if isinstance(parsed, dict)
                    else ""
                ),
                record.get("response_latency_seconds"),
                record.get("total_tokens"),
                str(record.get("error") or ""),
                "; ".join(record.get("validation_errors") or []),
                raw_response,
            ]
        )

    def _severity_figure(self, images_completed: int) -> Any:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        columns = 2
        rows = max(1, math.ceil(len(self.prompt_ids) / columns))
        figure, axes = plt.subplots(
            rows, columns, figsize=(12, 4.3 * rows), squeeze=False
        )
        bins = [-0.5, 0.5, 1.5, 2.5, 3.5]
        colors = ["#B7B7B7", "#54A24B", "#F2CF5B", "#E45756"]
        for axis, prompt_id in zip(axes.flat, self.prompt_ids):
            values = self.severity_values[prompt_id]
            counts = [values.count(score) for score in range(4)]
            axis.bar(range(4), counts, color=colors, edgecolor="white")
            for score, count in enumerate(counts):
                axis.text(score, count, str(count), ha="center", va="bottom")
            axis.set_xticks(range(4), [value.title() for value in SEVERITY_ORDER])
            axis.set_ylabel("Distortion assessments")
            axis.set_title(prompt_id)
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
        for axis in axes.flat[len(self.prompt_ids) :]:
            axis.axis("off")
        figure.suptitle(
            "Cumulative predicted severity distribution\n"
            f"Updated after {images_completed} completed images",
            fontsize=15,
        )
        figure.tight_layout(rect=[0, 0, 1, 0.93])
        return figure

    def _prediction_figure(
        self,
        image_path: Path,
        repeat_index: int,
        images_completed: int,
    ) -> Any:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from PIL import Image

        image_id = image_path.stem
        matrix = np.full(
            (len(self.prompt_ids), len(DISTORTION_ORDER)), np.nan
        )
        labels = [["ERR"] * len(DISTORTION_ORDER) for _ in self.prompt_ids]
        for prompt_index, prompt_id in enumerate(self.prompt_ids):
            record = self.records_by_key.get(
                (repeat_index, image_id, prompt_id), {}
            )
            parsed = record.get("parsed_response")
            distortions = (
                parsed.get("distortions") if isinstance(parsed, dict) else {}
            )
            for distortion_index, distortion in enumerate(DISTORTION_ORDER):
                assessment = (
                    distortions.get(distortion)
                    if isinstance(distortions, dict)
                    else None
                )
                severity = (
                    str(assessment.get("severity"))
                    if isinstance(assessment, dict)
                    else ""
                )
                if severity in SEVERITY_SCORE:
                    matrix[prompt_index, distortion_index] = SEVERITY_SCORE[
                        severity
                    ]
                    labels[prompt_index][distortion_index] = severity.title()

        figure, (image_axis, score_axis) = plt.subplots(
            1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.15, 1]}
        )
        with Image.open(image_path) as source_image:
            image_axis.imshow(source_image.convert("RGB"))
        image_axis.set_title(f"Image: {image_id}")
        image_axis.axis("off")

        color_map = plt.get_cmap("viridis", 4).copy()
        color_map.set_bad("#DDDDDD")
        heatmap = score_axis.imshow(
            np.ma.masked_invalid(matrix),
            cmap=color_map,
            vmin=-0.5,
            vmax=3.5,
            aspect="auto",
        )
        score_axis.set_xticks(
            range(len(DISTORTION_ORDER)),
            [value.replace("_", " ").title() for value in DISTORTION_ORDER],
            rotation=25,
            ha="right",
        )
        score_axis.set_yticks(range(len(self.prompt_ids)), self.prompt_ids)
        score_axis.set_title("Predicted severity by prompt")
        for row_index in range(len(self.prompt_ids)):
            for column_index in range(len(DISTORTION_ORDER)):
                score_axis.text(
                    column_index,
                    row_index,
                    labels[row_index][column_index],
                    ha="center",
                    va="center",
                    color="white" if matrix[row_index, column_index] >= 2 else "black",
                    fontsize=9,
                )
        color_bar = figure.colorbar(heatmap, ax=score_axis, ticks=range(4))
        color_bar.ax.set_yticklabels(
            [value.title() for value in SEVERITY_ORDER]
        )
        figure.suptitle(
            f"Latest monitoring example after {images_completed} images",
            fontsize=15,
        )
        figure.tight_layout(rect=[0, 0, 1, 0.94])
        return figure

    def _recent_table(self) -> Any:
        columns = [
            "image_id",
            "repeat_index",
            "prompt_id",
            *DISTORTION_ORDER,
            "dominant_distortion",
            "overall_restoration_need",
            "latency_seconds",
            "total_tokens",
            "error",
            "validation_errors",
            "raw_answer",
        ]
        return self.wandb.Table(columns=columns, data=list(self.recent_rows))

    def log_image(
        self,
        images_completed: int,
        total_images: int,
        image_path: Path,
        repeat_index: int,
        force_histogram: bool = False,
    ) -> None:
        if not self.enabled or self.failed:
            return
        try:
            payload: dict[str, Any] = {
                "progress/images_completed": images_completed,
                "progress/images_total": total_images,
                "progress/fraction_complete": images_completed / total_images,
            }
            current_records = [
                self.records_by_key.get(
                    (repeat_index, image_path.stem, prompt_id), {}
                )
                for prompt_id in self.prompt_ids
            ]
            latencies = [
                float(record["response_latency_seconds"])
                for record in current_records
                if isinstance(record.get("response_latency_seconds"), (int, float))
            ]
            tokens = [
                float(record["total_tokens"])
                for record in current_records
                if isinstance(record.get("total_tokens"), (int, float))
            ]
            errors = sum(bool(record.get("error")) for record in current_records)
            if latencies:
                payload["progress/latest_image_mean_latency_seconds"] = sum(
                    latencies
                ) / len(latencies)
            if tokens:
                payload["progress/latest_image_mean_total_tokens"] = sum(
                    tokens
                ) / len(tokens)
            payload["progress/latest_image_errors"] = errors

            if force_histogram or images_completed % self.histogram_every == 0:
                figure = self._severity_figure(images_completed)
                payload["monitor/severity_histograms"] = self.wandb.Image(
                    figure
                )
                import matplotlib.pyplot as plt

                plt.close(figure)
                payload["monitor/recent_answers"] = self._recent_table()
                for prompt_id, values in self.severity_values.items():
                    if values:
                        payload[
                            f"severity_native/{prompt_id}"
                        ] = self.wandb.Histogram(values)

            if images_completed % self.example_every == 0:
                example = self._prediction_figure(
                    image_path, repeat_index, images_completed
                )
                payload[
                    "monitor/latest_prediction_example"
                ] = self.wandb.Image(example, caption=image_path.stem)
                import matplotlib.pyplot as plt

                plt.close(example)

            self.run.log(payload, step=images_completed)
        except Exception as exc:
            self.failed = True
            print(
                f"WARNING: W&B logging failed: {type(exc).__name__}: {exc}. "
                "Inference will continue.",
                file=sys.stderr,
            )

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            try:
                self.run.finish(exit_code=exit_code)
            except Exception as exc:
                print(
                    f"WARNING: W&B finish failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                )



def validate_resume(
    metadata_path: Path,
    args: argparse.Namespace,
    images: list[Path],
    selected_ids: list[str],
    prompt_path: Path,
) -> None:
    if not metadata_path.is_file():
        raise ValueError(
            f"Resume metadata is missing: {core.display_path(metadata_path)}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "model_path": args.model_path,
        "prompt_file_sha256": core.file_sha256(prompt_path),
        "prompt_ids": selected_ids,
        "image_ids": [path.stem for path in images],
        "repeats": args.repeats,
        "repeat_start": args.repeat_start,
        "generation": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "num_beams": args.num_beams,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "dtype": args.dtype,
        "device": args.device,
    }
    mismatches = [
        key for key, value in expected.items() if metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Resume settings do not match the original run metadata: "
            + ", ".join(mismatches)
        )


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    images: list[Path],
    selected_ids: list[str],
    prompt_path: Path,
    image_list_path: Path | None,
    backend: InternVLUBackend,
) -> None:
    metadata = {
        "run_name": args.run_name,
        "created_at_utc": core.utc_now(),
        "backend": "internvlu_local",
        "model_path": args.model_path,
        "requested_model_revision": args.model_revision,
        "resolved_model_revision": backend.resolved_model_revision,
        "internvlu_source_commit": git_commit(INTERNVLU_SOURCE),
        "conversation_mode": "internvlu_text",
        "image_count": len(images),
        "image_ids": [image.stem for image in images],
        "image_list": (
            core.portable_path(image_list_path)
            if image_list_path is not None
            else None
        ),
        "image_list_sha256": (
            core.file_sha256(image_list_path)
            if image_list_path is not None
            else None
        ),
        "prompt_file": core.portable_path(prompt_path),
        "prompt_file_sha256": core.file_sha256(prompt_path),
        "prompt_ids": selected_ids,
        "repeats": args.repeats,
        "repeat_start": args.repeat_start,
        "generation": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "num_beams": args.num_beams,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "dtype": args.dtype,
        "device": args.device,
        "use_flash_attention": backend.use_flash_attention,
        "environment": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "diffusers": package_version("diffusers"),
            "accelerate": package_version("accelerate"),
            "flash_attn": package_version("flash-attn"),
            "timm": package_version("timm"),
            "wandb": package_version("wandb"),
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "slurm_job_id": os.getenv("SLURM_JOB_ID"),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.resume else "x"
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def load_existing_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                record = json.loads(line)
                if isinstance(record, dict):
                    records.append(record)
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--image", type=Path, help="Run one image.")
    source.add_argument(
        "--image-list",
        type=Path,
        default=core.DEFAULT_IMAGE_LIST,
        help="CSV with image_path/image_id, or one path per line.",
    )
    source.add_argument("--image-dir", type=Path)
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH.as_posix(),
        help="Local InternVL-U checkpoint directory or Hugging Face model ID.",
    )
    parser.add_argument("--model-revision")
    parser.add_argument(
        "--prompts",
        default="all",
        help="Comma-separated v1 prompt IDs, or 'all' (default).",
    )
    parser.add_argument(
        "--prompt-file", type=Path, default=core.DEFAULT_PROMPTS
    )
    parser.add_argument("--offset", type=core.nonnegative_int, default=0)
    parser.add_argument("--limit", type=core.positive_int)
    parser.add_argument("--repeats", type=core.positive_int, default=1)
    parser.add_argument("--repeat-start", type=core.positive_int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=core.probability, default=1.0)
    parser.add_argument("--num-beams", type=core.positive_int, default=1)
    parser.add_argument(
        "--max-new-tokens", type=core.positive_int, default=700
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Refuse model downloads at runtime (default: true).",
    )
    parser.add_argument("--run-name", required=True, type=core.safe_run_name)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the plan without importing Transformers, CUDA, or W&B.",
    )
    parser.add_argument("--wandb-project", default=DEFAULT_WANDB_PROJECT)
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--wandb-run-id")
    parser.add_argument(
        "--wandb-mode",
        choices=["online", "offline", "disabled"],
        default="online",
    )
    parser.add_argument(
        "--wandb-tags", default="internvlu,4b,dev100,monitoring"
    )
    parser.add_argument(
        "--wandb-histogram-every", type=core.positive_int, default=5
    )
    parser.add_argument(
        "--wandb-example-every", type=core.positive_int, default=10
    )
    parser.add_argument(
        "--wandb-table-rows", type=core.positive_int, default=20
    )
    parser.add_argument("--wandb-strict", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.temperature < 0:
        parser.error("temperature must be at least 0")

    prompt_path = core.project_path(args.prompt_file)
    prompts = core.load_prompts(prompt_path)
    try:
        selected_ids = core.select_prompts(prompts, args.prompts)
    except ValueError as exc:
        parser.error(str(exc))

    image_list_path: Path | None = None
    if args.image is None and args.image_dir is None:
        image_list_path = core.project_path(args.image_list)
    try:
        images = core.collect_images(
            args.image,
            image_list_path,
            args.image_dir,
            args.offset,
            args.limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    output_path = core.project_path(core.RESULTS_DIR) / f"{args.run_name}.jsonl"
    metadata_path = (
        core.project_path(core.METADATA_DIR) / f"{args.run_name}.json"
    )
    if args.resume:
        if not output_path.is_file():
            parser.error(
                f"--resume requires an existing {core.display_path(output_path)}"
            )
        try:
            validate_resume(
                metadata_path, args, images, selected_ids, prompt_path
            )
            done = core.completed_keys(output_path)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        existing = [path for path in (output_path, metadata_path) if path.exists()]
        if existing and not args.dry_run:
            parser.error(
                "Run name already exists: "
                + ", ".join(core.display_path(path) for path in existing)
            )
        done = set()

    total_responses = len(images) * len(selected_ids) * args.repeats
    remaining = sum(
        (args.repeat_start + repeat_offset, image_path.stem, prompt_id)
        not in done
        for repeat_offset in range(args.repeats)
        for image_path in images
        for prompt_id in selected_ids
    )
    total_image_units = len(images) * args.repeats
    print(
        f"Plan: {len(images)} image(s) x {len(selected_ids)} prompt(s) x "
        f"{args.repeats} repeat(s) = {total_responses} inference(s)."
    )
    print(
        f"W&B: project={args.wandb_project}, mode={args.wandb_mode}, "
        f"histogram every {args.wandb_histogram_every} image(s), "
        f"example every {args.wandb_example_every} image(s)."
    )
    print(f"Results: {core.display_path(output_path)}")
    if args.dry_run:
        print("Dry run complete: no model, W&B run, or output file created.")
        return
    if remaining == 0:
        print("Run is already complete; nothing to do.")
        return

    monitor_config = {
        "backend": "internvlu_local",
        "monitoring": "wandb",
        "model_path": args.model_path,
        "prompt_file": core.portable_path(prompt_path),
        "prompt_file_sha256": core.file_sha256(prompt_path),
        "prompt_ids": selected_ids,
        "image_count": len(images),
        "repeats": args.repeats,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "num_beams": args.num_beams,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "dtype": args.dtype,
        "device": args.device,
        "histogram_every_images": args.wandb_histogram_every,
        "example_every_images": args.wandb_example_every,
    }
    monitor = WandbMonitor(args, selected_ids, monitor_config)
    exit_code = 1
    try:
        random.seed(args.seed)
        backend = InternVLUBackend(args)
        backend.torch.manual_seed(args.seed)
        backend.torch.cuda.manual_seed_all(args.seed)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not (args.resume and metadata_path.exists()):
            write_metadata(
                metadata_path,
                args,
                images,
                selected_ids,
                prompt_path,
                image_list_path,
                backend,
            )

        prior_records = load_existing_records(output_path) if args.resume else []
        for prior_record in prior_records:
            monitor.add_record(prior_record)

        completed_image_keys = {
            (repeat_index, image_path.stem)
            for repeat_index in range(
                args.repeat_start, args.repeat_start + args.repeats
            )
            for image_path in images
            if all(
                (repeat_index, image_path.stem, prompt_id) in done
                for prompt_id in selected_ids
            )
        }
        images_completed = len(completed_image_keys)
        responses_completed = total_responses - remaining
        mode = "a" if args.resume else "x"
        with output_path.open(mode, encoding="utf-8") as output:
            for repeat_offset in range(args.repeats):
                repeat_index = args.repeat_start + repeat_offset
                for image_path in images:
                    image_key = (repeat_index, image_path.stem)
                    image_had_new_record = False
                    for prompt_id in selected_ids:
                        key = (repeat_index, image_path.stem, prompt_id)
                        if key in done:
                            continue
                        image_had_new_record = True
                        responses_completed += 1
                        print(
                            f"[{responses_completed}/{total_responses}] "
                            f"repeat={repeat_index} | {image_path.name} | "
                            f"{prompt_id}",
                            flush=True,
                        )
                        started_at = core.utc_now()
                        call_started = time.perf_counter()
                        raw_response: str | None = None
                        parsed_response: dict[str, Any] | None = None
                        validation_errors: list[str] = []
                        metrics: dict[str, Any] = {
                            "prompt_tokens": None,
                            "completion_tokens": None,
                            "total_tokens": None,
                            "response_latency_seconds": None,
                            "observed_completion_tokens_per_second": None,
                            "peak_gpu_memory_gib": None,
                        }
                        error: str | None = None
                        try:
                            raw_response, metrics = backend.generate(
                                image_path,
                                prompts[prompt_id],
                                image_path.stem,
                            )
                            parsed_response = core.extract_json(raw_response)
                            validation_errors = core.validate_output(
                                parsed_response, image_path.stem
                            )
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"

                        record = {
                            "run_name": args.run_name,
                            "backend": "internvlu_local",
                            "image_id": image_path.stem,
                            "image_path": core.portable_path(image_path),
                            "model": args.model_path,
                            "requested_model": args.model_path,
                            "model_revision": (
                                backend.resolved_model_revision
                                or args.model_revision
                            ),
                            "prompt_id": prompt_id,
                            "prompt_idea": prompts[prompt_id]["idea"],
                            "repeat_index": repeat_index,
                            "temperature": args.temperature,
                            "top_p": args.top_p,
                            "num_beams": args.num_beams,
                            "max_new_tokens": args.max_new_tokens,
                            "seed": args.seed,
                            "dtype": args.dtype,
                            "device": args.device,
                            "use_flash_attention": backend.use_flash_attention,
                            "conversation_mode": "internvlu_text",
                            "request_started_at_utc": started_at,
                            "response_received_at_utc": core.utc_now(),
                            "total_elapsed_seconds": round(
                                time.perf_counter() - call_started, 3
                            ),
                            **metrics,
                            "parsed_response": parsed_response,
                            "validation_errors": validation_errors,
                            "raw_response": raw_response,
                            "usage": {
                                "prompt_tokens": metrics["prompt_tokens"],
                                "completion_tokens": metrics[
                                    "completion_tokens"
                                ],
                                "total_tokens": metrics["total_tokens"],
                            },
                            "wandb_project": args.wandb_project,
                            "wandb_run_id": (
                                monitor.run.id if monitor.run is not None else None
                            ),
                            "error": error,
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                        output.flush()
                        done.add(key)
                        monitor.add_record(record)
                        if error:
                            print(
                                f"  ERROR: {error}", file=sys.stderr, flush=True
                            )
                            if args.fail_fast:
                                raise RuntimeError(error)

                    if image_had_new_record and image_key not in completed_image_keys:
                        if all(
                            (repeat_index, image_path.stem, prompt_id) in done
                            for prompt_id in selected_ids
                        ):
                            completed_image_keys.add(image_key)
                            images_completed += 1
                            monitor.log_image(
                                images_completed,
                                total_image_units,
                                image_path,
                                repeat_index,
                            )

        if images_completed % args.wandb_histogram_every != 0:
            final_repeat = args.repeat_start + args.repeats - 1
            monitor.log_image(
                images_completed,
                total_image_units,
                images[-1],
                final_repeat,
                force_histogram=True,
            )
        print(f"Results saved to: {core.display_path(output_path)}")
        print(f"Metadata saved to: {core.display_path(metadata_path)}")
        exit_code = 0
    finally:
        monitor.finish(exit_code=exit_code)


if __name__ == "__main__":
    main()

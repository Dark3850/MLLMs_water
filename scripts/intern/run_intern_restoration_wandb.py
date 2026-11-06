#!/usr/bin/env python3
"""Restore selected shallow-water images with a local model and W&B logging."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import PIL.Image


REPO_ROOT = Path(__file__).resolve().parents[2]
INTERNVLU_SOURCE = REPO_ROOT / "models" / "InternVL-U"
MAMMOTHMODA2_SOURCE = REPO_ROOT / "models" / "MammothModa2"
MAMMOTHMODA2_PACKAGE = MAMMOTHMODA2_SOURCE / "mamoda2"
SENSENOVA_SOURCE = REPO_ROOT / "models" / "SenseNova-U1"
S1_OMNI_IMAGE_SOURCE = REPO_ROOT / "models" / "S1-Omni-Image"
DEFAULT_MODEL_PATH = Path("models/InternVL-U/checkpoints/InternVL-U")
DEFAULT_MANIFEST = Path("experiments/internvlu_restoration_top10.json")
DEFAULT_PROMPTS = Path(
    "prompts/restoration/internvlu_restoration_prompts.json"
)
DEFAULT_WANDB_PROJECT = "water-distortion-internvlu-restoration"
CHECKPOINT_REVISION = "f012d760e69712bb47f7d3d09a24280f346cee01"
MAMMOTHMODA2_CHECKPOINT_REVISION = (
    "461ad0d7d846bd5fa944619b08213a936eee2e30"
)
SENSENOVA_CHECKPOINT_REVISION = (
    "846ff1352e3a4e900d064740cddfc163b115646f"
)
S1_OMNI_IMAGE_CHECKPOINT_REVISION = (
    "69e247956ef64c42fa78e159e31ef9b4300990b3"
)

ACTION_TEMPLATES = {
    "sun_glint": (
        "Suppress saturated or mirror-like surface glare locally; retain "
        "recoverable seabed texture and do not invent detail in clipped areas."
    ),
    "refraction": (
        "Reduce water-surface geometric warping and restore local edge "
        "continuity without moving or redesigning real scene objects."
    ),
    "caustics": (
        "Flatten bright rippled or net-like illumination modulation while "
        "preserving underlying albedo and fine seabed texture."
    ),
    "turbidity": (
        "Reduce scattering haze and visibility loss conservatively, restoring "
        "natural local contrast without aggressive dehazing."
    ),
    "light_absorption": (
        "Correct broad attenuation and color imbalance after other operations, "
        "keeping a natural shallow-water color response."
    ),
}


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def portable_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def load_prompts(path: Path) -> dict[str, dict[str, Any]]:
    document = load_json(path)
    values = document.get("prompts")
    if not isinstance(values, list) or not values:
        raise ValueError(f"No prompts found in {path}.")
    prompts: dict[str, dict[str, Any]] = {}
    required = {"prompt_id", "idea", "generation_mode", "system", "user_template"}
    for prompt in values:
        if not isinstance(prompt, dict) or not required.issubset(prompt):
            raise ValueError(f"Malformed prompt entry in {path}.")
        prompt_id = str(prompt["prompt_id"])
        if prompt_id in prompts:
            raise ValueError(f"Duplicate prompt ID: {prompt_id}")
        if prompt["generation_mode"] not in {"image", "text_image"}:
            raise ValueError(
                f"Unsupported generation_mode for {prompt_id}: "
                f'{prompt["generation_mode"]}'
            )
        prompts[prompt_id] = prompt
    return prompts


def select_prompt_ids(
    prompts: dict[str, dict[str, Any]], requested: str
) -> list[str]:
    if requested.strip().lower() == "all":
        return list(prompts)
    selected = [value.strip() for value in requested.split(",") if value.strip()]
    unknown = [prompt_id for prompt_id in selected if prompt_id not in prompts]
    if unknown:
        raise ValueError(f"Unknown prompt IDs: {', '.join(unknown)}")
    if not selected:
        raise ValueError("No prompt IDs selected.")
    return selected


def validate_manifest(document: dict[str, Any]) -> list[dict[str, Any]]:
    images = document.get("images")
    if not isinstance(images, list) or not images:
        raise ValueError("Selection manifest has no images.")
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for item in images:
        if not isinstance(item, dict):
            raise ValueError("Manifest image entries must be objects.")
        required = {
            "image_id",
            "image_path",
            "selection_rank",
            "diagnosis",
            "correction_plan",
            "assessment_metrics",
        }
        if not required.issubset(item):
            missing = sorted(required - set(item))
            raise ValueError(f"Manifest entry is missing: {missing}")
        image_id = str(item["image_id"])
        if image_id in seen:
            raise ValueError(f"Duplicate image in manifest: {image_id}")
        seen.add(image_id)
        image_path = project_path(Path(str(item["image_path"])))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        ground_truth_value = item.get("ground_truth_path")
        if ground_truth_value:
            ground_truth_path = project_path(Path(str(ground_truth_value)))
            if not ground_truth_path.is_file():
                raise FileNotFoundError(ground_truth_path)
        if not isinstance(item["correction_plan"], list):
            raise ValueError(f"Invalid correction plan for {image_id}.")
        validated.append(item)
    return sorted(validated, key=lambda item: int(item["selection_rank"]))


def ordered_actions(plan: list[dict[str, Any]]) -> str:
    if not plan:
        return (
            "No correction has a positive score. Preserve the source image "
            "without restoration."
        )
    lines: list[str] = []
    for index, item in enumerate(plan, start=1):
        distortion = str(item["distortion"])
        action = ACTION_TEMPLATES.get(
            distortion, f"Correct {distortion} conservatively."
        )
        lines.append(
            f'{index}. {distortion} (severity={item["severity"]}, '
            f'confidence={float(item["confidence"]):.2f}, '
            f'score={float(item["correction_score"]):.3f}): {action}'
        )
    return "\n".join(lines)


def render_prompt(prompt: dict[str, Any], item: dict[str, Any]) -> str:
    replacements = {
        "{{IMAGE_ID}}": str(item["image_id"]),
        "{{DIAGNOSIS_JSON}}": json.dumps(
            item["diagnosis"], indent=2, ensure_ascii=False
        ),
        "{{PRIORITY_PLAN_JSON}}": json.dumps(
            item["correction_plan"], indent=2, ensure_ascii=False
        ),
        "{{ORDERED_ACTIONS}}": ordered_actions(item["correction_plan"]),
    }
    rendered = str(prompt["user_template"])
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    unresolved = [
        token
        for token in (
            "{{IMAGE_ID}}",
            "{{DIAGNOSIS_JSON}}",
            "{{PRIORITY_PLAN_JSON}}",
            "{{ORDERED_ACTIONS}}",
        )
        if token in rendered
    ]
    if unresolved:
        raise ValueError(f"Unresolved template variables: {unresolved}")
    return rendered


class InternVLURestorationBackend:
    """Official InternVL-U image-editing pipeline adapter."""

    backend_name = "internvlu_local_editing"
    source_path = INTERNVLU_SOURCE
    source_commit_key = "internvlu_source_commit"

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        source_path = str(INTERNVLU_SOURCE.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from internvlu import InternVLUPipeline

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run restoration inside an allocated GPU job."
            )
        self.torch = torch
        self.args = args
        candidate = project_path(Path(args.model_path))
        model_path = str(candidate) if candidate.exists() else args.model_path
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
        self.pipeline.generation_decoder.eval()
        self.pipeline.vae.eval()
        self.tokenizer = self.pipeline.processor.tokenizer
        self.device = self.pipeline.vlm.device
        self.resolved_model_revision = getattr(
            self.pipeline.vlm.config, "_commit_hash", None
        )
        if (
            self.resolved_model_revision is None
            and candidate.exists()
            and candidate.resolve() == project_path(DEFAULT_MODEL_PATH).resolve()
        ):
            self.resolved_model_revision = CHECKPOINT_REVISION

    def restore(
        self,
        image_path: Path,
        prompt: dict[str, Any],
        rendered_prompt: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        from PIL import Image

        generation_mode = str(prompt["generation_mode"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original_width, original_height = image.size
            width, height = original_width, original_height
            if self.args.max_output_side and max(width, height) > self.args.max_output_side:
                scale = self.args.max_output_side / max(width, height)
                width = max(64, round(width * scale))
                height = max(64, round(height * scale))

            generator = self.torch.Generator(device=self.args.device).manual_seed(
                seed
            )
            kwargs: dict[str, Any] = {
                "prompt": rendered_prompt,
                "image": image,
                "system_prompt": str(prompt["system"]),
                "generation_mode": generation_mode,
                "height": height,
                "width": width,
                "num_inference_steps": self.args.num_inference_steps,
                "generator": generator,
            }
            if generation_mode == "text_image":
                kwargs.update(
                    all_cfg_scale=self.args.cot_all_cfg_scale,
                    part_cfg_scale=self.args.cot_part_cfg_scale,
                    max_new_tokens=self.args.cot_max_new_tokens,
                    num_beams=self.args.cot_num_beams,
                    do_sample=self.args.cot_temperature > 0,
                )
                if self.args.cot_temperature > 0:
                    kwargs.update(
                        temperature=self.args.cot_temperature,
                        top_p=self.args.cot_top_p,
                    )
            else:
                kwargs.update(
                    all_cfg_scale=self.args.image_all_cfg_scale,
                    part_cfg_scale=self.args.image_part_cfg_scale,
                )

            self.torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            with self.torch.inference_mode():
                result = self.pipeline(**kwargs)
            self.torch.cuda.synchronize()
            latency = time.perf_counter() - started

        if not result.images:
            raise RuntimeError("InternVL-U returned no restored image.")
        restored = result.images[0].convert("RGB")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        restored.save(output_path, format="PNG", optimize=True)

        reasoning_text: str | None = None
        if generation_mode == "text_image" and result.generate_output is not None:
            generated_ids = result.generate_output
            if hasattr(generated_ids, "sequences"):
                generated_ids = generated_ids.sequences
            if generated_ids.ndim == 1:
                generated_ids = generated_ids.unsqueeze(0)
            reasoning_text = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()

        metrics = {
            "generation_mode": generation_mode,
            "seed": seed,
            "source_width": original_width,
            "source_height": original_height,
            "output_width": restored.width,
            "output_height": restored.height,
            "num_inference_steps": self.args.num_inference_steps,
            "all_cfg_scale": (
                self.args.cot_all_cfg_scale
                if generation_mode == "text_image"
                else self.args.image_all_cfg_scale
            ),
            "part_cfg_scale": (
                self.args.cot_part_cfg_scale
                if generation_mode == "text_image"
                else self.args.image_part_cfg_scale
            ),
            "response_latency_seconds": round(latency, 3),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "reasoning_text": reasoning_text,
            "output_sha256": sha256_file(output_path),
        }
        del result, restored
        return metrics


class MammothModa2RestorationBackend:
    """Official MammothModa2 reference-image editing adapter."""

    backend_name = "mammothmoda2_local_editing"
    source_path = MAMMOTHMODA2_SOURCE
    source_commit_key = "mammothmoda2_source_commit"

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        package_path = str(MAMMOTHMODA2_PACKAGE.resolve())
        if package_path not in sys.path:
            sys.path.insert(0, package_path)

        from mammothmoda2.model import (
            DEFAULT_NEGATIVE_PROMPT,
            Mammothmoda2Model,
        )
        from mammothmoda2.utils import (
            decode_diffusion_image,
            process_vision_info,
        )
        from transformers import AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run restoration inside an allocated GPU job."
            )

        self.torch = torch
        self.args = args
        self.decode_diffusion_image = decode_diffusion_image
        self.process_vision_info = process_vision_info
        self.negative_prompt = DEFAULT_NEGATIVE_PROMPT
        candidate = project_path(Path(args.model_path))
        model_path = str(candidate) if candidate.exists() else args.model_path
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.dtype = dtype_map[args.dtype]
        load_kwargs: dict[str, Any] = {
            "torch_dtype": self.dtype,
            "device_map": {"": args.device},
            "local_files_only": args.local_files_only,
            "low_cpu_mem_usage": True,
            "t2i_generate": True,
        }
        if args.model_revision:
            load_kwargs["revision"] = args.model_revision
        if args.device.startswith("cuda"):
            load_kwargs["attn_implementation"] = "flash_attention_2"

        self.model = Mammothmoda2Model.from_pretrained(
            model_path, **load_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            revision=args.model_revision,
            local_files_only=args.local_files_only,
            t2i_generate=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.resolved_model_revision = getattr(
            self.model.config, "_commit_hash", None
        )
        if (
            self.resolved_model_revision is None
            and candidate.exists()
            and candidate.resolve()
            == project_path(
                Path(
                    "models/MammothModa2/checkpoints/MammothModa2-Dev"
                )
            ).resolve()
        ):
            self.resolved_model_revision = MAMMOTHMODA2_CHECKPOINT_REVISION

    def restore(
        self,
        image_path: Path,
        prompt: dict[str, Any],
        rendered_prompt: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        from PIL import Image

        generation_mode = str(prompt["generation_mode"])
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        original_width, original_height = image.size
        width, height = original_width, original_height
        if self.args.max_output_side and max(width, height) > self.args.max_output_side:
            scale = self.args.max_output_side / max(width, height)
            width = max(32, int(round(width * scale)) // 32 * 32)
            height = max(32, int(round(height * scale)) // 32 * 32)
            image = image.resize((width, height), Image.Resampling.LANCZOS)

        ar_width = max(1, width // 32)
        ar_height = max(1, height // 32)
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": str(prompt["system"])}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_gen", "image_gen": image},
                    {"type": "text", "text": rendered_prompt},
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            t2i_generate=True,
            ar_height=ar_height,
            ar_width=ar_width,
        )
        image_inputs, gen_image_inputs, video_inputs = (
            self.process_vision_info(messages)
        )
        ar_cfg_scale = (
            self.args.cot_all_cfg_scale
            if generation_mode == "text_image"
            else self.args.image_all_cfg_scale
        )
        image_guidance_scale = (
            self.args.cot_part_cfg_scale
            if generation_mode == "text_image"
            else self.args.image_part_cfg_scale
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            gen_images=gen_image_inputs,
            videos=video_inputs,
            num_images_per_prompt=1,
            cfg_scale=ar_cfg_scale,
            negative_prompt=self.negative_prompt,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            return_token_type_ids=False,
            t2i_generate=True,
        )
        inputs = inputs.to(self.device)
        if inputs.get("gen_pixel_values") is not None:
            inputs["gen_pixel_values"] = [
                value.to(self.device)
                for value in inputs["gen_pixel_values"]
            ]
        prompt_ids = inputs.input_ids.clone()
        negative_ids = inputs.pop("negative_ids", None)
        negative_mask = inputs.pop("negative_mask", None)

        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="mammothmoda2_decode_",
            dir=output_path.parent,
        ) as temporary_output:
            with (
                self.torch.inference_mode(),
                self.torch.autocast(
                    device_type="cuda",
                    dtype=self.dtype,
                    enabled=self.dtype
                    in (self.torch.float16, self.torch.bfloat16),
                ),
            ):
                generated_ids, attention_mask = self.model.generate(
                    **inputs,
                    tokenizer=self.processor.tokenizer,
                    t2i_generate=True,
                    ar_height=ar_height,
                    ar_width=ar_width,
                    cfg_scale=ar_cfg_scale,
                )
                decoded = self.decode_diffusion_image(
                    prompt_ids=prompt_ids,
                    generated_ids=generated_ids,
                    attention_mask=attention_mask,
                    negative_ids=negative_ids,
                    negative_mask=negative_mask,
                    model=self.model,
                    tokenizer=self.processor.tokenizer,
                    output_dir=temporary_output,
                    ref_images=gen_image_inputs,
                    gen_condition_mode="text_image",
                    num_images_per_prompt=1,
                    text_guidance_scale=ar_cfg_scale,
                    image_guidance_scale=image_guidance_scale,
                    num_inference_steps=self.args.num_inference_steps,
                    height=height,
                    width=width,
                    device=self.device,
                    index=None,
                )
            self.torch.cuda.synchronize()
            latency = time.perf_counter() - started
            if not decoded:
                raise RuntimeError("MammothModa2 returned no restored image.")
            restored = decoded[0]["decoded_img"].convert("RGB")
            restored.save(output_path, format="PNG", optimize=True)

        metrics = {
            "generation_mode": generation_mode,
            "seed": seed,
            "source_width": original_width,
            "source_height": original_height,
            "output_width": restored.width,
            "output_height": restored.height,
            "num_inference_steps": self.args.num_inference_steps,
            "all_cfg_scale": ar_cfg_scale,
            "part_cfg_scale": image_guidance_scale,
            "response_latency_seconds": round(latency, 3),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "reasoning_text": None,
            "output_sha256": sha256_file(output_path),
        }
        del (
            inputs,
            prompt_ids,
            negative_ids,
            negative_mask,
            generated_ids,
            attention_mask,
            decoded,
            restored,
            image_inputs,
            gen_image_inputs,
            video_inputs,
        )
        return metrics


class SenseNovaRestorationBackend:
    """Official SenseNova-U1 image-to-image editing adapter."""

    backend_name = "sensenova_u1_local_editing"
    source_path = SENSENOVA_SOURCE
    source_commit_key = "sensenova_source_commit"

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        source_path = str((SENSENOVA_SOURCE / "src").resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        import sensenova_u1
        from sensenova_u1.utils import load_model_and_tokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run restoration inside an allocated GPU job."
            )

        self.torch = torch
        self.args = args
        candidate = project_path(Path(args.model_path))
        model_path = str(candidate) if candidate.exists() else args.model_path
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        sensenova_u1.set_attn_backend("auto")
        self.effective_attn_backend = sensenova_u1.effective_attn_backend()
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_path,
            dtype=dtype_map[args.dtype],
            device=args.device,
        )
        self.model.eval()
        self.device = args.device
        self.resolved_model_revision = getattr(
            self.model.config, "_commit_hash", None
        )
        default_checkpoint = project_path(
            Path(
                "models/SenseNova-U1/checkpoints/"
                "SenseNova-U1-8B-MoT-SFT"
            )
        )
        if (
            self.resolved_model_revision is None
            and candidate.exists()
            and candidate.resolve() == default_checkpoint.resolve()
        ):
            self.resolved_model_revision = SENSENOVA_CHECKPOINT_REVISION

    @staticmethod
    def _output_size(width: int, height: int, max_side: int) -> tuple[int, int]:
        if max_side and max(width, height) > max_side:
            scale = max_side / max(width, height)
            width = max(32, round(width * scale))
            height = max(32, round(height * scale))
        width = max(32, round(width / 32) * 32)
        height = max(32, round(height / 32) * 32)
        return width, height

    def restore(
        self,
        image_path: Path,
        prompt: dict[str, Any],
        rendered_prompt: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        import numpy as np
        from PIL import Image

        generation_mode = str(prompt["generation_mode"])
        with Image.open(image_path) as source_image:
            original_width, original_height = source_image.size
            if source_image.mode == "RGBA":
                image = Image.new("RGB", source_image.size, (255, 255, 255))
                image.paste(source_image, mask=source_image.getchannel("A"))
            else:
                image = source_image.convert("RGB")
        width, height = self._output_size(
            original_width, original_height, self.args.max_output_side
        )
        cfg_scale = (
            self.args.cot_all_cfg_scale
            if generation_mode == "text_image"
            else self.args.image_all_cfg_scale
        )
        image_cfg_scale = (
            self.args.cot_part_cfg_scale
            if generation_mode == "text_image"
            else self.args.image_part_cfg_scale
        )
        think_mode = generation_mode == "text_image"
        full_prompt = f'{prompt["system"].strip()}\n\n{rendered_prompt}'

        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.it2i_generate(
                self.tokenizer,
                full_prompt,
                [image],
                image_size=(width, height),
                cfg_scale=cfg_scale,
                img_cfg_scale=image_cfg_scale,
                cfg_norm="none",
                timestep_shift=3.0,
                cfg_interval=(0.0, 1.0),
                num_steps=self.args.num_inference_steps,
                batch_size=1,
                think_mode=think_mode,
                seed=seed,
            )
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started

        reasoning_text: str | None = None
        if think_mode:
            image_tensor, reasoning_text = output
        else:
            image_tensor = output
        array = (
            image_tensor[0]
            .float()
            .mul(0.5)
            .add(0.5)
            .clamp(0, 1)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        restored = Image.fromarray((array * 255.0).round().astype(np.uint8))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        restored.save(output_path, format="PNG", optimize=True)

        metrics = {
            "generation_mode": generation_mode,
            "seed": seed,
            "source_width": original_width,
            "source_height": original_height,
            "output_width": restored.width,
            "output_height": restored.height,
            "num_inference_steps": self.args.num_inference_steps,
            "all_cfg_scale": cfg_scale,
            "part_cfg_scale": image_cfg_scale,
            "response_latency_seconds": round(latency, 3),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "reasoning_text": reasoning_text,
            "thinking_mode": think_mode,
            "attention_backend": self.effective_attn_backend,
            "output_sha256": sha256_file(output_path),
        }
        del output, image_tensor, array, restored
        return metrics


class S1OmniImageRestorationBackend:
    """Official S1-Omni-Image forced image-editing adapter."""

    backend_name = "s1_omni_image_local_editing"
    source_path = S1_OMNI_IMAGE_SOURCE
    source_commit_key = "s1_omni_image_source_commit"

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        source_path = str(S1_OMNI_IMAGE_SOURCE.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)
        from s1_omni_image import S1OmniImageModel

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run restoration inside an allocated GPU job."
            )
        if torch.cuda.device_count() < 2:
            raise RuntimeError(
                "S1 restoration needs two visible 80 GB A100 GPUs: Qwen3-VL "
                "occupies one device and the DiT/VAE components occupy the other."
            )
        if args.device != "cuda":
            raise ValueError("S1 restoration requires --device cuda.")

        self.torch = torch
        self.args = args
        candidate = project_path(Path(args.model_path))
        if not candidate.is_dir():
            raise FileNotFoundError(
                f"S1 requires the complete local unified checkpoint: {candidate}"
            )
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.model = S1OmniImageModel.from_pretrained(
            str(candidate),
            device="cuda",
            torch_dtype=dtype_map[args.dtype],
            device_map={
                "qwen3_vl": "cuda:0",
                "alignment_layer": "cuda:1",
                "transformer": "cuda:1",
                "vae": "cuda:1",
            },
            attn_implementation="sdpa",
        )
        self.model.qwen3_model.eval()
        self.model.alignment_layer.eval()
        self.model.transformer.eval()
        self.model.vae.eval()
        self.resolved_model_revision = S1_OMNI_IMAGE_CHECKPOINT_REVISION

    @staticmethod
    def _output_size(width: int, height: int, max_side: int) -> tuple[int, int]:
        if max_side and max(width, height) > max_side:
            scale = max_side / max(width, height)
            width = max(64, int(width * scale))
            height = max(64, int(height * scale))
        # S1's latent packing requires spatial dimensions divisible by 16.
        width = max(64, (width // 16) * 16)
        height = max(64, (height // 16) * 16)
        return width, height

    def restore(
        self,
        image_path: Path,
        prompt: dict[str, Any],
        rendered_prompt: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        from PIL import Image

        generation_mode = str(prompt["generation_mode"])
        with Image.open(image_path) as source_image:
            original_width, original_height = source_image.size
            if source_image.mode == "RGBA":
                image = Image.new("RGB", source_image.size, (255, 255, 255))
                image.paste(source_image, mask=source_image.getchannel("A"))
            else:
                image = source_image.convert("RGB")
        width, height = self._output_size(
            original_width, original_height, self.args.max_output_side
        )
        full_prompt = f'{prompt["system"].strip()}\n\n{rendered_prompt}'
        cfg_scale = (
            self.args.cot_all_cfg_scale
            if generation_mode == "text_image"
            else self.args.image_all_cfg_scale
        )

        for device_index in range(self.torch.cuda.device_count()):
            self.torch.cuda.reset_peak_memory_stats(device_index)
        started = time.perf_counter()
        with self.torch.inference_mode():
            result = self.model.generate(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": full_prompt},
                        ],
                    }
                ],
                mode="edit",
                max_new_tokens=self.args.cot_max_new_tokens,
                temperature=self.args.cot_temperature,
                top_p=self.args.cot_top_p,
                do_sample=self.args.cot_temperature > 0,
                height=height,
                width=width,
                num_inference_steps=self.args.num_inference_steps,
                true_cfg_scale=cfg_scale,
                seed=seed,
            )
        for device_index in range(self.torch.cuda.device_count()):
            self.torch.cuda.synchronize(device_index)
        latency = time.perf_counter() - started

        restored_value = result.get("image")
        if restored_value is None or result.get("task") != "edit":
            raise RuntimeError(
                f"S1 returned task={result.get('task')!r} without an edited image."
            )
        restored = restored_value.convert("RGB")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        restored.save(output_path, format="PNG", optimize=True)
        per_gpu_peak_gib = [
            round(
                self.torch.cuda.max_memory_allocated(index) / (1024**3), 3
            )
            for index in range(self.torch.cuda.device_count())
        ]
        metrics = {
            "generation_mode": generation_mode,
            "seed": seed,
            "source_width": original_width,
            "source_height": original_height,
            "output_width": restored.width,
            "output_height": restored.height,
            "num_inference_steps": self.args.num_inference_steps,
            "all_cfg_scale": cfg_scale,
            "part_cfg_scale": None,
            "response_latency_seconds": round(latency, 3),
            "peak_gpu_memory_gib": round(sum(per_gpu_peak_gib), 3),
            "peak_gpu_memory_per_device_gib": per_gpu_peak_gib,
            "gpu_count": self.torch.cuda.device_count(),
            "reasoning_text": str(result.get("content") or "").strip() or None,
            "forced_routing_mode": "edit",
            "output_sha256": sha256_file(output_path),
        }
        del result, restored, restored_value, image
        return metrics


class WandbRestorationMonitor:
    def __init__(
        self,
        args: argparse.Namespace,
        config: dict[str, Any],
    ) -> None:
        self.enabled = False
        self.failed = False
        self.run: Any = None
        self.wandb: Any = None
        self.table: Any = None
        self.args = args
        if args.wandb_mode == "disabled":
            print("W&B monitoring disabled.")
            return
        try:
            import wandb

            tags = [tag.strip() for tag in args.wandb_tags.split(",") if tag.strip()]
            options: dict[str, Any] = {
                "project": args.wandb_project,
                "name": args.wandb_name or args.run_name,
                "mode": args.wandb_mode,
                "config": config,
                "tags": tags,
                "settings": wandb.Settings(init_timeout=60),
            }
            if args.wandb_entity:
                options["entity"] = args.wandb_entity
            if args.wandb_run_id:
                options["id"] = args.wandb_run_id
                options["resume"] = "allow"
            self.run = wandb.init(**options)
            self.wandb = wandb
            self.enabled = self.run is not None
            if self.enabled:
                self.run.define_metric("progress/outputs_completed")
                self.run.define_metric(
                    "generation/*", step_metric="progress/outputs_completed"
                )
                self.table = wandb.Table(
                    columns=[
                        "selection_rank",
                        "image_id",
                        "prompt_id",
                        "generation_mode",
                        "source",
                        "restored",
                        "priority_order",
                        "exact_accuracy",
                        "within_one_accuracy",
                        "severity_mae",
                        "latency_seconds",
                        "peak_gpu_memory_gib",
                        "reasoning_text",
                        "error",
                    ]
                )
                print(
                    f"W&B monitoring: project={args.wandb_project}, "
                    f"run={args.wandb_name or args.run_name}, "
                    f"mode={args.wandb_mode}"
                )
        except Exception as exc:
            self.failed = True
            message = f"W&B initialization failed: {type(exc).__name__}: {exc}"
            if args.wandb_strict:
                raise RuntimeError(message) from exc
            print(message, file=sys.stderr)

    def log_record(
        self,
        record: dict[str, Any],
        completed: int,
        total: int,
    ) -> None:
        if not self.enabled:
            return
        try:
            priority_order = " > ".join(
                item["distortion"] for item in record["correction_plan"]
            )
            source = None
            restored = None
            if record.get("image_path"):
                source = self.wandb.Image(str(project_path(Path(record["image_path"]))))
            if record.get("output_path") and not record.get("error"):
                restored = self.wandb.Image(
                    str(project_path(Path(record["output_path"]))),
                    caption=(
                        f'{record["image_id"]} | {record["prompt_id"]} | '
                        f"{priority_order}"
                    ),
                )
            metrics = record["assessment_metrics"]
            self.table.add_data(
                record["selection_rank"],
                record["image_id"],
                record["prompt_id"],
                record["generation_mode"],
                source,
                restored,
                priority_order,
                metrics["exact_accuracy"],
                metrics["within_one_accuracy"],
                metrics["severity_mae"],
                record.get("response_latency_seconds"),
                record.get("peak_gpu_memory_gib"),
                record.get("reasoning_text"),
                record.get("error"),
            )
            payload: dict[str, Any] = {
                "progress/outputs_completed": completed,
                "progress/outputs_total": total,
                "progress/fraction": completed / total,
                "generation/latency_seconds": record.get(
                    "response_latency_seconds"
                ),
                "generation/peak_gpu_memory_gib": record.get(
                    "peak_gpu_memory_gib"
                ),
                "generation/error_count": int(bool(record.get("error"))),
            }
            if restored is not None:
                payload["examples/latest_restoration"] = restored
            self.run.log(payload)
        except Exception as exc:
            self.failed = True
            message = f"W&B logging failed: {type(exc).__name__}: {exc}"
            if self.args.wandb_strict:
                raise RuntimeError(message) from exc
            print(message, file=sys.stderr)

    def finish(self, exit_code: int) -> None:
        if not self.enabled:
            return
        try:
            if self.table is not None:
                self.run.log({"results/restoration_table": self.table})
            self.run.summary["exit_code"] = exit_code
            self.run.summary["wandb_logging_failed"] = self.failed
            self.run.finish(exit_code=exit_code)
        except Exception as exc:
            if self.args.wandb_strict:
                raise
            print(
                f"W&B finalization failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--prompts", default="all")
    parser.add_argument(
        "--backend",
        choices=["internvlu", "mammothmoda2", "sensenova", "s1_omni_image"],
        default="internvlu",
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH.as_posix(),
        help="Local checkpoint directory or Hugging Face model ID.",
    )
    parser.add_argument("--model-revision")
    parser.add_argument(
        "--run-name",
        default="internvlu_4b_restoration_top10x4_wandb_v1",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--results-file", type=Path)
    parser.add_argument("--metadata-file", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dtype",
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-inference-steps", type=positive_int, default=20)
    parser.add_argument("--max-output-side", type=nonnegative_int, default=1024)
    parser.add_argument("--image-all-cfg-scale", type=float, default=4.5)
    parser.add_argument("--image-part-cfg-scale", type=float, default=2.0)
    parser.add_argument("--cot-all-cfg-scale", type=float, default=3.5)
    parser.add_argument("--cot-part-cfg-scale", type=float, default=1.5)
    parser.add_argument("--cot-max-new-tokens", type=positive_int, default=200)
    parser.add_argument("--cot-num-beams", type=positive_int, default=5)
    parser.add_argument("--cot-temperature", type=float, default=0.0)
    parser.add_argument("--cot-top-p", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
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
        "--wandb-tags",
        default="internvlu,restoration,image-editing,top10,prompt-comparison",
    )
    parser.add_argument("--wandb-strict", action="store_true")
    return parser


def load_completed_keys(path: Path) -> set[tuple[str, str]]:
    completed: set[tuple[str, str]] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            output_value = record.get("output_path")
            if (
                not record.get("error")
                and output_value
                and project_path(Path(output_value)).is_file()
            ):
                completed.add((record["image_id"], record["prompt_id"]))
    return completed


def write_metadata(
    path: Path,
    args: argparse.Namespace,
    manifest_path: Path,
    prompt_path: Path,
    selected_ids: list[str],
    images: list[dict[str, Any]],
    backend: Any,
) -> None:
    metadata = {
        "run_name": args.run_name,
        "created_at_utc": utc_now(),
        "task": "priority_guided_shallow_water_image_restoration",
        "backend": args.backend,
        "model": args.model_path,
        "model_revision": backend.resolved_model_revision or args.model_revision,
        backend.source_commit_key: git_commit(backend.source_path),
        "selection_manifest": portable_path(manifest_path),
        "selection_manifest_sha256": sha256_file(manifest_path),
        "prompt_file": portable_path(prompt_path),
        "prompt_file_sha256": sha256_file(prompt_path),
        "prompt_ids": selected_ids,
        "image_count": len(images),
        "expected_outputs": len(images) * len(selected_ids),
        "seed_policy": "seed + selection_rank - 1; identical latent seed across prompts for each image",
        "seed": args.seed,
        "dtype": args.dtype,
        "device": args.device,
        "num_inference_steps": args.num_inference_steps,
        "max_output_side": args.max_output_side,
        "direct_image_cfg": {
            "all_cfg_scale": args.image_all_cfg_scale,
            "part_cfg_scale": args.image_part_cfg_scale,
        },
        "reasoning_guided_cfg": {
            "all_cfg_scale": args.cot_all_cfg_scale,
            "part_cfg_scale": args.cot_part_cfg_scale,
            "max_new_tokens": args.cot_max_new_tokens,
            "num_beams": args.cot_num_beams,
            "temperature": args.cot_temperature,
            "top_p": args.cot_top_p,
        },
        "wandb": {
            "project": args.wandb_project,
            "entity": args.wandb_entity,
            "name": args.wandb_name or args.run_name,
            "mode": args.wandb_mode,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "diffusers": package_version("diffusers"),
            "wandb": package_version("wandb"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "hostname": platform.node(),
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.cot_temperature < 0:
        raise ValueError("--cot-temperature must be nonnegative.")
    if not 0 < args.cot_top_p <= 1:
        raise ValueError("--cot-top-p must be in (0, 1].")

    manifest_path = project_path(args.selection_manifest)
    prompt_path = project_path(args.prompt_file)
    manifest = load_json(manifest_path)
    images = validate_manifest(manifest)
    prompts = load_prompts(prompt_path)
    selected_ids = select_prompt_ids(prompts, args.prompts)
    output_dir = project_path(
        args.output_dir or Path("results/restoration") / args.run_name
    )
    results_path = project_path(
        args.results_file or Path("results/json") / f"{args.run_name}.jsonl"
    )
    metadata_path = project_path(
        args.metadata_file or Path("results/metadata") / f"{args.run_name}.json"
    )
    total = len(images) * len(selected_ids)

    print(f"Run: {args.run_name}")
    print(f"Images: {len(images)}")
    print(f"Prompts: {', '.join(selected_ids)}")
    print(f"Expected restored images: {total}")
    print(f"Manifest: {portable_path(manifest_path)}")
    print(f"Output directory: {portable_path(output_dir)}")
    for item in images:
        print(
            f'  {int(item["selection_rank"]):02d}. {item["image_id"]}: '
            + " > ".join(
                entry["distortion"] for entry in item["correction_plan"]
            )
        )

    if args.dry_run:
        print("Dry run complete: model, CUDA, W&B, and output files were not used.")
        return

    if results_path.exists() and not args.resume:
        raise FileExistsError(
            f"{results_path} already exists. Use --resume or a new --run-name."
        )
    completed_keys = load_completed_keys(results_path) if args.resume else set()
    prior_records: list[dict[str, Any]] = []
    if args.resume and results_path.exists():
        with results_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                prior_record = json.loads(line)
                prior_key = (
                    prior_record.get("image_id"),
                    prior_record.get("prompt_id"),
                )
                if prior_key in completed_keys:
                    prior_records.append(prior_record)
    remaining = total - sum(
        (item["image_id"], prompt_id) in completed_keys
        for item in images
        for prompt_id in selected_ids
    )
    print(f"Remaining outputs: {remaining}/{total}")

    random.seed(args.seed)
    run_config = {
        "task": "priority_guided_shallow_water_image_restoration",
        "backend": args.backend,
        "model": args.model_path,
        "manifest": portable_path(manifest_path),
        "prompts": selected_ids,
        "image_count": len(images),
        "expected_outputs": total,
        "num_inference_steps": args.num_inference_steps,
        "seed": args.seed,
        "dtype": args.dtype,
        "image_all_cfg_scale": args.image_all_cfg_scale,
        "image_part_cfg_scale": args.image_part_cfg_scale,
        "cot_all_cfg_scale": args.cot_all_cfg_scale,
        "cot_part_cfg_scale": args.cot_part_cfg_scale,
        "cot_num_beams": args.cot_num_beams,
        "cot_max_new_tokens": args.cot_max_new_tokens,
    }
    monitor = WandbRestorationMonitor(args, run_config)
    for replay_index, prior_record in enumerate(prior_records, start=1):
        monitor.log_record(prior_record, replay_index, total)
    exit_code = 1
    try:
        backend_classes = {
            "internvlu": InternVLURestorationBackend,
            "mammothmoda2": MammothModa2RestorationBackend,
            "sensenova": SenseNovaRestorationBackend,
            "s1_omni_image": S1OmniImageRestorationBackend,
        }
        backend_class = backend_classes[args.backend]
        backend = backend_class(args)
        backend.torch.manual_seed(args.seed)
        backend.torch.cuda.manual_seed_all(args.seed)
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        if not (args.resume and metadata_path.exists()):
            write_metadata(
                metadata_path,
                args,
                manifest_path,
                prompt_path,
                selected_ids,
                images,
                backend,
            )

        completed = total - remaining
        mode = "a" if args.resume else "x"
        with results_path.open(mode, encoding="utf-8") as output:
            for item in images:
                image_id = str(item["image_id"])
                image_path = project_path(Path(str(item["image_path"])))
                image_seed = args.seed + int(item["selection_rank"]) - 1
                for prompt_id in selected_ids:
                    key = (image_id, prompt_id)
                    if key in completed_keys:
                        continue
                    completed += 1
                    prompt = prompts[prompt_id]
                    rendered = render_prompt(prompt, item)
                    model_names = {
                        "mammothmoda2": "MammothModa2",
                        "sensenova": "SenseNova-U1",
                        "s1_omni_image": "S1-Omni-Image",
                    }
                    if args.backend in model_names:
                        rendered = rendered.replace(
                            "InternVL-U", model_names[args.backend]
                        )
                    restored_path = (
                        output_dir / image_id / f"{image_id}_{prompt_id}.png"
                    )
                    print(
                        f"[{completed}/{total}] {image_id} | {prompt_id} | "
                        f'{prompt["generation_mode"]}',
                        flush=True,
                    )
                    started_at = utc_now()
                    call_started = time.perf_counter()
                    error: str | None = None
                    metrics: dict[str, Any] = {
                        "generation_mode": prompt["generation_mode"],
                        "seed": image_seed,
                        "response_latency_seconds": None,
                        "peak_gpu_memory_gib": None,
                        "reasoning_text": None,
                    }
                    try:
                        metrics = backend.restore(
                            image_path,
                            prompt,
                            rendered,
                            restored_path,
                            image_seed,
                        )
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                    record = {
                        "run_name": args.run_name,
                        "task": "image_restoration",
                        "backend": backend.backend_name,
                        "model": args.model_path,
                        "model_revision": (
                            backend.resolved_model_revision or args.model_revision
                        ),
                        "selection_rank": item["selection_rank"],
                        "image_id": image_id,
                        "image_path": portable_path(image_path),
                        "ground_truth_path": item.get("ground_truth_path"),
                        "input_sha256": sha256_file(image_path),
                        "assessment_prompt_id": item["assessment_prompt_id"],
                        "assessment_repeat_index": item[
                            "assessment_repeat_index"
                        ],
                        "assessment_metrics": item["assessment_metrics"],
                        "diagnosis": item["diagnosis"],
                        "correction_plan": item["correction_plan"],
                        "prompt_id": prompt_id,
                        "prompt_idea": prompt["idea"],
                        "system_prompt": prompt["system"],
                        "rendered_prompt": rendered,
                        "request_started_at_utc": started_at,
                        "response_received_at_utc": utc_now(),
                        "total_elapsed_seconds": round(
                            time.perf_counter() - call_started, 3
                        ),
                        **metrics,
                        "output_path": (
                            portable_path(restored_path) if not error else None
                        ),
                        "wandb_project": args.wandb_project,
                        "wandb_run_id": (
                            monitor.run.id if monitor.run is not None else None
                        ),
                        "error": error,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
                    output.flush()
                    monitor.log_record(record, completed, total)
                    if error:
                        print(f"  ERROR: {error}", file=sys.stderr, flush=True)
                        if args.fail_fast:
                            raise RuntimeError(error)

        print(f"Restored images saved to: {portable_path(output_dir)}")
        print(f"Records saved to: {portable_path(results_path)}")
        print(f"Metadata saved to: {portable_path(metadata_path)}")
        exit_code = 0
    finally:
        monitor.finish(exit_code)


if __name__ == "__main__":
    main()

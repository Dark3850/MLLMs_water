#!/usr/bin/env python3
"""Run frozen PromptFix or InstructIR restoration on the 100-image cohort.

This program is intentionally restoration-only.  Its inference manifest is
rejected if it contains ground-truth fields, and no ground-truth directory is
opened.  Quality evaluation is performed by a separate dependent job.
"""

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
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "experiments/restoration_benchmark100_inference_only.json"
DEFAULT_PROMPTS = ROOT / "prompts/restoration/non_llm_restoration_prompts.json"
ORIGINAL_PROMPTS = ROOT / "prompts/restoration/internvlu_restoration_prompts.json"
PROMPTFIX_SOURCE = ROOT / "models/PromptFix"
INSTRUCTIR_SOURCE = ROOT / "models/InstructIR"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def reject_ground_truth(value: Any, location: str = "manifest") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower()
            if "ground_truth" in normalized or normalized.startswith("gt_"):
                raise ValueError(
                    f"Ground-truth field forbidden during restoration: {location}.{key}"
                )
            reject_ground_truth(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_ground_truth(child, f"{location}[{index}]")


def load_manifest(path: Path) -> list[dict[str, Any]]:
    document = load_json(path)
    reject_ground_truth(document)
    images = document.get("images")
    if not isinstance(images, list) or len(images) != 100:
        raise ValueError("Inference manifest must contain exactly 100 images")
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for item in images:
        required = {
            "image_id",
            "image_path",
            "source",
            "selection_rank",
            "diagnosis",
            "correction_plan",
        }
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f"Malformed inference item: {item}")
        image_id = str(item["image_id"])
        if image_id in seen:
            raise ValueError(f"Duplicate image ID: {image_id}")
        seen.add(image_id)
        image_path = project_path(Path(str(item["image_path"])))
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        output.append(item)
    return sorted(output, key=lambda item: int(item["selection_rank"]))


def load_prompts(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    document = load_json(path)
    prompts = document.get("prompts")
    if not isinstance(prompts, list) or len(prompts) != 4:
        raise ValueError("Exactly four compact restoration prompts are required")
    indexed = {str(item["prompt_id"]): item for item in prompts}
    expected = {
        "R0_priority_direct",
        "R1_expert_optics",
        "R2_reasoning_guided",
        "R3_conservative_constraints",
    }
    if set(indexed) != expected:
        raise ValueError(f"Unexpected prompt IDs: {sorted(indexed)}")
    auxiliary = document.get("promptfix_auxiliary_template")
    if not isinstance(auxiliary, str) or "{{ORDERED_LABELS}}" not in auxiliary:
        raise ValueError("Missing PromptFix auxiliary template")
    return indexed, auxiliary


def selected_prompt_ids(prompts: dict[str, dict[str, Any]], request: str) -> list[str]:
    if request.strip().lower() == "all":
        return list(prompts)
    values = [item.strip() for item in request.split(",") if item.strip()]
    unknown = set(values) - set(prompts)
    if not values or unknown:
        raise ValueError(f"Invalid prompt selection; unknown={sorted(unknown)}")
    return values


def ordered_labels(item: dict[str, Any]) -> str:
    plan = sorted(item["correction_plan"], key=lambda value: int(value.get("rank", 0)))
    if not plan:
        return "no positive-severity artifact; preserve the input unchanged"
    labels = []
    for entry in plan:
        name = str(entry["distortion"]).replace("_", " ")
        labels.append(f"{name} ({entry['severity']})")
    return ", then ".join(labels)


def render_prompts(
    prompt: dict[str, Any], auxiliary_template: str, item: dict[str, Any]
) -> tuple[str, str]:
    labels = ordered_labels(item)
    instruction = str(prompt["instruction_template"]).replace(
        "{{ORDERED_LABELS}}", labels
    )
    auxiliary = auxiliary_template.replace("{{ORDERED_LABELS}}", labels)
    if "{{" in instruction or "{{" in auxiliary:
        raise ValueError("Unresolved prompt template variable")
    return instruction, auxiliary


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def atomic_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    image.save(temporary, format="PNG", optimize=True)
    os.replace(temporary, path)


class InstructIRBackend:
    name = "instructir_official_frozen"
    label = "InstructIR"
    source = INSTRUCTIR_SOURCE

    def __init__(self, args: argparse.Namespace) -> None:
        import torch
        import torch.nn.functional as functional
        import yaml
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        sys.path.insert(0, str(INSTRUCTIR_SOURCE))
        from models import instructir
        from text.models import LMHead

        config = yaml.safe_load(
            project_path(args.instructir_config).read_text(encoding="utf-8")
        )
        model_config = config["model"]
        self.torch = torch
        self.functional = functional
        self.device = torch.device(args.device)
        self.image_model = instructir.create_model(
            input_channels=model_config["in_ch"],
            width=model_config["width"],
            enc_blks=model_config["enc_blks"],
            middle_blk_num=model_config["middle_blk_num"],
            dec_blks=model_config["dec_blks"],
            txtdim=model_config["textdim"],
        ).to(self.device)
        image_weights = project_path(args.instructir_image_weights)
        lm_weights = project_path(args.instructir_lm_weights)
        self.image_model.load_state_dict(
            torch.load(image_weights, map_location="cpu", weights_only=True),
            strict=True,
        )
        self.image_model.eval()
        self.text_encoder_path = project_path(args.instructir_text_encoder)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.text_encoder_path, local_files_only=True
        )
        self.text_model = (
            AutoModel.from_pretrained(self.text_encoder_path, local_files_only=True)
            .cpu()
            .eval()
        )
        for parameter in self.text_model.parameters():
            parameter.requires_grad = False
        self.lm_head = LMHead(
            embedding_dim=config["llm"]["model_dim"],
            hidden_dim=config["llm"]["embd_dim"],
            num_classes=config["llm"]["nclasses"],
        ).to(self.device)
        self.lm_head.load_state_dict(
            torch.load(lm_weights, map_location="cpu", weights_only=True), strict=True
        )
        self.lm_head.eval()
        self.revision = sha256_file(image_weights)
        self.weight_hashes = {
            portable(image_weights): sha256_file(image_weights),
            portable(lm_weights): sha256_file(lm_weights),
        }

    def _text_embedding(self, prompt: str) -> tuple[Any, int, bool]:
        encoded = self.tokenizer(
            [prompt], padding=True, truncation=False, return_tensors="pt"
        )
        full = self.tokenizer([prompt], padding=False, truncation=False)
        token_count = len(full["input_ids"][0])
        if token_count > 512:
            raise ValueError(
                f"InstructIR instruction has {token_count} tokens; the frozen limit is 512"
            )
        with self.torch.inference_mode():
            outputs = self.text_model(**encoded)
            mask = (
                encoded["attention_mask"]
                .unsqueeze(-1)
                .expand(outputs[0].size())
                .float()
            )
            pooled = self.torch.sum(outputs[0] * mask, dim=1) / self.torch.clamp(
                mask.sum(1), min=1e-9
            )
            pooled = self.functional.normalize(pooled, p=2, dim=1).to(self.device)
            embedding, _unused_degradation_logits = self.lm_head(pooled)
        return embedding, token_count, False

    def restore(
        self,
        image_path: Path,
        instruction: str,
        auxiliary: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        del auxiliary
        seed_everything(seed)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
            original_size = image.size
            array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = (
            self.torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )
        text_embedding, token_count, truncated = self._text_embedding(instruction)
        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with self.torch.inference_mode():
            restored = self.image_model(tensor, text_embedding)
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        result = (
            restored[0]
            .permute(1, 2, 0)
            .clamp(0, 1)
            .mul(255)
            .round()
            .byte()
            .cpu()
            .numpy()
        )
        output = Image.fromarray(result, mode="RGB")
        if output.size != original_size:
            raise RuntimeError(f"Output size changed: {original_size} -> {output.size}")
        atomic_png(output, output_path)
        metrics = {
            "source_width": original_size[0],
            "source_height": original_size[1],
            "output_width": output.width,
            "output_height": output.height,
            "seed": seed,
            "stochastic_backend": False,
            "instruction_token_count": token_count,
            "instruction_truncated": truncated,
            "response_latency_seconds": round(latency, 4),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / 1024**3, 4
            ),
            "padding_policy": "official internal pad to multiple of 16, then crop",
            "output_sha256": sha256_file(output_path),
        }
        del tensor, text_embedding, restored, result, output
        return metrics


class PromptFixCFGDenoiser:
    """Official PromptFix three-branch classifier-free guidance."""

    def __init__(self, module: Any, inner_model: Any) -> None:
        class Denoiser(module.nn.Module):
            def __init__(self, wrapped: Any) -> None:
                super().__init__()
                self.inner_model = wrapped

            def forward(
                self,
                latent: Any,
                sigma: Any,
                cond: dict[str, Any],
                uncond: dict[str, Any],
                text_cfg_scale: float,
                image_cfg_scale: float,
            ) -> Any:
                import einops

                repeated_latent = einops.repeat(
                    latent, "b ... -> (repeat b) ...", repeat=3
                )
                repeated_sigma = einops.repeat(
                    sigma, "b ... -> (repeat b) ...", repeat=3
                )
                combined = {
                    "c_crossattn": [
                        module.cat(
                            [
                                cond["c_crossattn"][0],
                                uncond["c_crossattn"][0],
                                cond["c_crossattn"][0],
                            ]
                        )
                    ],
                    "c_concat": [
                        module.cat(
                            [
                                cond["c_concat"][0],
                                cond["c_concat"][0],
                                uncond["c_concat"][0],
                            ]
                        )
                    ],
                }
                out_cond, out_img_cond, out_txt_cond = self.inner_model(
                    repeated_latent, repeated_sigma, cond=combined
                ).chunk(3)
                return (
                    0.5 * (out_img_cond + out_txt_cond)
                    + text_cfg_scale * (out_cond - out_img_cond)
                    + image_cfg_scale * (out_cond - out_txt_cond)
                )

        self.model = Denoiser(inner_model)


class PromptFixBackend:
    name = "promptfix_official_frozen"
    label = "PromptFix"
    source = PROMPTFIX_SOURCE

    def __init__(self, args: argparse.Namespace) -> None:
        import k_diffusion as K
        import torch
        from omegaconf import OmegaConf

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        sys.path.insert(0, str(PROMPTFIX_SOURCE))
        sys.path.insert(0, str(PROMPTFIX_SOURCE / "stable_diffusion"))
        sys.path.insert(
            0, str(PROMPTFIX_SOURCE / "third_party" / "taming-transformers")
        )
        from ldm.util import instantiate_from_config

        self.torch = torch
        self.K = K
        self.device = torch.device(args.device)
        config = OmegaConf.load(project_path(args.promptfix_config))
        # The released checkpoint is complete.  Avoid the constructor's obsolete
        # Stable-Diffusion-v1 bootstrap checkpoint and load the released state once.
        config.model.params.ckpt_path = None
        clip_init = project_path(args.promptfix_clip_init)
        config.model.params.cond_stage_config.params = {"version": str(clip_init)}
        model = instantiate_from_config(config.model)
        checkpoint = project_path(args.promptfix_checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("state_dict", payload)
        missing, unexpected = model.load_state_dict(state, strict=False)
        expected_missing = {
            "betas",
            "alphas_cumprod",
            "alphas_cumprod_prev",
            "sqrt_alphas_cumprod",
            "sqrt_one_minus_alphas_cumprod",
            "log_one_minus_alphas_cumprod",
            "sqrt_recip_alphas_cumprod",
            "sqrt_recipm1_alphas_cumprod",
            "posterior_variance",
            "posterior_log_variance_clipped",
            "posterior_mean_coef1",
            "posterior_mean_coef2",
        }
        if set(missing) != expected_missing or unexpected:
            raise RuntimeError(
                f"PromptFix checkpoint mismatch: missing={missing}, unexpected={unexpected}"
            )
        self.checkpoint_load_notes = {
            "accepted_missing_keys": sorted(expected_missing),
            "reason": "Diffusion schedule buffers are reconstructed deterministically from the pinned YAML before checkpoint loading.",
        }
        del payload, state
        self.model = model.eval().to(self.device)
        self.model_wrap = K.external.CompVisDenoiser(self.model)
        self.cfg = PromptFixCFGDenoiser(torch, self.model_wrap).model
        self.null_token = self.model.get_learned_conditioning([""])
        self.steps = args.promptfix_steps
        self.text_cfg = args.promptfix_text_cfg
        self.image_cfg = args.promptfix_image_cfg
        self.resolution = args.promptfix_resolution
        self.tokenizer = self.model.cond_stage_model.tokenizer
        self.revision = sha256_file(checkpoint)
        self.weight_hashes = {portable(checkpoint): self.revision}

    @staticmethod
    def _resize_for_model(image: Image.Image, resolution: int) -> Image.Image:
        width, height = image.size
        scale = resolution / min(width, height)
        model_width = (int(width * scale) // 64) * 64
        model_height = (int(height * scale) // 64) * 64
        if model_width < 64 or model_height < 64:
            raise ValueError("PromptFix model dimensions must be at least 64 pixels")
        return ImageOps.fit(
            image,
            (model_width, model_height),
            method=Image.Resampling.LANCZOS,
        )

    def _token_count(self, text: str) -> int:
        return len(
            self.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"]
        )

    def restore(
        self,
        image_path: Path,
        instruction: str,
        auxiliary: str,
        output_path: Path,
        seed: int,
    ) -> dict[str, Any]:
        from einops import rearrange

        instruction_tokens = self._token_count(instruction)
        auxiliary_tokens = self._token_count(auxiliary)
        if instruction_tokens > 77 or auxiliary_tokens > 77:
            raise ValueError(
                f"PromptFix CLIP limit exceeded: instruction={instruction_tokens}, auxiliary={auxiliary_tokens}"
            )
        seed_everything(seed)
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        original_width, original_height = image.size
        model_image = self._resize_for_model(image, self.resolution)
        model_width, model_height = model_image.size
        array = np.asarray(model_image, dtype=np.uint8)
        input_tensor = self.torch.from_numpy(array.copy()).float().mul_(2 / 255).sub_(1)
        input_tensor = rearrange(input_tensor, "h w c -> 1 c h w").to(self.device)
        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with (
            self.torch.inference_mode(),
            self.torch.autocast(device_type="cuda", dtype=self.torch.float16),
        ):
            cond = {
                "c_crossattn": [
                    self.model.get_learned_conditioning([instruction, auxiliary])
                ],
                "c_concat": [self.model.encode_first_stage(input_tensor).mode()],
            }
            uncond = {
                "c_crossattn": [self.torch.cat([self.null_token, self.null_token], 0)],
                "c_concat": [self.torch.zeros_like(cond["c_concat"][0])],
            }
            sigmas = self.model_wrap.get_sigmas(self.steps)
            extra = {
                "cond": cond,
                "uncond": uncond,
                "text_cfg_scale": self.text_cfg,
                "image_cfg_scale": self.image_cfg,
            }
            _, skip_connections = self.model.first_stage_model.encoder(input_tensor)
            latent = self.torch.randn_like(cond["c_concat"][0]) * sigmas[0]
            latent = self.K.sampling.sample_euler_ancestral(
                self.cfg, latent, sigmas, extra_args=extra, disable=True
            )
            decoded = self.model.decode_first_stage(
                latent, skip_connect_hs=skip_connections
            )
            decoded = decoded.clamp(-1, 1).add(1).mul(127.5)
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        result = rearrange(decoded, "1 c h w -> h w c").byte().cpu().numpy()
        model_output = Image.fromarray(result, mode="RGB")
        if model_output.size != (model_width, model_height):
            raise RuntimeError("PromptFix model output changed the inference dimensions")
        output = (
            model_output
            if model_output.size == (original_width, original_height)
            else model_output.resize(
                (original_width, original_height), Image.Resampling.LANCZOS
            )
        )
        if output.size != (original_width, original_height):
            raise RuntimeError("PromptFix failed the strict final-size invariant")
        atomic_png(output, output_path)
        metrics = {
            "source_width": original_width,
            "source_height": original_height,
            "output_width": output.width,
            "output_height": output.height,
            "seed": seed,
            "stochastic_backend": True,
            "instruction_token_count": instruction_tokens,
            "auxiliary_token_count": auxiliary_tokens,
            "instruction_truncated": False,
            "auxiliary_truncated": False,
            "num_inference_steps": self.steps,
            "text_cfg_scale": self.text_cfg,
            "image_cfg_scale": self.image_cfg,
            "high_frequency_guidance": False,
            "model_input_width": model_width,
            "model_input_height": model_height,
            "inference_resolution": self.resolution,
            "preprocessing_policy": f"official PromptFix short-side resize to {self.resolution} and floor each dimension to a multiple of 64 using Lanczos",
            "final_size_policy": "Lanczos resize restored model output to the source dimensions for the shared strict evaluator",
            "response_latency_seconds": round(latency, 4),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / 1024**3, 4
            ),
            "output_sha256": sha256_file(output_path),
        }
        del (
            cond,
            uncond,
            sigmas,
            extra,
            skip_connections,
            latent,
            decoded,
            input_tensor,
            result,
            model_image,
            model_output,
            output,
        )
        self.torch.cuda.empty_cache()
        return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["promptfix", "instructir"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prompt-file", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--prompts", default="all")
    parser.add_argument("--repeat-index", required=True, type=int, choices=[1, 2, 3])
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--results-file", type=Path)
    parser.add_argument("--metadata-file", type=Path)
    parser.add_argument("--completion-file", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--fail-fast", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--promptfix-checkpoint",
        type=Path,
        default=Path("models/PromptFix/checkpoints/promptfix.ckpt"),
    )
    parser.add_argument(
        "--promptfix-config",
        type=Path,
        default=Path("models/PromptFix/configs/promptfix.yaml"),
    )
    parser.add_argument(
        "--promptfix-clip-init",
        type=Path,
        default=Path(
            "models/LLaVA/checkpoints/hf-cache/hub/models--openai--clip-vit-large-patch14-336/snapshots/ce19dc912ca5cd21c8a653c79e251e808ccabcd1"
        ),
    )
    parser.add_argument("--promptfix-resolution", type=int, default=640)
    parser.add_argument("--promptfix-steps", type=int, default=20)
    parser.add_argument("--promptfix-text-cfg", type=float, default=6.5)
    parser.add_argument("--promptfix-image-cfg", type=float, default=1.25)
    parser.add_argument(
        "--instructir-config",
        type=Path,
        default=Path("models/InstructIR/configs/eval5d.yml"),
    )
    parser.add_argument(
        "--instructir-image-weights",
        type=Path,
        default=Path("models/InstructIR/models/im_instructir-7d.pt"),
    )
    parser.add_argument(
        "--instructir-lm-weights",
        type=Path,
        default=Path("models/InstructIR/models/lm_instructir-7d.pt"),
    )
    parser.add_argument(
        "--instructir-text-encoder",
        type=Path,
        default=Path("models/InstructIR/checkpoints/bge-micro-v2"),
    )
    return parser


def completed_keys(path: Path) -> set[tuple[str, str]]:
    output: set[tuple[str, str]] = set()
    if not path.is_file():
        return output
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        result = project_path(Path(str(record.get("output_path", ""))))
        if (
            not record.get("error")
            and result.is_file()
            and sha256_file(result) == record.get("output_sha256")
        ):
            output.add((str(record["image_id"]), str(record["prompt_id"])))
    return output


def main() -> None:
    args = build_parser().parse_args()
    manifest_path = project_path(args.manifest)
    prompt_path = project_path(args.prompt_file)
    images = load_manifest(manifest_path)
    if args.limit:
        images = images[: args.limit]
    prompts, auxiliary_template = load_prompts(prompt_path)
    prompt_ids = selected_prompt_ids(prompts, args.prompts)
    base_name = (
        f"{args.backend}_restoration_benchmark100x4_v1_repeat{args.repeat_index}"
    )
    run_name = args.run_name or base_name
    output_dir = project_path(args.output_dir or Path("results/restoration") / run_name)
    results_file = project_path(
        args.results_file or Path("results/json") / f"{run_name}.jsonl"
    )
    metadata_file = project_path(
        args.metadata_file or Path("results/metadata") / f"{run_name}.json"
    )
    completion_file = project_path(
        args.completion_file or Path("results/metadata") / f"{run_name}.complete.json"
    )
    model_source = (
        PROMPTFIX_SOURCE if args.backend == "promptfix" else INSTRUCTIR_SOURCE
    )
    fingerprint_data = {
        "backend": args.backend,
        "repeat_index": args.repeat_index,
        "base_seed": args.base_seed,
        "seed_policy": "base_seed + selection_rank - 1; same seeds and hyperparameters in repeats 1-3",
        "manifest_sha256": sha256_file(manifest_path),
        "compact_prompt_sha256": sha256_file(prompt_path),
        "original_prompt_sha256": sha256_file(ORIGINAL_PROMPTS),
        "prompt_ids": prompt_ids,
        "source_commit": git_commit(model_source),
        "promptfix_resolution": args.promptfix_resolution,
        "promptfix_steps": args.promptfix_steps,
        "promptfix_text_cfg": args.promptfix_text_cfg,
        "promptfix_image_cfg": args.promptfix_image_cfg,
        "size_policy": (
            "official PromptFix 640-pixel preprocessing plus declared Lanczos return to source size"
            if args.backend == "promptfix"
            else "strict native dimensions; official internal padding and crop; no resampling"
        ),
    }
    protocol_fingerprint = stable_hash(fingerprint_data)
    print(f"Run={run_name} backend={args.backend} repeat={args.repeat_index}")
    print(
        f"Images={len(images)} prompts={len(prompt_ids)} expected={len(images) * len(prompt_ids)}"
    )
    print(f"Protocol fingerprint={protocol_fingerprint}")
    if args.dry_run:
        for item in images:
            for prompt_id in prompt_ids:
                instruction, auxiliary = render_prompts(
                    prompts[prompt_id], auxiliary_template, item
                )
                if not instruction or not auxiliary:
                    raise ValueError("Empty rendered prompt")
        print("Dry-run validation complete; no model, GT, or output was accessed")
        return
    if results_file.exists() and not args.resume:
        raise FileExistsError(f"{results_file} exists; pass --resume")
    backend_class = (
        PromptFixBackend if args.backend == "promptfix" else InstructIRBackend
    )
    seed_everything(args.base_seed)
    backend = backend_class(args)
    fingerprint_data["model_revision"] = backend.revision
    fingerprint_data["weight_hashes"] = backend.weight_hashes
    if hasattr(backend, "checkpoint_load_notes"):
        fingerprint_data["checkpoint_load_notes"] = backend.checkpoint_load_notes
    protocol_fingerprint = stable_hash(fingerprint_data)
    if completion_file.exists():
        prior = load_json(completion_file)
        if prior.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError("Completion file belongs to another frozen protocol")
        print("Run already complete")
        return
    metadata = {
        "schema_version": 1,
        "run_name": run_name,
        "created_at_utc": utc_now(),
        "task": "restoration_only",
        "explicitly_excluded": [
            "distortion assessment",
            "ground-truth access",
            "training",
            "fine-tuning",
            "hyperparameter selection",
        ],
        "model_label": backend.label,
        "backend": backend.name,
        "repeat_index": args.repeat_index,
        "image_count": len(images),
        "prompt_count": len(prompt_ids),
        "expected_outputs": len(images) * len(prompt_ids),
        "protocol_fingerprint": protocol_fingerprint,
        "protocol": fingerprint_data,
        "weight_hashes": backend.weight_hashes,
        "prompt_adaptation_note": "The same four prompt intents/IDs are rendered compactly for non-LLM restoration encoders. R2 executes the precomputed plan and does not claim model reasoning. PromptFix receives a second compact flaw description derived from the same frozen diagnosis.",
        "inference_manifest": portable(manifest_path),
        "prompt_file": portable(prompt_path),
        "output_dir": portable(output_dir),
        "environment": {
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "numpy": package_version("numpy"),
            "pillow": package_version("Pillow"),
            "k_diffusion": package_version("k-diffusion"),
            "hostname": platform.node(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        },
    }
    if metadata_file.exists():
        previous = load_json(metadata_file)
        if previous.get("protocol_fingerprint") != protocol_fingerprint:
            raise RuntimeError("Refusing resume because frozen protocol changed")
    else:
        metadata_file.parent.mkdir(parents=True, exist_ok=True)
        metadata_file.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
    done = completed_keys(results_file) if args.resume else set()
    expected = {
        (str(item["image_id"]), prompt_id)
        for item in images
        for prompt_id in prompt_ids
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if results_file.exists() else "x"
    errors = 0
    with results_file.open(mode, encoding="utf-8", buffering=1) as stream:
        for item in images:
            image_id = str(item["image_id"])
            image_path = project_path(Path(str(item["image_path"])))
            image_seed = args.base_seed + int(item["selection_rank"]) - 1
            for prompt_id in prompt_ids:
                key = (image_id, prompt_id)
                if key in done:
                    continue
                output_path = output_dir / image_id / f"{image_id}_{prompt_id}.png"
                instruction, auxiliary = render_prompts(
                    prompts[prompt_id], auxiliary_template, item
                )
                print(
                    f"[{len(done) + 1}/{len(expected)}] {image_id} {prompt_id} seed={image_seed}",
                    flush=True,
                )
                started = utc_now()
                error: str | None = None
                metrics: dict[str, Any] = {"seed": image_seed}
                try:
                    metrics = backend.restore(
                        image_path, instruction, auxiliary, output_path, image_seed
                    )
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    errors += 1
                record = {
                    "run_name": run_name,
                    "task": "image_restoration",
                    "backend": backend.name,
                    "model": backend.label,
                    "model_revision": backend.revision,
                    "protocol_fingerprint": protocol_fingerprint,
                    "repeat_index": args.repeat_index,
                    "selection_rank": item["selection_rank"],
                    "image_id": image_id,
                    "image_path": portable(image_path),
                    "input_sha256": sha256_file(image_path),
                    "source": item["source"],
                    "assessment_prompt_id": item.get("assessment_prompt_id"),
                    "assessment_repeat_index": item.get("assessment_repeat_index"),
                    "diagnosis": item["diagnosis"],
                    "correction_plan": item["correction_plan"],
                    "prompt_id": prompt_id,
                    "prompt_idea": prompts[prompt_id]["idea"],
                    "compact_instruction": instruction,
                    "promptfix_auxiliary_prompt": auxiliary
                    if args.backend == "promptfix"
                    else None,
                    "request_started_at_utc": started,
                    "response_received_at_utc": utc_now(),
                    **metrics,
                    "output_path": portable(output_path) if error is None else None,
                    "error": error,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                if error:
                    print(error, file=sys.stderr, flush=True)
                    if args.fail_fast:
                        raise RuntimeError(error)
                else:
                    done.add(key)
    done = completed_keys(results_file)
    missing = sorted(expected - done)
    if missing or errors:
        raise RuntimeError(
            f"Incomplete restoration: completed={len(done)}/{len(expected)} errors={errors}"
        )
    completion = {
        "schema_version": 1,
        "run_name": run_name,
        "completed_at_utc": utc_now(),
        "protocol_fingerprint": protocol_fingerprint,
        "completed_outputs": len(done),
        "expected_outputs": len(expected),
        "results_file": portable(results_file),
        "results_sha256": sha256_file(results_file),
        "ground_truth_accessed": False,
    }
    completion_file.write_text(
        json.dumps(completion, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Complete: {len(done)} outputs; {portable(completion_file)}")


if __name__ == "__main__":
    main()

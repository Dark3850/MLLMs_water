#!/usr/bin/env python3
"""Run local SenseNova-U1 VQA with progressive W&B monitoring."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Reuse the established, model-agnostic experiment/W&B orchestration while
# keeping the SenseNova model adapter in this file.
QWEN_RUNNER_DIR = Path(__file__).resolve().parents[1] / "qwen"
if str(QWEN_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(QWEN_RUNNER_DIR))

import run_qwen_wandb as runner  # noqa: E402

SENSENOVA_SOURCE = runner.core.REPO_ROOT / "models" / "SenseNova-U1"
DEFAULT_MODEL_PATH = Path(
    "models/SenseNova-U1/checkpoints/SenseNova-U1-8B-MoT-SFT"
)
CHECKPOINT_REVISION = "846ff1352e3a4e900d064740cddfc163b115646f"
SOURCE_REVISION = "acb8b5f80fb9492ff6d4e0241b0c9af452e42455"
DEFAULT_WANDB_PROJECT = "water-distortion-sensenova-monitor"
DEFAULT_WANDB_TAGS = "sensenova-u1,8b-mot-sft,dev100,monitoring"


class SenseNovaBackend:
    """Adapter around the official SenseNova-U1 visual-understanding API."""

    def __init__(self, args: argparse.Namespace) -> None:
        import torch

        source_path = str((SENSENOVA_SOURCE / "src").resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        import sensenova_u1
        from sensenova_u1.models.neo_unify.conversation import get_conv_template
        from sensenova_u1.models.neo_unify.utils import load_image_native
        from sensenova_u1.utils import (
            infer_input_device,
            load_model_and_tokenizer,
            make_offload_ctx,
            vram_mode_to_prefetch_count,
        )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run SenseNova-U1 inside an allocated GPU job."
            )
        if args.load_4bit or args.load_8bit:
            raise ValueError(
                "BitsAndBytes loading is not supported by the official SenseNova "
                "path. Use --vram-mode balanced/low or the upstream GGUF path."
            )
        if args.vram_mode != "full" and args.device_map:
            raise ValueError(
                "--vram-mode balanced/low cannot be combined with --device-map. "
                "Pass --device-map '' when using layer offload."
            )

        self.torch = torch
        self.args = args
        self.load_image_native = load_image_native
        self.get_conv_template = get_conv_template
        self.make_offload_ctx = make_offload_ctx
        self.prefetch_count = vram_mode_to_prefetch_count(args.vram_mode)

        attention_backend = "flash" if args.use_flash_attention else args.attn_backend
        sensenova_u1.set_attn_backend(attention_backend)
        self.effective_attn_backend = sensenova_u1.effective_attn_backend()

        model_candidate = runner.core.project_path(Path(args.model_path))
        model_path = (
            str(model_candidate) if model_candidate.exists() else args.model_path
        )
        dtype_map = {
            "auto": torch.bfloat16,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        device_map = args.device_map or None
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_path,
            dtype=dtype_map[args.dtype],
            device=args.device,
            for_offload=self.prefetch_count > 0,
            device_map=device_map,
            max_memory=args.max_memory,
        )
        self.model.eval()
        self.device = str(
            infer_input_device(self.model, fallback=args.device)
            if device_map
            else args.device
        )
        self.resolved_model_revision = getattr(self.model.config, "_commit_hash", None)
        if (
            self.resolved_model_revision is None
            and model_candidate.exists()
            and model_candidate.resolve()
            == runner.core.project_path(DEFAULT_MODEL_PATH).resolve()
        ):
            self.resolved_model_revision = CHECKPOINT_REVISION

    def _chat_without_thinking(
        self,
        model: Any,
        pixel_values: Any,
        grid_hw: Any,
        question: str,
        generation_config: dict[str, Any],
    ) -> tuple[str, int]:
        """Run official VQA generation with an empty thinking-block prefill."""
        image_start = "<img>"
        image_end = "</img>"
        image_context = "<IMG_CONTEXT>"
        if pixel_values is not None and "<image>" not in question:
            question = "<image>\n" + question

        base_model = self.model
        base_model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
            image_context
        )
        base_model.img_start_token_id = self.tokenizer.convert_tokens_to_ids(
            image_start
        )
        template = self.get_conv_template(base_model.template)
        template.system_message = base_model.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt() + "<think>\n\n</think>\n\n"

        for index in range(grid_hw.shape[0]):
            patch_tokens = int(
                grid_hw[index, 0]
                * grid_hw[index, 1]
                * base_model.downsample_ratio**2
            )
            image_tokens = (
                image_start + image_context * patch_tokens + image_end
            )
            query = query.replace("<image>", image_tokens, 1)

        model_inputs = self.tokenizer(query, return_tensors="pt")
        input_ids = model_inputs["input_ids"].to(self.device)
        attention_mask = model_inputs["attention_mask"].to(self.device)
        config = dict(generation_config)
        config["eos_token_id"] = self.tokenizer.convert_tokens_to_ids(
            template.sep.strip()
        )
        generated = model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            grid_hw=grid_hw,
            attention_mask=attention_mask,
            **config,
        )
        response = self.tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0]
        response = response.split(template.sep.strip())[0].strip()
        return response, int(input_ids.shape[-1])

    def generate(
        self,
        image_path: Path,
        prompt: dict[str, str],
        image_id: str,
    ) -> tuple[str, dict[str, Any]]:
        user_text = prompt["user"].replace("<IMAGE_ID>", image_id)
        # The official chat method reads its system role from model.system_message.
        self.model.system_message = prompt["system"].strip()
        question = user_text
        pixel_values, grid_hw = self.load_image_native(image_path)
        pixel_values = pixel_values.to(self.device, dtype=self.model.dtype)
        grid_hw = grid_hw.to(self.device)

        generation_config: dict[str, Any] = {
            "max_new_tokens": self.args.max_new_tokens,
            "do_sample": self.args.temperature > 0,
            "num_beams": self.args.num_beams,
        }
        if self.args.temperature > 0:
            generation_config.update(
                temperature=self.args.temperature,
                top_p=self.args.top_p,
            )
            if self.args.top_k is not None:
                generation_config["top_k"] = self.args.top_k
        if self.args.repetition_penalty is not None:
            generation_config["repetition_penalty"] = self.args.repetition_penalty

        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with self.torch.inference_mode(), self.make_offload_ctx(
            self.model, self.prefetch_count, self.device
        ) as model:
            output_text, prompt_tokens = self._chat_without_thinking(
                model, pixel_values, grid_hw, question, generation_config
            )
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        output_text = str(output_text).strip()
        completion_tokens = len(
            self.tokenizer(output_text, add_special_tokens=False).input_ids
        )
        metrics = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "response_latency_seconds": round(latency, 3),
            "observed_completion_tokens_per_second": (
                round(completion_tokens / latency, 3) if latency > 0 else None
            ),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "prompt_token_count_scope": "full_chat_with_image_tokens",
            "top_k": self.args.top_k,
            "repetition_penalty": self.args.repetition_penalty,
            "vram_mode": self.args.vram_mode,
            "attention_backend": self.effective_attn_backend,
            "thinking_mode": "disabled_by_empty_prefill",
        }
        del pixel_values, grid_hw
        return output_text, metrics


class SenseNovaWandbMonitor(runner.WandbMonitor):
    """Add SenseNova-specific generation settings to the W&B config."""

    def __init__(
        self,
        args: argparse.Namespace,
        prompt_ids: list[str],
        run_config: dict[str, Any],
    ) -> None:
        run_config = {
            **run_config,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
            "vram_mode": args.vram_mode,
            "attn_backend": args.attn_backend,
            "thinking_mode": "disabled_by_empty_prefill",
        }
        super().__init__(args, prompt_ids, run_config)


_base_build_parser = runner.build_parser
_base_write_metadata = runner.write_metadata


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = _base_build_parser()
    parser.description = __doc__
    parser.add_argument("--top-k", type=runner.core.positive_int)
    parser.add_argument(
        "--repetition-penalty", type=positive_float, default=1.0
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-memory")
    parser.add_argument(
        "--vram-mode", choices=["full", "balanced", "low"], default="full"
    )
    parser.add_argument(
        "--attn-backend", choices=["auto", "flash", "sdpa"], default="auto"
    )
    return parser


def validate_resume(
    metadata_path: Path,
    args: argparse.Namespace,
    images: list[Path],
    selected_ids: list[str],
    prompt_path: Path,
) -> None:
    if not metadata_path.is_file():
        raise ValueError(
            f"Resume metadata is missing: {runner.core.display_path(metadata_path)}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {
        "model_path": args.model_path,
        "prompt_file_sha256": runner.core.file_sha256(prompt_path),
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
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
        },
        "quantization": {"load_4bit": False, "load_8bit": False},
        "dtype": args.dtype,
        "use_flash_attention": args.use_flash_attention,
        "vram_mode": args.vram_mode,
        "attn_backend": args.attn_backend,
    }
    mismatches = [
        key for key, value in expected.items() if metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError(
            "Resume settings do not match the original SenseNova run: "
            + ", ".join(mismatches)
        )


def write_metadata(*args: Any, **kwargs: Any) -> None:
    _base_write_metadata(*args, **kwargs)
    path: Path = args[0]
    namespace: argparse.Namespace = args[1]
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["generation"].update(
        top_k=namespace.top_k,
        repetition_penalty=namespace.repetition_penalty,
    )
    metadata.update(
        vram_mode=namespace.vram_mode,
        attn_backend=namespace.attn_backend,
        source_revision_expected=SOURCE_REVISION,
        prompt_token_count_scope="full_chat_with_image_tokens",
        thinking_mode="disabled_by_empty_prefill",
    )
    metadata["environment"]["sensenova_u1"] = runner.package_version(
        "sensenova-u1"
    )
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    runner.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
    runner.DEFAULT_WANDB_PROJECT = DEFAULT_WANDB_PROJECT
    runner.DEFAULT_WANDB_TAGS = DEFAULT_WANDB_TAGS
    runner.QWEN_SOURCE = SENSENOVA_SOURCE
    runner.CHECKPOINT_REVISION = CHECKPOINT_REVISION
    runner.MODEL_LABEL = "SenseNova-U1-8B-MoT-SFT"
    runner.BACKEND_NAME = "sensenova_u1_local"
    runner.SOURCE_COMMIT_KEY = "sensenova_source_commit"
    runner.CONVERSATION_MODE = "sensenova_u1_vqa_no_think_prefill"
    runner.QwenBackend = SenseNovaBackend
    runner.WandbMonitor = SenseNovaWandbMonitor
    runner.build_parser = build_parser
    runner.validate_resume = validate_resume
    runner.write_metadata = write_metadata
    runner.main()


if __name__ == "__main__":
    main()

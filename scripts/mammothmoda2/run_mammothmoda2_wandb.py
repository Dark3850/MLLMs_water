#!/usr/bin/env python3
"""Run local MammothModa2-Dev with progressive W&B monitoring."""

from __future__ import annotations

import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
QWEN_RUNNER_DIR = REPO_ROOT / "scripts" / "qwen"
MAMMOTH_SOURCE = REPO_ROOT / "models" / "MammothModa2"
MAMMOTH_PACKAGE_DIR = MAMMOTH_SOURCE / "mamoda2"

# Reuse the established result schema, resume checks, and W&B panels. The
# backend below is the only model-specific part of the benchmark.
sys.path.insert(0, str(QWEN_RUNNER_DIR))
import run_qwen_wandb as runner  # noqa: E402

DEFAULT_MODEL_PATH = Path(
    "models/MammothModa2/checkpoints/MammothModa2-Dev"
)
CHECKPOINT_REVISION = "461ad0d7d846bd5fa944619b08213a936eee2e30"


class MammothModa2Backend:
    """Official MammothModa2 adapter for multimodal understanding."""

    def __init__(self, args: Any) -> None:
        sys.path.insert(0, str(MAMMOTH_PACKAGE_DIR))

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run MammothModa2 inside an allocated "
                "GPU job."
            )

        from mammothmoda2.model import Mammothmoda2Model
        from qwen_vl_utils import process_vision_info
        from transformers import AutoProcessor, BitsAndBytesConfig

        self.torch = torch
        self.args = args
        self.process_vision_info = process_vision_info
        model_candidate = runner.core.project_path(Path(args.model_path))
        model_path = (
            str(model_candidate) if model_candidate.exists() else args.model_path
        )
        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        selected_dtype = dtype_map[args.dtype]
        self.autocast_dtype = (
            selected_dtype
            if selected_dtype in (torch.float16, torch.bfloat16)
            else None
        )
        load_kwargs: dict[str, Any] = {
            "torch_dtype": selected_dtype,
            "device_map": args.device_map,
            "local_files_only": args.local_files_only,
            "low_cpu_mem_usage": True,
        }
        if args.model_revision:
            load_kwargs["revision"] = args.model_revision
        if args.use_flash_attention:
            load_kwargs["attn_implementation"] = "flash_attention_2"
        if args.load_4bit or args.load_8bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=args.load_4bit,
                load_in_8bit=args.load_8bit,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )

        self.model = Mammothmoda2Model.from_pretrained(
            model_path, **load_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            revision=args.model_revision,
            local_files_only=args.local_files_only,
        )
        self.model.eval()
        self.device = self.model.device
        # MammothModa2 concatenates its normal language-model logits with a
        # separate image-generation vocabulary. Understanding responses must
        # never sample from that second head: those IDs decode as visual
        # special tokens and can silently corrupt otherwise textual JSON.
        text_vocab_size = self.model.llm_model.lm_head.out_features
        full_vocab_size = self.model.llm_model.full_vocab_size
        self.understanding_suppress_tokens = list(
            range(text_vocab_size, full_vocab_size)
        )
        self.resolved_model_revision = getattr(
            self.model.config, "_commit_hash", None
        )
        if (
            self.resolved_model_revision is None
            and model_candidate.exists()
            and model_candidate.resolve()
            == runner.core.project_path(DEFAULT_MODEL_PATH).resolve()
        ):
            self.resolved_model_revision = CHECKPOINT_REVISION

    def generate(
        self,
        image_path: Path,
        prompt: dict[str, str],
        image_id: str,
    ) -> tuple[str, dict[str, Any]]:
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": prompt["system"]}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": str(image_path.resolve())},
                    {
                        "type": "text",
                        "text": prompt["user"].replace("<IMAGE_ID>", image_id),
                    },
                ],
            },
        ]
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            t2i_generate=False,
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            padding_side="left",
            return_tensors="pt",
            return_token_type_ids=False,
            t2i_generate=False,
        ).to(self.device)
        input_tokens = int(inputs.input_ids.shape[-1])
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.args.max_new_tokens,
            "do_sample": self.args.temperature > 0,
            "num_beams": self.args.num_beams,
            "use_cache": True,
            "t2i_generate": False,
            "suppress_tokens": self.understanding_suppress_tokens,
        }
        if self.args.temperature > 0:
            generation_kwargs.update(
                temperature=self.args.temperature,
                top_p=self.args.top_p,
            )

        autocast = (
            self.torch.autocast(
                device_type="cuda", dtype=self.autocast_dtype
            )
            if self.autocast_dtype is not None
            else nullcontext()
        )
        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with self.torch.inference_mode(), autocast:
            output_ids = self.model.generate(**inputs, **generation_kwargs)
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        generated_ids = [
            output[len(input_ids) :]
            for input_ids, output in zip(inputs.input_ids, output_ids)
        ]
        completion_tokens = int(generated_ids[0].shape[-1])
        output_text = self.processor.batch_decode(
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
        del inputs, output_ids, generated_ids, image_inputs, video_inputs
        return output_text, metrics


runner.DEFAULT_WANDB_PROJECT = "water-distortion-mammothmoda2-monitor"
runner.QWEN_SOURCE = MAMMOTH_SOURCE
runner.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
runner.CHECKPOINT_REVISION = CHECKPOINT_REVISION
runner.MODEL_LABEL = "MammothModa2-Dev"
runner.BACKEND_NAME = "mammothmoda2_local"
runner.SOURCE_COMMIT_KEY = "mammothmoda2_source_commit"
runner.CONVERSATION_MODE = "mammothmoda2_qwen3_vl_chat"
runner.DEFAULT_WANDB_TAGS = "mammothmoda2,dev,dev100,monitoring"
runner.__doc__ = __doc__
runner.QwenBackend = MammothModa2Backend


if __name__ == "__main__":
    runner.main()

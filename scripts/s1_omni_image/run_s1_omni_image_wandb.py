#!/usr/bin/env python3
"""Run local S1-Omni-Image understanding with progressive W&B monitoring."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
QWEN_RUNNER_DIR = REPO_ROOT / "scripts" / "qwen"
S1_SOURCE = REPO_ROOT / "models" / "S1-Omni-Image"

# Reuse the established plan validation, result schema, resume protection,
# structured-response checks, and W&B panels. Only the model adapter differs.
sys.path.insert(0, str(QWEN_RUNNER_DIR))
import run_qwen_wandb as runner  # noqa: E402

DEFAULT_MODEL_PATH = Path(
    "models/S1-Omni-Image/checkpoints/S1-Omni-Image"
)
CHECKPOINT_REVISION = "69e247956ef64c42fa78e159e31ef9b4300990b3"
SOURCE_REVISION = "7cdb79d6481aaf09e21c406eb9f0527769d2ff0a"


class S1OmniImageBackend:
    """Adapter around the official S1-Omni-Image unified model API."""

    def __init__(self, args: Any) -> None:
        if str(S1_SOURCE) not in sys.path:
            sys.path.insert(0, str(S1_SOURCE))

        import torch
        from s1_omni_image import S1OmniImageModel
        from s1_omni_image.prompts import QWEN3_EDIT_TEMPLATE
        from s1_omni_image.utils import resize_for_encoder

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run S1-Omni-Image inside an allocated "
                "multi-GPU job."
            )
        if torch.cuda.device_count() < 2 and args.device_map == "auto":
            raise RuntimeError(
                "The official automatic placement requires at least two visible "
                "GPUs for the 54B BF16 checkpoint."
            )
        if args.load_4bit or args.load_8bit:
            raise ValueError(
                "The official S1-Omni-Image loader does not support "
                "BitsAndBytes quantization."
            )
        if args.num_beams != 1:
            raise ValueError(
                "The official S1-Omni-Image API does not expose beam search; "
                "use --num-beams 1."
            )

        self.torch = torch
        self.args = args
        self.chat_template = (
            QWEN3_EDIT_TEMPLATE + "<think>\n\n</think>\n\n"
        )
        self.resize_for_encoder = resize_for_encoder

        model_candidate = runner.core.project_path(Path(args.model_path))
        if not model_candidate.is_dir():
            raise FileNotFoundError(
                "S1-Omni-Image requires a complete local unified checkpoint: "
                f"{model_candidate}"
            )

        dtype_map = {
            "auto": torch.bfloat16,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        component_map: dict[str, str] | None = None
        if args.device_map not in ("", "auto"):
            try:
                parsed_map = json.loads(args.device_map)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "--device-map must be 'auto' or a JSON object mapping S1 "
                    "components to devices."
                ) from exc
            if not isinstance(parsed_map, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in parsed_map.items()
            ):
                raise ValueError("--device-map JSON must map strings to strings.")
            component_map = parsed_map

        attention = (
            "flash_attention_2" if args.use_flash_attention else "sdpa"
        )
        self.model = S1OmniImageModel.from_pretrained(
            str(model_candidate),
            device="cuda",
            torch_dtype=dtype_map[args.dtype],
            device_map=component_map,
            attn_implementation=attention,
        )
        self.model.qwen3_model.eval()
        self.resolved_model_revision = CHECKPOINT_REVISION

    def generate(
        self,
        image_path: Path,
        prompt: dict[str, str],
        image_id: str,
    ) -> tuple[str, dict[str, Any]]:
        from PIL import Image

        user_text = prompt["user"].replace("<IMAGE_ID>", image_id)
        # Upstream generate() currently extracts only the latest user text and
        # injects its own fixed system role. Prefixing the benchmark system text
        # here prevents the requested expert role/JSON constraint from being lost.
        combined_prompt = f'{prompt["system"].strip()}\n\n{user_text.strip()}'

        with Image.open(image_path) as source:
            image = source.convert("RGB").copy()

        # Match the official edit/chat preprocessing so usage is comparable.
        resized = self.resize_for_encoder(image)
        rendered = self.chat_template.format(combined_prompt)
        tokenized = self.model.qwen3_processor(
            text=[rendered], images=[resized], padding=True, return_tensors="pt"
        )
        prompt_tokens = int(tokenized["input_ids"].shape[-1])
        del tokenized, resized

        for device_index in range(self.torch.cuda.device_count()):
            self.torch.cuda.reset_peak_memory_stats(device_index)
        started = time.perf_counter()
        with self.torch.inference_mode():
            output_ids, generation_prompt_tokens = (
                self.model._generate_output_ids(
                    user_prompt=combined_prompt,
                    template=self.chat_template,
                    max_new_tokens=self.args.max_new_tokens,
                    temperature=self.args.temperature,
                    top_p=self.args.top_p,
                    do_sample=self.args.temperature > 0,
                    edit_images=[image],
                )
            )
            output_text = self.model.qwen3_tokenizer.decode(
                output_ids[0][generation_prompt_tokens:],
                skip_special_tokens=True,
            ).strip()
        for device_index in range(self.torch.cuda.device_count()):
            self.torch.cuda.synchronize(device_index)
        latency = time.perf_counter() - started

        completion_tokens = int(
            output_ids.shape[-1] - generation_prompt_tokens
        )
        per_gpu_peak_gib = [
            round(
                self.torch.cuda.max_memory_allocated(device_index) / (1024**3),
                3,
            )
            for device_index in range(self.torch.cuda.device_count())
        ]
        metrics = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "response_latency_seconds": round(latency, 3),
            "observed_completion_tokens_per_second": (
                round(completion_tokens / latency, 3) if latency > 0 else None
            ),
            # The shared efficiency plot expects one scalar. For this model it
            # is the sum across allocated devices; the per-GPU values are kept too.
            "peak_gpu_memory_gib": round(sum(per_gpu_peak_gib), 3),
            "peak_gpu_memory_per_device_gib": per_gpu_peak_gib,
            "gpu_count": self.torch.cuda.device_count(),
            "routing_mode": "chat",
            "thinking_mode": "disabled_by_empty_prefill",
            "sampling_mode": (
                "sampling" if self.args.temperature > 0 else "greedy"
            ),
        }
        del image, output_ids
        return output_text, metrics


runner.DEFAULT_WANDB_PROJECT = "water-distortion-s1-omni-image-monitor"
runner.QWEN_SOURCE = S1_SOURCE
runner.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
runner.CHECKPOINT_REVISION = CHECKPOINT_REVISION
runner.MODEL_LABEL = "S1-Omni-Image"
runner.BACKEND_NAME = "s1_omni_image_local"
runner.SOURCE_COMMIT_KEY = "s1_omni_image_source_commit"
runner.CONVERSATION_MODE = (
    "s1_omni_image_forced_chat_empty_thinking_prefill"
)
runner.DEFAULT_WANDB_TAGS = "s1-omni-image,54b,dev100,monitoring"
runner.__doc__ = __doc__
runner.QwenBackend = S1OmniImageBackend


if __name__ == "__main__":
    runner.main()

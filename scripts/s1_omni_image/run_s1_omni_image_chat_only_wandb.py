#!/usr/bin/env python3
"""Run S1 assessment while loading only its Qwen3-VL branch."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
S1_SOURCE = REPO_ROOT / "models" / "S1-Omni-Image"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(S1_SOURCE))

import run_s1_omni_image_wandb as base  # noqa: E402


class ChatOnlyModel:
    """Small compatibility wrapper for the established assessment adapter."""

    def __init__(self, model: Any, tokenizer: Any, processor: Any, resize: Any):
        self.qwen3_model = model
        self.qwen3_tokenizer = tokenizer
        self.qwen3_processor = processor
        self.resize = resize

    def _generate_output_ids(
        self,
        *,
        user_prompt: str,
        template: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool,
        edit_images: list[Any] | None,
        streamer: Any | None = None,
    ) -> tuple[Any, int]:
        inputs = self.qwen3_processor(
            text=[template.format(user_prompt)],
            images=[self.resize(image) for image in (edit_images or [])],
            padding=True,
            return_tensors="pt",
        ).to(self.qwen3_model.device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        kwargs: dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs.get("image_grid_thw"),
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p)
        if streamer is not None:
            kwargs["streamer"] = streamer
        return self.qwen3_model.generate(**kwargs), prompt_tokens


class S1ChatOnlyBackend(base.S1OmniImageBackend):
    """Omit alignment, DiT, and VAE, which forced-chat assessment never uses."""

    def __init__(self, args: Any) -> None:
        import torch
        from safetensors import safe_open
        from transformers import (
            AutoTokenizer,
            GenerationConfig,
            Qwen3VLForConditionalGeneration,
            Qwen3VLProcessor,
        )
        from s1_omni_image.loading import (
            fix_qwen3_rotary_inv_freq,
            load_state_dict_from_shards,
            materialize_meta_module,
        )
        from s1_omni_image.modeling import _hf_config_from_dict
        from s1_omni_image.prompts import QWEN3_EDIT_TEMPLATE
        from s1_omni_image.utils import resize_for_encoder

        if not torch.cuda.is_available():
            raise RuntimeError("S1 chat-only assessment requires one CUDA GPU.")
        if args.load_4bit or args.load_8bit:
            raise ValueError("The unified S1 loader does not support quantization.")
        if args.num_beams != 1:
            raise ValueError("S1 assessment supports --num-beams 1 only.")

        self.torch = torch
        self.args = args
        self.chat_template = QWEN3_EDIT_TEMPLATE + "<think>\n\n</think>\n\n"
        self.resize_for_encoder = resize_for_encoder
        model_path = base.runner.core.project_path(Path(args.model_path))
        config = json.loads((model_path / "config.json").read_text())
        index = json.loads(
            (model_path / "model.safetensors.index.json").read_text()
        )
        prefix = config["prefixes"]["qwen3_vl"]
        weight_map = index["weight_map"]
        keys = [key for key in weight_map if key.startswith(prefix)]
        dtype = {
            "auto": torch.bfloat16,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.dtype]

        print("=" * 70)
        print(f"[S1 chat-only] loading {model_path}")
        print(f"  qwen3_vl -> cuda:0 ({len(keys)} tensors)")
        print("  alignment/DiT/VAE -> omitted (unused in chat mode)")
        started = time.perf_counter()
        qwen_config = _hf_config_from_dict(config["qwen3_vl_config"])
        with torch.device("meta"):
            qwen_model = Qwen3VLForConditionalGeneration(qwen_config)
        handles: dict[str, Any] = {}

        def get_tensor(filename: str, key: str) -> Any:
            if filename not in handles:
                handles[filename] = safe_open(
                    model_path / filename, framework="pt", device="cpu"
                )
            return handles[filename].get_tensor(key)

        missing, unexpected = load_state_dict_from_shards(
            qwen_model,
            prefix,
            keys,
            weight_map,
            get_tensor,
            strict=False,
        )
        materialize_meta_module(qwen_model, "cuda:0", dtype)
        fix_qwen3_rotary_inv_freq(qwen_model, "cuda:0")
        if getattr(qwen_config, "tie_word_embeddings", False):
            qwen_model.tie_weights()
        qwen_model.generation_config = GenerationConfig.from_pretrained(
            model_path, local_files_only=True
        )
        qwen_model.eval()
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            fix_mistral_regex=True,
        )
        processor = Qwen3VLProcessor.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
            fix_mistral_regex=True,
        )
        processor.image_processor.min_pixels = 256 * 28 * 28
        processor.image_processor.max_pixels = 1280 * 28 * 28
        handles.clear()
        torch.cuda.empty_cache()
        if missing or unexpected:
            print(
                f"  warning: missing={len(missing)}, "
                f"unexpected={len(unexpected)}"
            )
        print(f"[S1 chat-only] ready ({time.perf_counter() - started:.1f}s)")
        print("=" * 70)
        self.model = ChatOnlyModel(
            qwen_model, tokenizer, processor, resize_for_encoder
        )
        self.resolved_model_revision = base.CHECKPOINT_REVISION


base.runner.BACKEND_NAME = "s1_omni_image_chat_only_local"
base.runner.CONVERSATION_MODE = "s1_chat_only_empty_thinking_prefill"
base.runner.DEFAULT_WANDB_TAGS = "s1-omni-image,54b,final900,chat-only"
base.runner.QwenBackend = S1ChatOnlyBackend
base.runner.__doc__ = __doc__

if __name__ == "__main__":
    base.runner.main()

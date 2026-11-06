#!/usr/bin/env python3
"""Run local BAGEL-7B-MoT with progressive W&B monitoring."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
QWEN_RUNNER_DIR = REPO_ROOT / "scripts" / "qwen"
BAGEL_SOURCE = REPO_ROOT / "models" / "BAGEL"

# Reuse the established result schema, resume checks, parsing, and W&B panels.
# Only the model-loading and generation backend below are BAGEL-specific.
sys.path.insert(0, str(QWEN_RUNNER_DIR))
import run_qwen_wandb as runner  # noqa: E402

DEFAULT_MODEL_PATH = Path("models/BAGEL/checkpoints/BAGEL-7B-MoT")
CHECKPOINT_REVISION = "5019f57d168e5816e8f3f701b17cc816bb7cf24b"


class BagelBackend:
    """BAGEL's official visual-understanding path with benchmark metrics."""

    def __init__(self, args: Any) -> None:
        if args.num_beams != 1:
            raise ValueError(
                "BAGEL's official text decoder does not implement beam search; "
                "use --num-beams 1."
            )
        if args.dtype not in {"auto", "bfloat16"}:
            raise ValueError(
                "BAGEL's official CUDA inference path is BF16-only; use "
                "--dtype bfloat16."
            )
        if not args.use_flash_attention:
            raise ValueError(
                "BAGEL imports FlashAttention directly; install flash-attn and "
                "enable --use-flash-attention."
            )

        sys.path.insert(0, str(BAGEL_SOURCE))

        import torch
        from accelerate import (
            infer_auto_device_map,
            init_empty_weights,
            load_checkpoint_and_dispatch,
        )
        from accelerate.utils import (
            BnbQuantizationConfig,
            load_and_quantize_model,
        )
        from data.data_utils import add_special_tokens, pil_img2rgb
        from data.transforms import ImageTransform
        from modeling.bagel import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.bagel.qwen2_navit import NaiveCache
        from modeling.qwen2 import Qwen2Tokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run BAGEL inside an allocated GPU job."
            )

        self.torch = torch
        self.args = args
        self.NaiveCache = NaiveCache
        model_path = runner.core.project_path(Path(args.model_path))
        if not model_path.is_dir():
            raise FileNotFoundError(
                "BAGEL requires a local checkpoint directory; not found: "
                f"{model_path}"
            )
        required = [
            model_path / "ema.safetensors",
            model_path / "llm_config.json",
            model_path / "vit_config.json",
            model_path / "tokenizer_config.json",
        ]
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Incomplete BAGEL checkpoint at {model_path}; missing: "
                + ", ".join(missing)
            )

        llm_config = Qwen2Config.from_json_file(
            str(model_path / "llm_config.json")
        )
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"

        vit_config = SiglipVisionConfig.from_json_file(
            str(model_path / "vit_config.json")
        )
        vit_config.rope = False
        vit_config.num_hidden_layers -= 1

        # The benchmark only needs visual understanding. This matches BAGEL's
        # official VLM evaluator and avoids loading the unused VAE.
        config = BagelConfig(
            visual_gen=False,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
        )
        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(
                vit_config, meta=True
            )

        no_split = ["Bagel", "Qwen2MoTDecoderLayer"]
        if args.device_map == "auto":
            max_memory = {
                index: (
                    f"{max(1, int(torch.cuda.get_device_properties(index).total_memory / 1024**3) - 2)}GiB"
                )
                for index in range(torch.cuda.device_count())
            }
            device_map: dict[str, Any] = infer_auto_device_map(
                model,
                max_memory=max_memory,
                no_split_module_classes=no_split,
                dtype=torch.bfloat16,
            )
        else:
            max_memory = None
            target: Any = (
                int(args.device_map)
                if str(args.device_map).isdigit()
                else args.device_map
            )
            device_map = {"": target}

        offload_dir = model_path.parent / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = model_path / "ema.safetensors"
        if args.load_4bit or args.load_8bit:
            quantization = BnbQuantizationConfig(
                load_in_4bit=args.load_4bit,
                load_in_8bit=args.load_8bit,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=False,
                bnb_4bit_quant_type="nf4",
                torch_dtype=(torch.float32 if args.load_8bit else None),
            )
            model = load_and_quantize_model(
                model,
                weights_location=str(checkpoint),
                bnb_quantization_config=quantization,
                device_map=device_map,
                no_split_module_classes=no_split,
                max_memory=max_memory,
                offload_folder=str(offload_dir),
            )
        else:
            model = load_checkpoint_and_dispatch(
                model,
                checkpoint=str(checkpoint),
                device_map=device_map,
                no_split_module_classes=no_split,
                max_memory=max_memory,
                offload_buffers=True,
                offload_folder=str(offload_dir),
                dtype=torch.bfloat16,
                force_hooks=True,
                strict=False,
            )
        self.model = model.eval()

        self.tokenizer = Qwen2Tokenizer.from_pretrained(
            str(model_path), local_files_only=args.local_files_only
        )
        self.tokenizer, self.new_token_ids, _ = add_special_tokens(
            self.tokenizer
        )
        self.image_transform = ImageTransform(
            max_image_size=980,
            min_image_size=378,
            image_stride=14,
            max_pixels=2_007_040,
        )
        self.pil_img2rgb = pil_img2rgb
        self.device = next(self.model.parameters()).device
        self.resolved_model_revision = (
            CHECKPOINT_REVISION
            if model_path.resolve()
            == runner.core.project_path(DEFAULT_MODEL_PATH).resolve()
            else None
        )

    @staticmethod
    def _move_tensors(values: dict[str, Any], device: Any) -> None:
        for key, value in values.items():
            if hasattr(value, "to"):
                values[key] = value.to(device)

    def _generate_text(
        self,
        past_key_values: Any,
        generation_input: dict[str, Any],
    ) -> Any:
        """Adapt BAGEL's decoder to add nucleus sampling (top-p)."""
        torch = self.torch
        key_values_lens = generation_input["key_values_lens"]
        packed_key_value_indexes = generation_input[
            "packed_key_value_indexes"
        ]
        packed_query_position_ids = generation_input[
            "packed_query_position_ids"
        ]
        current_tokens = generation_input["packed_start_tokens"]
        generated = []

        for _ in range(self.args.max_new_tokens):
            generated.append(current_tokens)
            embeddings = self.model.language_model.model.embed_tokens(
                current_tokens
            )
            query_lens = torch.ones_like(current_tokens)
            query_indexes = torch.cumsum(key_values_lens, dim=0) + torch.arange(
                len(key_values_lens),
                device=key_values_lens.device,
                dtype=key_values_lens.dtype,
            )
            unpacked = list(
                packed_key_value_indexes.split(key_values_lens.tolist(), dim=0)
            )
            for index in range(len(unpacked)):
                unpacked[index] += index
            packed_key_value_indexes = torch.cat(unpacked, dim=0)

            output = self.model.language_model.forward_inference(
                packed_query_sequence=embeddings,
                query_lens=query_lens,
                packed_query_position_ids=packed_query_position_ids,
                packed_query_indexes=query_indexes,
                past_key_values=past_key_values,
                key_values_lens=key_values_lens,
                packed_key_value_indexes=packed_key_value_indexes,
                update_past_key_values=True,
                is_causal=True,
                mode="und",
            )
            past_key_values = output.past_key_values
            logits = self.model.language_model.lm_head(
                output.packed_query_sequence
            )

            if self.args.temperature > 0:
                logits = logits / self.args.temperature
                if self.args.top_p < 1:
                    sorted_logits, sorted_indices = torch.sort(
                        logits, descending=True, dim=-1
                    )
                    cumulative = torch.softmax(
                        sorted_logits, dim=-1
                    ).cumsum(dim=-1)
                    remove = cumulative > self.args.top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(
                        remove, float("-inf")
                    )
                    logits = torch.full_like(logits, float("-inf")).scatter(
                        -1, sorted_indices, sorted_logits
                    )
                current_tokens = torch.multinomial(
                    torch.softmax(logits, dim=-1), num_samples=1
                ).squeeze(1)
            else:
                current_tokens = torch.argmax(logits, dim=-1)

            unpacked = list(
                packed_key_value_indexes.split(key_values_lens.tolist(), dim=0)
            )
            for index in range(len(unpacked)):
                unpacked[index] = torch.cat(
                    [unpacked[index], unpacked[index][-1:] + 1], dim=0
                )
            packed_key_value_indexes = torch.cat(unpacked, dim=0)
            key_values_lens = key_values_lens + 1
            packed_query_position_ids = packed_query_position_ids + 1
            if int(current_tokens[0]) == self.new_token_ids["eos_token_id"]:
                break

        output_device = generated[0].device
        return torch.stack(
            [tokens.to(output_device) for tokens in generated], dim=0
        )

    def generate(
        self,
        image_path: Path,
        prompt: dict[str, str],
        image_id: str,
    ) -> tuple[str, dict[str, Any]]:
        from PIL import Image

        user_text = prompt["user"].replace("<IMAGE_ID>", image_id)
        combined_prompt = f"{prompt['system'].strip()}\n\n{user_text.strip()}"
        with Image.open(image_path) as source_image:
            image = self.pil_img2rgb(source_image)

        device = self.device
        new_token_ids = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in self.new_token_ids.items()
        }
        cache = self.NaiveCache(self.model.config.llm_config.num_hidden_layers)
        context_lengths = [0]
        rope_positions = [0]

        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with self.torch.inference_mode(), self.torch.amp.autocast(
            "cuda", enabled=True, dtype=self.torch.bfloat16
        ):
            model_input, context_lengths, rope_positions = (
                self.model.prepare_vit_images(
                    curr_kvlens=context_lengths,
                    curr_rope=rope_positions,
                    images=[image],
                    transforms=self.image_transform,
                    new_token_ids=new_token_ids,
                )
            )
            self._move_tensors(model_input, device)
            cache = self.model.forward_cache_update_vit(cache, **model_input)

            model_input, context_lengths, rope_positions = (
                self.model.prepare_prompts(
                    curr_kvlens=context_lengths,
                    curr_rope=rope_positions,
                    prompts=[combined_prompt],
                    tokenizer=self.tokenizer,
                    new_token_ids=new_token_ids,
                )
            )
            self._move_tensors(model_input, device)
            cache = self.model.forward_cache_update_text(cache, **model_input)
            prompt_tokens = int(context_lengths[0])

            generation_input = self.model.prepare_start_tokens(
                context_lengths, rope_positions, new_token_ids
            )
            self._move_tensors(generation_input, device)
            output_ids = self._generate_text(cache, generation_input)

        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        decoded = self.tokenizer.decode(output_ids[:, 0])
        output_text = decoded.split("<|im_end|>", 1)[0]
        output_text = output_text.rsplit("<|im_start|>", 1)[-1].strip()
        completion_tokens = max(0, int(output_ids.shape[0]) - 1)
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
        }
        del cache, generation_input, image, model_input, output_ids
        return output_text, metrics


_original_build_parser = runner.build_parser


def build_parser() -> Any:
    parser = _original_build_parser()
    # FlashAttention is mandatory in BAGEL's custom NaViT attention modules.
    parser.set_defaults(use_flash_attention=True)
    return parser


runner.DEFAULT_WANDB_PROJECT = "water-distortion-bagel-monitor"
runner.QWEN_SOURCE = BAGEL_SOURCE
runner.DEFAULT_MODEL_PATH = DEFAULT_MODEL_PATH
runner.CHECKPOINT_REVISION = CHECKPOINT_REVISION
runner.MODEL_LABEL = "BAGEL-7B-MoT"
runner.BACKEND_NAME = "bagel_7b_mot_local"
runner.SOURCE_COMMIT_KEY = "bagel_source_commit"
runner.CONVERSATION_MODE = "bagel_vlm_image_then_text"
runner.DEFAULT_WANDB_TAGS = "bagel,7b-mot,dev100,monitoring"
runner.__doc__ = __doc__
runner.QwenBackend = BagelBackend
runner.build_parser = build_parser


if __name__ == "__main__":
    runner.main()

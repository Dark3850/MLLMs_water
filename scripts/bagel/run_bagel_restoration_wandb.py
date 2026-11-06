#!/usr/bin/env python3
"""Restore the shared 100-image benchmark with local BAGEL and W&B logging."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
BAGEL_SOURCE = REPO_ROOT / "models" / "BAGEL"
INTERN_SCRIPTS = REPO_ROOT / "scripts" / "intern"
sys.path.insert(0, str(INTERN_SCRIPTS))

import run_intern_restoration_wandb as core  # noqa: E402


DEFAULT_MODEL_PATH = Path("models/BAGEL/checkpoints/BAGEL-7B-MoT")
CHECKPOINT_REVISION = "5019f57d168e5816e8f3f701b17cc816bb7cf24b"
DEFAULT_MANIFEST = Path("experiments/bagel_restoration_benchmark100.json")
DEFAULT_RUN_NAME = "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v1"


class BagelRestorationBackend:
    """BAGEL's official interleaved image-editing path."""

    backend_name = "bagel_7b_mot_local_editing"
    source_path = BAGEL_SOURCE
    source_commit_key = "bagel_source_commit"

    def __init__(self, args: argparse.Namespace) -> None:
        import numpy as np
        import torch
        from accelerate import (
            infer_auto_device_map,
            init_empty_weights,
            load_checkpoint_and_dispatch,
        )

        source_path = str(BAGEL_SOURCE.resolve())
        if source_path not in sys.path:
            sys.path.insert(0, source_path)

        from data.data_utils import add_special_tokens
        from data.transforms import ImageTransform
        from inferencer import InterleaveInferencer
        from modeling.autoencoder import load_ae
        from modeling.bagel import (
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.qwen2 import Qwen2Tokenizer

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Run BAGEL restoration in a GPU job."
            )
        if args.dtype != "bfloat16":
            raise ValueError("BAGEL's official CUDA path requires bfloat16.")
        if args.device != "cuda":
            raise ValueError("BAGEL restoration requires --device cuda.")

        model_path = core.project_path(Path(args.model_path))
        required = [
            "ema.safetensors",
            "ae.safetensors",
            "llm_config.json",
            "vit_config.json",
            "tokenizer_config.json",
        ]
        missing = [name for name in required if not (model_path / name).is_file()]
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
        vae_model, vae_config = load_ae(
            local_path=str(model_path / "ae.safetensors")
        )

        config = BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
            latent_patch_size=2,
            max_latent_size=64,
        )
        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(
                vit_config, meta=True
            )

        reserve_gib = 8
        max_memory = {
            index: (
                f"{max(1, int(torch.cuda.get_device_properties(index).total_memory / 1024**3) - reserve_gib)}GiB"
            )
            for index in range(torch.cuda.device_count())
        }
        no_split = ["Bagel", "Qwen2MoTDecoderLayer"]
        device_map: dict[str, Any] = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split,
            dtype=torch.bfloat16,
        )
        same_device_modules = [
            "language_model.model.embed_tokens",
            "time_embedder",
            "latent_pos_embed",
            "vae2llm",
            "llm2vae",
            "connector",
            "vit_pos_embed",
        ]
        first_device = device_map.get(same_device_modules[0], "cuda:0")
        for name in same_device_modules:
            device_map[name] = first_device

        offload_dir = model_path.parent / "offload"
        offload_dir.mkdir(parents=True, exist_ok=True)
        self.model = load_checkpoint_and_dispatch(
            model,
            checkpoint=str(model_path / "ema.safetensors"),
            device_map=device_map,
            no_split_module_classes=no_split,
            max_memory=max_memory,
            offload_buffers=True,
            offload_folder=str(offload_dir),
            dtype=torch.bfloat16,
            force_hooks=True,
            strict=False,
        ).eval()
        self.device = next(self.model.parameters()).device
        self.vae_model = vae_model.to(self.device).eval()

        tokenizer = Qwen2Tokenizer.from_pretrained(
            str(model_path), local_files_only=args.local_files_only
        )
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)
        new_token_ids = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in new_token_ids.items()
        }
        max_side = args.max_output_side or 1024
        if max_side > 1024:
            raise ValueError("BAGEL supports --max-output-side up to 1024.")
        vae_transform = ImageTransform(max_side, min(512, max_side), 16)
        vit_transform = ImageTransform(980, 378, 14)
        self.inferencer = InterleaveInferencer(
            model=self.model,
            vae_model=self.vae_model,
            tokenizer=tokenizer,
            vae_transform=vae_transform,
            vit_transform=vit_transform,
            new_token_ids=new_token_ids,
        )
        self.torch = torch
        self.np = np
        self.args = args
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
        full_prompt = f'{prompt["system"].strip()}\n\n{rendered_prompt}'
        think = generation_mode == "text_image"
        text_cfg = (
            self.args.cot_all_cfg_scale
            if think
            else self.args.image_all_cfg_scale
        )
        image_cfg = (
            self.args.cot_part_cfg_scale
            if think
            else self.args.image_part_cfg_scale
        )

        random.seed(seed)
        self.np.random.seed(seed)
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        self.torch.backends.cudnn.deterministic = True
        self.torch.backends.cudnn.benchmark = False
        self.torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = self.inferencer(
            image=image,
            text=full_prompt,
            think=think,
            max_think_token_n=self.args.cot_max_new_tokens,
            do_sample=self.args.cot_temperature > 0,
            text_temperature=(
                self.args.cot_temperature
                if self.args.cot_temperature > 0
                else 0.3
            ),
            cfg_text_scale=text_cfg,
            cfg_img_scale=image_cfg,
            cfg_interval=[0.0, 1.0],
            timestep_shift=3.0,
            num_timesteps=self.args.num_inference_steps,
            cfg_renorm_min=0.0,
            cfg_renorm_type="text_channel",
        )
        self.torch.cuda.synchronize()
        latency = time.perf_counter() - started
        restored_value = result.get("image")
        if restored_value is None:
            raise RuntimeError("BAGEL returned no restored image.")
        restored = restored_value.convert("RGB")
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
            "all_cfg_scale": text_cfg,
            "part_cfg_scale": image_cfg,
            "cfg_interval": [0.0, 1.0],
            "timestep_shift": 3.0,
            "cfg_renorm_min": 0.0,
            "cfg_renorm_type": "text_channel",
            "response_latency_seconds": round(latency, 3),
            "peak_gpu_memory_gib": round(
                self.torch.cuda.max_memory_allocated() / (1024**3), 3
            ),
            "reasoning_text": (
                str(result.get("text") or "").strip() or None
            ),
            "output_sha256": core.sha256_file(output_path),
        }
        del result, restored, restored_value, image
        return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = core.build_parser()
    for action in parser._actions:
        if action.dest == "backend":
            action.choices = ["bagel"]
            action.default = "bagel"
    parser.set_defaults(
        selection_manifest=DEFAULT_MANIFEST,
        model_path=DEFAULT_MODEL_PATH.as_posix(),
        model_revision=CHECKPOINT_REVISION,
        run_name=DEFAULT_RUN_NAME,
        dtype="bfloat16",
        device="cuda",
        num_inference_steps=50,
        max_output_side=1024,
        image_all_cfg_scale=4.0,
        image_part_cfg_scale=2.0,
        cot_all_cfg_scale=4.0,
        cot_part_cfg_scale=2.0,
        cot_num_beams=1,
        cot_temperature=0.0,
        cot_top_p=1.0,
        wandb_project="water-distortion-bagel-restoration",
        wandb_mode="offline",
        wandb_tags=(
            "bagel,7b-mot,restoration,benchmark100,"
            "balanced-sources,prompt-comparison"
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.backend != "bagel":
        raise ValueError("This runner supports only --backend bagel.")
    if args.dtype != "bfloat16":
        raise ValueError("BAGEL restoration requires --dtype bfloat16.")
    if args.cot_num_beams != 1:
        raise ValueError("BAGEL reasoning supports only --cot-num-beams 1.")
    if args.cot_temperature < 0:
        raise ValueError("--cot-temperature must be nonnegative.")
    if args.cot_top_p != 1:
        raise ValueError(
            "BAGEL's official editing inferencer has no top-p filter; use 1."
        )

    manifest_path = core.project_path(args.selection_manifest)
    prompt_path = core.project_path(args.prompt_file)
    images = core.validate_manifest(core.load_json(manifest_path))
    prompts = core.load_prompts(prompt_path)
    selected_ids = core.select_prompt_ids(prompts, args.prompts)
    output_dir = core.project_path(
        args.output_dir or Path("results/restoration") / args.run_name
    )
    results_path = core.project_path(
        args.results_file or Path("results/json") / f"{args.run_name}.jsonl"
    )
    metadata_path = core.project_path(
        args.metadata_file
        or Path("results/metadata") / f"{args.run_name}.json"
    )
    total = len(images) * len(selected_ids)

    print(f"Run: {args.run_name}")
    print(f"Images: {len(images)}")
    print(f"Prompts: {', '.join(selected_ids)}")
    print(f"Expected restored images: {total}")
    print(f"Manifest: {core.portable_path(manifest_path)}")
    print(f"Output directory: {core.portable_path(output_dir)}")
    if args.dry_run:
        print("Dry run complete: model, CUDA, W&B, and outputs were not used.")
        return

    if results_path.exists() and not args.resume:
        raise FileExistsError(
            f"{results_path} exists. Use --resume or a new --run-name."
        )
    completed_keys = (
        core.load_completed_keys(results_path) if args.resume else set()
    )
    prior_records: list[dict[str, Any]] = []
    if args.resume and results_path.exists():
        with results_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if (record.get("image_id"), record.get("prompt_id")) in completed_keys:
                    prior_records.append(record)
    remaining = total - sum(
        (item["image_id"], prompt_id) in completed_keys
        for item in images
        for prompt_id in selected_ids
    )
    print(f"Remaining outputs: {remaining}/{total}")

    run_config = {
        "task": "priority_guided_shallow_water_image_restoration",
        "backend": args.backend,
        "model": args.model_path,
        "manifest": core.portable_path(manifest_path),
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
    monitor = core.WandbRestorationMonitor(args, run_config)
    for index, record in enumerate(prior_records, start=1):
        monitor.log_record(record, index, total)

    exit_code = 1
    try:
        backend = BagelRestorationBackend(args)
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        if not (args.resume and metadata_path.exists()):
            core.write_metadata(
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
                image_path = core.project_path(Path(str(item["image_path"])))
                image_seed = args.seed + int(item["selection_rank"]) - 1
                for prompt_id in selected_ids:
                    if (image_id, prompt_id) in completed_keys:
                        continue
                    completed += 1
                    prompt = prompts[prompt_id]
                    rendered = core.render_prompt(prompt, item).replace(
                        "InternVL-U", "BAGEL-7B-MoT"
                    )
                    restored_path = (
                        output_dir / image_id / f"{image_id}_{prompt_id}.png"
                    )
                    print(
                        f"[{completed}/{total}] {image_id} | {prompt_id} | "
                        f'{prompt["generation_mode"]}',
                        flush=True,
                    )
                    started_at = core.utc_now()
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
                        "model_revision": backend.resolved_model_revision,
                        "selection_rank": item["selection_rank"],
                        "image_id": image_id,
                        "image_path": core.portable_path(image_path),
                        "ground_truth_path": item.get("ground_truth_path"),
                        "ground_truth_sha256": item.get("ground_truth_sha256"),
                        "input_sha256": core.sha256_file(image_path),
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
                        "response_received_at_utc": core.utc_now(),
                        "total_elapsed_seconds": round(
                            time.perf_counter() - call_started, 3
                        ),
                        **metrics,
                        "output_path": (
                            core.portable_path(restored_path)
                            if not error
                            else None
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

        print(f"Restored images saved to: {core.portable_path(output_dir)}")
        print(f"Records saved to: {core.portable_path(results_path)}")
        print(f"Metadata saved to: {core.portable_path(metadata_path)}")
        exit_code = 0
    finally:
        monitor.finish(exit_code)


if __name__ == "__main__":
    main()

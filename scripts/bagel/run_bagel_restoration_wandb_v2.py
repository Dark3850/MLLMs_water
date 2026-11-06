#!/usr/bin/env python3
"""Device-safe entry point for BAGEL restoration.

BAGEL's stock InterleaveInferencer leaves tensors returned by ``prepare_*`` on
CPU.  That works for a model placed wholly on CUDA, but it is unsafe with an
Accelerate-dispatched BF16 checkpoint.  The official evaluation scripts move
each prepared tensor dictionary to the inference device before forwarding it;
this wrapper applies the same rule while retaining the shared benchmark runner.
"""

from __future__ import annotations

import os
import traceback
from typing import Any

import run_bagel_restoration_wandb as base


_BaseBackend = base.BagelRestorationBackend


class DeviceSafeBagelRestorationBackend(_BaseBackend):
    """BAGEL backend with official device movement for prepared inputs."""

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        self._patch_prepared_inputs()
        vae_parameter = next(self.vae_model.parameters())
        print(
            "BAGEL device fix active: "
            f"target={self.device}, vae={vae_parameter.device}/{vae_parameter.dtype}",
            flush=True,
        )

    def _move_prepared(self, value: Any) -> Any:
        if isinstance(value, self.torch.Tensor):
            return value.to(self.device, non_blocking=True)
        if isinstance(value, dict):
            return {key: self._move_prepared(item) for key, item in value.items()}
        if isinstance(value, tuple):
            return tuple(self._move_prepared(item) for item in value)
        if isinstance(value, list):
            return [self._move_prepared(item) for item in value]
        return value

    def _patch_prepared_inputs(self) -> None:
        preparation_methods = (
            "prepare_prompts",
            "prepare_vae_images",
            "prepare_vit_images",
            "prepare_start_tokens",
            "prepare_vae_latent",
            "prepare_vae_latent_cfg",
        )
        for method_name in preparation_methods:
            original = getattr(self.model, method_name)

            def device_safe(*args: Any, _original=original, **kwargs: Any) -> Any:
                return self._move_prepared(_original(*args, **kwargs))

            setattr(self.model, method_name, device_safe)

    def restore(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return super().restore(*args, **kwargs)
        except Exception:
            traceback.print_exc()
            raise


_validate_manifest = base.core.validate_manifest


def _validate_manifest_with_optional_limit(document: Any) -> list[dict[str, Any]]:
    rows = _validate_manifest(document)
    raw_limit = os.environ.get("BAGEL_RESTORATION_LIMIT", "").strip()
    if not raw_limit:
        return rows
    limit = int(raw_limit)
    if limit < 1:
        raise ValueError("BAGEL_RESTORATION_LIMIT must be positive.")
    print(f"Smoke-test manifest limit active: {limit}/{len(rows)} images", flush=True)
    return rows[:limit]


base.BagelRestorationBackend = DeviceSafeBagelRestorationBackend
base.core.validate_manifest = _validate_manifest_with_optional_limit
base.DEFAULT_RUN_NAME = "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2"


if __name__ == "__main__":
    base.main()

# PromptFix frozen restoration workflow

This folder documents the PromptFix diffusion restoration baseline used on the
fixed 100-image cohort. The parent folder is the pinned official implementation.
The workflow performs restoration only; it does not assess distortions, train,
fine-tune, inspect GT, or select outputs using quality metrics.

## Frozen protocol

- Official source commit: `5c8a34db6a38b865a28ec194b1c1765b910cf102`
- Official released checkpoint: `checkpoints/promptfix.ckpt`
- Sampler: Euler ancestral, 20 steps
- Guidance: text 6.5, image 1.25
- High-frequency gradient guidance: disabled, matching the official default
- Cohort: `experiments/restoration_benchmark100_inference_only.json`
- Prompts: four compact variants retaining the established R0--R3 intents
- Repeats: 1--3 use identical frozen seeds and hyperparameters
- Image policy: official short-side resize to 640 with dimensions floored to multiples of 64; restore; then declared Lanczos return to native dimensions for the shared evaluator
- Artifact lock: `workflow/CHECKSUMS.sha256`
- Output: one lossless PNG per image/prompt plus JSONL and SHA-256 provenance

PromptFix uses a 77-token CLIP encoder and two text contexts. The workflow
therefore validates that neither the instruction nor the auxiliary flaw summary
is truncated. Both contexts are deterministic renderings of the same precomputed
diagnosis; no new VLM assessment is run.

The pinned `third_party/taming-transformers` source supplies the legacy VQ module that upstream distributes only via an editable checkout.

The cached CLIP-ViT-L/14-336 snapshot is used only to initialize the identical
CLIP text architecture before the complete PromptFix checkpoint is loaded. This
avoids storing a duplicate CLIP download. A strict state-dict check ensures the
released PromptFix weights replace every model parameter.

## Commands

```bash
python scripts/restoration_baselines/run_text_restoration.py \
  --backend promptfix --repeat-index 1 --dry-run

python scripts/restoration_baselines/run_text_restoration.py \
  --backend promptfix --repeat-index 1
```

## Reviewer-facing scope

This is an externally pretrained, frozen, zero-shot restoration baseline—not an
unsupervised-training claim. It does not use Sea-Undistort-trained ResShift
weights or any checkpoint adapted to the evaluation cohort.

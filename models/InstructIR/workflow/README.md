# InstructIR frozen restoration workflow

This folder documents the InstructIR non-LLM restoration baseline used on the
fixed 100-image cohort. The official source is pinned by the parent repository
commit. No training, fine-tuning, distortion assessment, or ground-truth access
occurs in the restoration job.

## Frozen protocol

- Official source commit: `3c0299ff6dc32cdd218ec02abbb92febab6fcfb2`
- Official image weights: `models/im_instructir-7d.pt`
- Official language head: `models/lm_instructir-7d.pt`
- Text encoder: local `TaylorAI/bge-micro-v2` snapshot
- Cohort: `experiments/restoration_benchmark100_inference_only.json`
- Prompts: four compact, model-compatible variants retaining R0--R3 IDs
- Repeats: 1--3 use the same base seed 42 and per-image rule
  `42 + selection_rank - 1`, matching the prior restoration repeats
- Image policy: native dimensions, official internal padding, then exact crop
- Artifact lock: `workflow/CHECKSUMS.sha256`
- Output: one PNG per image and prompt, JSONL provenance, SHA-256 per file

InstructIR is deterministic in evaluation mode, so the repeats are expected to
be pixel-identical. Running all three nevertheless preserves the paper protocol
and empirically verifies that expectation.

## Commands

Dry validation (does not load the model or GT):

```bash
python scripts/restoration_baselines/run_text_restoration.py \
  --backend instructir --repeat-index 1 --dry-run
```

Full restoration, after providing images and checkpoints:

```bash
python scripts/restoration_baselines/run_text_restoration.py \
  --backend instructir --repeat-index 1
```

Evaluate only after restoration completes. Metrics use
`data/restoration_benchmark100/gt` only after all restored files exist.

## Reviewer-facing scope

This is an externally pretrained, frozen, zero-shot restoration baseline—not a
claim that InstructIR was trained without paired data. The baseline receives an
existing frozen diagnosis from the MLLM experiment, but InstructIR itself does
not assess the image and never receives the benchmark GT.

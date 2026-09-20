# MLLM Project

Placeholder for content.

<!--
# Ocean-image distortion benchmark

Reproducibility package for the paper's distortion assessment and image-restoration experiments. This is a copy of the experiment materials; the working IBEX files were not moved or changed.

## What is here

| Path | Contents |
| --- | --- |
| `prompts/` | Exact assessment and restoration prompt JSON files. |
| `experiments/` | Frozen 1,000-image assessment split, 100-image restoration cohort, image hashes, and run configurations. |
| `GT_Interface_Estimation/labels/` | Three annotators' retained labels and the aggregate label file. |
| `scripts/` | Inference, evaluation, plotting, and package-validation code. |
| `results/json/`, `results/metadata/` | Published predictions and available run/protocol metadata, including repeat runs. |
| `results/evaluation/`, `results/paper_metrics/` | Compact per-image metrics and analysis inputs (no restored-image binaries). |
| `analysis/` | Benchmark analysis code and numerical CSV/JSON outputs; no manuscript files. |
| `data/image_checksums.csv` | SHA-256 hashes for the fixed 1,000 input/reference pairs. |

The assessment uses five MLLMs, four assessment prompts, and the fixed 1,000-image cohort. The restoration comparison uses those five models plus InstructIR and PromptFix, four restoration prompts, a fixed 100-image cohort, and three recorded repeats. See `experiments/README.md` for the canonical run files and `models/README.md` for pinned upstream code and checkpoint links.

## Reproduce the analysis

From this directory, install the evaluation and figure dependencies (for example in a new virtual environment), then run:

```bash
python scripts/validate_package.py
python -m pip install -r requirements-restoration-eval.txt
python -m pip install PyMuPDF
python analysis/tools/refresh_best_prompt_assessment.py
python analysis/tools/build_dataset_analysis.py
```

The package contains the saved predictions, labels, and per-image restoration metrics needed to inspect or recompute numerical results without model weights. The manuscript, LaTeX, and published figure files are not included. Some figure-rebuilding scripts and the restoration output-integrity audit additionally require the original images and restored PNGs.

For a complete *new inference run*, obtain the images and external checkpoints, place the images at the relative paths in the manifests, and verify them with `python data/verify_images.py`. Follow the pinned model sources, dependencies, and Python runners. Scheduler job files are not included. Do not treat the saved metric CSVs as a substitute for independent image-level re-evaluation.

## Data and size

Model checkpoints (hundreds of GB in total), the approximately 2.2 GB image/reference corpus, and restored-image outputs are deliberately **not included**. This package is therefore not a turnkey rerun of inference. Sea-Undistort is linked in `data/README.md`; a public KAUSTics image download has not been identified here, so that part requires access to the original dataset. Check dataset and checkpoint licenses before redistributing them.

Before public release, review the one retained free-text annotation note and add a project license; neither decision is made by this packaging step.

The public copy replaces the original account-specific project paths with repository-relative paths and the few environment-specific interpreter examples with `python`. The annotation CSVs retain all ratings but replace the three annotator IDs with `1`–`3` and omit their timestamp column. `data/release_redactions.csv` and `data/annotation_privacy_audit.csv` record the file-hash changes; completion receipts and analysis provenance refer to the public-copy hashes. The saved JSONL predictions otherwise differ from the originals only by path substitutions. Input, reference, and restored-image hashes were not changed. Set your own model/data paths before new inference.
-->

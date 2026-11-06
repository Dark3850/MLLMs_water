# Shallow-Water Image Distortion Assessment and Restoration

Code and benchmark materials for *Zero-Shot Benchmarking of Unified Multimodal Models for Shallow-Water UAV Image Distortion Assessment and Restoration*.

We evaluate five pretrained unified multimodal models on water-induced distortion assessment across 1,000 paired images from KAUSTics and Sea-Undistort. Three independent annotators rated five distortion types. We then compare diagnosis-guided restoration by the same models and two restoration baselines on a shared 100-image subset. The benchmark uses four prompts for each task.

## Benchmark workflow

<img src="assets/method.png" width="520" alt="Benchmark workflow showing three human annotators, four assessment prompts on 1,000 images, and four restoration prompts on a 100-image subset">

## Restoration examples

![Figure 9 showing five distorted inputs, paired references, and restoration outputs from five unified models and two baselines](assets/figure-9-restoration.png)

*Figure 9. Five examples using restoration prompt R0. Image IDs ending in `_s` are from Sea-Undistort and IDs ending in `_k` are from KAUSTics.*

## Released materials

| Material | Location |
| --- | --- |
| Individual and aggregate human annotations | [Label CSVs](GT_Interface_Estimation/labels/) |
| Assessment and restoration prompts | [Assessment P0–P3](prompts/v1/prompts.json) and [restoration R0–R3](prompts/restoration/) |
| Saved model responses and run metadata | [JSONL responses](results/json/) and [metadata](results/metadata/) |
| Cohort manifests, image checksums, and data access | [Experiment definitions](experiments/README.md) and [data guide](data/README.md) |
| Inference, evaluation, annotation, and analysis code | [Scripts](scripts/), [annotation tool](GT_Interface_Estimation/), and [analysis tools](analysis/tools/) |
| Per-image restoration metrics and analysis outputs | [Evaluation results](results/evaluation/) and [analysis outputs](analysis/generated/) |

Run `python scripts/validate_package.py` from the repository root to check the saved records, cohorts, and checksums. Fresh inference requires the original images and the upstream weights. The full image corpus, restored-image files, and model weights are external to this release.

## Source datasets

| Dataset | Hugging Face | GitHub |
| --- | --- | --- |
| KAUSTics | [KAUSTics dataset](https://huggingface.co/datasets/dar96io/KAUSTics) | [KAUSTics-Net](https://github.com/Dark3850/KAUSTics-Net) |
| Sea-Undistort | [Original dataset](https://huggingface.co/datasets/maxkromer/Sea-Undistort) and [KAUSTics-Net evaluation split](https://huggingface.co/datasets/dar96io/Sea-Undistort-evaluation) | [Sea-Undistort](https://github.com/pagraf/Sea-Undistort) |

Use this repository's [cohort manifests](experiments/README.md) and [image checksums](data/image_checksums.csv) to identify the exact pairs for this benchmark.

## Upstream model checkpoints

| Model | Role | Hugging Face checkpoint |
| --- | --- | --- |
| BAGEL | Assessment and restoration | [BAGEL-7B-MoT](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT) |
| InternVL-U | Assessment and restoration | [InternVL-U](https://huggingface.co/InternVL-U/InternVL-U) |
| MammothModa2 | Assessment and restoration | [MammothModa2-Dev](https://huggingface.co/bytedance-research/MammothModa2-Dev) |
| S1-Omni-Image | Assessment and restoration | [S1-Omni-Image](https://huggingface.co/ScienceOne-AI/S1-Omni-Image) |
| SenseNova-U1 | Assessment and restoration | [SenseNova-U1-8B-MoT-SFT](https://huggingface.co/sensenova/SenseNova-U1-8B-MoT-SFT) |
| InstructIR | Restoration baseline | [InstructIR 7D](https://huggingface.co/marcosv/InstructIR) and [bge-micro-v2 text encoder](https://huggingface.co/TaylorAI/bge-micro-v2) |
| PromptFix | Restoration baseline | [PromptFix](https://huggingface.co/yeates/PromptFix) and [CLIP ViT-L/14 at 336 px](https://huggingface.co/openai/clip-vit-large-patch14-336) |

See [model setup](models/README.md) for the recorded checkpoint revisions, exact baseline filenames, upstream code commits, and the official Segment Anything checkpoint used for downstream diagnostics.

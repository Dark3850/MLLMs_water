# Frozen experiment definitions

`prompt_selection_dev.csv` and `final_benchmark.csv` partition the same 1,000-image assessment cohort. The paper's model-level assessment reports the highest pooled presence balanced-accuracy prompt **within these 1,000 images**; this is descriptive prompt selection, not a held-out selection estimate. Exact prompt text is in `prompts/v1/prompts.json`.

`restoration_benchmark100.csv` fixes the 100 image/reference pairs and hashes. `restoration_benchmark100_inference_only.json` is the inference manifest without ground truth. The four restoration prompts and non-LLM prompt mapping are in `prompts/restoration/`. Run configurations are the other JSON files here; the per-run metadata in `results/metadata/` records the actual executed settings and seeds.

The canonical restoration run IDs (repeat 1 shown; repeats 2 and 3 are alongside them in `results/json/`) are:

| Model | Run ID |
| --- | --- |
| BAGEL | `bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2` |
| InternVL-U | `internvlu_4b_restoration_benchmark100x4_wandb_v1` |
| MammothModa2 | `mammothmoda2_dev_restoration_benchmark100x4_v2_repeat1` |
| S1-Omni-Image | `s1_omni_image_54b_restoration_benchmark100x4_wandb_v1` |
| SenseNova-U1 | `sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1` |
| InstructIR | `instructir_restoration_benchmark100x4_v1_repeat1` |
| PromptFix | `promptfix_restoration_benchmark100x4_v1_repeat1` |

The analysis pipeline's constants in `analysis/tools/build_restoration_extension.py` are the authority for figure/table run mapping. The raw repeat records are retained even where only the first repeat's restoration metrics were needed for the published table. InternVL-U repeats 2 and 3 have raw run records but no copied per-image metric tables; their image-level metrics require the corresponding restored PNGs.

# Image data

The full image corpus is not copied into this GitHub-sized package. To rerun inference, provide the fixed input and reference images as `data/merged/images/<image_id>.png` and `data/merged/gt/<image_id>.png`; the IDs are in `experiments/prompt_selection_dev.csv` and `experiments/final_benchmark.csv`. Verify all files with `python data/verify_images.py` from the repository root. The 100-image subset and its separate hashes are in `experiments/restoration_benchmark100.csv`.

- **KAUSTics** — [Hugging Face dataset](https://huggingface.co/datasets/dar96io/KAUSTics) and [KAUSTics-Net code](https://github.com/Dark3850/KAUSTics-Net).
- **Sea-Undistort** — [original Hugging Face dataset](https://huggingface.co/datasets/maxkromer/Sea-Undistort), [upstream code](https://github.com/pagraf/Sea-Undistort), and [project page](https://www.magicbathy.eu/Sea-Undistort.html). The [KAUSTics-Net evaluation split](https://huggingface.co/datasets/dar96io/Sea-Undistort-evaluation) accompanies the separate KAUSTics-Net study.

Use this benchmark's manifests and SHA-256 checksums to identify and verify the exact image pairs. Follow the upstream dataset terms.

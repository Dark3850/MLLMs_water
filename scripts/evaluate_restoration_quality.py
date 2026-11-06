#!/usr/bin/env python3
"""Model-agnostic full/no-reference evaluation of restored images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GT = Path("data/merged/gt")
DEFAULT_TORCH_CACHE = Path("models/quality-metrics/torch-cache")
DEFAULT_HF_CACHE = Path("models/quality-metrics/hf-cache")

INFO = {
    "psnr": ("PSNR (dB)", "higher", "full"),
    "ssim": ("SSIM", "higher", "full"),
    "ms_ssim": ("MS-SSIM", "higher", "full"),
    "mae": ("MAE", "lower", "full"),
    "rmse": ("RMSE", "lower", "full"),
    "fsim": ("FSIM", "higher", "full"),
    "gmsd": ("GMSD", "lower", "full"),
    "lpips": ("LPIPS", "lower", "full"),
    "dists": ("DISTS", "lower", "full"),
    "clip_iqa": ("CLIP-IQA", "higher", "no_ref"),
    "brisque": ("BRISQUE", "lower", "no_ref"),
    "sharpness": ("Sharpness", "diagnostic", "no_ref"),
    "entropy": ("Entropy", "diagnostic", "no_ref"),
    "colorfulness": ("Colorfulness", "diagnostic", "no_ref"),
    "brightness": ("Brightness", "diagnostic", "no_ref"),
    "contrast": ("Contrast", "diagnostic", "no_ref"),
}
CORE = [
    "psnr", "ssim", "ms_ssim", "mae", "rmse", "fsim", "gmsd",
    "sharpness", "entropy", "colorfulness", "brightness", "contrast",
]
STANDARD = CORE + ["lpips", "clip_iqa", "brisque"]
ALL = STANDARD + ["dists"]
PROMPT_LABELS = {
    "R0_priority_direct": "R0 Direct",
    "R1_expert_optics": "R1 Expert",
    "R2_reasoning_guided": "R2 Reasoning",
    "R3_conservative_constraints": "R3 Conservative",
}


def root_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def portable(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        value = value.get("records")
    if not isinstance(value, list):
        raise ValueError(f"Unsupported records structure: {path}")
    return value


def metric_list(value: str) -> list[str]:
    value = value.strip().lower()
    if value == "core":
        return list(CORE)
    if value == "standard":
        return list(STANDARD)
    if value == "all":
        return list(ALL)
    result = [item.strip() for item in value.split(",") if item.strip()]
    unknown = [item for item in result if item not in INFO]
    if unknown:
        raise ValueError(f"Unknown metrics: {unknown}")
    return list(dict.fromkeys(result))


def model_name(record: dict[str, Any]) -> str:
    value = str(record.get("model_label") or record.get("model") or "Unknown")
    return Path(value).name if "/" in value else value


def prompt_name(prompt_id: str) -> str:
    if prompt_id in PROMPT_LABELS:
        return PROMPT_LABELS[prompt_id]
    value = re.sub(r"^[PR]\d+[_-]*", "", prompt_id).replace("_", " ").replace("-", " ")
    return value.strip().title() or prompt_id


def load_pil_tensor(path: Path) -> tuple[Image.Image, torch.Tensor]:
    with Image.open(path) as source:
        image = source.convert("RGB")
    array = np.asarray(image, dtype=np.float32) / 255.0
    return image, torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def pil_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def resize_pair(prediction: Image.Image, target: Image.Image, policy: str) -> tuple[Image.Image, Image.Image, bool]:
    if prediction.size == target.size:
        return prediction, target, False
    if policy == "resize_output":
        return prediction.resize(target.size, Image.Resampling.LANCZOS), target, True
    raise ValueError(f"Size mismatch: restored={prediction.size}, GT={target.size}")


def diagnostics(tensor: torch.Tensor) -> dict[str, float]:
    rgb = tensor.squeeze(0).permute(1, 2, 0).numpy()
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    histogram = np.histogram(gray, bins=256, range=(0, 1))[0].astype(np.float64)
    probabilities = histogram / max(histogram.sum(), 1)
    nonzero = probabilities > 0
    entropy = float(-(probabilities[nonzero] * np.log2(probabilities[nonzero])).sum())
    laplacian = (
        -4 * gray + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
        + np.roll(gray, 1, 1) + np.roll(gray, -1, 1)
    )
    laplacian[[0, -1], :] = 0
    laplacian[:, [0, -1]] = 0
    rg, yb = red - green, 0.5 * (red + green) - blue
    colorfulness = math.sqrt(float(np.var(rg) + np.var(yb)))
    colorfulness += 0.3 * math.sqrt(float(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    return {
        "sharpness": float(np.var(laplacian)),
        "entropy": entropy,
        "colorfulness": colorfulness,
        "brightness": float(np.mean(gray)),
        "contrast": float(np.std(gray)),
    }


class Engine:
    def __init__(self, metrics: list[str], device: torch.device, size: int, strict: bool) -> None:
        self.metrics, self.device, self.size, self.strict = metrics, device, size, strict
        self.disabled: dict[str, str] = {}
        self.piq: Any = None
        self.lpips: Any = None
        self.dists: Any = None
        self.clip_iqa: Any = None
        if any(name in metrics for name in ["ssim", "ms_ssim", "fsim", "gmsd", "dists", "clip_iqa", "brisque"]):
            try:
                import piq
                self.piq = piq
            except Exception as exc:
                self._fail("piq", exc)
        if "lpips" in metrics:
            try:
                from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
                self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).eval().to(device)
            except Exception as exc:
                self._fail("lpips", exc)
        if "dists" in metrics and self.piq:
            try:
                self.dists = self.piq.DISTS().eval().to(device)
            except Exception as exc:
                self._fail("dists", exc)
        if "clip_iqa" in metrics and self.piq:
            try:
                self.clip_iqa = self.piq.CLIPIQA().eval().to(device)
            except Exception as exc:
                self._fail("clip_iqa", exc)

    def _fail(self, name: str, exc: Exception) -> None:
        reason = f"{type(exc).__name__}: {exc}"
        self.disabled[name] = reason
        if self.strict:
            raise RuntimeError(f"{name} unavailable: {reason}") from exc
        warnings.warn(f"Skipping {name}: {reason}")

    def _safe(self, name: str, call: Callable[[], Any]) -> float:
        if name in self.disabled:
            return math.nan
        try:
            value = call()
            if isinstance(value, torch.Tensor):
                value = value.detach().float().mean().cpu().item()
            return float(value)
        except Exception as exc:
            self._fail(name, exc)
            return math.nan

    def learned(self, tensor: torch.Tensor) -> torch.Tensor:
        # Antialiased interpolation can overshoot the source range by a few ULPs.
        # LPIPS validates the range strictly, so restore the documented [0, 1]
        # invariant after resizing.
        return F.interpolate(
            tensor,
            (self.size, self.size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).clamp_(0.0, 1.0)

    def full(self, prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        output: dict[str, float] = {}
        delta = prediction - target
        mse = float(delta.square().mean())
        if "psnr" in self.metrics:
            output["psnr"] = math.inf if mse == 0 else -10 * math.log10(mse)
        if "mae" in self.metrics:
            output["mae"] = float(delta.abs().mean())
        if "rmse" in self.metrics:
            output["rmse"] = math.sqrt(mse)
        x, y = prediction.to(self.device), target.to(self.device)
        calls = {
            "ssim": lambda: self.piq.ssim(x, y, data_range=1.0),
            "ms_ssim": lambda: self.piq.multi_scale_ssim(x, y, data_range=1.0),
            "fsim": lambda: self.piq.fsim(x, y, data_range=1.0),
            "gmsd": lambda: self.piq.gmsd(x, y, data_range=1.0),
        }
        for name, call in calls.items():
            if name in self.metrics and self.piq:
                output[name] = self._safe(name, call)
        lx, ly = self.learned(x), self.learned(y)
        if "lpips" in self.metrics and self.lpips:
            output["lpips"] = self._safe("lpips", lambda: self.lpips(lx, ly))
        if "dists" in self.metrics and self.dists:
            output["dists"] = self._safe("dists", lambda: self.dists(lx, ly))
        return output

    def no_ref(self, tensor: torch.Tensor) -> dict[str, float]:
        output = {key: value for key, value in diagnostics(tensor).items() if key in self.metrics}
        x = tensor.to(self.device)
        if "clip_iqa" in self.metrics and self.clip_iqa:
            output["clip_iqa"] = self._safe("clip_iqa", lambda: self.clip_iqa(self.learned(x)))
        if "brisque" in self.metrics and self.piq:
            output["brisque"] = self._safe("brisque", lambda: self.piq.brisque(x, data_range=1.0))
        return output


def improvements(frame: pd.DataFrame, full_metrics: list[str]) -> pd.DataFrame:
    result = frame.copy()
    source = result[result.variant_type == "source"].set_index("image_id")
    for metric in full_metrics:
        if metric not in result or metric not in source:
            continue
        values = []
        for _, row in result.iterrows():
            if row.image_id not in source.index or pd.isna(row.get(metric)):
                values.append(math.nan)
                continue
            baseline, current = float(source.loc[row.image_id, metric]), float(row[metric])
            values.append(current - baseline if INFO[metric][1] == "higher" else baseline - current)
        result[f"{metric}_improvement"] = values
    return result


def aggregate(frame: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    groups = ["run_name", "model_label", "prompt_id", "prompt_label", "method_label", "variant_type"]
    rows = []
    for keys, group in frame.groupby(groups, dropna=False, sort=False):
        row = dict(zip(groups, keys))
        row["n"] = group.image_id.nunique()
        for metric in metrics:
            if metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
            if not values.notna().any():
                continue
            for statistic, function in [
                ("mean", values.mean), ("std", lambda: values.std(ddof=1)),
                ("median", values.median), ("min", values.min), ("max", values.max),
            ]:
                row[f"{metric}_{statistic}"] = float(function())
        rows.append(row)
    return pd.DataFrame(rows)


def latex_escape(value: str) -> str:
    table = {"&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}"}
    return "".join(table.get(character, character) for character in value)


def latex_table(path: Path, summary: pd.DataFrame, metrics: list[str], types: set[str], caption: str, label: str) -> None:
    data = summary[summary.variant_type.isin(types)]
    metrics = [metric for metric in metrics if f"{metric}_mean" in data and data[f"{metric}_mean"].notna().any()]
    headers = ["Method"]
    for metric in metrics:
        arrow = r"$\uparrow$" if INFO[metric][1] == "higher" else r"$\downarrow$" if INFO[metric][1] == "lower" else ""
        headers.append(f"{INFO[metric][0]} {arrow}".strip())
    lines = [
        r"\begin{table*}[t]", r"\centering", r"\small",
        f"\\caption{{{latex_escape(caption)}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{l{'c' * len(metrics)}}}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule",
    ]
    for _, row in data.iterrows():
        cells = [latex_escape(str(row.method_label))]
        for metric in metrics:
            mean, std = row[f"{metric}_mean"], row[f"{metric}_std"]
            decimals = 2 if metric in {"psnr", "brisque"} else 3
            if pd.isna(mean):
                cells.append("--")
            else:
                cells.append("$" + f"{mean:.{decimals}f}" + r" \pm " + f"{std:.{decimals}f}" + "$")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def mpl() -> tuple[Any, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid")
    return plt, sns


def metric_plot(frame: pd.DataFrame, metrics: list[str], types: set[str], path: Path, title: str) -> bool:
    metrics = [metric for metric in metrics if metric in frame and frame[metric].notna().any()]
    if not metrics:
        return False
    plt, sns = mpl()
    data = frame[frame.variant_type.isin(types)]
    columns, rows = min(3, len(metrics)), math.ceil(len(metrics) / min(3, len(metrics)))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.2 * rows), squeeze=False)
    for axis, metric in zip(axes.flat, metrics):
        sns.boxplot(data=data, x="method_label", y=metric, hue="method_label", legend=False, showfliers=False, ax=axis)
        sns.stripplot(data=data, x="method_label", y=metric, color="black", alpha=.5, size=3, ax=axis)
        direction = INFO[metric][1]
        axis.set_title(f"{INFO[metric][0]} {'↑' if direction == 'higher' else '↓' if direction == 'lower' else ''}")
        axis.set(xlabel="", ylabel="")
        axis.tick_params(axis="x", rotation=32)
    for axis in axes.flat[len(metrics):]:
        axis.set_visible(False)
    figure.suptitle(title, fontsize=15)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return True


def improvement_plot(frame: pd.DataFrame, metrics: list[str], path: Path) -> bool:
    data = frame[frame.variant_type == "restored"]
    metrics = [metric for metric in metrics if f"{metric}_improvement" in data and data[f"{metric}_improvement"].notna().any()]
    if not metrics:
        return False
    plt, sns = mpl()
    columns, rows = min(3, len(metrics)), math.ceil(len(metrics) / min(3, len(metrics)))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.2 * rows), squeeze=False)
    for axis, metric in zip(axes.flat, metrics):
        sns.barplot(data=data, x="method_label", y=f"{metric}_improvement", hue="method_label", legend=False, errorbar="sd", ax=axis)
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(f"{INFO[metric][0]} improvement")
        axis.set(xlabel="", ylabel="Gain over distorted input")
        axis.tick_params(axis="x", rotation=32)
    for axis in axes.flat[len(metrics):]:
        axis.set_visible(False)
    figure.suptitle("Restoration improvement over distorted input", fontsize=15)
    figure.tight_layout()
    figure.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    return True


def font(size: int) -> ImageFont.ImageFont:
    for path in [Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")]:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def cell(path: Path, title: str, size: int, title_height: int, text_font: ImageFont.ImageFont) -> Image.Image:
    with Image.open(path) as source:
        image = ImageOps.contain(source.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
    output = Image.new("RGB", (size, size + title_height), "white")
    output.paste(image, ((size - image.width) // 2, title_height + (size - image.height) // 2))
    draw = ImageDraw.Draw(output)
    box = draw.textbbox((0, 0), title, font=text_font)
    draw.text(((size - (box[2] - box[0])) // 2, 8), title, font=text_font, fill=(20, 20, 20))
    return output


def grid(rows: list[list[Image.Image]], gap: int = 8) -> Image.Image:
    width = max(item.width for row in rows for item in row)
    height = max(item.height for row in rows for item in row)
    columns = max(map(len, rows))
    output = Image.new("RGB", (columns * width + (columns + 1) * gap, len(rows) * height + (len(rows) + 1) * gap), (225, 225, 225))
    for row_index, row in enumerate(rows):
        for column_index, item in enumerate(row):
            output.paste(item, (gap + column_index * (width + gap), gap + row_index * (height + gap)))
    return output


def comparison_grids(frame: pd.DataFrame, directory: Path, size: int) -> list[Path]:
    restored = frame[frame.variant_type == "restored"]
    methods = list(dict.fromkeys(restored.method_label))
    text_font, title_height = font(max(14, size // 18)), max(40, size // 8)
    directory.mkdir(parents=True, exist_ok=True)
    saved, overview = [], []
    ordering = restored[["image_id", "selection_rank"]].drop_duplicates().sort_values(["selection_rank", "image_id"], na_position="last")
    for image_id in ordering.image_id:
        subset = frame[frame.image_id == image_id]
        source = subset[subset.variant_type == "source"].iloc[0]
        reference = subset[subset.variant_type == "reference"].iloc[0]
        row = [
            cell(root_path(Path(source.image_path)), f"{image_id} input", size, title_height, text_font),
            cell(root_path(Path(reference.image_path)), "Ground truth", size, title_height, text_font),
        ]
        for method in methods:
            match = subset[(subset.variant_type == "restored") & (subset.method_label == method)]
            if not match.empty:
                row.append(cell(root_path(Path(match.iloc[0].image_path)), method, size, title_height, text_font))
        overview.append(row)
        path = directory / f"{image_id}_restored_vs_gt.png"
        grid([row]).save(path, format="PNG", optimize=True)
        saved.append(path)
    path = directory / "all_restored_vs_gt.png"
    grid(overview).save(path, format="PNG", optimize=True)
    return saved + [path]


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("records", nargs="+", type=Path)
    value.add_argument("--gt-dir", type=Path, default=DEFAULT_GT)
    value.add_argument("--model-label")
    value.add_argument("--run-label")
    value.add_argument("--metrics", default="standard")
    value.add_argument("--device", default="auto")
    value.add_argument("--learned-size", type=int, default=224)
    value.add_argument("--size-policy", choices=["strict", "resize_output"], default="strict")
    value.add_argument("--strict-metrics", action="store_true")
    value.add_argument("--output-dir", type=Path)
    value.add_argument("--plots-dir", type=Path)
    value.add_argument("--cell-size", type=int, default=280)
    return value


def main() -> None:
    args = parser().parse_args()
    if args.model_label and len(args.records) != 1:
        raise ValueError("--model-label is valid with one records file.")
    metrics = metric_list(args.metrics)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    os.environ.setdefault("TORCH_HOME", str(root_path(DEFAULT_TORCH_CACHE)))
    os.environ.setdefault("HF_HOME", str(root_path(DEFAULT_HF_CACHE)))
    Path(os.environ["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    gt_dir = root_path(args.gt_dir)
    inputs, records = [], []
    for supplied in args.records:
        path = root_path(supplied)
        inputs.append(path)
        for record in read_records(path):
            record["_records_file"] = portable(path)
            if record.get("output_path") and not record.get("error"):
                records.append(record)
    if not records:
        raise ValueError("No successful restoration records.")
    run_names = list(dict.fromkeys(str(record.get("run_name") or "restoration") for record in records))
    run_label = args.run_label or (run_names[0] if len(run_names) == 1 else "combined_restoration_models")
    output_dir = root_path(args.output_dir or Path("results/evaluation/restoration") / run_label)
    plots_dir = root_path(args.plots_dir or Path("results/plots") / run_label / "quality_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    print(f"Restorations={len(records)} metrics={','.join(metrics)} device={device}", flush=True)
    engine = Engine(metrics, device, args.learned_size, args.strict_metrics)
    model_labels = {args.model_label or model_name(record) for record in records}
    rows, baseline, no_ref_cache = [], {}, {}
    for index, record in enumerate(records, 1):
        image_id = str(record["image_id"])
        restored_path = root_path(Path(str(record["output_path"])))
        source_path = root_path(Path(str(record["image_path"])))
        reference_matches = list(gt_dir.glob(f"{image_id}.*"))
        if len(reference_matches) != 1:
            raise FileNotFoundError(f"Expected one GT for {image_id}; found {reference_matches}")
        reference_path = reference_matches[0]
        model_label = args.model_label or model_name(record)
        prompt_id = str(record.get("prompt_id") or "restored")
        prompt_label = prompt_name(prompt_id)
        method_label = prompt_label if len(model_labels) == 1 else f"{model_label} / {prompt_label}"
        print(f"[{index}/{len(records)}] {image_id} | {model_label} | {prompt_id}", flush=True)
        if image_id not in baseline:
            source_image, source_tensor = load_pil_tensor(source_path)
            reference_image, reference_tensor = load_pil_tensor(reference_path)
            source_image, reference_image, resized = resize_pair(source_image, reference_image, args.size_policy)
            if resized:
                source_tensor = pil_tensor(source_image)
            source_metrics = engine.full(source_tensor, reference_tensor)
            source_no_ref = no_ref_cache.setdefault(str(source_path), engine.no_ref(source_tensor))
            reference_no_ref = no_ref_cache.setdefault(str(reference_path), engine.no_ref(reference_tensor))
            source_row = {
                "run_name": run_label, "model_label": "Input", "prompt_id": "SOURCE",
                "prompt_label": "Distorted input", "method_label": "Distorted input",
                "variant_type": "source", "image_id": image_id,
                "selection_rank": record.get("selection_rank"), "image_path": portable(source_path),
                "reference_path": portable(reference_path), "resized_for_metrics": resized,
                **source_metrics, **source_no_ref,
            }
            reference_row = {
                "run_name": run_label, "model_label": "Reference", "prompt_id": "GT",
                "prompt_label": "Ground truth", "method_label": "Ground truth",
                "variant_type": "reference", "image_id": image_id,
                "selection_rank": record.get("selection_rank"), "image_path": portable(reference_path),
                "reference_path": portable(reference_path), "resized_for_metrics": False,
                **reference_no_ref,
            }
            baseline[image_id] = True
            rows.extend([source_row, reference_row])
        restored_image, restored_tensor = load_pil_tensor(restored_path)
        reference_image, reference_tensor = load_pil_tensor(reference_path)
        restored_image, reference_image, resized = resize_pair(restored_image, reference_image, args.size_policy)
        if resized:
            restored_tensor = pil_tensor(restored_image)
        reference_tensor = pil_tensor(reference_image)
        rows.append({
            "run_name": run_label, "model_label": model_label,
            "prompt_id": prompt_id, "prompt_label": prompt_label, "method_label": method_label,
            "variant_type": "restored", "image_id": image_id,
            "selection_rank": record.get("selection_rank"), "image_path": portable(restored_path),
            "source_path": portable(source_path), "reference_path": portable(reference_path),
            "records_file": record["_records_file"], "resized_for_metrics": resized,
            **engine.full(restored_tensor, reference_tensor),
            **no_ref_cache.setdefault(str(restored_path), engine.no_ref(restored_tensor)),
        })
    frame = pd.DataFrame(rows)
    full_metrics = [name for name in metrics if INFO[name][2] == "full"]
    no_ref_metrics = [name for name in metrics if INFO[name][2] == "no_ref"]
    frame = improvements(frame, full_metrics)
    summary = aggregate(frame, metrics)
    per_image_path = output_dir / "restoration_metrics_per_image.csv"
    aggregate_path = output_dir / "restoration_metrics_aggregate.csv"
    frame.to_csv(per_image_path, index=False)
    summary.to_csv(aggregate_path, index=False)
    full_tex = output_dir / "restoration_full_reference_table.tex"
    no_ref_tex = output_dir / "restoration_no_reference_table.tex"
    latex_table(full_tex, summary, full_metrics, {"source", "restored"}, "Full-reference restoration quality (mean $\\pm$ standard deviation).", "tab:restoration_full_reference")
    latex_table(no_ref_tex, summary, no_ref_metrics, {"source", "reference", "restored"}, "No-reference restoration quality and diagnostics (mean $\\pm$ standard deviation).", "tab:restoration_no_reference")
    plot_paths = []
    for names, types, filename, title in [
        (full_metrics, {"source", "restored"}, "full_reference_metrics.png", "Restored images versus clean ground truth"),
        (no_ref_metrics, {"source", "reference", "restored"}, "no_reference_metrics.png", "No-reference quality and diagnostics"),
    ]:
        path = plots_dir / filename
        if metric_plot(frame, names, types, path, title):
            plot_paths.append(path)
    path = plots_dir / "improvement_over_distorted_input.png"
    if improvement_plot(frame, full_metrics, path):
        plot_paths.append(path)
    plot_paths.extend(comparison_grids(frame, plots_dir / "restored_vs_gt", args.cell_size))
    metadata = {
        "schema_version": 1, "run_label": run_label, "model_label_override": args.model_label,
        "records": [portable(path) for path in inputs],
        "record_hashes": {portable(path): sha256(path) for path in inputs},
        "gt_dir": portable(gt_dir), "metrics_requested": metrics,
        "metrics_disabled": engine.disabled,
        "metric_info": {name: {"label": INFO[name][0], "direction": INFO[name][1], "class": INFO[name][2]} for name in metrics},
        "device": str(device), "learned_size": args.learned_size, "size_policy": args.size_policy,
        "images": len(baseline), "restorations": len(records),
        "python": platform.python_version(), "torch": torch.__version__,
        "outputs": {
            "per_image_csv": portable(per_image_path), "aggregate_csv": portable(aggregate_path),
            "full_reference_latex": portable(full_tex), "no_reference_latex": portable(no_ref_tex),
            "plots": [portable(item) for item in plot_paths],
        },
        "notes": [
            "Distorted input is included as the full-reference baseline.",
            "CLIP-IQA and BRISQUE are no-reference estimators.",
            "Sharpness, entropy, colorfulness, brightness, and contrast are diagnostics, not monotonic quality scores.",
            "Pixel metrics use native resolution; learned metrics use a fixed resized copy.",
        ],
    }
    metadata_path = output_dir / "restoration_evaluation_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Evaluation complete:")
    for path in [per_image_path, aggregate_path, full_tex, no_ref_tex, metadata_path, *plot_paths]:
        print(f"  {portable(path)}")
    if engine.disabled:
        print("Skipped metrics:")
        for name, reason in engine.disabled.items():
            print(f"  {name}: {reason}")


if __name__ == "__main__":
    main()

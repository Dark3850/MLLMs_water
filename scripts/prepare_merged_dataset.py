#!/usr/bin/env python3
"""Merge the selected SU and KAUSTics pairs and plot their distribution."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = Path("data")
DEFAULT_OUTPUT_ROOT = Path("data/merged")
DEFAULT_PLOT_PATH = Path("results/plots/dataset/merged_dataset_distribution.png")
DEFAULT_SINGLE_PLOT_PATH = Path(
    "results/plots/dataset/merged_dataset_distribution_single.png"
)
EXPECTED_SU_COUNT = 400
EXPECTED_KAUSTICS_COUNT = 600
MANIFEST_FIELDS = [
    "merged_name",
    "dataset",
    "source_suffix",
    "source_distorted_path",
    "source_gt_path",
    "distortion_category",
    "has_sun_glint",
    "has_refraction",
    "has_light_absorption",
]


def project_path(path: Path) -> Path:
    """Resolve a relative path from the portable repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def natural_key(path: Path) -> list[Any]:
    """Sort filenames naturally so embedded integers are ordered numerically."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def files_by_lower_name(directory: Path) -> dict[str, Path]:
    files = {path.name.lower(): path for path in directory.iterdir() if path.is_file()}
    if not files:
        raise ValueError(f"No files found in {directory}")
    return files


def sea_undistort_pairs(data_root: Path) -> list[dict[str, Any]]:
    distorted_dir = data_root / "SU" / "distorted_images"
    gt_dir = data_root / "SU" / "gt"
    distorted_files = sorted(
        (path for path in distorted_dir.iterdir() if path.is_file()),
        key=natural_key,
    )
    gt_files = files_by_lower_name(gt_dir)
    pairs: list[dict[str, Any]] = []
    used_gt: set[str] = set()

    for distorted_path in distorted_files:
        stem = distorted_path.stem
        no_sun_glint = stem.lower().endswith("_no_sunglint")
        no_waves = stem.lower().endswith("_no_waves")
        clean_stem = re.sub(
            r"_(?:no_sunglint|no_waves)$", "", stem, flags=re.IGNORECASE
        )
        gt_name = f"{clean_stem}_ground{distorted_path.suffix}".lower()
        gt_path = gt_files.get(gt_name)
        if gt_path is None:
            raise ValueError(
                f"Missing Sea Undistort GT for {distorted_path.name}: {gt_name}"
            )
        if gt_name in used_gt:
            raise ValueError(f"Sea Undistort GT paired more than once: {gt_path.name}")
        used_gt.add(gt_name)

        if no_sun_glint:
            category = "refraction_only"
        elif no_waves:
            category = "sun_glint_only"
        else:
            category = "sun_glint_and_refraction"
        pairs.append(
            {
                "dataset": "Sea Undistort",
                "source_suffix": "s",
                "distorted_path": distorted_path,
                "gt_path": gt_path,
                "distortion_category": category,
                "has_sun_glint": not no_sun_glint,
                "has_refraction": not no_waves,
                "has_light_absorption": False,
            }
        )

    unused_gt = set(gt_files) - used_gt
    if unused_gt:
        raise ValueError(f"Sea Undistort has {len(unused_gt)} unused GT files")
    return pairs


def kaustics_pairs(data_root: Path) -> list[dict[str, Any]]:
    distorted_dir = data_root / "KAUSTics" / "distorted_images"
    gt_dir = data_root / "KAUSTics" / "gt"
    distorted_files = sorted(
        (path for path in distorted_dir.iterdir() if path.is_file()),
        key=natural_key,
    )
    gt_files = files_by_lower_name(gt_dir)
    pairs: list[dict[str, Any]] = []
    used_gt: set[str] = set()

    for distorted_path in distorted_files:
        gt_name = distorted_path.name.lower()
        gt_path = gt_files.get(gt_name)
        if gt_path is None:
            raise ValueError(f"Missing KAUSTics GT for {distorted_path.name}")
        if gt_name in used_gt:
            raise ValueError(f"KAUSTics GT paired more than once: {gt_path.name}")
        used_gt.add(gt_name)
        has_color_transfer = "color_transfer" in distorted_path.stem.lower()
        pairs.append(
            {
                "dataset": "KAUSTics",
                "source_suffix": "k",
                "distorted_path": distorted_path,
                "gt_path": gt_path,
                "distortion_category": (
                    "light_absorption_and_caustics"
                    if has_color_transfer
                    else "caustics_only"
                ),
                "has_sun_glint": False,
                "has_refraction": False,
                "has_light_absorption": has_color_transfer,
            }
        )

    unused_gt = set(gt_files) - used_gt
    if unused_gt:
        raise ValueError(f"KAUSTics has {len(unused_gt)} unused GT files")
    return pairs


def validate_counts(su_pairs: list[dict[str, Any]], kaustics: list[dict[str, Any]]) -> None:
    if len(su_pairs) != EXPECTED_SU_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SU_COUNT} Sea Undistort pairs, found {len(su_pairs)}"
        )
    if len(kaustics) != EXPECTED_KAUSTICS_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_KAUSTICS_COUNT} KAUSTics pairs, found {len(kaustics)}"
        )


def merge_pairs(
    pairs: list[dict[str, Any]], output_root: Path
) -> tuple[Path, list[dict[str, str]]]:
    """Copy pairs into images/gt and write a traceability manifest."""
    image_dir = output_root / "images"
    gt_dir = output_root / "gt"
    manifest_path = output_root / "manifest.csv"
    occupied = [
        path
        for path in (image_dir, gt_dir)
        if path.exists() and any(path.iterdir())
    ]
    if occupied or manifest_path.exists():
        locations = (
            ", ".join(display_path(path) for path in occupied)
            or display_path(manifest_path)
        )
        raise FileExistsError(
            f"Merged output already exists ({locations}). It was not overwritten."
        )

    image_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, str]] = []
    total = len(pairs)
    width = max(4, len(str(total - 1)))

    for index, pair in enumerate(pairs):
        suffix = pair["source_suffix"]
        merged_name = f"{index:0{width}d}_{suffix}.png"
        destination_image = image_dir / merged_name
        destination_gt = gt_dir / merged_name
        shutil.copy2(str(pair["distorted_path"]), str(destination_image))
        shutil.copy2(str(pair["gt_path"]), str(destination_gt))
        manifest_rows.append(
            {
                "merged_name": merged_name,
                "dataset": str(pair["dataset"]),
                "source_suffix": str(suffix),
                "source_distorted_path": str(
                    pair["distorted_path"].resolve().relative_to(REPO_ROOT)
                ).replace("\\", "/"),
                "source_gt_path": str(
                    pair["gt_path"].resolve().relative_to(REPO_ROOT)
                ).replace("\\", "/"),
                "distortion_category": str(pair["distortion_category"]),
                "has_sun_glint": str(pair["has_sun_glint"]).lower(),
                "has_refraction": str(pair["has_refraction"]).lower(),
                "has_light_absorption": str(pair["has_light_absorption"]).lower(),
            }
        )

    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    if len(list(image_dir.glob("*.png"))) != total:
        raise RuntimeError("Merged image count does not match the manifest")
    if len(list(gt_dir.glob("*.png"))) != total:
        raise RuntimeError("Merged GT count does not match the manifest")
    return manifest_path, manifest_rows


def load_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def count_label(values: list[int]):
    total = sum(values)

    def format_slice(percent: float) -> str:
        count = int(round(percent * total / 100.0))
        return f"{percent:.1f}%\n({count:,})"

    return format_slice


def plot_distribution(rows: list[dict[str, str]], plot_path: Path) -> Path:
    """Create three Seaborn-styled donut charts from the merged manifest."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib and seaborn. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    dataset_counts = Counter(row["dataset"] for row in rows)
    kaustics_rows = [row for row in rows if row["dataset"] == "KAUSTics"]
    sea_rows = [row for row in rows if row["dataset"] == "Sea Undistort"]
    dataset_values = [dataset_counts["KAUSTics"], dataset_counts["Sea Undistort"]]
    kaustics_values = [
        sum(row["has_light_absorption"] == "true" for row in kaustics_rows),
        sum(row["has_light_absorption"] != "true" for row in kaustics_rows),
    ]
    sea_values = [
        sum(row["has_sun_glint"] == "true" for row in sea_rows),
        sum(row["has_sun_glint"] != "true" for row in sea_rows),
    ]

    sns.set_theme(style="white", context="talk")
    palette = sns.color_palette("viridis", 6)
    figure, axes = plt.subplots(1, 3, figsize=(19, 7))
    specifications = [
        (
            axes[0],
            ["KAUSTics", "Sea Undistort"],
            dataset_values,
            [palette[1], palette[4]],
            "Dataset source",
        ),
        (
            axes[1],
            ["Light absorption\n(color transfer)", "Caustics only"],
            kaustics_values,
            [palette[5], palette[2]],
            "KAUSTics composition",
        ),
        (
            axes[2],
            ["Sun glint present", "Refraction only\n(no sun glint)"],
            sea_values,
            [palette[4], palette[0]],
            "Sea Undistort composition",
        ),
    ]

    for axis, labels, values, colors, title in specifications:
        wedges, _texts, auto_texts = axis.pie(
            values,
            labels=labels,
            colors=colors,
            autopct=count_label(values),
            startangle=90,
            counterclock=False,
            pctdistance=0.72,
            labeldistance=1.08,
            wedgeprops={
                "width": 0.48,
                "edgecolor": "white",
                "linewidth": 2,
                "alpha": 0.84,
            },
        )
        for text in auto_texts:
            text.set_fontweight("bold")
            text.set_fontsize(12)
        axis.set_title(title, pad=18, fontweight="bold")
        axis.set_aspect("equal")

    figure.suptitle(
        f"Merged underwater dataset distribution (n={len(rows):,})",
        fontsize=20,
        fontweight="bold",
    )
    figure.tight_layout(rect=[0, 0, 1, 0.93])
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(plot_path), dpi=180, bbox_inches="tight", transparent=False)
    plt.close(figure)
    return plot_path


def plot_single_distribution(rows: list[dict[str, str]], plot_path: Path) -> Path:
    """Create one hierarchical donut combining source and composition."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib and seaborn. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    total = len(rows)
    kaustics_rows = [row for row in rows if row["dataset"] == "KAUSTics"]
    sea_rows = [row for row in rows if row["dataset"] == "Sea Undistort"]
    kaustics_light = sum(
        row["has_light_absorption"] == "true" for row in kaustics_rows
    )
    sea_sun = sum(row["has_sun_glint"] == "true" for row in sea_rows)
    inner_values = [len(kaustics_rows), len(sea_rows)]
    outer_values = [
        kaustics_light,
        len(kaustics_rows) - kaustics_light,
        sea_sun,
        len(sea_rows) - sea_sun,
    ]
    outer_names = [
        "KAUSTics - Light absorption (color transfer)",
        "KAUSTics - Caustics only",
        "Sea Undistort - Sun glint present",
        "Sea Undistort - Refraction only (no sun glint)",
    ]

    sns.set_theme(style="white", context="talk")
    viridis = sns.color_palette("viridis", 8)
    inner_colors = [viridis[5], viridis[1]]
    outer_colors = [viridis[7], viridis[4], viridis[2], viridis[0]]
    figure, axis = plt.subplots(figsize=(14, 10))

    outer_wedges, _outer_texts, outer_auto_texts = axis.pie(
        outer_values,
        radius=1.0,
        labels=None,
        colors=outer_colors,
        autopct=count_label(outer_values),
        startangle=90,
        counterclock=False,
        pctdistance=0.84,
        wedgeprops={
            "width": 0.30,
            "edgecolor": "white",
            "linewidth": 2.5,
            "alpha": 0.86,
        },
    )
    _inner_wedges, inner_texts = axis.pie(
        inner_values,
        radius=0.68,
        labels=["KAUSTics\n60%", "Sea Undistort\n40%"],
        labeldistance=0.63,
        colors=inner_colors,
        startangle=90,
        counterclock=False,
        wedgeprops={
            "width": 0.34,
            "edgecolor": "white",
            "linewidth": 2.5,
            "alpha": 0.58,
        },
        textprops={"fontweight": "bold", "fontsize": 12},
    )
    for text in outer_auto_texts:
        text.set_fontsize(10)
        text.set_fontweight("bold")
    for text in inner_texts:
        text.set_horizontalalignment("center")

    axis.text(
        0,
        0,
        f"n={total:,}",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
    )
    legend_labels = [
        f"{name}\n{value:,} images ({value / total * 100:.1f}% of total)"
        for name, value in zip(outer_names, outer_values)
    ]
    axis.legend(
        outer_wedges,
        legend_labels,
        title="Outer ring: distortion composition",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        labelspacing=1.25,
        fontsize=11,
        title_fontsize=12,
    )
    axis.set_title(
        "Merged underwater dataset: source and distortion composition\n"
        "Inner ring = dataset source | Outer ring = selected distortion group",
        pad=25,
        fontweight="bold",
        fontsize=18,
    )
    axis.set_aspect("equal")
    figure.subplots_adjust(left=0.03, right=0.72, top=0.88, bottom=0.06)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(str(plot_path), dpi=180, bbox_inches="tight", transparent=False)
    plt.close(figure)
    return plot_path


def print_summary(rows: list[dict[str, str]]) -> None:
    datasets = Counter(row["dataset"] for row in rows)
    kaustics_light = sum(
        row["dataset"] == "KAUSTics" and row["has_light_absorption"] == "true"
        for row in rows
    )
    sea_sun = sum(
        row["dataset"] == "Sea Undistort" and row["has_sun_glint"] == "true"
        for row in rows
    )
    print(f"Total pairs: {len(rows)}")
    print(f"  KAUSTics: {datasets['KAUSTics']}")
    print(f"    Light absorption/color transfer: {kaustics_light}")
    print(f"    Caustics only: {datasets['KAUSTics'] - kaustics_light}")
    print(f"  Sea Undistort: {datasets['Sea Undistort']}")
    print(f"    Sun glint present: {sea_sun}")
    print(f"    Refraction only/no sun glint: {datasets['Sea Undistort'] - sea_sun}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--plot-output", type=Path, default=DEFAULT_PLOT_PATH)
    parser.add_argument(
        "--single-plot-output", type=Path, default=DEFAULT_SINGLE_PLOT_PATH
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the plot from the existing merged manifest.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate pairs and print counts without copying files.",
    )
    args = parser.parse_args()
    data_root = project_path(args.data_root)
    output_root = project_path(args.output_root)
    plot_output = project_path(args.plot_output)
    single_plot_output = project_path(args.single_plot_output)

    if args.plot_only:
        rows = load_manifest(output_root / "manifest.csv")
        print_summary(rows)
        plot_path = plot_distribution(rows, plot_output)
        single_path = plot_single_distribution(rows, single_plot_output)
        print(f"Plot saved to: {display_path(plot_path)}")
        print(
            "Single plot saved to: "
            f"{display_path(single_path)}"
        )
        return

    su_pairs = sea_undistort_pairs(data_root)
    kaustics = kaustics_pairs(data_root)
    validate_counts(su_pairs, kaustics)
    pairs = su_pairs + kaustics
    preview_rows = [
        {
            "dataset": str(pair["dataset"]),
            "has_light_absorption": str(pair["has_light_absorption"]).lower(),
            "has_sun_glint": str(pair["has_sun_glint"]).lower(),
        }
        for pair in pairs
    ]
    print_summary(preview_rows)
    if args.dry_run:
        print("Dry run complete; no files were copied.")
        return

    manifest_path, rows = merge_pairs(pairs, output_root)
    plot_path = plot_distribution(rows, plot_output)
    single_plot_path = plot_single_distribution(rows, single_plot_output)
    print(f"Manifest saved to: {display_path(manifest_path)}")
    print(f"Plot saved to: {display_path(plot_path)}")
    print(f"Single plot saved to: {display_path(single_plot_path)}")


if __name__ == "__main__":
    main()

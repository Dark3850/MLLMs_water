#!/usr/bin/env python3
"""Create reproducible image/prediction/ground-truth comparison grids."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DISTORTION_ORDER = [
    "caustics",
    "refraction",
    "sun_glint",
    "turbidity",
    "light_absorption",
]
SEVERITY_ORDER = ["none", "low", "medium", "high"]
SEVERITY_SCORE = {
    severity: index for index, severity in enumerate(SEVERITY_ORDER)
}
SEVERITY_COLORS = ["#B7B7B7", "#54A24B", "#F2CF5B", "#E45756"]


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def safe_filename(value: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )


def short_model(value: str) -> str:
    normalized = value.rstrip("\\/").replace("\\", "/")
    return normalized.split("/")[-1] or value


def evenly_spaced(values: list[str], count: int) -> list[str]:
    """Select deterministic examples across the complete sorted ID range."""
    if len(values) <= count:
        return values
    indices = [round(index * (len(values) - 1) / (count - 1)) for index in range(count)]
    return [values[index] for index in indices]


def shared_example_ids(
    rows: list[dict[str, Any]], conditions: list[tuple[str, str]], count: int
) -> list[str]:
    images_by_condition: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        key = (str(row["model"]), str(row["prompt_id"]))
        images_by_condition[key].add(str(row["image_id"]))
    common = set.intersection(
        *(images_by_condition[condition] for condition in conditions)
    )
    if not common:
        raise ValueError(
            "No image IDs are shared by every model/prompt condition."
        )
    return evenly_spaced(sorted(common), count)


def save_qualitative_grids(
    rows: list[dict[str, Any]],
    result_path: Path,
    output_dir: Path,
    example_count: int = 4,
) -> list[Path]:
    """Save one four-row image/severity grid for each model and prompt."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.colors import BoundaryNorm, ListedColormap
        from matplotlib.patches import Patch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Qualitative plots require matplotlib, numpy, and Pillow. Run: "
            "python -m pip install -r requirements.txt"
        ) from exc

    if example_count < 1:
        raise ValueError("example_count must be at least 1.")
    conditions = list(
        dict.fromkeys(
            (str(row["model"]), str(row["prompt_id"])) for row in rows
        )
    )
    selected_ids = shared_example_ids(rows, conditions, example_count)
    rows_by_key: dict[
        tuple[str, str, str], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    image_paths: dict[str, Path] = {}
    for row in rows:
        key = (
            str(row["model"]),
            str(row["prompt_id"]),
            str(row["image_id"]),
        )
        rows_by_key[key][str(row["distortion"])] = row
        image_paths[str(row["image_id"])] = project_path(
            Path(str(row["image_path"]))
        )

    color_map = ListedColormap(SEVERITY_COLORS)
    normalizer = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], color_map.N)
    distortion_labels = [
        distortion.replace("_", " ").title()
        for distortion in DISTORTION_ORDER
    ]
    legend_handles = [
        Patch(facecolor=color, label=severity.title())
        for severity, color in zip(SEVERITY_ORDER, SEVERITY_COLORS)
    ]
    output_paths: list[Path] = []

    for model, prompt_id in conditions:
        figure, axes = plt.subplots(
            len(selected_ids),
            2,
            figsize=(14, 3.7 * len(selected_ids)),
            squeeze=False,
            gridspec_kw={"width_ratios": [1.15, 1]},
        )
        for row_index, image_id in enumerate(selected_ids):
            image_axis, severity_axis = axes[row_index]
            image_path = image_paths[image_id]
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as source_image:
                image_axis.imshow(source_image.convert("RGB"))
            image_axis.set_title(f"Image: {image_id}", fontsize=11)
            image_axis.axis("off")

            assessments = rows_by_key[(model, prompt_id, image_id)]
            matrix = np.full((len(DISTORTION_ORDER), 2), np.nan)
            labels = [["Missing", "Missing"] for _ in DISTORTION_ORDER]
            differences: list[int] = []
            for distortion_index, distortion in enumerate(DISTORTION_ORDER):
                assessment = assessments.get(distortion)
                if assessment is None:
                    continue
                actual = str(assessment["gt_severity"])
                predicted = str(assessment["predicted_severity"])
                actual_score = SEVERITY_SCORE[actual]
                predicted_score = SEVERITY_SCORE[predicted]
                matrix[distortion_index] = [actual_score, predicted_score]
                labels[distortion_index] = [actual.title(), predicted.title()]
                differences.append(abs(actual_score - predicted_score))

            severity_axis.imshow(
                np.ma.masked_invalid(matrix),
                cmap=color_map,
                norm=normalizer,
                aspect="auto",
            )
            severity_axis.set_xticks([0, 1], ["Ground truth", "Prediction"])
            severity_axis.set_yticks(
                range(len(DISTORTION_ORDER)), distortion_labels
            )
            severity_axis.set_xticks([-0.5, 0.5, 1.5], minor=True)
            severity_axis.set_yticks(
                [value - 0.5 for value in range(len(DISTORTION_ORDER) + 1)],
                minor=True,
            )
            severity_axis.grid(
                which="minor", color="white", linewidth=2
            )
            severity_axis.tick_params(which="minor", bottom=False, left=False)
            for distortion_index in range(len(DISTORTION_ORDER)):
                for column_index in range(2):
                    score = matrix[distortion_index, column_index]
                    severity_axis.text(
                        column_index,
                        distortion_index,
                        labels[distortion_index][column_index],
                        ha="center",
                        va="center",
                        color="white" if score == 3 else "black",
                        fontweight="bold",
                        fontsize=10,
                    )
            exact = sum(difference == 0 for difference in differences)
            mean_error = (
                sum(differences) / len(differences) if differences else 0.0
            )
            severity_axis.set_title(
                f"Exact: {exact}/{len(DISTORTION_ORDER)} | "
                f"Ordinal MAE: {mean_error:.2f}",
                fontsize=11,
            )

        figure.suptitle(
            "Qualitative severity comparison\n"
            f"Run: {result_path.stem} | Model: {short_model(model)} | "
            f"Prompt: {prompt_id}",
            fontsize=15,
        )
        figure.legend(
            handles=legend_handles,
            title="Severity",
            loc="lower center",
            ncol=4,
            frameon=False,
        )
        figure.text(
            0.5,
            0.025,
            "Examples selected deterministically at even intervals across "
            "the sorted image IDs shared by all prompts.",
            ha="center",
            fontsize=9,
        )
        figure.tight_layout(rect=[0, 0.06, 1, 0.95])
        output_path = output_dir / (
            f"{result_path.stem}_{safe_filename(short_model(model))}_"
            f"{safe_filename(prompt_id)}_qualitative_grid.png"
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        output_paths.append(output_path)

    return output_paths

#!/usr/bin/env python3
"""Tkinter interface for assigning ground-truth distortion severities."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Tuple

import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from PIL import Image, ImageOps, ImageTk

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
DEFAULT_IMAGE_DIR = Path("data/merged/images")
DEFAULT_LABEL_PATH = Path(
    "GT_Interface_Estimation/labels/ground_truth_labels.csv"
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DISTORTIONS = [
    ("caustics", "Caustics"),
    ("refraction", "Refraction"),
    ("sun_glint", "Sun glint"),
    ("turbidity", "Turbidity"),
    ("light_absorption", "Light absorption"),
]
SEVERITIES = ["none", "low", "medium", "high"]
CSV_FIELDS = [
    "image_id",
    "image_path",
    *[name for name, _ in DISTORTIONS],
    "annotator",
    "notes",
    "labeled_at_utc",
]
LabelKey = Tuple[str, str]


def project_path(path: Path) -> Path:
    """Resolve a relative path from the portable repository root."""
    return path if path.is_absolute() else REPO_ROOT / path


def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def label_key(annotator: str, image_path: str) -> LabelKey:
    """Create a case-insensitive annotator/image key."""
    return annotator.strip().casefold(), image_path


def discover_images(image_dir: Path) -> list[Path]:
    """Return supported images recursively in stable relative-path order."""
    image_dir = project_path(image_dir).resolve()
    return sorted(
        (
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.relative_to(image_dir).as_posix().lower(),
    )


def load_labels(csv_path: Path) -> dict[LabelKey, dict[str, str]]:
    """Load labels keyed by annotator and relative image path."""
    csv_path = project_path(csv_path)
    labels: dict[LabelKey, dict[str, str]] = {}
    if not csv_path.exists():
        return labels
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "image_path" not in reader.fieldnames:
            raise ValueError(f"CSV is missing the 'image_path' column: {csv_path}")
        for row in reader:
            image_path = (row.get("image_path") or "").strip()
            if image_path:
                annotator = (row.get("annotator") or "").strip()
                labels[label_key(annotator, image_path)] = {
                    field: row.get(field, "") for field in CSV_FIELDS
                }
    return labels


def write_labels_atomic(
    csv_path: Path, labels: dict[LabelKey, dict[str, str]]
) -> None:
    """Atomically rewrite the CSV so an interrupted save cannot corrupt it."""
    csv_path = project_path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for key in sorted(labels):
            writer.writerow(
                {field: labels[key].get(field, "") for field in CSV_FIELDS}
            )
    os.replace(str(temporary_path), str(csv_path))


def record_is_complete(record: dict[str, str] | None) -> bool:
    if not record:
        return False
    return all(record.get(name) in SEVERITIES for name, _ in DISTORTIONS)


class GroundTruthApp:
    def __init__(
        self,
        root: tk.Tk,
        image_dir: Path | None,
        labels_path: Path,
        annotator: str,
    ) -> None:
        self.root = root
        self.root.title("Ground Truth Distortion Severity Annotation")
        self.root.geometry("1420x860")
        self.root.minsize(1050, 680)

        self.image_dir: Path | None = None
        self.labels_path = project_path(labels_path).resolve()
        self.images: list[Path] = []
        self.labels: dict[LabelKey, dict[str, str]] = {}
        self.current_index = 0
        self.original_image: Image.Image | None = None
        self.photo_image: ImageTk.PhotoImage | None = None
        self.render_job: str | None = None
        self.dirty = False
        self.loading_form = False

        self.severity_vars = {
            name: tk.StringVar(value="") for name, _ in DISTORTIONS
        }
        self.annotator = annotator.strip()
        self.annotator_var = tk.StringVar(value=self.annotator)
        self.folder_var = tk.StringVar(value="No image folder selected")
        self.csv_var = tk.StringVar(value=display_path(self.labels_path))
        self.image_name_var = tk.StringVar(value="Select an image folder to begin")
        self.progress_var = tk.StringVar(value="0 / 0")
        self.status_var = tk.StringVar(value="Ready")

        self._configure_style()
        self._build_interface()
        self._bind_shortcuts()
        self._load_label_file(self.labels_path)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        if image_dir is not None:
            self.load_image_directory(image_dir)
        else:
            self.root.after(100, self.choose_image_directory)

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        style.configure("Title.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Section.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Severity.TRadiobutton", padding=(5, 7))

    def _build_interface(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(12, 10))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        ttk.Label(header, text="Ground Truth Labeling", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 18)
        )
        ttk.Label(header, textvariable=self.image_name_var).grid(
            row=0, column=1, sticky="w"
        )
        ttk.Label(header, textvariable=self.progress_var).grid(
            row=0, column=2, sticky="e", padx=(12, 0)
        )

        main = ttk.Panedwindow(self.root, orient=tk.HORIZONTAL)
        main.grid(row=1, column=0, sticky="nsew", padx=12)

        image_frame = ttk.Frame(main, padding=5)
        image_frame.columnconfigure(0, weight=1)
        image_frame.rowconfigure(0, weight=1)
        self.image_canvas = tk.Canvas(
            image_frame,
            background="#202124",
            highlightthickness=1,
            highlightbackground="#555555",
        )
        self.image_canvas.grid(row=0, column=0, sticky="nsew")
        self.image_canvas.bind("<Configure>", self._schedule_image_render)
        main.add(image_frame, weight=3)

        controls = ttk.Frame(main, padding=(18, 8))
        controls.columnconfigure(0, weight=1)
        main.add(controls, weight=2)

        ttk.Label(controls, text="Severity labels", style="Title.TLabel").grid(
            row=0, column=0, sticky="w", pady=(0, 4)
        )
        ttk.Label(
            controls,
            text="Select exactly one severity for every distortion.",
        ).grid(row=1, column=0, sticky="w", pady=(0, 12))

        severity_frame = ttk.LabelFrame(controls, text="Distortions", padding=10)
        severity_frame.grid(row=2, column=0, sticky="ew")
        for column, severity in enumerate(SEVERITIES, start=1):
            ttk.Label(
                severity_frame, text=severity.title(), style="Section.TLabel"
            ).grid(row=0, column=column, padx=7, pady=(0, 5))

        for row, (name, label) in enumerate(DISTORTIONS, start=1):
            ttk.Label(severity_frame, text=label, style="Section.TLabel").grid(
                row=row, column=0, sticky="w", padx=(0, 12), pady=3
            )
            for column, severity in enumerate(SEVERITIES, start=1):
                button = ttk.Radiobutton(
                    severity_frame,
                    variable=self.severity_vars[name],
                    value=severity,
                    style="Severity.TRadiobutton",
                    command=self._mark_dirty,
                )
                button.grid(row=row, column=column, padx=9, pady=3)

        ttk.Button(
            severity_frame, text="Clear choices", command=self.clear_choices
        ).grid(row=len(DISTORTIONS) + 1, column=0, columnspan=5, pady=(8, 0))

        metadata = ttk.LabelFrame(controls, text="Annotation metadata", padding=10)
        metadata.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        metadata.columnconfigure(1, weight=1)
        ttk.Label(metadata, text="Annotator").grid(row=0, column=0, sticky="w")
        ttk.Label(
            metadata,
            textvariable=self.annotator_var,
            style="Section.TLabel",
        ).grid(row=0, column=1, sticky="w", padx=(8, 0))
        ttk.Label(metadata, text="Notes").grid(
            row=1, column=0, sticky="nw", pady=(8, 0)
        )
        self.notes_text = tk.Text(metadata, height=5, wrap="word", undo=True)
        self.notes_text.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=(8, 0))
        self.notes_text.bind("<<Modified>>", self._notes_modified)

        navigation = ttk.Frame(controls)
        navigation.grid(row=4, column=0, sticky="ew", pady=(14, 0))
        for column in range(4):
            navigation.columnconfigure(column, weight=1)
        ttk.Button(navigation, text="Previous", command=self.previous_image).grid(
            row=0, column=0, sticky="ew", padx=(0, 4)
        )
        ttk.Button(navigation, text="Skip", command=self.next_image).grid(
            row=0, column=1, sticky="ew", padx=4
        )
        ttk.Button(navigation, text="Save", command=self.save_current).grid(
            row=0, column=2, sticky="ew", padx=4
        )
        ttk.Button(
            navigation,
            text="Save && Next",
            command=lambda: self.save_current(advance=True),
        ).grid(row=0, column=3, sticky="ew", padx=(4, 0))

        files = ttk.LabelFrame(controls, text="Session files", padding=10)
        files.grid(row=5, column=0, sticky="ew", pady=(14, 0))
        files.columnconfigure(1, weight=1)
        ttk.Button(
            files, text="Choose image folder", command=self.choose_image_directory
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(files, textvariable=self.folder_var, wraplength=430).grid(
            row=0, column=1, sticky="w", padx=(8, 0)
        )
        ttk.Button(files, text="Choose labels CSV", command=self.choose_label_file).grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        ttk.Label(files, textvariable=self.csv_var, wraplength=430).grid(
            row=1, column=1, sticky="w", padx=(8, 0), pady=(8, 0)
        )

        footer = ttk.Frame(self.root, padding=(12, 8))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status_var).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            footer,
            text="Ctrl+S Save | Ctrl+Enter Save & Next | Alt+Left/Right Navigate",
        ).grid(row=0, column=1, sticky="e")

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Control-s>", lambda _event: self.save_current())
        self.root.bind(
            "<Control-Return>", lambda _event: self.save_current(advance=True)
        )
        self.root.bind("<Alt-Left>", lambda _event: self.previous_image())
        self.root.bind("<Alt-Right>", lambda _event: self.next_image())

    def _notes_modified(self, _event: tk.Event[Any]) -> None:
        if self.notes_text.edit_modified():
            if not self.loading_form:
                self.dirty = True
            self.notes_text.edit_modified(False)

    def _mark_dirty(self) -> None:
        if not self.loading_form:
            self.dirty = True

    def _load_label_file(self, csv_path: Path) -> None:
        csv_path = project_path(csv_path).resolve()
        try:
            self.labels = load_labels(csv_path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot load labels", str(exc))
            self.labels = {}
        self.labels_path = csv_path
        self.csv_var.set(display_path(self.labels_path))

    def choose_label_file(self) -> None:
        if not self._confirm_discard_changes():
            return
        selected = filedialog.asksaveasfilename(
            title="Choose or create a ground-truth CSV",
            initialdir=str(self.labels_path.parent),
            initialfile=self.labels_path.name,
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not selected:
            return
        self._load_label_file(Path(selected))
        self._resume_or_load_current()

    def choose_image_directory(self) -> None:
        if not self._confirm_discard_changes():
            return
        selected = filedialog.askdirectory(
            title="Choose the folder containing images",
            initialdir=str(self.image_dir or project_path(DEFAULT_IMAGE_DIR)),
        )
        if selected:
            self.load_image_directory(Path(selected))

    def load_image_directory(self, image_dir: Path) -> None:
        if not image_dir.is_dir():
            messagebox.showerror(
                "Invalid folder",
                f"Folder not found:\n{display_path(project_path(image_dir))}",
            )
            return
        resolved_image_dir = project_path(image_dir).resolve()
        images = discover_images(resolved_image_dir)
        if not images:
            messagebox.showwarning(
                "No images",
                "No supported images were found in:\n"
                f"{display_path(resolved_image_dir)}",
            )
            return
        self.image_dir = resolved_image_dir
        self.images = images
        self.folder_var.set(display_path(self.image_dir))
        self._resume_or_load_current()

    def _resume_or_load_current(self) -> None:
        if not self.images or self.image_dir is None:
            self._update_progress()
            return
        self.current_index = 0
        for index, path in enumerate(self.images):
            key = path.relative_to(self.image_dir).as_posix()
            if not record_is_complete(
                self.labels.get(label_key(self.annotator, key))
            ):
                self.current_index = index
                break
        self.load_current_image()

    def _current_key(self) -> str:
        if self.image_dir is None or not self.images:
            return ""
        return self.images[self.current_index].relative_to(self.image_dir).as_posix()

    def load_current_image(self) -> None:
        if not self.images:
            return
        path = self.images[self.current_index]
        key = self._current_key()
        self.image_name_var.set(key)
        self.loading_form = True
        record = self.labels.get(label_key(self.annotator, key), {})
        for name, _ in DISTORTIONS:
            value = record.get(name, "")
            self.severity_vars[name].set(value if value in SEVERITIES else "")
        self.notes_text.delete("1.0", "end")
        self.notes_text.insert("1.0", record.get("notes", ""))
        self.notes_text.edit_modified(False)
        self.loading_form = False
        self.dirty = False

        try:
            with Image.open(str(path)) as source:
                self.original_image = ImageOps.exif_transpose(source).convert("RGB")
            self.status_var.set(f"Loaded {key}")
            self._render_image()
        except (OSError, ValueError) as exc:
            self.original_image = None
            self.image_canvas.delete("all")
            self.image_canvas.create_text(
                self.image_canvas.winfo_width() // 2,
                self.image_canvas.winfo_height() // 2,
                text=f"Cannot display image:\n{exc}",
                fill="white",
                justify="center",
            )
            self.status_var.set(f"Image load error: {exc}")
        self._update_progress()

    def _schedule_image_render(self, _event: tk.Event[Any]) -> None:
        if self.render_job is not None:
            self.root.after_cancel(self.render_job)
        self.render_job = self.root.after(100, self._render_image)

    def _render_image(self) -> None:
        self.render_job = None
        if self.original_image is None:
            return
        width = max(self.image_canvas.winfo_width() - 20, 100)
        height = max(self.image_canvas.winfo_height() - 20, 100)
        display = self.original_image.copy()
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        display.thumbnail((width, height), resampling)
        self.photo_image = ImageTk.PhotoImage(display)
        self.image_canvas.delete("all")
        self.image_canvas.create_image(
            self.image_canvas.winfo_width() // 2,
            self.image_canvas.winfo_height() // 2,
            image=self.photo_image,
            anchor="center",
        )

    def clear_choices(self) -> None:
        for variable in self.severity_vars.values():
            variable.set("")
        self._mark_dirty()

    def save_current(self, advance: bool = False) -> bool:
        if not self.images or self.image_dir is None:
            messagebox.showinfo("No image", "Choose an image folder first.")
            return False
        missing = [
            label
            for name, label in DISTORTIONS
            if self.severity_vars[name].get() not in SEVERITIES
        ]
        if missing:
            messagebox.showwarning(
                "Incomplete labels",
                "Choose a severity for:\n- " + "\n- ".join(missing),
            )
            return False

        path = self.images[self.current_index]
        key = self._current_key()
        record = {
            "image_id": path.stem,
            "image_path": key,
            **{name: self.severity_vars[name].get() for name, _ in DISTORTIONS},
            "annotator": self.annotator,
            "notes": self.notes_text.get("1.0", "end-1c").strip(),
            "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.labels[label_key(self.annotator, key)] = record
        try:
            write_labels_atomic(self.labels_path, self.labels)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return False
        self.dirty = False
        self.status_var.set(f"Saved {key} to {self.labels_path.name}")
        self._update_progress()
        if advance:
            if self.current_index < len(self.images) - 1:
                self.current_index += 1
                self.load_current_image()
            else:
                messagebox.showinfo("Complete", "You reached the final image.")
        return True

    def _confirm_discard_changes(self) -> bool:
        if not self.dirty:
            return True
        return messagebox.askyesno(
            "Unsaved changes",
            "Discard the unsaved changes for the current image?",
        )

    def previous_image(self) -> None:
        if not self.images or not self._confirm_discard_changes():
            return
        if self.current_index > 0:
            self.current_index -= 1
            self.load_current_image()

    def next_image(self) -> None:
        if not self.images or not self._confirm_discard_changes():
            return
        if self.current_index < len(self.images) - 1:
            self.current_index += 1
            self.load_current_image()

    def _update_progress(self) -> None:
        if not self.images or self.image_dir is None:
            self.progress_var.set("0 / 0")
            return
        labeled = sum(
            record_is_complete(
                self.labels.get(
                    label_key(
                        self.annotator,
                        path.relative_to(self.image_dir).as_posix(),
                    )
                )
            )
            for path in self.images
        )
        self.progress_var.set(
            f"Image {self.current_index + 1}/{len(self.images)} | "
            f"Labeled {labeled}/{len(self.images)}"
        )

    def _on_close(self) -> None:
        if self._confirm_discard_changes():
            self.root.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=DEFAULT_IMAGE_DIR,
        help="Folder of images to label (default: %(default)s).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABEL_PATH,
        help="CSV to create or resume (default: %(default)s).",
    )
    parser.add_argument(
        "--annotator",
        default="",
        help="Optional initial value for the required annotator-name dialog.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(
            "Tk could not start. On Windows, rerun the Python installer and "
            "enable 'tcl/tk and IDLE'."
        ) from exc
    root.withdraw()
    initial_annotator = args.annotator
    while True:
        annotator = simpledialog.askstring(
            "Annotator identification",
            "Enter your annotator name or ID:\n"
            "Progress will be tracked separately under this name.",
            initialvalue=initial_annotator,
            parent=root,
        )
        if annotator is None:
            root.destroy()
            return
        annotator = annotator.strip()
        if annotator:
            break
        messagebox.showerror(
            "Annotator required",
            "An annotator name or ID is required.",
            parent=root,
        )
        initial_annotator = ""
    root.deiconify()
    GroundTruthApp(root, args.image_dir, args.labels, annotator)
    root.mainloop()


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)

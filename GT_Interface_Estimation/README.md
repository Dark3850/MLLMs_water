# Ground Truth Interface Estimation

This Tkinter application supports manual severity labeling of large image
collections. It displays one image at a time and records one of four severity
levels for each distortion:

- `none`
- `low`
- `medium`
- `high`

The five distortion types are caustics, refraction, sun glint, turbidity, and
light absorption.

## Folder layout

```text
GT_Interface_Estimation/
|-- annotate_ground_truth.py
|-- labels/
|   `-- ground_truth_labels.csv   Created after the first save
|-- README.md
`-- requirements.txt
```

The prepared 1,000-image annotation pool is in `data/merged/images/`. You can
also select any external folder; the interface searches it recursively.

## Installation

From the repository root:

```powershell
python -m pip install -r GT_Interface_Estimation/requirements.txt
```

Tkinter is included with the standard Windows Python installer; it is not a pip
package. If Tkinter is missing, rerun the Python installer, choose **Modify**,
and enable **tcl/tk and IDLE**.

## Start labeling

Open the interface. It loads `data/merged/images/` by default, and you can
choose another folder from the interface if needed:

```powershell
python GT_Interface_Estimation/annotate_ground_truth.py
```

Or provide the image directory and label file explicitly. `--annotator` only
prefills the required confirmation dialog; the identity is still confirmed at
every launch:

```powershell
python GT_Interface_Estimation/annotate_ground_truth.py `
  --image-dir data/merged/images `
  --labels GT_Interface_Estimation/labels/ground_truth_labels.csv `
  --annotator "Your Name"
```

## Workflow

1. Inspect the displayed image.
2. Select exactly one severity for every distortion.
3. Optionally enter notes.
4. Select **Save & Next**.

The application asks for an annotator name or ID every time it opens. The CSV
is keyed by both annotator and image path, so three annotators can label the
same image without overwriting or skipping one another. Each annotator's
progress and resume position are calculated independently.

The CSV is updated atomically after every saved image. Closing and reopening
the application resumes at the first image that the current annotator has not
completely labeled. Existing annotations for that annotator can be revisited
with **Previous** and **Skip** and saved again after correction.

Navigation shortcuts:

| Shortcut | Action |
|---|---|
| `Ctrl+S` | Save current image |
| `Ctrl+Enter` | Save and advance |
| `Alt+Left` | Previous image |
| `Alt+Right` | Next image without saving |

Unsaved changes trigger a confirmation before navigation or exit.

## CSV format

Each annotator-image pair occupies one row. With three annotators, a completely
labeled 1,000-image pool contains 3,000 rows. `image_path` is stored relative to
the selected image directory, so the dataset can be moved without invalidating
labels.

```text
image_id,image_path,caustics,refraction,sun_glint,turbidity,light_absorption,annotator,notes
```

The released label files are UTF-8 CSV with the three original annotator IDs
pseudonymized as `1`, `2`, and `3`; annotation timestamps have been removed.
The combination of `annotator` and `image_path` is the unique annotation key.
The collection interface may record timestamps in *new local* CSVs, so run the
privacy step before sharing any newly collected labels.

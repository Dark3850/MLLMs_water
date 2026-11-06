#!/usr/bin/env python3
"""Visualize all frozen best-case diagnostics without rerunning or reselecting.

Each page: Input/Restored/GT rows, RGB/SAM/SIFT columns. SIFT marginals
show coordinate-bin counts, sharing bin edges and count limits within a case.
SAM colors distinguish masks locally; they are not semantic class labels.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
import seaborn as sns

from build_restoration_extension import MODELS, sha256

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
OUT = PAPER / 'generated/downstream_diagnostics'
FIG = PAPER / 'figures/downstream_gallery'
VARIANTS = [('Input', 'source_path'), ('Restored', 'restored_path'), ('GT', 'reference_path')]


def load_asset(path, size, protocol, cache_dir=None):
    cache_dir = OUT/'cache' if cache_dir is None else Path(cache_dir)
    digest = sha256(ROOT / path)
    key = hashlib.sha256((digest + str(size)
                         + json.dumps(protocol['sam_params'], sort_keys=True)
                         + json.dumps(protocol['sift_params'], sort_keys=True)).encode()).hexdigest()
    meta = json.loads((cache_dir / (key + '.json')).read_text())
    assert meta['sha256'] == digest and tuple(meta['analysis_size']) == size
    with Image.open(ROOT / path) as im:
        im = im.convert('RGB')
        if im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        rgb = np.asarray(im)
    with np.load(cache_dir / (key + '.npz')) as cache:
        xy = cache['xy'].copy()
        masks = np.unpackbits(cache['masks'], axis=1, count=size[0]*size[1])
        masks = masks.reshape((-1, size[1], size[0])).astype(bool)
    assert len(xy) == meta['sift_count'] and len(masks) == meta['sam_mask_count']
    return rgb, xy, masks, meta


def segmentation(rgb, masks):
    # Largest first, so overlapping small masks remain visible. Deterministic
    # permuted viridis colors avoid spatially adjacent, near-identical colors.
    result = rgb.astype(np.float32) / 255
    order = np.argsort(-masks.sum(axis=(1, 2)), kind='stable')
    for j, k in enumerate(order):
        color = np.asarray(plt.get_cmap('viridis')(.08 + .84*((j*.61803398875) % 1)))[:3]
        result[masks[k]] = .48*(rgb[masks[k]]/255.) + .52*color
    return result


def case_figure(row, assets):
    w, h = assets[0][3]['analysis_size']
    color = plt.get_cmap('viridis')(.73)
    bins_x, bins_y = np.linspace(0, w, 21), np.linspace(0, h, 21)
    maximum = max([1] + [int(np.histogram(a[1][:, d], bins=b)[0].max())
                         for a in assets for d, b in [(0, bins_x), (1, bins_y)]])
    fig = plt.figure(figsize=(8.3, 9.6))
    # Keep panels square and show the entire GT canvas (no crop/stretch).
    side, gap_x, gap_y, margin = .258, .037, .065, .037
    panel_height = side*8.3/9.6
    x0, ytop = .064, .880
    headings = ['RGB image', 'SAM segmentation', 'SIFT + spatial distribution']
    for c, heading in enumerate(headings):
        fig.text(x0+c*(side+gap_x)+side/2, .932, heading,
                 ha='center', fontsize=10, fontweight='bold')
    for r, ((variant, _), (rgb, xy, masks, info)) in enumerate(zip(VARIANTS, assets)):
        y = ytop-panel_height-r*(panel_height+gap_y)
        for c in range(3):
            x = x0+c*(side+gap_x)
            ax = fig.add_axes([x, y, side, panel_height])
            ax.imshow(segmentation(rgb, masks) if c == 1 else rgb,
                      extent=(0, w, h, 0), interpolation='nearest')
            ax.set_xlim(0, w); ax.set_ylim(h, 0); ax.set_aspect('equal')
            ax.set_axis_off()
            if c == 0:
                ax.text(-.07, .5, variant, transform=ax.transAxes, ha='right',
                        va='center', rotation=90, fontsize=10, fontweight='bold')
            if c == 2:
                ax.scatter(xy[:, 0], xy[:, 1], s=2.0, color=color,
                           linewidths=0, alpha=.8, rasterized=True)
                # Draw after aspect adjustment so marginals align with the image.
                fig.canvas.draw()
                box = ax.get_position()
                top = fig.add_axes([box.x0, box.y1+.003, box.width, margin])
                right = fig.add_axes([box.x1+.003, box.y0, margin, box.height])
                if len(xy):
                    sns.histplot(x=xy[:, 0], bins=bins_x, stat='count', color=color,
                                 alpha=.65, edgecolor=None, ax=top)
                    sns.histplot(y=xy[:, 1], bins=bins_y, stat='count', color=color,
                                 alpha=.65, edgecolor=None, ax=right)
                top.set(xlim=(0, w), ylim=(0, maximum*1.05))
                right.set(ylim=(h, 0), xlim=(0, maximum*1.05))
                top.set_axis_off(); right.set_axis_off()
            if c > 0:
                n = info['sam_mask_count'] if c == 1 else info['sift_count']
                ax.text(.025, .025, f'n = {n:,}', transform=ax.transAxes,
                        va='bottom', ha='left', fontsize=8, color='white',
                        bbox=dict(facecolor='black', alpha=.55, edgecolor='none', pad=2))
    fig.suptitle(f"{row.model} | {row.dataset} | selected rank {int(row['rank'])}",
                 y=.99, fontsize=12, fontweight='bold')
    fig.text(.5, .956, f"Image {row.image_id}  |  {row.prompt_id.split('_')[0]}  |  "
             f"SSIM gain {row.ssim_improvement:+.3f}", ha='center', fontsize=9)
    fig.text(.5, .025, 'Same GT grid; no crop. SIFT: all detections; 20-bin x/y marginals, shared count scale within this page.\n'
             'SAM: overlapping mask overlays, not semantic classes. Colors do not identify corresponding objects.\n'
             'Evaluation-selected best cases per model; not a matched or representative model comparison.',
             ha='center', va='bottom', fontsize=7, linespacing=1.5)
    return fig


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((OUT/'protocol.json').read_text())
    complete = json.loads((OUT/'complete.json').read_text())
    selection = PAPER/'generated/dataset_analysis/downstream_selection.csv'
    assert sha256(selection) == protocol['selection_sha256']
    assert sha256(OUT/'diagnostics.csv') == complete['metrics_sha256']
    manifest = pd.read_csv(selection)
    diagnostics = pd.read_csv(OUT/'diagnostics.csv')
    assert len(manifest) == 42 and manifest.groupby(['model', 'dataset']).size().eq(3).all()
    plt.rcParams.update({'font.family':'DejaVu Sans', 'pdf.fonttype':42, 'font.size':8})
    pages = []
    atlas = FIG/'downstream_image_gallery.pdf'
    with PdfPages(atlas) as pdf:
        pdf.infodict()['Title'] = 'Frozen best-case restoration: RGB, SAM and SIFT image gallery'
        for model, *_ in MODELS:
            for dataset in ['KAUSTics', 'Sea-Undistort']:
                for _, row in manifest.loc[(manifest.model == model) & (manifest.dataset == dataset)].sort_values('rank').iterrows():
                    with Image.open(ROOT/row.reference_path) as im:
                        size = im.size
                    assets = [load_asset(row[field], size, protocol) for _, field in VARIANTS]
                    for (variant, _), asset in zip(VARIANTS, assets):
                        expected = diagnostics.loc[(diagnostics.model == model) & (diagnostics.image_id == row.image_id) & (diagnostics.variant == variant)]
                        assert len(expected) == 1
                        assert int(expected.iloc[0].sift_count) == len(asset[1])
                        assert int(expected.iloc[0].sam_mask_count) == len(asset[2])
                    fig = case_figure(row, assets)
                    pdf.savefig(fig, dpi=220)
                    # Two full-resolution previews; all 42 cases remain in the PDF.
                    if model == MODELS[0][0] and row['rank'] == 1:
                        fig.savefig(FIG/f'preview_{dataset}.png', dpi=300)
                    plt.close(fig)
                    pages.append(dict(page=len(pages)+1, model=model, dataset=dataset,
                                      image_id=row.image_id, rank=int(row['rank']), prompt_id=row.prompt_id))
                    print(f"Page {len(pages)}/42: {model} {dataset} {row.image_id}", flush=True)
    # Compress only the display PDF; original RGB, detection caches, and the
    # lossless PNG previews are untouched. Text and histograms stay vector.
    optimized = atlas.with_suffix('.optimized.pdf')
    with pymupdf.open(atlas) as document:
        assert len(document) == 42
        document.rewrite_images(quality=92, bitonal=False)
        document.save(optimized, garbage=4, deflate=True)
    optimized.replace(atlas)
    pd.DataFrame(pages).to_csv(OUT/'image_gallery_index.csv', index=False)
    (OUT/'image_gallery_provenance.json').write_text(json.dumps(dict(
        selection_sha256=sha256(selection), metrics_sha256=sha256(OUT/'diagnostics.csv'),
        gallery_sha256=sha256(atlas), pages=len(pages), variants_per_page=3,
        palette='viridis', sam_overlay_alpha=.52, sift_bins=20,
        sift_marginal_scale='Shared absolute count limits across all variants and both axes within each case.',
        inference_rerun=False, display_dpi=220, display_jpeg_quality=92), indent=2))
    print(atlas, flush=True)


if __name__ == '__main__':
    main()

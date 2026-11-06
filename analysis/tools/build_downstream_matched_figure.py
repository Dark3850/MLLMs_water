#!/usr/bin/env python3
"""Matched, user-specified images; frozen R0/repeat-1 outputs from every model."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pymupdf
import seaborn as sns
from build_restoration_extension import MODELS, PROMPTS, sha256
from build_downstream_image_gallery import load_asset, segmentation

PAPER=Path(__file__).resolve().parents[1]
ROOT=PAPER.parent
OUT=PAPER/'generated/downstream_matched'
CACHE=PAPER/'generated/downstream_diagnostics/cache'
CASES=[('0277_s','Sea-Undistort'),('0467_k','KAUSTics')]
PROMPT=PROMPTS[0]


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[]; hashes={}; cohorts=[]
    for model,run,_ in MODELS:
        frame=pd.read_csv(ROOT/'results/evaluation/restoration'/run/'restoration_metrics_per_image.csv')
        frame=frame.loc[(frame.variant_type=='restored')&(frame.prompt_id==PROMPT)]
        cohorts.append(set(frame.image_id))
        for image_id,dataset in CASES:
            chosen=frame.loc[frame.image_id==image_id]
            assert len(chosen)==1, (model,image_id)
            r=chosen.iloc[0]
            source=frame.loc[frame.image_id==image_id].iloc[0].source_path
            for variant,path in [('Input',source),('GT',r.reference_path)]:
                digest=sha256(ROOT/path)
                key=(image_id,variant)
                assert key not in hashes or hashes[key]==digest, (model,key,'Unmatched pixels')
                hashes[key]=digest
            assert (ROOT/r.image_path).is_file()
            rows.append(dict(model=model,run=run,dataset=dataset,rank=1,image_id=image_id,
                             prompt_id=PROMPT,ssim_improvement=r.ssim_improvement,
                             restored_path=r.image_path,reference_path=r.reference_path,source_path=source))
    manifest=pd.DataFrame(rows)
    assert len(manifest)==14 and manifest.groupby('image_id').size().eq(7).all()
    manifest.to_csv(OUT/'selection.csv',index=False)
    (OUT/'selection_audit.json').write_text(json.dumps(dict(
        selected_by='User specified 0277_s and 0467_k; fixed R0 for all models; primary repeat 1.',
        selection_sha256=sha256(OUT/'selection.csv'),source_and_gt_identical_across_models=True,
        image_hashes=[dict(image_id=k[0],variant=k[1],sha256=v) for k,v in hashes.items()],
        all_model_intersection_size=len(set.intersection(*cohorts))),indent=2))
    print(manifest[['model','image_id','prompt_id']].to_string(index=False),flush=True)


def plot():
    manifest=pd.read_csv(OUT/'selection.csv')
    protocol=json.loads((OUT/'protocol.json').read_text())
    complete=json.loads((OUT/'complete.json').read_text())
    metrics=pd.read_csv(OUT/'diagnostics.csv')
    assert sha256(OUT/'selection.csv')==protocol['selection_sha256']
    assert sha256(OUT/'diagnostics.csv')==complete['metrics_sha256']
    assert len(metrics)==42 and len(manifest)==14
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':6})
    fig=plt.figure(figsize=(7.16,4.3))
    labels=['Reference','Input','BAGEL','InternVL-U','Mammoth\nModa2','S1-Omni-\nImage','SenseNova-\nU1','InstructIR','PromptFix']
    x0,side_x,gap=.045,.094,.010
    side_y=side_x*7.16/4.3
    color=plt.get_cmap('viridis')(.73)
    panel_records=[]
    for c,label in enumerate(labels):
        fig.text(x0+c*(side_x+gap)+side_x/2,.953,label,ha='center',va='center',fontsize=6,fontweight='bold',linespacing=1.1)
    for case_index,(image_id,dataset) in enumerate(CASES):
        group=manifest.loc[manifest.image_id==image_id].set_index('model')
        first=group.loc[MODELS[0][0]]
        with Image.open(ROOT/first.reference_path) as im: size=im.size
        paths=[first.reference_path,first.source_path]+[group.loc[m[0]].restored_path for m in MODELS]
        assets=[load_asset(p,size,protocol,CACHE) for p in paths]
        w,h=size; bins_x=np.linspace(0,w,21); bins_y=np.linspace(0,h,21)
        maximum=max([1]+[int(np.histogram(a[1][:,d],bins=b)[0].max())
                         for a in assets for d,b in [(0,bins_x),(1,bins_y)]])
        fig.text(.505,.909 if case_index==0 else .466,f'{dataset} — {image_id}',
                 ha='center',va='center',fontsize=7,fontweight='bold')
        for method in range(2):
            top=[.870,.665,.425,.220][2*case_index+method]
            y=top-side_y
            fig.text(x0-.008,y+side_y/2,'SAM' if method==0 else 'SIFT',ha='center',va='center',
                     rotation=90,fontsize=6,fontweight='bold')
            for c,(rgb,xy,masks,info) in enumerate(assets):
                x=x0+c*(side_x+gap)
                ax=fig.add_axes([x,y,side_x,side_y])
                ax.imshow(segmentation(rgb,masks) if method==0 else rgb,extent=(0,w,h,0),interpolation='nearest')
                ax.set(xlim=(0,w),ylim=(h,0)); ax.set_aspect('equal'); ax.set_axis_off()
                count=len(masks) if method==0 else len(xy)
                ax.text(.025,.025,f'n={count:,}',transform=ax.transAxes,ha='left',va='bottom',
                        fontsize=5.6,color='white',bbox=dict(facecolor='black',alpha=.65,edgecolor='none',pad=1.1),zorder=6)
                if method==1:
                    # Enlarged relative to the image, but scaled to these
                    # narrow panels: a 2-pt² gallery marker is ~0.19 pt² here.
                    # Keeping 2 pt² at this scale would completely hide imagery.
                    ax.scatter(xy[:,0],xy[:,1],s=.25,color=color,alpha=.65,linewidths=0,rasterized=True)
                    fig.canvas.draw(); box=ax.get_position()
                    marginal_top=fig.add_axes([box.x0,box.y1+.002,box.width,.023])
                    marginal_right=fig.add_axes([box.x1+.001,box.y0,.007,box.height])
                    if len(xy):
                        sns.histplot(x=xy[:,0],bins=bins_x,stat='count',color=color,alpha=.65,edgecolor=None,ax=marginal_top)
                        sns.histplot(y=xy[:,1],bins=bins_y,stat='count',color=color,alpha=.65,edgecolor=None,ax=marginal_right)
                    marginal_top.set(xlim=(0,w),ylim=(0,maximum*1.05))
                    marginal_right.set(ylim=(h,0),xlim=(0,maximum*1.05))
                    marginal_top.set_axis_off(); marginal_right.set_axis_off()
                panel_records.append(dict(image_id=image_id,dataset=dataset,column=labels[c].replace('\n',''),
                                          method='SAM' if method==0 else 'SIFT',count=count,path=paths[c]))
    for ext in ['pdf','png']:
        fig.savefig(PAPER/'figures'/f'downstream_matched_examples.{ext}',dpi=300,bbox_inches='tight',pad_inches=.025)
    plt.close(fig)
    figure_path=PAPER/'figures/downstream_matched_examples.pdf'
    optimized=figure_path.with_suffix('.optimized.pdf')
    with pymupdf.open(figure_path) as doc:
        doc.rewrite_images(quality=95,bitonal=False)
        doc.save(optimized,garbage=4,deflate=True)
    optimized.replace(figure_path)
    panels=pd.DataFrame(panel_records)
    assert len(panels)==36
    for row in panels.itertuples(index=False):
        values=metrics.loc[(metrics.image_id==row.image_id)&(metrics.path==row.path),
                           'sam_mask_count' if row.method=='SAM' else 'sift_count']
        assert len(values)>0 and values.eq(row.count).all()
    panels.to_csv(OUT/'figure_panel_counts.csv',index=False)
    (OUT/'figure_provenance.json').write_text(json.dumps(dict(
        selection_sha256=sha256(OUT/'selection.csv'),metrics_sha256=sha256(OUT/'diagnostics.csv'),
        figure_sha256=sha256(PAPER/'figures/downstream_matched_examples.pdf'),
        prompt=PROMPT,repeat=1,sift_marker_area_pt2=.25,sift_marker_alpha=.65,sift_histogram_bins=20,
        histogram_scale='Shared absolute count scale across all nine columns and both axes within each image.',
        palette='viridis',panels=36,display_dpi=300,display_jpeg_quality=95),indent=2))
    print('Matched figure complete: 36 panels; all counts checked.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--prepare-only',action='store_true'); args=parser.parse_args()
    if args.prepare_only: prepare()
    else: plot()

#!/usr/bin/env python3
"""Frozen SIFT/SAM diagnostics for evaluation-selected best-case restorations.

Raw keypoint/mask counts are not object truth or scientific-product accuracy.
Outputs are resized to the paired reference grid; inputs and GT are evaluated
by exactly the same pipeline. Never selects examples using diagnostic scores.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

PAPER=Path(__file__).resolve().parents[1]
ROOT=PAPER.parent
OUT=PAPER/'generated/downstream_diagnostics'
CHECKPOINT=ROOT/'models/downstream-sam/sam_vit_b_01ec64.pth'
CHECKPOINT_SHA='ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912'
SAM_COMMIT='dca509fe793f601edb92606367a655c15ac00fdf'
SAM_PARAMS=dict(points_per_side=32,points_per_batch=16,pred_iou_thresh=.88,stability_score_thresh=.95,
                stability_score_offset=1.0,box_nms_thresh=.7,crop_n_layers=0,crop_nms_thresh=.7,
                crop_overlap_ratio=512/1500,crop_n_points_downscale_factor=1,min_mask_region_area=0,output_mode='binary_mask')
SIFT_PARAMS=dict(nfeatures=0,nOctaveLayers=3,contrastThreshold=.04,edgeThreshold=10,sigma=1.6)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()

def read(path,size):
    with Image.open(path) as im:
        im=im.convert('RGB'); original=im.size
        if im.size!=size: im=im.resize(size,Image.Resampling.LANCZOS)
        return np.asarray(im),original

def main():
    global OUT
    ap=argparse.ArgumentParser(); ap.add_argument('--device',default='cuda')
    ap.add_argument('--selection',type=Path,default=PAPER/'generated/dataset_analysis/downstream_selection.csv')
    ap.add_argument('--output-dir',type=Path,default=OUT)
    ap.add_argument('--cache-dir',type=Path)
    ap.add_argument('--selection-description',default='Each model own 3 distinct images per dataset, highest SSIM gain over input; best prompt per image, ties by image ID/prompt. Post-hoc best cases only.')
    args=ap.parse_args(); OUT=args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True); cache=args.cache_dir or OUT/'cache'; cache.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK',4)))
    cv2.setNumThreads(1); cv2.setRNGSeed(20260912); np.random.seed(20260912); torch.manual_seed(20260912)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if args.device=='cuda': assert torch.cuda.is_available()
    assert sha(CHECKPOINT)==CHECKPOINT_SHA
    sam=sam_model_registry['vit_b'](checkpoint=str(CHECKPOINT)).to(args.device).eval()
    for p in sam.parameters(): p.requires_grad_(False)
    generator=SamAutomaticMaskGenerator(sam,**SAM_PARAMS)
    sift=cv2.SIFT_create(**SIFT_PARAMS)
    manifest_path=args.selection.resolve()
    manifest=pd.read_csv(manifest_path)
    assert len(manifest)>0 and manifest.groupby(['model','dataset']).size().nunique()==1
    if manifest_path==PAPER/'generated/dataset_analysis/downstream_selection.csv':
        assert len(manifest)==42 and manifest.groupby(['model','dataset']).size().eq(3).all()
    assert not manifest.duplicated(['model','image_id']).any()
    config=dict(selection_sha256=sha(manifest_path),checkpoint_sha256=CHECKPOINT_SHA,sam_source_commit=SAM_COMMIT,
                sam_params=SAM_PARAMS,sift_params=SIFT_PARAMS,seed=20260912,ratio_test=.75,mutual_matches=True,
                homography_ransac_threshold_pixels=5.,homography_max_iters=2000,homography_confidence=.995,
                mask_matching_iou_threshold=.5,size_policy='Resize RGB input/output to each paired GT grid with PIL Lanczos; no registration or enhancement.',
                device=args.device,device_name=torch.cuda.get_device_name(0) if args.device=='cuda' else 'CPU',
                torch=torch.__version__,opencv=cv2.__version__,numpy=np.__version__,pillow=importlib.metadata.version('Pillow'),
                selection=args.selection_description)
    config_path=OUT/'protocol.json'
    if config_path.exists():
        previous=json.loads(config_path.read_text())
        assert previous==config,'Configuration changed: use a new output folder rather than mixing cached metrics.'
    else: config_path.write_text(json.dumps(config,indent=2))
    records=[]; asset_records=[]; memo={}
    def evaluate(path,size):
        path=ROOT/path; digest=sha(path)
        key=hashlib.sha256((digest+str(size)+json.dumps(SAM_PARAMS,sort_keys=True)+json.dumps(SIFT_PARAMS,sort_keys=True)).encode()).hexdigest()
        if key in memo: return memo[key]
        npz=cache/(key+'.npz'); meta=cache/(key+'.json')
        image,original=read(path,size)
        if npz.exists() and meta.exists():
            data=np.load(npz); info=json.loads(meta.read_text()); xy=data['xy']; descriptors=data['descriptors']
            masks=np.unpackbits(data['masks'],axis=1,count=size[0]*size[1]).reshape((-1,size[1],size[0])).astype(bool)
        else:
            start=time.monotonic(); keypoints,descriptors=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),None)
            xy=np.array([k.pt for k in keypoints],dtype=np.float32).reshape(-1,2)
            if descriptors is None: descriptors=np.empty((0,128),dtype=np.float32)
            with torch.inference_mode(): generated=generator.generate(image)
            masks=np.stack([m['segmentation'] for m in generated]) if generated else np.zeros((0,size[1],size[0]),dtype=bool)
            np.savez_compressed(npz,xy=xy,descriptors=descriptors,masks=np.packbits(masks.reshape(len(masks),size[0]*size[1]),axis=1))
            info=dict(path=str(path.relative_to(ROOT)),sha256=digest,original_size=original,analysis_size=size,
                      sift_count=len(xy),sam_mask_count=len(masks),elapsed_seconds=time.monotonic()-start,
                      sam_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if args.device=='cuda' else None)
            meta.write_text(json.dumps(info,indent=2))
            print('asset',info['path'],'SIFT',len(xy),'SAM',len(masks),'seconds',round(info['elapsed_seconds'],2),flush=True)
        # Downsample masks only for IoU matching (counts use original masks).
        small=np.stack([cv2.resize(m.astype('uint8'),(256,256),interpolation=cv2.INTER_NEAREST) for m in masks]) if len(masks) else np.zeros((0,256,256),'uint8')
        result=(xy,descriptors,small,info); memo[key]=result; asset_records.append(info)
        return result
    def compare(asset,gt):
        xy,desc,masks,_=asset; gxy,gdesc,gmasks,_=gt
        nmatch=ninlier=0; median_error=np.nan
        if len(desc)>=2 and len(gdesc)>=2:
            matcher=cv2.BFMatcher(cv2.NORM_L2)
            forward=[a for a,b in matcher.knnMatch(desc,gdesc,k=2) if a.distance<.75*b.distance]
            backward={(a.trainIdx,a.queryIdx) for a,b in matcher.knnMatch(gdesc,desc,k=2) if a.distance<.75*b.distance}
            matches=[m for m in forward if (m.queryIdx,m.trainIdx) in backward]; nmatch=len(matches)
            if nmatch>=4:
                src=np.float32([xy[m.queryIdx] for m in matches]); dst=np.float32([gxy[m.trainIdx] for m in matches])
                cv2.setRNGSeed(20260912)
                H,mask=cv2.findHomography(src,dst,cv2.RANSAC,5.,maxIters=2000,confidence=.995)
                if H is not None and mask is not None:
                    valid=mask.ravel().astype(bool); ninlier=int(valid.sum())
                    errors=np.linalg.norm(cv2.perspectiveTransform(src[:,None,:],H)[:,0,:]-dst,axis=1)
                    median_error=float(np.median(errors[valid])) if ninlier else np.nan
        mask_tp=0
        if len(masks) and len(gmasks):
            a=masks.reshape(len(masks),-1).astype(np.float32); b=gmasks.reshape(len(gmasks),-1).astype(np.float32)
            intersection=a@b.T; union=a.sum(1)[:,None]+b.sum(1)[None,:]-intersection
            iou=np.divide(intersection,union,out=np.zeros_like(intersection),where=union>0)
            # Lexicographically prefer the maximum number of >=.5 matches,
            # then maximize IoU among equally sized matchings.
            reward=(iou>=.5).astype(float)*(min(iou.shape)+1)+iou
            r,c=linear_sum_assignment(-reward); mask_tp=int((iou[r,c]>=.5).sum())
        return dict(sift_ratio_to_gt=len(xy)/len(gxy) if len(gxy) else np.nan,
                    sift_count_abs_error=abs(len(xy)-len(gxy)),sift_mutual_ratio_matches=nmatch,
                    sift_ransac_inliers=ninlier,sift_inlier_fraction=ninlier/nmatch if nmatch else 0.,
                    sift_inlier_gt_fraction=ninlier/len(gxy) if len(gxy) else np.nan,sift_inlier_median_error_px=median_error,
                    sam_ratio_to_gt=len(masks)/len(gmasks) if len(gmasks) else np.nan,
                    sam_count_abs_error=abs(len(masks)-len(gmasks)),sam_matched_masks_iou50=mask_tp,
                    sam_mask_f1_iou50=2*mask_tp/(len(masks)+len(gmasks)) if len(masks)+len(gmasks) else np.nan)
    for i,row in manifest.iterrows():
        with Image.open(ROOT/row.reference_path) as im: size=im.size
        gt=evaluate(row.reference_path,size)
        for variant,path in [('Input',row.source_path),('Restored',row.restored_path),('GT',row.reference_path)]:
            asset=gt if variant=='GT' else evaluate(path,size)
            result=compare(asset,gt) if variant!='GT' else dict(sift_ratio_to_gt=1 if gt[3]['sift_count'] else np.nan,sam_ratio_to_gt=1 if gt[3]['sam_mask_count'] else np.nan)
            records.append(dict(model=row.model,dataset=row.dataset,rank=row['rank'],image_id=row.image_id,prompt_id=row.prompt_id,
                ssim_improvement=row.ssim_improvement,variant=variant,path=path,sift_count=asset[3]['sift_count'],sam_mask_count=asset[3]['sam_mask_count'],
                gt_sift_count=gt[3]['sift_count'],gt_sam_mask_count=gt[3]['sam_mask_count'],width=size[0],height=size[1],**result))
        pd.DataFrame(records).to_csv(OUT/'diagnostics.csv',index=False)
        print('case',i+1,'of',len(manifest),row.model,row.dataset,row.image_id,flush=True)
    pd.DataFrame(asset_records).to_csv(OUT/'unique_assets.csv',index=False)
    completed=dict(cases=len(manifest),unique_assets=len(asset_records),records=len(records),
                   metrics_sha256=sha(OUT/'diagnostics.csv'),protocol_sha256=sha(config_path),
                   gpu_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30 if args.device=='cuda' else None,
                   gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30 if args.device=='cuda' else None)
    (OUT/'complete.json').write_text(json.dumps(completed,indent=2)); print(json.dumps(completed),flush=True)

if __name__=='__main__': main()

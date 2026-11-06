#!/usr/bin/env python3
"""Audit the corrected runs; prepare all quantitative and downstream inputs.

Never publishes pending results or overwrites the manuscript's current data.
"""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from prepare_shared_cohort import ROOT, PAPER, OUT, MANIFEST, RUN_BASE, sha256, check

METRICS=['psnr','ssim','ms_ssim','lpips']


def main():
    check()
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    manifest=json.loads(MANIFEST.read_text()); images={r['image_id']:r for r in manifest['images']}
    expected={(i,p) for i in images for p in frozen['protocol']['prompt_ids']}
    hashes=[]; metric_frames=[]; records_checksums=[]; rendering=[]
    for repeat in (1,2,3):
        run=RUN_BASE+str(repeat)
        meta=json.loads((ROOT/f'results/metadata/{run}.json').read_text())
        for key,value in frozen['protocol'].items():
            assert meta[key]==value,(repeat,key)
        assert meta['selection_manifest_sha256']==sha256(MANIFEST)
        path=ROOT/f'results/json/{run}.jsonl'
        records=[json.loads(s) for s in path.read_text().splitlines() if s.strip()]
        assert len(records)==400 and {(r['image_id'],r['prompt_id']) for r in records}==expected
        keyed={}; prompts={}
        for r in records:
            item=images[r['image_id']]; key=(r['image_id'],r['prompt_id'])
            assert not r['error'] and r['seed']==42+item['selection_rank']-1
            assert r['input_sha256']==item['input_sha256']
            assert r['diagnosis']==item['diagnosis'] and r['correction_plan']==item['correction_plan']
            assert r['model_revision']==frozen['protocol']['model_revision']
            digest=sha256(ROOT/r['output_path']); assert digest==r['output_sha256']
            keyed[key]=digest; prompts[key]=(r['rendered_prompt'],r['system_prompt'])
        hashes.append(keyed); rendering.append(prompts)
        folder=ROOT/'results/evaluation/restoration'/run
        evaluation=json.loads((folder/'restoration_evaluation_metadata.json').read_text())
        frame=pd.read_csv(folder/'restoration_metrics_per_image.csv')
        restored=frame.loc[frame.variant_type=='restored'].copy()
        assert len(restored)==400 and set(zip(restored.image_id,restored.prompt_id))==expected
        assert not restored[METRICS].isna().any().any()
        assert len(frame.loc[frame.variant_type=='source'])==100
        assert evaluation['size_policy']=='resize_output',evaluation.keys()
        assert evaluation['learned_size']==224
        for r in restored.itertuples(index=False):
            item=images[r.image_id]
            assert sha256(ROOT/r.reference_path)==item['ground_truth_sha256']
            assert sha256(ROOT/r.source_path)==item['input_sha256']
        restored['repeat']=repeat; restored['dataset']=restored.image_id.map(lambda s:'KAUSTics' if s.endswith('_k') else 'Sea-Undistort')
        metric_frames.append(restored)
        records_checksums.append(dict(run=run,records_sha256=sha256(path),metrics_sha256=sha256(folder/'restoration_metrics_per_image.csv')))
    assert rendering[0]==rendering[1]==rendering[2]
    variance=[]
    for key in sorted(expected):
        row=dict(image_id=key[0],prompt_id=key[1],identical_outputs=len({h[key] for h in hashes})==1)
        for metric in METRICS:
            vals=[float(f.loc[(f.image_id==key[0])&(f.prompt_id==key[1]),metric].iloc[0]) for f in metric_frames]
            row[metric+'_range']=max(vals)-min(vals)
        variance.append(row)
    pd.DataFrame(variance).to_csv(OUT/'repeat_variance.csv',index=False)
    data=metric_frames[0]; summaries=[]
    for ds in ['Pooled','KAUSTics','Sea-Undistort']:
        for prompt in frozen['protocol']['prompt_ids']:
            group=data.loc[data.prompt_id==prompt]
            if ds!='Pooled': group=group.loc[group.dataset==ds]
            group=group.sort_values('image_id'); n=len(group)
            seed={'Pooled':20260815,'KAUSTics':20260815,'Sea-Undistort':20260816}[ds]
            draws=np.random.default_rng(seed).integers(0,n,(1000,n))
            for metric in METRICS:
                delta=group[metric+'_improvement'].to_numpy(); ci=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
                summaries.append(dict(dataset=ds,prompt_id=prompt,metric=metric,n=n,value=group[metric].mean(),
                    improvement=delta.mean(),ci_lower=ci[0],ci_upper=ci[1]))
    pd.DataFrame(summaries).to_csv(OUT/'replacement_metric_summary.csv',index=False)
    selections=[]
    for ds in ['KAUSTics','Sea-Undistort']:
        best=data.loc[data.dataset==ds].sort_values(['ssim_improvement','image_id','prompt_id'],ascending=[False,True,True]).drop_duplicates('image_id').head(3)
        for rank,(_,r) in enumerate(best.iterrows(),1):
            selections.append(selection(r,rank))
    pd.DataFrame(selections).to_csv(OUT/'downstream_best_six.csv',index=False)
    matched=data.loc[data.image_id.isin(['0277_s','0467_k'])&(data.prompt_id=='R0_priority_direct')]
    assert len(matched)==2
    pd.DataFrame([selection(r,1) for _,r in matched.iterrows()]).to_csv(OUT/'downstream_matched_two.csv',index=False)
    audit=dict(status='validated' if hashes[0]==hashes[1]==hashes[2] else 'requires_repeat_variance_review',
        cohort_size=100,dataset_counts={'KAUSTics':50,'Sea-Undistort':50},repeats=3,outputs_per_repeat=400,
        all_output_hashes_verified=True,rendered_prompts_identical=True,outputs_identical_across_repeats=hashes[0]==hashes[1]==hashes[2],
        replacement_run=RUN_BASE+'1',sources=records_checksums,
        publication_status='Ready for results review; manuscript has NOT been automatically changed.',
        refresh_targets=['Table VII','Figures 8, 9, 10, 11, 12, 13','Restoration Results and downstream counts',
                         'Discussion, Abstract/Conclusion claims','Separate supplementary image gallery'])
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2),flush=True)


def selection(r,rank):
    return dict(model='MammothModa2',run=RUN_BASE+'1',dataset=r.dataset,rank=rank,image_id=r.image_id,
                prompt_id=r.prompt_id,ssim_improvement=r.ssim_improvement,restored_path=r.image_path,
                reference_path=r.reference_path,source_path=r.source_path)


if __name__=='__main__': main()

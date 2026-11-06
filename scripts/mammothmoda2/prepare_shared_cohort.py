#!/usr/bin/env python3
"""Freeze MammothModa2 diagnoses onto the existing, ordered shared cohort."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/bagel'))
from create_bagel_restoration_benchmark100 import load_assessments, assessment_metrics, sha256
from select_restoration_images import build_priority_plan, BASE_PRIORITIES, SEVERITY_SCORES, DISTORTIONS

PAPER=ROOT/'6a7b3006f0eb75529cd37881'
OUT=PAPER/'generated/mammoth_cohort_fix'
MANIFEST=ROOT/'experiments/mammothmoda2_restoration_benchmark100_v2.json'
RUN_BASE='mammothmoda2_dev_restoration_benchmark100x4_v2_repeat'
MODEL=ROOT/'models/MammothModa2/checkpoints/MammothModa2-Dev'
PROMPTS=ROOT/'prompts/restoration/internvlu_restoration_prompts.json'
OLD=ROOT/'results/metadata/mammothmoda2_dev_restoration_dev100x4_wandb_offline_v1.json'
ASSESSMENTS=ROOT/'results/json/mammothmoda2_dev_full1000_merged_v1.jsonl'


def write_new(path,data):
    content=json.dumps(data,indent=2,ensure_ascii=False)+'\n'
    if path.exists():
        assert path.read_text()==content, f'Refusing to replace frozen file: {path}'
    else:
        path.parent.mkdir(parents=True,exist_ok=True); path.write_text(content)


def check():
    frozen=json.loads((OUT/'frozen_protocol.json').read_text())
    for entry in frozen['files']:
        assert sha256(ROOT/entry['path'])==entry['sha256'],entry['path']
    for entry in frozen['checkpoint_files']:
        path=ROOT/entry['path']; st=path.stat()
        assert st.st_size==entry['bytes'] and st.st_mtime_ns==entry['mtime_ns'],path
    assert subprocess.check_output(['git','-C',str(ROOT/'models/MammothModa2'),'rev-parse','HEAD'],text=True).strip()==frozen['protocol']['mammothmoda2_source_commit']
    manifest=json.loads(MANIFEST.read_text())
    for item in manifest['images']:
        assert sha256(ROOT/item['image_path'])==item['input_sha256']
        assert sha256(ROOT/item['ground_truth_path'])==item['ground_truth_sha256']
    print('Frozen files, checkpoint inventory, source revision and all 100 input/GT pairs verified.',flush=True)


def prepare():
    rows=list(csv.DictReader((ROOT/'experiments/restoration_benchmark100.csv').open()))
    diagnoses=load_assessments([ASSESSMENTS],'P0_direct_baseline',1)
    assert len(diagnoses)==1000 and len(rows)==100
    assert len({r['image_id'] for r in rows})==100
    assert [int(r['selection_rank']) for r in rows]==list(range(1,101))
    assert Counter(r['source'] for r in rows)=={'KAUSTics':50,'Sea_Undistort':50}
    images=[]
    for row in rows:
        image_id=row['image_id']; diagnosis=diagnoses[image_id]['parsed_response']
        assert sha256(ROOT/row['image_path'])==row['input_sha256']
        assert sha256(ROOT/row['gt_path'])==row['gt_sha256']
        plan,scores=build_priority_plan(diagnosis)
        gt={d:row[d].lower() for d in DISTORTIONS}
        images.append(dict(image_id=image_id,image_path=row['image_path'],ground_truth_path=row['gt_path'],
            input_sha256=row['input_sha256'],ground_truth_sha256=row['gt_sha256'],source=row['source'],
            selection_rank=int(row['selection_rank']),source_rank=int(row['source_rank']),
            assessment_prompt_id='P0_direct_baseline',assessment_repeat_index=1,
            assessment_metrics=assessment_metrics(diagnosis,gt),ground_truth_severities_selection_only=gt,
            diagnosis=diagnosis,correction_plan=plan,correction_scores=scores,
            max_correction_score=max(scores.values()),total_correction_score=round(sum(scores.values()),6)))
    for name in ['bagel','internvlu','s1_omni_image','sensenova']:
        other=json.loads((ROOT/f'experiments/{name}_restoration_benchmark100.json').read_text())
        assert [(r['image_id'],r['selection_rank']) for r in sorted(other['images'],key=lambda r:r['selection_rank'])]==[(r['image_id'],r['selection_rank']) for r in images],name
    baseline=json.loads((ROOT/'experiments/restoration_benchmark100_inference_only.json').read_text())
    assert {r['image_id'] for r in baseline['images']}=={r['image_id'] for r in images}
    prior=json.loads((ROOT/'experiments/mammothmoda2_restoration_dev100.json').read_text())
    prior_items={r['image_id']:r for r in prior['images']}
    for item in images:
        if item['image_id'] in prior_items:
            assert item['diagnosis']==prior_items[item['image_id']]['diagnosis']
    document=dict(schema_version=1,selection_name='mammothmoda2_restoration_benchmark100_v2',
        selection_scope='Exact pre-existing shared 100-image cohort and order; no reselection.',
        assessment_model=str(MODEL),assessment_results=[str(ASSESSMENTS.relative_to(ROOT))],
        assessment_prompt_id='P0_direct_baseline',assessment_repeat_index=1,
        assessment_results_sha256={str(ASSESSMENTS.relative_to(ROOT)):sha256(ASSESSMENTS)},
        selected_count=100,source_counts=dict(Counter(r['source'] for r in rows)),
        priority_scoring=dict(formula='base_priority * severity_score * confidence',base_priority=BASE_PRIORITIES,severity_score=SEVERITY_SCORES),
        ground_truth_usage='Reference images and labels are for provenance/evaluation only, never restoration conditioning.',
        images=images)
    write_new(MANIFEST,document)
    old=json.loads(OLD.read_text())
    assert sha256(PROMPTS)==old['prompt_file_sha256']
    keys=['backend','model','model_revision','mammothmoda2_source_commit','prompt_ids','seed_policy','seed','dtype','device',
          'num_inference_steps','max_output_side','direct_image_cfg','reasoning_guided_cfg']
    protocol={k:old[k] for k in keys}
    files=[MANIFEST,PROMPTS,ASSESSMENTS,ROOT/'experiments/restoration_benchmark100.csv',
           ROOT/'scripts/intern/run_intern_restoration_wandb.py',ROOT/'scripts/evaluate_restoration_quality.py',
           ROOT/'jobs/mammothmoda2/run_mammothmoda2_restoration_wandb_dev100x4.slurm',
           ROOT/'jobs/mammothmoda2/run_shared_cohort_repeats.slurm',Path(__file__).resolve()]
    checkpoint=[]
    for p in sorted(MODEL.iterdir()):
        if p.is_file():
            st=p.stat(); print('Checkpoint fingerprint:',p.name,flush=True)
            checkpoint.append(dict(path=str(p.relative_to(ROOT)),bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha256(p)))
    frozen=dict(protocol=protocol,runs=[RUN_BASE+str(r) for r in (1,2,3)],
                evaluator=dict(metrics='standard',learned_size=224,size_policy='resize_output',gt_dir='data/restoration_benchmark100/gt'),
                repeat_policy='Three independent executions; same 42 + shared selection_rank - 1 seed, weights, prompts and settings. No reused outputs.',
                files=[dict(path=str(p.relative_to(ROOT)),sha256=sha256(p)) for p in files],checkpoint_files=checkpoint)
    write_new(OUT/'frozen_protocol.json',frozen)
    print('Prepared exact shared cohort: 50 KAUSTics + 50 Sea-Undistort; 400 outputs x 3 runs.',flush=True)
    check()


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); args=ap.parse_args()
    check() if args.check else prepare()

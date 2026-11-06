"""Reproduce the full-benchmark best-prompt assessment revision (CPU only).

Recompute all 20 configurations from raw predictions; use one pooled-BA
winner per model for all model-level assessment summaries. Excluding
caustics keeps that prompt fixed. No model inference or restoration changes.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from assessment_best_prompts import MODEL_SOURCES
from analyze_disagreement_aware_metrics import (
    DEFAULT_ANNOTATIONS, DISTORTIONS, annotation_matrix, load_annotations,
)
from paper_prompt_sensitivity import (
    CORE_METRICS, load_all_prompt_predictions, metrics_for_split,
)

OUT = PAPER / 'generated/best_prompt_assessment'
NBOOT = 1000
SEED = 20260815


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ann, con, raters = load_annotations(DEFAULT_ANNOTATIONS)
    pred = load_all_prompt_predictions(1000)
    ids = sorted(ann.image_id.unique())
    assert len(ids) == 1000 and len(raters) == 3
    dist, overall = metrics_for_split(pred, ann, con, raters, ids, 'pooled')
    # Do not propagate obsolete selection metadata into the new artifacts.
    dist = dist.drop(columns='development_selected')
    overall = overall.drop(columns='development_selected')
    saved = pd.read_csv(PAPER / 'generated/dataset_analysis/assessment_pooled_validation.csv')
    keys = ['model', 'prompt_id']
    np.testing.assert_allclose(
        overall.set_index(keys)[list(CORE_METRICS)].sort_index(),
        saved.set_index(keys)[list(CORE_METRICS)].sort_index(), atol=1e-12, rtol=0,
        equal_nan=True,
    )
    winners = overall.sort_values(
        ['presence_balanced_accuracy', 'prompt_id'], ascending=[False, True]
    ).drop_duplicates('model').set_index('model')
    prompt_of = {s.label:s.prompt_id for s in MODEL_SOURCES}
    assert winners.prompt_id.to_dict() == prompt_of
    overall['best_pooled_ba_prompt'] = overall.prompt_id.eq(overall.model.map(prompt_of))
    overall.to_csv(OUT / 'all_prompts_pooled.csv', index=False)
    dist.to_csv(OUT / 'all_prompts_by_distortion.csv', index=False)
    winners.reset_index().to_csv(OUT / 'best_prompts_pooled.csv', index=False)

    # Resample images jointly, preserving all three labels and all distortions.
    samples = np.random.default_rng(SEED).integers(0, len(ids), (NBOOT, len(ids)))
    weights = np.stack([np.bincount(s, minlength=len(ids)) for s in samples]).astype(float)
    np.savez_compressed(OUT / 'pooled_bootstrap.npz', image_ids=np.array(ids), indices=samples)
    humans = {d:annotation_matrix(ann,d,raters,ids)>0 for d in DISTORTIONS}
    sensitivity = []
    for (model, prompt), group in dist.groupby(keys, sort=False):
        bootstrap_ba = []
        for d in DISTORTIONS:
            p = pred.loc[(pred.model==model)&(pred.prompt_id==prompt)&(pred.distortion==d)]
            pp = p.set_index('image_id').reindex(ids).predicted_score.to_numpy()>0
            hp = humans[d]
            stats = np.column_stack([
                (hp & pp[:,None]).sum(1), (~hp & ~pp[:,None]).sum(1),
                hp.sum(1), (~hp).sum(1),
            ])
            sums = weights @ stats
            assert (sums[:,2:] > 0).all(), 'Undefined pooled bootstrap BA'
            bootstrap_ba.append(.5*(sums[:,0]/sums[:,2]+sums[:,1]/sums[:,3]))
        bootstrap_ba = np.stack(bootstrap_ba)
        for scope, keep in [('five_distortions', list(DISTORTIONS)),
                            ('excluding_caustics', [d for d in DISTORTIONS if d!='caustics'])]:
            point = group.loc[group.distortion.isin(keep), 'presence_balanced_accuracy'].mean()
            values = bootstrap_ba[[list(DISTORTIONS).index(d) for d in keep]].mean(axis=0)
            lo, hi = np.percentile(values, [2.5,97.5])
            sensitivity.append(dict(model=model,prompt_id=prompt,scope=scope,
                best_pooled_ba_prompt=prompt==prompt_of[model],n_images=len(ids),n_distortions=len(keep),
                presence_balanced_accuracy=point,ci_lower=lo,ci_upper=hi,
                bootstrap_replicates=NBOOT,seed=SEED))
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT / 'caustics_sensitivity_all_prompts.csv', index=False)
    fixed = sensitivity.loc[sensitivity.best_pooled_ba_prompt]
    fixed.to_csv(OUT / 'caustics_sensitivity_best_prompts.csv', index=False)

    # Existing dataset bootstrap intervals cover all 20 configurations, so use
    # the corresponding rows without recomputing or reselecting within datasets.
    from build_dataset_analysis import assessment_table, severity_plot
    mapping = pd.read_csv(PAPER / 'generated/dataset_analysis/image_dataset_map.csv').set_index('image_id').dataset.to_dict()
    ds_scores = pd.read_csv(PAPER / 'generated/dataset_analysis/assessment_overall.csv')
    ds_ci = pd.read_csv(PAPER / 'generated/dataset_analysis/assessment_intervals.csv')
    for dataset in ['KAUSTics','Sea-Undistort']:
        ds_ids = sorted(k for k,v in mapping.items() if v==dataset)
        _, recomputed = metrics_for_split(pred,ann,con,raters,ds_ids,dataset)
        np.testing.assert_allclose(
            recomputed.set_index(keys)[list(CORE_METRICS)].sort_index(),
            ds_scores.loc[ds_scores.dataset==dataset].set_index(keys)[list(CORE_METRICS)].sort_index(),
            atol=1e-12,rtol=0,equal_nan=True,
        )
    assessment_table(ds_scores, ds_ci)
    from build_figure_revisions import style, figure5
    from build_typography_refinements import severity_confusion_matrices
    style()
    figure5_audit = figure5()
    ann['dataset'] = ann.image_id.map(mapping)
    pred['dataset'] = pred.image_id.map(mapping)
    severity_plot(ann,pred)
    confusion_audit = severity_confusion_matrices()
    provenance = dict(
        selection_metric='Mean five-distortion pooled presence balanced accuracy',
        selection_scope='All 1000 images; best of P0--P3 per model; descriptive, not held out',
        prompt_of=prompt_of,bootstrap_selection='Prompts fixed; intervals do not correct for prompt selection',
        exclusion_analysis='Remove caustics from macro average; retain same images, ratings and prompts',
        restoration_runs='Unchanged; original diagnosis inputs retained',
        sources={str(p.relative_to(ROOT)):digest(p) for p in [DEFAULT_ANNOTATIONS,*[s.path for s in MODEL_SOURCES]]},
        figure5=figure5_audit,confusion_matrices=confusion_audit,
    )
    (OUT / 'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(winners[list(CORE_METRICS)+['prompt_id']].to_string())
    print(fixed.to_string(index=False))


if __name__=='__main__':
    main()

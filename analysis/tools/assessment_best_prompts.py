"""One pooled-BA-maximizing prompt per model for manuscript assessments.

This is a descriptive best-of-four comparison on the full 1,000 images,
not held-out prompt evaluation. Historical run manifests remain unchanged.
"""
from dataclasses import replace
from pathlib import Path
import sys
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / 'scripts'))
from analyze_disagreement_aware_metrics import MODEL_SOURCES as RUN_SOURCES


def best_prompt_sources():
    # Full-precision, previously validated scores for every model/prompt.
    scores = pd.read_csv(PAPER / 'generated/dataset_analysis/assessment_pooled_validation.csv')
    assert len(scores) == 20 and not scores.duplicated(['model', 'prompt_id']).any()
    assert scores.n_images.eq(1000).all()
    # Deterministic prompt-ID tie break; no secondary metric optimization.
    best = scores.sort_values(
        ['presence_balanced_accuracy', 'prompt_id'], ascending=[False, True]
    ).drop_duplicates('model').set_index('model')
    return tuple(replace(s, prompt_id=best.loc[s.label, 'prompt_id']) for s in RUN_SOURCES)


MODEL_SOURCES = best_prompt_sources()

#!/usr/bin/env python3
"""Check public release records, cohorts, metrics, hashes and privacy (stdlib)."""

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EMAIL = re.compile(rb"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.IGNORECASE)
PRIVATE_ROOT = re.compile(rb"/(?:ibex/user|home)/[A-Za-z0-9._-]+/")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path, encoding="utf-8"):
    with path.open(newline="", encoding=encoding) as stream:
        return list(csv.DictReader(stream))


def check_records(files, ids, expected_runs, require_metadata=False):
    assert len(files) == expected_runs, (len(files), expected_runs)
    for path in files:
        seen = set()
        prompts = set()
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                key = (record["image_id"], record["prompt_id"])
                assert key not in seen, (path, key)
                seen.add(key)
                prompts.add(record["prompt_id"])
        assert len(prompts) == 4 and len(seen) == 4 * len(ids), path
        assert {image_id for image_id, _ in seen} == ids, path
        if require_metadata:
            assert (ROOT / "results/metadata" / (path.stem + ".json")).is_file(), path


def main():
    development = rows(ROOT / "experiments/prompt_selection_dev.csv")
    final = rows(ROOT / "experiments/final_benchmark.csv")
    assessment = development + final
    assessment_ids = {row["image_id"] for row in assessment}
    development_ids = {row["image_id"] for row in development}
    final_ids = {row["image_id"] for row in final}
    restoration = rows(ROOT / "experiments/restoration_benchmark100.csv")
    restoration_ids = {row["image_id"] for row in restoration}
    assert len(assessment) == len(assessment_ids) == 1000
    assert len(restoration) == len(restoration_ids) == 100
    assert restoration_ids <= assessment_ids

    checksums = rows(ROOT / "data/image_checksums.csv")
    by_id = {row["image_id"]: row for row in checksums}
    assert len(checksums) == len(by_id) == 1000 and set(by_id) == assessment_ids
    for row in restoration:
        checksum = by_id[row["image_id"]]
        assert checksum["input_sha256"] == row["input_sha256"]
        assert checksum["reference_sha256"] == row["gt_sha256"]

    labels = rows(ROOT / "GT_Interface_Estimation/labels/ground_truth_labels_all_annotators.csv", "utf-8-sig")
    assert len(labels) == 3000 and {row["image_id"] for row in labels} == assessment_ids
    assert {row["annotator"] for row in labels} == {"1", "2", "3"}
    assert "labeled_at_utc" not in labels[0]
    assert set(Counter(row["image_id"] for row in labels).values()) == {3}
    single = rows(ROOT / "GT_Interface_Estimation/labels/ground_truth_labels.csv", "utf-8-sig")
    assert len(single) == 1000 and {row["image_id"] for row in single} == assessment_ids
    assert {row["annotator"] for row in single} <= {"1", "2", "3"}
    assert "labeled_at_utc" not in single[0]

    result_dir = ROOT / "results/json"
    check_records(sorted(result_dir.glob("*full1000*.jsonl")), assessment_ids, 5)
    assessment_repeats = [path for path in result_dir.glob("*repeat[23].jsonl")
                          if "restoration" not in path.name]
    assert len(assessment_repeats) == 20
    for path in assessment_repeats:
        subset = development_ids if "dev100" in path.name else final_ids
        check_records([path], subset, 1, require_metadata=True)
    check_records(sorted(result_dir.glob("*restoration_benchmark100x4*.jsonl")),
                  restoration_ids, 21, require_metadata=True)

    published = (
        "bagel_7b_mot_restoration_benchmark100x4_wandb_offline_v2",
        "internvlu_4b_restoration_benchmark100x4_wandb_v1",
        "mammothmoda2_dev_restoration_benchmark100x4_v2_repeat1",
        "s1_omni_image_54b_restoration_benchmark100x4_wandb_v1",
        "sensenova_u1_8b_mot_sft_restoration_benchmark100x4_wandb_v1",
        "instructir_restoration_benchmark100x4_v1_repeat1",
        "promptfix_restoration_benchmark100x4_v1_repeat1",
    )
    for run in published:
        path = ROOT / "results/evaluation/restoration" / run / "restoration_metrics_per_image.csv"
        metric_rows = rows(path)
        restored = [row for row in metric_rows if row["variant_type"] == "restored"]
        assert len(restored) == 400 and {row["image_id"] for row in restored} == restoration_ids, path

    for name in ("assessment_best_prompts.py", "build_dataset_analysis.py",
                 "build_restoration_extension.py", "refresh_best_prompt_assessment.py"):
        assert (ROOT / "analysis/tools" / name).is_file(), name

    audit = rows(ROOT / "data/release_redactions.csv")
    assert len(audit) >= 88
    for row in audit:
        assert sha256(ROOT / row["file"]) == row["release_sha256"], row["file"]
    annotation_audit = rows(ROOT / "data/annotation_privacy_audit.csv")
    assert len(annotation_audit) == 2
    for row in annotation_audit:
        assert sha256(ROOT / row["file"]) == row["release_sha256"], row["file"]
    for receipt in (ROOT / "results/metadata").glob("*.complete.json"):
        record = json.loads(receipt.read_text())
        assert sha256(ROOT / record["results_file"]) == record["results_sha256"], receipt
    for folder in ("dataset_analysis", "best_prompt_assessment"):
        provenance = json.loads((ROOT / "analysis/generated" / folder / "provenance.json").read_text())
        sources = provenance["sources"]
        entries = sources.items() if isinstance(sources, dict) else ((row["path"], row["sha256"]) for row in sources)
        for path, expected in entries:
            assert sha256(ROOT / path) == expected, (folder, path)

    assert not (ROOT / "jobs").exists() and not (ROOT / "paper").exists()
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".jsonl", ".md", ".py", ".txt", ".yaml", ".yml"}:
            content = path.read_bytes()
            assert not EMAIL.search(content), path
            assert not PRIVATE_ROOT.search(content), path
    print("Release package valid: 1,000 assessment pairs, 100 restoration pairs, "
          "3,000 labels, 5 assessment runs plus 20 repeat split files, "
          "21 restoration runs, 7 metric tables, anonymized provenance.")


if __name__ == "__main__":
    main()

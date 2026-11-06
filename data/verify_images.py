#!/usr/bin/env python3
"""Create or verify SHA-256 hashes for the fixed 1,000-image benchmark.

Creation is for maintainers with the original images. Users normally run the
default verification after placing images under data/merged/{images,gt}/.
"""

import argparse
import csv
import hashlib
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "data/image_checksums.csv"
FIELDS = ("image_id", "source", "input_path", "reference_path", "input_sha256", "reference_sha256")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cohort():
    rows = []
    for name in ("prompt_selection_dev.csv", "final_benchmark.csv"):
        with (REPO / "experiments" / name).open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    ids = [row["image_id"] for row in rows]
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("Expected 1,000 unique assessment image IDs")
    return sorted(rows, key=lambda row: row["image_id"])


def create(root):
    rows = []
    for item in cohort():
        image_id = item["image_id"]
        input_path = item["image_path"]
        reference_path = f"data/merged/gt/{image_id}.png"
        rows.append(dict(image_id=image_id, source=item["source"],
                         input_path=input_path, reference_path=reference_path,
                         input_sha256=sha256(root / input_path),
                         reference_sha256=sha256(root / reference_path)))
    with MANIFEST.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} pairs to {MANIFEST}")


def verify(root):
    with MANIFEST.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {item["image_id"] for item in cohort()}
    if len(rows) != 1000 or {row["image_id"] for row in rows} != expected:
        raise ValueError("Checksum manifest does not match the fixed cohort")
    failures = []
    for row in rows:
        for path_field, hash_field in (("input_path", "input_sha256"),
                                        ("reference_path", "reference_sha256")):
            path = root / row[path_field]
            if not path.is_file():
                failures.append(f"missing: {path}")
            elif sha256(path) != row[hash_field]:
                failures.append(f"hash mismatch: {path}")
    if failures:
        print("\n".join(failures[:20]))
        raise SystemExit(f"{len(failures)} missing or mismatched files")
    print("Verified all 1,000 input/reference pairs (2,000 SHA-256 hashes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO,
                        help="Root containing data/merged/ (default: package root)")
    parser.add_argument("--create", action="store_true", help="Write hashes (maintainer use only)")
    args = parser.parse_args()
    (create if args.create else verify)(args.root.resolve())

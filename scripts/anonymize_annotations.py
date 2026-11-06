#!/usr/bin/env python3
"""Pseudonymize public annotation CSVs and omit annotation timestamps.

Run only once on a copied release tree. Original identifiers are discovered
from the input CSV and are never written to the public audit or this script.
"""

import csv
import io
from pathlib import Path

from sanitize_release import HEX_DIGEST, ROOT, TEXT_SUFFIXES, digest, write_atomic


LABELS = ROOT / "GT_Interface_Estimation/labels"
FILES = (LABELS / "ground_truth_labels_all_annotators.csv",
         LABELS / "ground_truth_labels.csv")
RELEASE_AUDIT = ROOT / "data/release_redactions.csv"
ANNOTATION_AUDIT = ROOT / "data/annotation_privacy_audit.csv"


def read_csv_bytes(data):
    has_bom = data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return has_bom, reader.fieldnames, list(reader)


def anonymize(data, mapping):
    has_bom, fieldnames, rows = read_csv_bytes(data)
    if "labeled_at_utc" not in fieldnames or "annotator" not in fieldnames:
        raise ValueError("Expected original annotation columns")
    released_fields = [field for field in fieldnames if field != "labeled_at_utc"]
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=released_fields,
                            lineterminator="\r\n" if b"\r\n" in data else "\n")
    writer.writeheader()
    for original in rows:
        row = {field: original[field] for field in released_fields}
        row["annotator"] = mapping[original["annotator"]]
        writer.writerow(row)
    result = (b"\xef\xbb\xbf" if has_bom else b"") + out.getvalue().encode("utf-8")
    _, check_fields, checked = read_csv_bytes(result)
    assert check_fields == released_fields and len(checked) == len(rows)
    for old, new in zip(rows, checked):
        assert all(old[field] == new[field] for field in released_fields if field != "annotator")
        assert new["annotator"] == mapping[old["annotator"]]
    return result, len(rows)


def main():
    if ANNOTATION_AUDIT.exists():
        raise SystemExit("This release copy already has anonymized annotations")
    _, _, all_rows = read_csv_bytes(FILES[0].read_bytes())
    original_ids = sorted({row["annotator"] for row in all_rows})
    assert len(original_ids) == 3
    mapping = {original: str(index) for index, original in enumerate(original_ids, 1)}

    files = sorted(path for path in ROOT.rglob("*") if path.is_file()
                   and path.suffix in TEXT_SUFFIXES and path not in {RELEASE_AUDIT, ANNOTATION_AUDIT})
    original_digests = {}
    digest_replacements = {}
    label_audit = []
    for path in FILES:
        before = path.read_bytes()
        after, n = anonymize(before, mapping)
        old_hash, new_hash = digest(before), digest(after)
        original_digests[path] = old_hash
        digest_replacements[old_hash] = new_hash
        write_atomic(path, after)
        label_audit.append(dict(file=str(path.relative_to(ROOT)),
                                pre_anonymization_sha256=old_hash,
                                release_sha256=new_hash, rows=n))

    for _ in range(12):
        changed = 0
        for path in files:
            before = path.read_bytes()
            after = HEX_DIGEST.sub(lambda match: digest_replacements.get(
                match.group().decode(), match.group().decode()).encode(), before)
            if after != before:
                original_digests.setdefault(path, digest(before))
                write_atomic(path, after)
                digest_replacements[digest(before)] = digest(after)
                changed += 1
        if not changed:
            break
    else:
        raise RuntimeError("Annotation digest references did not converge")

    with RELEASE_AUDIT.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        entries = {row["file"]: row for row in reader}
    for path, old_hash in original_digests.items():
        relative = str(path.relative_to(ROOT))
        entries.setdefault(relative, dict(file=relative, original_sha256=old_hash,
                                          path_replacements="0"))
        entries[relative]["release_sha256"] = digest(path.read_bytes())
    with RELEASE_AUDIT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(entries[key] for key in sorted(entries))
    with ANNOTATION_AUDIT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("file", "pre_anonymization_sha256",
                                         "release_sha256", "rows"))
        writer.writeheader()
        writer.writerows(label_audit)
    print(f"Anonymized {sum(row['rows'] for row in label_audit)} annotation rows; "
          f"updated digest references in {len(original_digests) - len(FILES)} other files.")


if __name__ == "__main__":
    main()

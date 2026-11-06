#!/usr/bin/env python3
"""Anonymize a copied release tree and repair checksums of changed text files.

Run only on the publication copy, never the original experiment directory.
The exact source roots are CLI inputs so no account name is stored in the repo.
Only path bytes and file-digest references are changed; output-image hashes and
image/reference hashes are not recomputed or replaced.
"""

import argparse
import csv
import hashlib
import os
import re
import stat
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/release_redactions.csv"
TEXT_SUFFIXES = {".csv", ".json", ".jsonl", ".md", ".py", ".sha256", ".txt", ".yaml", ".yml"}
HEX_DIGEST = re.compile(rb"[0-9a-f]{64}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    mode = stat.S_IMODE(path.stat().st_mode)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".release-redact-", delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    os.chmod(temporary, mode)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-project-root", required=True, type=Path)
    parser.add_argument("--original-home", required=True, type=Path)
    args = parser.parse_args()
    original_root = str(args.original_project_root).rstrip("/").encode()
    original_home = str(args.original_home).rstrip("/").encode()
    if not original_root.startswith(b"/") or not original_home.startswith(b"/"):
        parser.error("Both original roots must be absolute paths")
    if ROOT == args.original_project_root.resolve():
        parser.error("Refusing to modify the original experiment tree")
    if AUDIT.exists():
        parser.error("This release copy has already been sanitized; start from a fresh copy")

    files = sorted(path for path in ROOT.rglob("*") if path.is_file() and path != AUDIT
                   and path.suffix in TEXT_SUFFIXES)
    original_digests = {}
    path_edits = {}
    digest_replacements = {}
    for path in files:
        before = path.read_bytes()
        # A project-root prefix becomes a portable repository-relative path.
        after = before.replace(original_root + b"/", b"")
        after = after.replace(original_root, b".")
        # Historical Python examples need no machine-specific interpreter path.
        after = after.replace(original_home + b"/miniconda3/envs/internvlu/bin/python", b"python")
        after = after.replace(original_home, b"<USER_HOME>")
        if after != before:
            original_digests[path] = digest(before)
            path_edits[path] = before.count(original_root) + before.count(original_home)
            write_atomic(path, after)
            digest_replacements[digest(before)] = digest(after)

    # Published provenance files contain SHA-256 values of the changed JSONL
    # and configuration files. Point them at the public-copy bytes instead.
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
        raise RuntimeError("Digest references did not converge; inspect the copied tree")

    with AUDIT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, ("file", "original_sha256", "release_sha256", "path_replacements"))
        writer.writeheader()
        for path, original in sorted(original_digests.items()):
            writer.writerow(dict(file=str(path.relative_to(ROOT)), original_sha256=original,
                                 release_sha256=digest(path.read_bytes()),
                                 path_replacements=path_edits.get(path, 0)))
    print(f"Anonymized {len(path_edits)} path-bearing files; updated digest references in "
          f"{len(original_digests) - len(path_edits)} more files. Audit: {AUDIT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

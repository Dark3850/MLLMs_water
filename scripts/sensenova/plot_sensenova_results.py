#!/usr/bin/env python3
"""Run shared diagnostic and efficiency plotters for a SenseNova result."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="SenseNova JSONL result file.")
    parser.add_argument(
        "--with-ground-truth",
        action="store_true",
        help="Also run ground-truth evaluation and its plot generation.",
    )
    args = parser.parse_args()
    result = args.result if args.result.is_absolute() else REPO_ROOT / args.result
    if not result.is_file():
        parser.error(f"Result file does not exist: {result}")

    scripts = ["plot_results.py", "analyze_efficiency.py"]
    if args.with_ground_truth:
        scripts.append("evaluate_against_gt.py")
    for script in scripts:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script), str(result)],
            cwd=REPO_ROOT,
            check=True,
        )


if __name__ == "__main__":
    main()

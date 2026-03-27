# select_100.py
"""
Fast-JPEG Benchmark Script (Step 1/4)

Run order:
  1) python select_100.py ...
  2) python train_grid.py ...
  3) python bench_run.py ...
  4) python aggregate_report.py ...

What it does:
  - Recursively scans a dataset root (default: SCID-Compress900/)
  - Randomly selects N images (default: 100) using a fixed seed
  - Writes the selected file list to a text file for reproducible training/testing

Inputs:
  --root      Dataset folder (or a glob pattern)
  --n         Number of images to select
  --seed      RNG seed

Outputs (default under outputs/bench_YYYYMMDD_HHMMSS/dataset/):
  - selected_100.txt        One absolute image path per line
  - selected_meta.json      Seed, counts, sha256, root, timestamp

How to change comparisons later:
  - Changing --seed changes which images are selected (NOT recommended mid-study).
  - Keep selected_100.txt fixed so kernel training and benchmark runs are comparable.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np


def _now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _list_images(root_or_pattern: str) -> list[str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    p = Path(root_or_pattern)
    if p.exists() and p.is_dir():
        files = []
        for fp in p.rglob("*"):
            if fp.is_file() and fp.suffix.lower() in exts:
                files.append(str(fp.resolve()))
        return sorted(files)
    # glob pattern (supports **)
    files = []
    for s in glob.glob(root_or_pattern, recursive=True):
        fp = Path(s)
        if fp.is_file() and fp.suffix.lower() in exts:
            files.append(str(fp.resolve()))
    return sorted(set(files))


def _sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for ln in lines:
        h.update(ln.replace("\\", "/").encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser("Select a reproducible random subset of images for Fast-JPEG benchmarks.")
    ap.add_argument("--root", default="SCID-Compress900", help="Dataset directory (recursive) or glob pattern.")
    ap.add_argument("--n", type=int, default=100, help="How many images to select.")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed (keep fixed for a study).")
    ap.add_argument(
        "--out",
        default=None,
        help="Output selected list path (.txt). If omitted, creates outputs/bench_*/dataset/selected_100.txt",
    )
    args = ap.parse_args()

    all_files = _list_images(args.root)
    if not all_files:
        raise RuntimeError(f"No images found under/pattern: {args.root}")

    rng = np.random.default_rng(args.seed)
    n = int(args.n)
    if n <= 0:
        raise ValueError("--n must be > 0")

    if n > len(all_files):
        raise RuntimeError(f"Requested n={n} but only found {len(all_files)} images.")

    idx = rng.choice(len(all_files), size=n, replace=False)
    selected = [all_files[int(i)] for i in idx]
    selected = sorted(selected)

    if args.out is None:
        bench_root = Path("outputs") / f"bench_{_now_tag()}"
        out_path = bench_root / "dataset" / "selected_100.txt"
    else:
        out_path = Path(args.out)
        bench_root = out_path.parent.parent if out_path.parent.name == "dataset" else out_path.parent

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(selected) + "\n", encoding="utf-8")

    meta = {
        "dataset_root_or_pattern": args.root,
        "seed": int(args.seed),
        "n_selected": int(n),
        "n_total_found": int(len(all_files)),
        "selected_sha256": _sha256_lines(selected),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "selected_list": str(out_path.resolve()),
        "bench_root_guess": str(bench_root.resolve()),
    }
    meta_path = out_path.with_name("selected_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] Wrote:", str(out_path.resolve()))
    print("[OK] Wrote:", str(meta_path.resolve()))
    print(f"[INFO] total_found={meta['n_total_found']} selected={meta['n_selected']} seed={meta['seed']}")
    print(f"[INFO] sha256={meta['selected_sha256']}")


if __name__ == "__main__":
    main()


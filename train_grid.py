# train_grid.py
"""
Fast-JPEG Benchmark Script (Step 2/4)

Run order:
  1) python select_100.py ...
  2) python train_grid.py ...
  3) python bench_run.py ...
  4) python aggregate_report.py ...

What it does:
  - Uses the fixed dataset list from Step 1 (selected_100.txt)
  - Trains a GRID of horizontal/vertical kernels (H/V) by varying thresholds:
      train_flat_thresh  (3 steps)
      train_ratio_thresh (3 steps)
    -> 9 experiments -> 18 kernels (9 pairs)

Inputs:
  --selected   Path to selected_100.txt from Step 1
  --flat_vals  Comma-separated list, e.g. "1.0,2.0,3.0"
  --ratio_vals Comma-separated list, e.g. "1.4,1.8,2.2"

Outputs (default under <bench_root>/kernels/):
  - kernels/k_tf*_tr*/T_h.npy      Horizontal kernel (mode=1 placeholder)
  - kernels/k_tf*_tr*/T_v.npy      Vertical kernel (mode=2 placeholder)
  - kernels/k_tf*_tr*/train_meta.json
  - kernels/train_grid_meta.json

How to change comparisons:
  - Changing flat/ratio grids changes which blocks are selected for training and thus the learned kernels.
  - Keep selected_100.txt fixed to ensure fair comparisons across kernel designs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import train_modeT


def _row_norms(T: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(np.asarray(T, dtype=np.float64) ** 2, axis=1))


def _postprocess_T(T: np.ndarray, *, row_norm: bool, orthogonalize: str):
    """
    Post-process a kernel matrix before saving:
      - row_norm: normalize each row to unit L2 norm
      - orthogonalize: "none" | "qr" | "polar"
    Returns: T_out, norms_before, norms_after, ortho_err_after
    """
    T0 = np.asarray(T, dtype=np.float64)
    norms_before = _row_norms(T0)

    Tout = T0.copy()
    if row_norm:
        denom = np.maximum(norms_before, 1e-12)[:, None]
        Tout = Tout / denom

    if orthogonalize != "none":
        if orthogonalize == "qr":
            # QR on transpose -> orthonormal rows after transpose back
            Q, _ = np.linalg.qr(Tout.T)
            Tout = Q.T
        elif orthogonalize == "polar":
            # nearest orthogonal matrix (Frobenius) via SVD
            U, _, Vt = np.linalg.svd(Tout, full_matrices=False)
            Tout = U @ Vt
        else:
            raise ValueError(f"Unknown orthogonalize={orthogonalize}")

    norms_after = _row_norms(Tout)
    ortho_err_after = float(np.linalg.norm(Tout @ Tout.T - np.eye(8), ord="fro"))
    return Tout.astype(np.float64), norms_before.tolist(), norms_after.tolist(), ortho_err_after


def _slug_float(v: float) -> str:
    s = f"{float(v):.6g}"
    s = s.replace("-", "m").replace(".", "p")
    return s


def _read_selected_list(path: Path) -> list[str]:
    lines = [ln.strip().lstrip("\ufeff") for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _parse_csv_floats(s: str) -> list[float]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    return [float(p) for p in parts]


def main() -> None:
    ap = argparse.ArgumentParser("Train a grid of (horizontal, vertical) kernels for auto transform benchmarks.")
    ap.add_argument("--selected", required=True, help="Path to dataset/selected_100.txt from Step 1.")
    ap.add_argument("--out_dir", default=None, help="Output directory for kernels (default: <bench_root>/kernels).")
    ap.add_argument("--flat_vals", default="1.0,2.0,3.0", help="Training flat_thresh values (comma-separated).")
    ap.add_argument("--ratio_vals", default="1.4,1.8,2.2", help="Training ratio_thresh values (comma-separated).")
    ap.add_argument("--axis", default="auto", choices=["auto", "rows", "cols", "both"], help="See train_modeT.py.")
    ap.add_argument(
        "--axis_map",
        default="h_cols_v_rows",
        choices=["h_cols_v_rows", "h_rows_v_cols"],
        help="When --axis=auto, decide H/V mapping to rows/cols (see train_modeT.py).",
    )
    ap.add_argument(
        "--select",
        default="reservoir",
        choices=["reservoir", "topk", "random"],
        help="Per-image block selection strategy (see train_modeT.py).",
    )
    ap.add_argument(
        "--train_on_diff",
        default="none",
        choices=["none", "auto", "dx", "dy"],
        help="Train on directional diffs to emphasize edges (see train_modeT.py).",
    )
    ap.add_argument(
        "--no_row_norm",
        action="store_true",
        help="Disable row-wise L2 normalization before saving kernels (recommended to keep enabled).",
    )
    ap.add_argument(
        "--orthogonalize",
        default="none",
        choices=["none", "qr", "polar"],
        help="Optional orthogonalization after row normalization (qr/polar).",
    )
    ap.add_argument(
        "--mode_selector",
        default="diff",
        choices=["diff", "lshape"],
        help="How blocks are classified into H/V for training selection (diff or lshape).",
    )
    ap.add_argument("--lshape_t", type=int, default=3, help="L-shape thickness T for --mode_selector lshape.")
    ap.add_argument("--max_blocks_per_image_per_class", type=int, default=300)
    ap.add_argument("--max_images", type=int, default=None, help="Optionally sub-sample training images (debug).")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0, help="Training RNG seed (sampling inside each image).")
    ap.add_argument("--no_luma", action="store_true")
    ap.add_argument("--no_center128", action="store_true")
    ap.add_argument("--crop_square", action="store_true")
    args = ap.parse_args()

    selected_path = Path(args.selected)
    files = _read_selected_list(selected_path)
    if not files:
        raise RuntimeError(f"Selected list is empty: {selected_path}")

    bench_root = selected_path.parent.parent if selected_path.parent.name == "dataset" else selected_path.parent
    out_dir = Path(args.out_dir) if args.out_dir else (bench_root / "kernels")
    out_dir.mkdir(parents=True, exist_ok=True)

    flat_vals = _parse_csv_floats(args.flat_vals)
    ratio_vals = _parse_csv_floats(args.ratio_vals)
    if not flat_vals or not ratio_vals:
        raise ValueError("flat_vals/ratio_vals cannot be empty")

    grid_meta = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "selected_list": str(selected_path.resolve()),
        "selected_sha256": _sha256_file(selected_path),
        "n_images_in_list": int(len(files)),
        "train_seed": int(args.seed),
        "flat_vals": [float(x) for x in flat_vals],
        "ratio_vals": [float(x) for x in ratio_vals],
        "axis": str(args.axis),
        "axis_map": str(args.axis_map),
        "select": str(args.select),
        "train_on_diff": str(args.train_on_diff),
        "row_norm": bool(not args.no_row_norm),
        "orthogonalize": str(args.orthogonalize),
        "mode_selector": str(args.mode_selector),
        "lshape_t": int(args.lshape_t),
        "max_blocks_per_image_per_class": int(args.max_blocks_per_image_per_class),
        "max_images": None if args.max_images is None else int(args.max_images),
        "stride": int(args.stride),
        "use_luma": not bool(args.no_luma),
        "center_128": not bool(args.no_center128),
        "crop_square": bool(args.crop_square),
        "kernels_out_dir": str(out_dir.resolve()),
    }
    (out_dir / "train_grid_meta.json").write_text(
        json.dumps(grid_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    total_jobs = len(flat_vals) * len(ratio_vals)
    job_i = 0
    for flat in flat_vals:
        for ratio in ratio_vals:
            job_i += 1
            tag = f"k_tf{_slug_float(flat)}_tr{_slug_float(ratio)}"
            k_dir = out_dir / tag
            k_dir.mkdir(parents=True, exist_ok=True)

            out_h = k_dir / "T_h.npy"
            out_v = k_dir / "T_v.npy"

            print(f"\n[JOB {job_i}/{total_jobs}] train_flat={flat} train_ratio={ratio} -> {tag}")

            Th, Tv, stats = train_modeT.train_mode_T_streaming(
                files,
                out_axis=args.axis,
                axis_map=args.axis_map,
                train_on_diff=args.train_on_diff,
                select=args.select,
                flat_thresh=float(flat),
                ratio_thresh=float(ratio),
                mode_selector=str(args.mode_selector),
                lshape_t=int(args.lshape_t),
                max_blocks_per_image_per_class=int(args.max_blocks_per_image_per_class),
                max_images=args.max_images,
                seed=int(args.seed),
                use_luma=not args.no_luma,
                center_128=not args.no_center128,
                crop_square=args.crop_square,
                stride=int(args.stride),
            )

            Th_pp, h_norms_before, h_norms_after, h_ortho_after = _postprocess_T(
                Th, row_norm=not args.no_row_norm, orthogonalize=str(args.orthogonalize)
            )
            Tv_pp, v_norms_before, v_norms_after, v_ortho_after = _postprocess_T(
                Tv, row_norm=not args.no_row_norm, orthogonalize=str(args.orthogonalize)
            )

            np.save(out_h, Th_pp)
            np.save(out_v, Tv_pp)

            meta = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "tag": tag,
                "train_flat_thresh": float(flat),
                "train_ratio_thresh": float(ratio),
                "axis": str(args.axis),
                "axis_map": str(args.axis_map),
                "select": str(args.select),
                "train_on_diff": str(args.train_on_diff),
                "train_seed": int(args.seed),
                "selected_list": str(selected_path.resolve()),
                "selected_sha256": _sha256_file(selected_path),
                "n_images_in_list": int(len(files)),
                "T_h_path": str(out_h.resolve()),
                "T_v_path": str(out_v.resolve()),
                "postprocess": {
                    "row_norm": bool(not args.no_row_norm),
                    "orthogonalize": str(args.orthogonalize),
                    "h_row_norms_before": h_norms_before,
                    "h_row_norms_after": h_norms_after,
                    "v_row_norms_before": v_norms_before,
                    "v_row_norms_after": v_norms_after,
                    "h_ortho_err_after": float(h_ortho_after),
                    "v_ortho_err_after": float(v_ortho_after),
                },
                "stats": stats,
                "mode_selector": str(args.mode_selector),
                "lshape_t": int(args.lshape_t),
            }
            (k_dir / "train_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print("[OK] wrote:", str(out_h.resolve()))
            print("[OK] wrote:", str(out_v.resolve()))


if __name__ == "__main__":
    main()

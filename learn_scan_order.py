# learn_scan_order.py
"""
Learn per-mode scan orders (H/V) for Fast-JPEG auto mode.

Run order:
  1) python select_100.py ...
  2) python train_grid.py ...
  3) python learn_scan_order.py ...
  4) python bench_run.py ...
  5) python aggregate_report.py ...

What it does:
  - Loads images from a fixed list (selected_100.txt)
  - Runs encoder up to QUANT stage (no Huffman) in auto mode
  - Uses mode_map (0=DCT,1=H,2=V) and quantized Y coefficients to estimate per-position sparsity
  - Builds scan_h / scan_v by sorting indices 1..63 by p_nonzero desc
    (DC is forced to be first element 0 to keep DPCM semantics)

Outputs:
  - scan_h.npy, scan_v.npy (uint8, length 64)
  - scan_meta.json (stats + sha256 + parameters)

Note:
  - These custom scan orders make files NON-standard JPEG. Only our decoder will decode them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from encoder.encode import encode
from util.encoding_stages import STAGE_QUANT
from util.color_conversion import rgb_to_ycbcr
from util.scan_order import DCT_ZIGZAG_ORDER, validate_scan_order


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_selected_list(path: Path) -> list[str]:
    lines = [ln.strip().lstrip("\ufeff") for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _sha256_arr(a: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def _rank_from_dct_order() -> np.ndarray:
    rank = np.empty((64,), dtype=np.int16)
    for pos, idx in enumerate(DCT_ZIGZAG_ORDER.tolist()):
        rank[int(idx)] = int(pos)
    return rank


def _build_scan_from_p(p_nonzero: np.ndarray) -> np.ndarray:
    """
    p_nonzero: (64,) float64
    returns order: (64,) uint8
    """
    p = np.asarray(p_nonzero, dtype=np.float64).reshape(64)
    # Force DC first
    idx = np.arange(64, dtype=np.int16)
    idx_ac = idx[1:]
    rank = _rank_from_dct_order()
    # Sort by p desc; tie-break by DCT zigzag position for stability
    order_ac = sorted(idx_ac.tolist(), key=lambda k: (-float(p[k]), int(rank[k])))
    order = np.array([0] + order_ac, dtype=np.uint8)
    validate_scan_order(order)
    return order


def _build_q_from_p(base_qy: np.ndarray, p_nonzero: np.ndarray, *, min_scale: float, max_scale: float) -> np.ndarray:
    """
    Build a per-position Q table from base QY using p_nonzero as importance.
    Important positions (higher p_nonzero) keep or reduce step; unimportant positions increase step.
    """
    q = np.asarray(base_qy, dtype=np.float64).reshape(8, 8)
    p = np.asarray(p_nonzero, dtype=np.float64).reshape(64)
    p_max = float(np.max(p[1:])) if np.any(p[1:] > 0) else 1.0
    imp = np.clip(p / max(p_max, 1e-12), 0.0, 1.0)
    scale = max_scale - (max_scale - min_scale) * imp
    scale[0] = 1.0  # keep DC
    q_new = (q.reshape(64) * scale).reshape(8, 8)
    q_new = np.clip(q_new, 1, 255).astype(np.int32)
    return q_new


def main() -> None:
    ap = argparse.ArgumentParser("Learn per-mode scan orders for auto mode (H/V).")
    ap.add_argument("--selected", required=True, help="Path to dataset/selected_100.txt")
    ap.add_argument("--out_dir", default=None, help="Output dir (default: <bench_root>/scans)")
    ap.add_argument("--max_images", type=int, default=None, help="Use only first N images (debug)")
    ap.add_argument("--seed", type=int, default=0, help="(Reserved) seed for future sampling")
    ap.add_argument("--quality", type=int, default=75, help="FASTJPEG_QUALITY used for quant stage")
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1], help="Keep for config parity (not used here)")
    ap.add_argument("--auto_selector", default="diff", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=2.0, help="FASTJPEG_AUTO_FLAT_THRESH")
    ap.add_argument("--ratio", type=float, default=2.0, help="FASTJPEG_AUTO_RATIO_THRESH")
    ap.add_argument("--t_h", default="T_scc.npy", help="FASTJPEG_T_PATH_SCC")
    ap.add_argument("--t_v", default="T_sccall.npy", help="FASTJPEG_T_PATH_SCCALL")
    ap.add_argument("--qscale_h", type=float, default=1.0, help="FASTJPEG_QSCALE_H (must match benchmark)")
    ap.add_argument("--qscale_v", type=float, default=1.0, help="FASTJPEG_QSCALE_V (must match benchmark)")
    ap.add_argument("--qy_min_scale", type=float, default=1.0, help="Min scale for QY_H/QY_V (important positions).")
    ap.add_argument("--qy_max_scale", type=float, default=2.0, help="Max scale for QY_H/QY_V (unimportant positions).")
    args = ap.parse_args()

    selected_path = Path(args.selected)
    files = _read_selected_list(selected_path)
    if args.max_images is not None:
        files = files[: int(args.max_images)]
    if not files:
        raise RuntimeError("No images.")

    bench_root = selected_path.parent.parent if selected_path.parent.name == "dataset" else selected_path.parent
    out_dir = Path(args.out_dir) if args.out_dir else (bench_root / "scans")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Configure encoder for auto mode up to QUANT stage.
    os.environ["FASTJPEG_TRANSFORM_MODE"] = "auto"
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    os.environ["FASTJPEG_QUALITY"] = str(int(args.quality))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "0"
    os.environ["FASTJPEG_AUTO_SELECTOR"] = str(args.auto_selector)
    os.environ["FASTJPEG_LSHAPE_T"] = str(int(args.lshape_t))
    os.environ["FASTJPEG_AUTO_FLAT_THRESH"] = str(float(args.flat))
    os.environ["FASTJPEG_AUTO_RATIO_THRESH"] = str(float(args.ratio))
    os.environ["FASTJPEG_T_PATH_SCC"] = str(args.t_h)
    os.environ["FASTJPEG_T_PATH_SCCALL"] = str(args.t_v)
    os.environ["FASTJPEG_QSCALE_H"] = str(float(args.qscale_h))
    os.environ["FASTJPEG_QSCALE_V"] = str(float(args.qscale_v))

    count_h = 0
    count_v = 0
    nz_h = np.zeros((64,), dtype=np.int64)
    nz_v = np.zeros((64,), dtype=np.int64)
    abs_h = np.zeros((64,), dtype=np.float64)
    abs_v = np.zeros((64,), dtype=np.float64)
    sum_h = np.zeros((64,), dtype=np.float64)
    sum_v = np.zeros((64,), dtype=np.float64)
    sumsq_h = np.zeros((64,), dtype=np.float64)
    sumsq_v = np.zeros((64,), dtype=np.float64)

    base_qy = None

    for p in files:
        try:
            rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        except Exception:
            continue

        ycbcr = rgb_to_ycbcr(rgb)  # uint8
        y = ycbcr[..., 0].astype(np.float64)
        cb = ycbcr[..., 1].astype(np.float64)
        cr = ycbcr[..., 2].astype(np.float64)
        H, W = y.shape

        er = encode(
            y_channel=y,
            cb_channel=cb,
            cr_channel=cr,
            img_width=W,
            img_height=H,
            last_encoding_stage=STAGE_QUANT,
            verbose=False,
        )

        if base_qy is None:
            base_qy = getattr(er, "quantization_table_lum", None)

        mm = getattr(er, "mode_map", None)
        if mm is None:
            continue
        mm_flat = np.asarray(mm, dtype=np.uint8).reshape(-1)
        qy = np.asarray(er.quant_y, dtype=np.int16)
        if qy.shape[0] != mm_flat.shape[0]:
            continue

        flat = qy.reshape(qy.shape[0], 64)
        idx_h = (mm_flat == 1)
        idx_v = (mm_flat == 2)
        if np.any(idx_h):
            fh = flat[idx_h]
            count_h += int(fh.shape[0])
            nz_h += np.count_nonzero(fh, axis=0)
            abs_h += np.sum(np.abs(fh).astype(np.float64), axis=0)
            sum_h += np.sum(fh.astype(np.float64), axis=0)
            sumsq_h += np.sum((fh.astype(np.float64) ** 2), axis=0)
        if np.any(idx_v):
            fv = flat[idx_v]
            count_v += int(fv.shape[0])
            nz_v += np.count_nonzero(fv, axis=0)
            abs_v += np.sum(np.abs(fv).astype(np.float64), axis=0)
            sum_v += np.sum(fv.astype(np.float64), axis=0)
            sumsq_v += np.sum((fv.astype(np.float64) ** 2), axis=0)

    if count_h < 10 or count_v < 10:
        raise RuntimeError(f"Too few blocks: H={count_h} V={count_v}. Try lower flat/ratio or more images.")

    p_h = nz_h.astype(np.float64) / float(count_h)
    p_v = nz_v.astype(np.float64) / float(count_v)
    mean_abs_h = abs_h / float(count_h)
    mean_abs_v = abs_v / float(count_v)
    mean_h = sum_h / float(count_h)
    mean_v = sum_v / float(count_v)
    std_h = np.sqrt(np.maximum(sumsq_h / float(count_h) - mean_h * mean_h, 0.0))
    std_v = np.sqrt(np.maximum(sumsq_v / float(count_v) - mean_v * mean_v, 0.0))

    scan_h = _build_scan_from_p(p_h)
    scan_v = _build_scan_from_p(p_v)

    # Build per-mode Q tables from base QY
    if base_qy is None:
        raise RuntimeError("Base QY not found from encoder results.")
    if float(args.qy_min_scale) > float(args.qy_max_scale):
        raise ValueError("qy_min_scale must be <= qy_max_scale")
    qy_h = _build_q_from_p(base_qy, p_h, min_scale=float(args.qy_min_scale), max_scale=float(args.qy_max_scale))
    qy_v = _build_q_from_p(base_qy, p_v, min_scale=float(args.qy_min_scale), max_scale=float(args.qy_max_scale))

    out_h = out_dir / "scan_h.npy"
    out_v = out_dir / "scan_v.npy"
    np.save(out_h, scan_h.astype(np.uint8))
    np.save(out_v, scan_v.astype(np.uint8))

    np.save(out_dir / "p_nonzero_h.npy", p_h.reshape(8, 8))
    np.save(out_dir / "p_nonzero_v.npy", p_v.reshape(8, 8))
    np.save(out_dir / "mean_abs_h.npy", mean_abs_h.reshape(8, 8))
    np.save(out_dir / "mean_abs_v.npy", mean_abs_v.reshape(8, 8))
    np.save(out_dir / "std_h.npy", std_h.reshape(8, 8))
    np.save(out_dir / "std_v.npy", std_v.reshape(8, 8))
    np.save(out_dir / "QY_h.npy", qy_h)
    np.save(out_dir / "QY_v.npy", qy_v)

    meta = {
        "created_at": _now_iso(),
        "selected_list": str(selected_path.resolve()),
        "selected_sha256": _sha256_file(selected_path),
        "n_images": int(len(files)),
        "quality": int(args.quality),
        "auto_selector": str(args.auto_selector),
        "lshape_t": int(args.lshape_t),
        "flat": float(args.flat),
        "ratio": float(args.ratio),
        "t_h": str(args.t_h),
        "t_v": str(args.t_v),
        "qscale_h": float(args.qscale_h),
        "qscale_v": float(args.qscale_v),
        "qy_min_scale": float(args.qy_min_scale),
        "qy_max_scale": float(args.qy_max_scale),
        "count_blocks_h": int(count_h),
        "count_blocks_v": int(count_v),
        "scan_h_path": str(out_h.resolve()),
        "scan_v_path": str(out_v.resolve()),
        "scan_h_sha256": _sha256_arr(scan_h),
        "scan_v_sha256": _sha256_arr(scan_v),
        "qy_h_path": str((out_dir / "QY_h.npy").resolve()),
        "qy_v_path": str((out_dir / "QY_v.npy").resolve()),
        "p_nonzero_h_path": str((out_dir / "p_nonzero_h.npy").resolve()),
        "p_nonzero_v_path": str((out_dir / "p_nonzero_v.npy").resolve()),
        "mean_abs_h_path": str((out_dir / "mean_abs_h.npy").resolve()),
        "mean_abs_v_path": str((out_dir / "mean_abs_v.npy").resolve()),
        "std_h_path": str((out_dir / "std_h.npy").resolve()),
        "std_v_path": str((out_dir / "std_v.npy").resolve()),
        "top10_h": [{"idx": int(i), "p_nonzero": float(p_h[i])} for i in scan_h[:10].tolist()],
        "top10_v": [{"idx": int(i), "p_nonzero": float(p_v[i])} for i in scan_v[:10].tolist()],
        "mean_abs_h": mean_abs_h.tolist(),
        "mean_abs_v": mean_abs_v.tolist(),
        "std_h": std_h.tolist(),
        "std_v": std_v.tolist(),
    }
    (out_dir / "scan_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] wrote:", str(out_h.resolve()))
    print("[OK] wrote:", str(out_v.resolve()))
    print("[INFO] blocks H=", count_h, "V=", count_v)
    print("[INFO] scan_h_sha256=", meta["scan_h_sha256"])
    print("[INFO] scan_v_sha256=", meta["scan_v_sha256"])


if __name__ == "__main__":
    main()

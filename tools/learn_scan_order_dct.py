# tools/learn_scan_order_dct.py
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np
from PIL import Image

# --- make repo root importable ---
import sys

_THIS = Path(__file__).resolve()
_PROJ = _THIS.parent.parent if _THIS.parent.name == "tools" else _THIS.parent
if str(_PROJ) not in sys.path:
    sys.path.insert(0, str(_PROJ))
# -------------------------------

from util.mode_map import build_mode_map_8x8
from util.scan_order import DCT_ZIGZAG_ORDER, validate_scan_order
from encoder.partitioning import partition
from encoder.transform_modes import transform
from encoder.quantization import quantize
from util.quantization_tables import quantization_table_lum

def list_images_recursive(root: str):
    p = Path(root)
    if p.is_file():
        return [str(p)]
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
    out = []
    for fp in p.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in exts:
            out.append(str(fp))
    return sorted(out)

def rgb_to_y(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b

def scale_qy(base: np.ndarray, quality: int) -> np.ndarray:
    q = int(np.clip(quality, 1, 100))
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - 2 * q
    base = np.asarray(base, dtype=np.int32)
    scaled = (base * scale + 50) // 100
    return np.clip(scaled, 1, 255).astype(np.int32)

def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_scan_from_score(score_64: np.ndarray) -> np.ndarray:
    """DC(0)固定在首位，其余按 score 降序；tie-break 用 DCT zigzag 稳定。"""
    score = np.asarray(score_64, dtype=np.float64).reshape(64)
    idx = np.arange(64, dtype=np.int16)
    idx_ac = idx[1:]

    zig_rank = np.empty((64,), dtype=np.int16)
    for pos, k in enumerate(DCT_ZIGZAG_ORDER.tolist()):
        zig_rank[int(k)] = int(pos)

    order_ac = sorted(idx_ac.tolist(), key=lambda k: (-float(score[k]), int(zig_rank[k])))
    order = np.array([0] + order_ac, dtype=np.uint8)
    validate_scan_order(order)
    return order

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()

def _accumulate_bucket(
    flat: np.ndarray,
    nonzero: np.ndarray,
    abs_sum: np.ndarray,
    s: np.ndarray,
    ss: np.ndarray,
    logmag_sum: np.ndarray,
    size_sum: np.ndarray,
):
    nonzero += np.count_nonzero(flat, axis=0)
    f = flat.astype(np.float64)
    absf = np.abs(f)
    abs_sum += np.sum(absf, axis=0)
    s += np.sum(f, axis=0)
    ss += np.sum(f * f, axis=0)
    # E[log2(|c|+1)] proxy.
    logmag_sum += np.sum(np.log2(absf + 1.0), axis=0)
    # JPEG-like SIZE category proxy: SIZE=0 for 0, else floor(log2(|c|))+1.
    size = np.where(absf > 0.0, np.floor(np.log2(absf)) + 1.0, 0.0)
    size_sum += np.sum(size, axis=0)


def _finalize_stats(
    count: int,
    nonzero: np.ndarray,
    abs_sum: np.ndarray,
    s: np.ndarray,
    ss: np.ndarray,
    logmag_sum: np.ndarray,
    size_sum: np.ndarray,
):
    p = nonzero.astype(np.float64) / float(count)
    mean_abs = abs_sum / float(count)
    mean = s / float(count)
    var = np.maximum(ss / float(count) - mean * mean, 0.0)
    std = np.sqrt(var)
    mean_logmag = logmag_sum / float(count)
    mean_size = size_sum / float(count)
    return p, mean_abs, std, mean_logmag, mean_size


def _norm_ac(v: np.ndarray) -> np.ndarray:
    out = np.asarray(v, dtype=np.float64).copy()
    ac = out[1:]
    vmax = float(np.max(ac)) if ac.size else 0.0
    if vmax > 0.0:
        out[1:] = ac / vmax
    return out


def _build_score(
    *,
    score_mode: str,
    p_nonzero: np.ndarray,
    mean_abs: np.ndarray,
    mean_logmag: np.ndarray,
    mean_size: np.ndarray,
    alpha: float,
    beta: float,
) -> np.ndarray:
    mode = str(score_mode).strip().lower()
    if mode == "p_nonzero":
        score = p_nonzero
    elif mode == "logmag":
        score = mean_logmag
    elif mode == "size":
        score = mean_size
    elif mode == "combo":
        # Normalize AC terms to [0,1] so alpha/beta are interpretable.
        score = float(alpha) * _norm_ac(p_nonzero) + float(beta) * _norm_ac(mean_abs)
    else:
        raise ValueError(f"Unknown score_mode={score_mode}")
    score = np.asarray(score, dtype=np.float64).reshape(64)
    score[0] = np.max(score[1:]) + 1.0 if np.any(score[1:] > 0.0) else 1.0
    return score


def main():
    ap = argparse.ArgumentParser("Learn directional scan orders for pure DCT by H/V direction bucketing.")
    ap.add_argument("--input", required=True, help="Image file or directory (e.g., test-img/screen)")
    ap.add_argument("--out_dir", required=True, help="Output directory")
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--max_images", type=int, default=200)
    ap.add_argument("--selector", choices=["diff", "lshape"], default="diff",
                    help="How to build direction mode_map (uses util/mode_map.py).")
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=8.0)
    ap.add_argument("--ratio", type=float, default=5.0)
    ap.add_argument(
        "--score_mode",
        choices=["p_nonzero", "logmag", "size", "combo"],
        default="size",
        help="Scan ranking score: p_nonzero | logmag(E[log2(|c|+1)]) | size(E[SIZE]) | combo(alpha*p_nonzero + beta*mean_abs).",
    )
    ap.add_argument("--alpha", type=float, default=0.7, help="Weight for p_nonzero in --score_mode combo.")
    ap.add_argument("--beta", type=float, default=0.3, help="Weight for mean_abs in --score_mode combo.")
    args = ap.parse_args()

    imgs = list_images_recursive(args.input)
    if args.max_images and len(imgs) > args.max_images:
        imgs = imgs[:args.max_images]
    if not imgs:
        raise SystemExit(f"No images found under: {args.input}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    QY = scale_qy(quantization_table_lum, args.quality)

    # stats for H and V buckets
    count_h = 0
    count_v = 0
    nonzero_h = np.zeros(64, dtype=np.int64)
    nonzero_v = np.zeros(64, dtype=np.int64)
    abs_h = np.zeros(64, dtype=np.float64)
    abs_v = np.zeros(64, dtype=np.float64)
    sum_h = np.zeros(64, dtype=np.float64)
    sum_v = np.zeros(64, dtype=np.float64)
    sumsq_h = np.zeros(64, dtype=np.float64)
    sumsq_v = np.zeros(64, dtype=np.float64)
    logmag_h = np.zeros(64, dtype=np.float64)
    logmag_v = np.zeros(64, dtype=np.float64)
    size_h = np.zeros(64, dtype=np.float64)
    size_v = np.zeros(64, dtype=np.float64)

    for p in imgs:
        try:
            rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        except Exception:
            continue
        y = rgb_to_y(rgb)

        blocks = partition(y)  # (B,8,8)
        if blocks.shape[0] == 0:
            continue

        # build direction mode_map on Y (0/1/2)
        # 注意：这里的 mode_map 是“方向标签”，不是核模式；用于 DCT-dir-scan
        mm = build_mode_map_8x8(
            y_channel=y,
            selector=args.selector,
            flat_thresh=float(args.flat),
            ratio_thresh=float(args.ratio),
            lshape_t=int(args.lshape_t),
        )
        mm = np.asarray(mm, dtype=np.uint8).reshape(-1)  # block-wise

        # DCT transform for all blocks
        coeff = transform(blocks.astype(np.float64), mode="dct")
        q = quantize(coeff, QY).reshape(-1, 64)

        h_mask = (mm == 1)
        v_mask = (mm == 2)

        if np.any(h_mask):
            qh = q[h_mask]
            count_h += qh.shape[0]
            _accumulate_bucket(qh, nonzero_h, abs_h, sum_h, sumsq_h, logmag_h, size_h)

        if np.any(v_mask):
            qv = q[v_mask]
            count_v += qv.shape[0]
            _accumulate_bucket(qv, nonzero_v, abs_v, sum_v, sumsq_v, logmag_v, size_v)

    if count_h == 0 or count_v == 0:
        raise RuntimeError(f"Not enough H/V blocks: H={count_h}, V={count_v}. "
                           f"Try lowering --flat/--ratio or use more images.")

    p_h, mean_abs_h, std_h, mean_logmag_h, mean_size_h = _finalize_stats(
        count_h, nonzero_h, abs_h, sum_h, sumsq_h, logmag_h, size_h
    )
    p_v, mean_abs_v, std_v, mean_logmag_v, mean_size_v = _finalize_stats(
        count_v, nonzero_v, abs_v, sum_v, sumsq_v, logmag_v, size_v
    )

    score_h = _build_score(
        score_mode=args.score_mode,
        p_nonzero=p_h,
        mean_abs=mean_abs_h,
        mean_logmag=mean_logmag_h,
        mean_size=mean_size_h,
        alpha=float(args.alpha),
        beta=float(args.beta),
    )
    score_v = _build_score(
        score_mode=args.score_mode,
        p_nonzero=p_v,
        mean_abs=mean_abs_v,
        mean_logmag=mean_logmag_v,
        mean_size=mean_size_v,
        alpha=float(args.alpha),
        beta=float(args.beta),
    )

    scan_h = make_scan_from_score(score_h)
    scan_v = make_scan_from_score(score_v)

    # save
    np.save(out_dir / "scan_dct_h.npy", scan_h.astype(np.uint8))
    np.save(out_dir / "scan_dct_v.npy", scan_v.astype(np.uint8))
    np.save(out_dir / "p_nonzero_dct_h.npy", p_h.reshape(8,8))
    np.save(out_dir / "p_nonzero_dct_v.npy", p_v.reshape(8,8))
    np.save(out_dir / "mean_abs_dct_h.npy", mean_abs_h.reshape(8, 8))
    np.save(out_dir / "mean_abs_dct_v.npy", mean_abs_v.reshape(8, 8))
    np.save(out_dir / "std_dct_h.npy", std_h.reshape(8, 8))
    np.save(out_dir / "std_dct_v.npy", std_v.reshape(8, 8))
    np.save(out_dir / "mean_logmag_dct_h.npy", mean_logmag_h.reshape(8, 8))
    np.save(out_dir / "mean_logmag_dct_v.npy", mean_logmag_v.reshape(8, 8))
    np.save(out_dir / "mean_size_dct_h.npy", mean_size_h.reshape(8, 8))
    np.save(out_dir / "mean_size_dct_v.npy", mean_size_v.reshape(8, 8))
    np.save(out_dir / "score_dct_h.npy", score_h.reshape(8, 8))
    np.save(out_dir / "score_dct_v.npy", score_v.reshape(8, 8))

    meta = {
        "created_at": _now_iso(),
        "input": str(Path(args.input).resolve()),
        "n_images": int(len(imgs)),
        "quality": int(args.quality),
        "selector": str(args.selector),
        "lshape_t": int(args.lshape_t),
        "flat": float(args.flat),
        "ratio": float(args.ratio),
        "score_mode": str(args.score_mode),
        "alpha": float(args.alpha),
        "beta": float(args.beta),
        "count_blocks_h": int(count_h),
        "count_blocks_v": int(count_v),
        "scan_dct_h_path": str((out_dir / "scan_dct_h.npy").resolve()),
        "scan_dct_v_path": str((out_dir / "scan_dct_v.npy").resolve()),
        "scan_dct_h_sha256": sha256_file(out_dir / "scan_dct_h.npy"),
        "scan_dct_v_sha256": sha256_file(out_dir / "scan_dct_v.npy"),
        "top10_h": [{"idx": int(i), "score": float(score_h[i])} for i in scan_h[:10].tolist()],
        "top10_v": [{"idx": int(i), "score": float(score_v[i])} for i in scan_v[:10].tolist()],
    }
    (out_dir / "scan_meta_dct.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] wrote:", out_dir / "scan_dct_h.npy")
    print("[OK] wrote:", out_dir / "scan_dct_v.npy")
    print("[INFO] blocks H=", count_h, "V=", count_v)
    print("[INFO] scan_dct_h_sha256=", meta["scan_dct_h_sha256"])
    print("[INFO] scan_dct_v_sha256=", meta["scan_dct_v_sha256"])

if __name__ == "__main__":
    main()
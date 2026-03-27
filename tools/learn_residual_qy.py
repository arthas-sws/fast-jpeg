from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.fftpack import dct

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from encoder.partitioning import partition
from util.color_conversion import rgb_to_ycbcr
from util.predict import choose_predict_mode_from_recon
from util.quantization_tables import quantization_table_lum


def dct2(block: np.ndarray) -> np.ndarray:
    return dct(dct(block, axis=1, norm="ortho"), axis=0, norm="ortho")


def scale_quant_table(base: np.ndarray, quality: int) -> np.ndarray:
    q = int(max(1, min(100, quality)))
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - 2 * q
    b = np.asarray(base, dtype=np.int32)
    t = (b * scale + 50) // 100
    return np.clip(t, 1, 255).astype(np.float64)


def main() -> None:
    ap = argparse.ArgumentParser("Learn residual-specific QY from predictive residual DCT stats.")
    ap.add_argument("--image", required=True, help="Input image path.")
    ap.add_argument("--out", required=True, help="Output .npy path for learned 8x8 Q table.")
    ap.add_argument("--quality", type=int, default=50, help="Base JPEG quality used for baseline QY scaling.")
    ap.add_argument("--selector", choices=["diff", "lshape"], default="lshape", help="Deterministic hvdc selector.")
    ap.add_argument("--lshape_t", type=int, default=3, help="L-shape thickness.")
    ap.add_argument("--dir_gate", type=float, default=2.0, help="Directional ratio gate for H/V.")
    ap.add_argument("--dc_gate", type=float, default=2.0, help="DC fallback gate.")
    ap.add_argument("--residual_shift", type=float, default=0.0, help="Residual level shift before DCT.")
    ap.add_argument("--beta", type=float, default=0.35, help="Strength of residual-aware scaling (higher -> more aggressive).")
    ap.add_argument("--min_scale", type=float, default=0.9, help="Lower clamp on per-frequency quant scale.")
    ap.add_argument("--max_scale", type=float, default=1.35, help="Upper clamp on per-frequency quant scale.")
    args = ap.parse_args()

    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    y = rgb_to_ycbcr(rgb)[..., 0].astype(np.float64)
    blocks = np.asarray(partition(y), dtype=np.float64)
    n = int(blocks.shape[0])
    h, w = y.shape
    hb = (h + 7) // 8
    wb = (w + 7) // 8
    if hb * wb != n:
        raise ValueError(f"Unexpected block grid: hb*wb={hb*wb}, blocks={n}")

    recon = np.empty_like(blocks, dtype=np.float64)
    coeffs = np.empty_like(blocks, dtype=np.float64)

    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            left = recon[i - 1] if c > 0 else None
            top = recon[i - wb] if r > 0 else None
            mode = choose_predict_mode_from_recon(
                left,
                top,
                selector=args.selector,
                dir_gate_thresh=float(args.dir_gate),
                dc_gate_thresh=float(args.dc_gate),
                lshape_t=int(args.lshape_t),
            )

            if mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            elif mode == 0:
                if left is not None and top is not None:
                    pred = 0.5 * (left + top)
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)
            else:
                pred = np.zeros((8, 8), dtype=np.float64)

            residual = blocks[i] - pred
            c8 = dct2(residual - float(args.residual_shift))
            coeffs[i] = c8
            recon[i] = residual + pred

    abs_c = np.abs(coeffs)
    mean_abs = np.mean(abs_c, axis=0)
    std = np.std(coeffs, axis=0)
    p_nz = np.mean(abs_c > 0.5, axis=0)

    # Residual importance score: larger means keep finer quantization.
    score = (p_nz + 1e-6) * (mean_abs + 0.25 * std + 1e-6)
    score_norm = score / max(float(np.max(score)), 1e-12)

    base_q = scale_quant_table(quantization_table_lum, int(args.quality))
    q_scale_map = np.power(np.clip(score_norm, 1e-3, 1.0), -float(args.beta))
    q_scale_map = np.clip(q_scale_map, float(args.min_scale), float(args.max_scale))
    q_res = np.clip(np.rint(base_q * q_scale_map), 1, 255).astype(np.int32)

    # Keep DC conservative to avoid strong low-frequency drift.
    q_res[0, 0] = int(base_q[0, 0])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, q_res)

    print("Saved:", str(out_path))
    print("QY_res:\n", q_res)
    print("p_nz mean:", float(np.mean(p_nz)), "mean_abs mean:", float(np.mean(mean_abs)), "std mean:", float(np.mean(std)))


if __name__ == "__main__":
    main()

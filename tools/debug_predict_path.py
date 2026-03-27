"""
Step-1 debug tool: verify whether predictor residual enters DCT in pixel domain
or is only applied in quant domain.

Runs a single image (default: screen.jpg) and prints:
- 3 sampled block stats (orig/pred/residual mean,std)
- pre-DCT checksum and DCT checksum baseline vs pred mode
- nonzero counts baseline vs pred mode
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from encoder.encode import encode
from util.color_conversion import rgb_to_ycbcr
from util.encoding_stages import STAGE_JPEG
from util.predict import build_predict_mode_map_8x8, compute_pixel_prediction_and_residual


def _md5(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    return hashlib.md5(a.tobytes()).hexdigest()[:16]


def _stats(x: np.ndarray) -> tuple[float, float]:
    y = np.asarray(x, dtype=np.float64)
    return float(np.mean(y)), float(np.std(y))


def _energy(x: np.ndarray) -> float:
    y = np.asarray(x, dtype=np.float64)
    return float(np.mean(y * y))


def main() -> None:
    ap = argparse.ArgumentParser("Debug predictor stage on one image")
    ap.add_argument("--image", default="test-img/screen.jpg")
    ap.add_argument("--quality", type=int, default=50)
    ap.add_argument("--selector", default="diff", choices=["diff", "lshape"])
    ap.add_argument("--flat", type=float, default=2.0)
    ap.add_argument("--ratio", type=float, default=2.0)
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260310)
    args = ap.parse_args()

    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    ycc = rgb_to_ycbcr(rgb)
    y = ycc[..., 0].astype(np.float64)
    cb = ycc[..., 1].astype(np.float64)
    cr = ycc[..., 2].astype(np.float64)

    os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    os.environ["FASTJPEG_QUALITY"] = str(int(args.quality))
    os.environ["FASTJPEG_PRED_SELECTOR"] = str(args.selector)
    os.environ["FASTJPEG_PRED_FLAT_THRESH"] = str(float(args.flat))
    os.environ["FASTJPEG_PRED_RATIO_THRESH"] = str(float(args.ratio))
    os.environ["FASTJPEG_PRED_LSHAPE_T"] = str(int(args.lshape_t))
    os.environ["FASTJPEG_PRED_VARIANT"] = "dc_only"
    os.environ["FASTJPEG_PRED_DC_GATE_THRESH"] = "8.0"
    os.environ["FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT"] = "1"
    os.environ["FASTJPEG_PRED_RESIDUAL_SHIFT"] = "0.0"

    # Baseline encode
    os.environ["FASTJPEG_PREDICT_MODE"] = "off"
    enc_base = encode(
        y_channel=y,
        cb_channel=cb,
        cr_channel=cr,
        img_width=rgb.shape[1],
        img_height=rgb.shape[0],
        last_encoding_stage=STAGE_JPEG,
        verbose=False,
    )

    # Current pred encode (existing implementation)
    os.environ["FASTJPEG_PREDICT_MODE"] = "on"
    enc_pred = encode(
        y_channel=y,
        cb_channel=cb,
        cr_channel=cr,
        img_width=rgb.shape[1],
        img_height=rgb.shape[0],
        last_encoding_stage=STAGE_JPEG,
        verbose=False,
    )

    mode_map = build_predict_mode_map_8x8(
        y_channel=y,
        flat_thresh=float(args.flat),
        ratio_thresh=float(args.ratio),
        selector=str(args.selector),
        lshape_t=int(args.lshape_t),
    )
    pred_blocks, residual_blocks = compute_pixel_prediction_and_residual(enc_pred.mcus_y, mode_map)

    rng = np.random.default_rng(int(args.seed))
    n = enc_pred.mcus_y.shape[0]
    idxs = rng.choice(n, size=min(3, n), replace=False)

    print("=== PREDICT STAGE DIAG ===")
    print(f"image={args.image}")
    print(f"predict_stage_reported={getattr(enc_pred, 'predict_stage', None)}")

    print("\n[Checksums]")
    print(f"baseline pre_dct(mcus_y) md5={_md5(enc_base.mcus_y)}")
    print(f"pred     pre_dct(mcus_y) md5={_md5(enc_pred.mcus_y)}")
    print(f"same_pre_dct={_md5(enc_base.mcus_y) == _md5(enc_pred.mcus_y)}")

    baseline_transform_in = enc_base.mcus_y - 128.0
    if getattr(enc_pred, "predict_stage", None) == "pixel-domain":
        pred_transform_in = residual_blocks
    else:
        pred_transform_in = enc_pred.mcus_y - 128.0
    print(f"baseline transform_input md5={_md5(baseline_transform_in)}")
    print(f"pred     transform_input md5={_md5(pred_transform_in)}")
    print(f"same_transform_input={_md5(baseline_transform_in) == _md5(pred_transform_in)}")

    print(f"baseline dct_y md5={_md5(enc_base.dct_y)}")
    print(f"pred     dct_y md5={_md5(enc_pred.dct_y)}")
    print(f"same_dct={_md5(enc_base.dct_y) == _md5(enc_pred.dct_y)}")

    residual_all = residual_blocks
    print("\n[Residual Distribution]")
    print(
        f"residual mean={float(np.mean(residual_all)):.6f} "
        f"std={float(np.std(residual_all)):.6f} "
        f"min={float(np.min(residual_all)):.3f} "
        f"max={float(np.max(residual_all)):.3f}"
    )

    print("\n[DCT Energy]")
    print(f"baseline dct_energy={_energy(enc_base.dct_y):.6f}")
    print(f"pred     dct_energy={_energy(enc_pred.dct_y):.6f}")

    print("\n[3 Block Stats: pixel domain]")
    for i in idxs.tolist():
        b_mu, b_std = _stats(enc_pred.mcus_y[i])
        p_mu, p_std = _stats(pred_blocks[i])
        r_mu, r_std = _stats(residual_blocks[i])
        print(
            f"block_idx={i} "
            f"block(mu={b_mu:.3f},std={b_std:.3f}) "
            f"pred(mu={p_mu:.3f},std={p_std:.3f}) "
            f"residual(mu={r_mu:.3f},std={r_std:.3f})"
        )

    print("\n[Nonzero Compare]")
    dct_nz_base = int(np.count_nonzero(np.abs(enc_base.dct_y) > 1e-9))
    dct_nz_pred = int(np.count_nonzero(np.abs(enc_pred.dct_y) > 1e-9))
    q_nz_base = int(np.count_nonzero(enc_base.quant_y))
    q_nz_pred = int(np.count_nonzero(enc_pred.quant_y))
    print(f"dct_nonzero baseline={dct_nz_base} pred={dct_nz_pred} delta={dct_nz_pred - dct_nz_base}")
    print(f"quant_nonzero baseline={q_nz_base} pred={q_nz_pred} delta={q_nz_pred - q_nz_base}")


if __name__ == "__main__":
    main()

"""coef_stats.py

统计并可视化 8x8 变换系数的分布（按模式：DCT / H / V）。

用法示例：
  python tools/coef_stats.py --input test-img --outdir outputs/coef_stats --quality 75

输出：每个模式保存热图、64维曲线和 numpy 数据文件。
"""
from __future__ import annotations

# ---- add project root to PYTHONPATH ----
import sys
from pathlib import Path
_THIS = Path(__file__).resolve()
_PROJ_ROOT = _THIS.parent.parent  # .../tools -> repo root
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))
# ---------------------------------------

import os
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from encoder.partitioning import partition
from encoder.transform_modes import transform
from encoder.quantization import quantize
from util.quantization_tables import quantization_table_lum
from util.scan_order import DCT_ZIGZAG_ORDER


def list_images_recursive(root_or_pattern: str):
    if os.path.isdir(root_or_pattern):
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
        files = []
        for root, _, filenames in os.walk(root_or_pattern):
            for fn in filenames:
                if fn.lower().endswith(exts):
                    files.append(os.path.join(root, fn))
        return sorted(files)
    import glob
    return sorted(glob.glob(root_or_pattern, recursive=True))


def rgb_to_y(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def scale_qy(base: np.ndarray, quality: int) -> np.ndarray:
    q = int(quality)
    if q < 1:
        q = 1
    if q > 100:
        q = 100
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - 2 * q
    base = np.asarray(base, dtype=np.int32)
    scaled = (base * scale + 50) // 100
    return np.clip(scaled, 1, 255).astype(np.int32)


def accumulate_stats(acc, quant_blocks, order=DCT_ZIGZAG_ORDER):
    # quant_blocks: (B,8,8) int-like
    B = quant_blocks.shape[0]
    flat = quant_blocks.reshape(B, 64)

    # p_nonzero counts
    acc['count_blocks'] += B
    acc['nonzero_counts'] += (flat != 0).sum(axis=0)

    # mean_abs streaming
    acc['sum_abs'] += np.abs(flat).sum(axis=0)

    # std streaming: track sum and sumsq of raw quant values
    acc['sum'] += flat.sum(axis=0)
    acc['sumsq'] += (flat.astype(np.float64) ** 2).sum(axis=0)

    # EOB: last non-zero index in scan order
    scanned = flat[:, order]
    nonzero = scanned != 0
    # last_nonzero: -1 if all zero else 0..63
    rev_nonzero = nonzero[:, ::-1]
    any_nonzero = nonzero.any(axis=1)
    last_nonzero = np.full((B,), -1, dtype=np.int16)
    if B:
        last_nonzero[any_nonzero] = 63 - np.argmax(rev_nonzero[any_nonzero], axis=1)

    # histogram
    for v in last_nonzero:
        acc['eob_hist'][int(v) + 1] += 1  # shift by +1 so index 0 = all-zero blocks

    # AC token count (exclude DC)
    ac_counts = (scanned[:, 1:] != 0).sum(axis=1)
    for c in ac_counts:
        if c <= 63:
            acc['ac_count_hist'][int(c)] += 1
        else:
            acc['ac_count_hist'][-1] += 1


def finalize_stats(acc):
    N = acc['count_blocks']
    if N == 0:
        raise RuntimeError("No blocks processed; check input images or partitioning.")
    p_nonzero = (acc['nonzero_counts'] / N).reshape(8, 8)
    mean_abs = (acc['sum_abs'] / N).reshape(8, 8)
    mean = (acc['sum'] / N).reshape(8, 8)
    var = (acc['sumsq'] / N).reshape(8, 8) - (mean ** 2)
    var = np.maximum(var, 0.0)
    std = np.sqrt(var)
    return p_nonzero, mean_abs, std


def plot_heatmap(mat, title, outpath, cmap='viridis'):
    plt.figure(figsize=(4, 4))
    plt.imshow(mat, interpolation='nearest', cmap=cmap, origin='upper')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_64curves(vectors, labels, title, outpath):
    # vectors: list of 64-d arrays
    x = np.arange(64)
    plt.figure(figsize=(10, 3.5))
    for vec, lbl in zip(vectors, labels):
        plt.plot(x, vec, label=lbl)
    plt.xlabel('scan index (zigzag order)')
    plt.legend()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=False, default='test-img', help='image dir or glob')
    ap.add_argument('--outdir', required=False, default='outputs/coef_stats', help='output dir')
    ap.add_argument('--quality', type=int, default=75)
    ap.add_argument('--max_images', type=int, default=200)
    ap.add_argument('--modes', default='dct,h,v', help='comma separated: dct,h,v')
    args = ap.parse_args()

    imgs = list_images_recursive(args.input)
    if args.max_images and len(imgs) > args.max_images:
        imgs = imgs[: args.max_images]
    os.makedirs(args.outdir, exist_ok=True)

    modes = [m.strip().lower() for m in args.modes.split(',') if m.strip()]
    # map user-friendly to transform_modes strings
    mode_map = {'dct': 'dct', 'h': 'scc', 'v': 'sccall'}
    modes = [mode_map.get(m, m) for m in modes]

    QY = scale_qy(quantization_table_lum, args.quality)

    for mode in modes:
        print(f"Processing mode={mode} images={len(imgs)} quality={args.quality}")

        acc = {
            'count_blocks': 0,
            'nonzero_counts': np.zeros((64,), dtype=np.int64),
            'sum_abs': np.zeros((64,), dtype=np.float64),
            'sum': np.zeros((64,), dtype=np.float64),
            'sumsq': np.zeros((64,), dtype=np.float64),
            'eob_hist': np.zeros((66,), dtype=np.int64),  # index0 = all-zero, 1..65 -> last_nonzero -1..64 shifted
            'ac_count_hist': np.zeros((64 + 1,), dtype=np.int64),
        }

        for p in imgs:
            try:
                im = Image.open(p).convert('RGB')
            except Exception as e:
                print('skip', p, e)
                continue
            arr = np.asarray(im)
            y = rgb_to_y(arr)
            # partition into non-overlapping 8x8 blocks
            blocks = partition(y)
            if blocks.shape[0] == 0:
                continue

            # transform
            # transform() expects float64 blocks (n,8,8)
            dct_coeff = transform(blocks.astype(np.float64), mode=mode)

            # quantize using base QY
            quant = quantize(dct_coeff, QY)

            accumulate_stats(acc, quant)

        # finalize
        p_nonzero, mean_abs, std = finalize_stats(acc)

        # save numpy
        base = os.path.join(args.outdir, f'stats_{mode}')
        np.save(base + '_p_nonzero.npy', p_nonzero)
        np.save(base + '_mean_abs.npy', mean_abs)
        np.save(base + '_std.npy', std)
        np.save(base + '_eob_hist.npy', acc['eob_hist'])
        np.save(base + '_ac_count_hist.npy', acc['ac_count_hist'])

        # heatmaps
        plot_heatmap(p_nonzero, f'p_nonzero ({mode})', base + '_p_nonzero.png')
        plot_heatmap(mean_abs, f'mean_abs ({mode})', base + '_mean_abs.png')
        plot_heatmap(std, f'std ({mode})', base + '_std.png')

        # 64-d curves in zigzag order
        order = DCT_ZIGZAG_ORDER
        flat_p = p_nonzero.reshape(64)[order]
        flat_m = mean_abs.reshape(64)[order]
        flat_s = std.reshape(64)[order]
        plot_64curves([flat_p, flat_m, flat_s], ['p_nonzero', 'mean_abs', 'std'], f'64-d curves ({mode})', base + '_64curves.png')

        print(f"Done mode={mode}. outputs under {args.outdir}")


if __name__ == '__main__':
    main()

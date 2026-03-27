import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    plt = None
    _HAS_MPL = False


# =========================
# 基础工具
# =========================

def list_images_recursive(root_or_pattern: str) -> List[str]:
    if os.path.isdir(root_or_pattern):
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
        files = []
        for root, _, filenames in os.walk(root_or_pattern):
            for fn in filenames:
                if fn.lower().endswith(exts):
                    files.append(os.path.join(root, fn))
        return sorted(files)
    return sorted(glob.glob(root_or_pattern, recursive=True))


def rgb_to_y(img_rgb: np.ndarray) -> np.ndarray:
    img = img_rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def load_image_y(path: str, use_luma: bool = True, crop_square: bool = False) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    if use_luma:
        y = rgb_to_y(arr)
    else:
        y = np.asarray(img.convert("L"), dtype=np.uint8).astype(np.float64)
    if crop_square:
        side = min(y.shape[0], y.shape[1])
        y = y[:side, :side]
    return y


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# 与 train_modeT.py 对齐的 block / mode map 逻辑
# =========================

def _blocks_stride8_padded(y: np.ndarray) -> np.ndarray:
    h, w = y.shape
    padded_h = ((h + 7) // 8) * 8
    padded_w = ((w + 7) // 8) * 8
    padded = np.pad(y, ((0, padded_h - h), (0, padded_w - w)), mode="edge")
    blocks = padded.reshape(padded_h // 8, 8, padded_w // 8, 8).swapaxes(1, 2)
    return blocks.astype(np.float64)


def _compute_ex_ey_strength(blocks_hwb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dx = np.abs(np.diff(blocks_hwb, axis=3))
    dy = np.abs(np.diff(blocks_hwb, axis=2))
    ex = dx.sum(axis=(2, 3))
    ey = dy.sum(axis=(2, 3))
    strength = ex + ey
    return ex, ey, strength


def _build_mode_map_from_exey(
    ex: np.ndarray,
    ey: np.ndarray,
    strength: np.ndarray,
    flat_thresh: float,
    ratio_thresh: float,
) -> np.ndarray:
    mm = np.zeros_like(strength, dtype=np.int32)
    valid = strength > float(flat_thresh)
    ratio_h = (ex + 1e-12) / (ey + 1e-12)
    ratio_v = (ey + 1e-12) / (ex + 1e-12)
    mm[valid & (ratio_h >= float(ratio_thresh))] = 1
    mm[valid & (ratio_v >= float(ratio_thresh))] = 2
    return mm


def classify_block_mode(block: np.ndarray, flat_thresh: float, ratio_thresh: float) -> int:
    dx = np.abs(np.diff(block, axis=1)).sum()
    dy = np.abs(np.diff(block, axis=0)).sum()
    strength = dx + dy
    if strength <= float(flat_thresh):
        return 0
    if (dx + 1e-12) / (dy + 1e-12) >= float(ratio_thresh):
        return 1
    if (dy + 1e-12) / (dx + 1e-12) >= float(ratio_thresh):
        return 2
    return 0


def iter_blocks_with_coords(y: np.ndarray, stride: int = 8):
    h, w = y.shape
    h8 = (h // 8) * 8
    w8 = (w // 8) * 8
    if h8 < 8 or w8 < 8:
        return
    y = y[:h8, :w8]
    for i in range(0, h8 - 7, stride):
        for j in range(0, w8 - 7, stride):
            yield y[i:i + 8, j:j + 8], i, j


def _pick_indices_from_mode_map(
    mm: np.ndarray,
    strength_map: np.ndarray,
    mode_id: int,
    K: int,
    select: str,
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ys, xs = np.where(mm == mode_id)
    if ys.size == 0 or K <= 0:
        return None
    s = strength_map[ys, xs]
    if ys.size <= K:
        pick = np.arange(ys.size)
    else:
        if select == "topk":
            pick = np.argpartition(s, -K)[-K:]
            pick = pick[np.argsort(s[pick])[::-1]]
        elif select == "random":
            pick = rng.choice(ys.size, size=K, replace=False)
        else:
            raise ValueError(f"Unsupported select={select} for stride=8 mode map branch")
    return ys[pick], xs[pick], s[pick]


# =========================
# 训练前中间数据导出
# =========================

def _norm_to_u8(block_8x8: np.ndarray) -> np.ndarray:
    b = block_8x8.astype(np.float64)
    mn, mx = float(b.min()), float(b.max())
    if mx - mn < 1e-12:
        return np.zeros((8, 8), dtype=np.uint8)
    out = (b - mn) / (mx - mn) * 255.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def save_block_bundle(block: np.ndarray, out_dir: str, stem: str, vis_scale: int = 1) -> None:
    ensure_dir(out_dir)
    np.save(os.path.join(out_dir, f"{stem}.npy"), block.astype(np.float64))
    np.savetxt(os.path.join(out_dir, f"{stem}.txt"), block.astype(np.float64), fmt="%.6f")
    img = Image.fromarray(_norm_to_u8(block), mode="L")
    img.save(os.path.join(out_dir, f"{stem}.png"))
    if int(vis_scale) > 1:
        enlarged = img.resize((8 * int(vis_scale), 8 * int(vis_scale)), resample=Image.NEAREST)
        enlarged.save(os.path.join(out_dir, f"{stem}_x{int(vis_scale)}.png"))


def save_vector_samples(block: np.ndarray, out_dir: str, stem: str) -> None:
    ensure_dir(out_dir)
    rows = block.astype(np.float64)
    cols = block.astype(np.float64).T
    np.savetxt(os.path.join(out_dir, f"{stem}_rows.txt"), rows, fmt="%.6f")
    np.savetxt(os.path.join(out_dir, f"{stem}_cols.txt"), cols, fmt="%.6f")


def save_heatmap(arr: np.ndarray, out_path: str, title: str, cmap: str = "viridis") -> None:
    if not _HAS_MPL:
        return
    plt.figure(figsize=(6, 5))
    plt.imshow(arr, interpolation="nearest", cmap=cmap)
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_mode_map_overlay(y: np.ndarray, mm: np.ndarray, out_path: str) -> None:
    h, w = y.shape
    hb, wb = mm.shape
    base = Image.fromarray(np.clip(np.round(y), 0, 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(base, "RGBA")
    color_map = {
        0: (0, 0, 0, 0),
        1: (255, 0, 0, 90),
        2: (0, 255, 0, 90),
    }
    for by in range(hb):
        for bx in range(wb):
            mode = int(mm[by, bx])
            if mode == 0:
                continue
            x0, y0 = bx * 8, by * 8
            x1, y1 = min(x0 + 8, w), min(y0 + 8, h)
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color_map[mode], outline=(255, 255, 255, 70))
    base.save(out_path)


def save_selected_blocks_overlay(
    y: np.ndarray,
    coords: List[Tuple[int, int]],
    out_path: str,
    color: Tuple[int, int, int, int],
) -> None:
    """Visualize which blocks are fed into PCA for one class."""
    h, w = y.shape
    base = Image.fromarray(np.clip(np.round(y), 0, 255).astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(base, "RGBA")
    for by, bx in coords:
        x0, y0 = int(bx) * 8, int(by) * 8
        x1, y1 = min(x0 + 8, w), min(y0 + 8, h)
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color, outline=(255, 255, 255, 120))
    base.save(out_path)


def save_selected_blocks_mask(mm_shape: Tuple[int, int], coords: List[Tuple[int, int]], out_path: str) -> None:
    """Save block-space binary mask before PCA (white=selected)."""
    mask = np.zeros(mm_shape, dtype=np.uint8)
    for by, bx in coords:
        mask[int(by), int(bx)] = 255
    Image.fromarray(mask, mode="L").save(out_path)


def save_blocks_montage(blocks: np.ndarray, out_path: str, tile_scale: int = 16, max_cols: int = 8) -> None:
    """Save a contact sheet for all 8x8 blocks used by PCA."""
    if blocks.size == 0:
        return
    n = int(blocks.shape[0])
    cols = max(1, min(int(max_cols), n))
    rows = int(math.ceil(n / float(cols)))
    tile = 8 * max(1, int(tile_scale))
    canvas = Image.new("L", (cols * tile, rows * tile), color=0)
    for i in range(n):
        r = i // cols
        c = i % cols
        b = _norm_to_u8(blocks[i])
        tile_img = Image.fromarray(b, mode="L").resize((tile, tile), resample=Image.NEAREST)
        canvas.paste(tile_img, (c * tile, r * tile))
    canvas.save(out_path)


def _apply_block_diff(blocks_8x8: np.ndarray, diff_kind: str) -> np.ndarray:
    b = blocks_8x8.astype(np.float64)
    if diff_kind == "dx":
        out = np.zeros_like(b)
        out[:, :, 0] = b[:, :, 0]
        out[:, :, 1:] = b[:, :, 1:] - b[:, :, :-1]
        return out
    if diff_kind == "dy":
        out = np.zeros_like(b)
        out[:, 0, :] = b[:, 0, :]
        out[:, 1:, :] = b[:, 1:, :] - b[:, :-1, :]
        return out
    raise ValueError(f"Unsupported diff_kind={diff_kind}")


def transform_block_for_training(block: np.ndarray, train_on_diff: str, center_128: bool, mode_id: int) -> np.ndarray:
    b = block.astype(np.float64).copy()
    if train_on_diff != "none":
        diff_kind = train_on_diff
        if train_on_diff == "auto":
            diff_kind = "dy" if mode_id == 1 else "dx"
        b = _apply_block_diff(b[None, ...], diff_kind)[0]
    elif center_128:
        b -= 128.0
    return b


# =========================
# DCT / PCA 相关可解释输出
# =========================

def make_dct_matrix(N: int = 8) -> np.ndarray:
    C = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        alpha = math.sqrt(1.0 / N) if k == 0 else math.sqrt(2.0 / N)
        for n in range(N):
            C[k, n] = alpha * math.cos(math.pi * (2 * n + 1) * k / (2 * N))
    return C


def pca_from_blocks(blocks: np.ndarray, axis: str) -> Dict[str, np.ndarray]:
    if blocks.size == 0:
        raise ValueError("No blocks for PCA.")
    if axis == "rows":
        samples = blocks.reshape(-1, 8)
    elif axis == "cols":
        samples = blocks.transpose(0, 2, 1).reshape(-1, 8)
    elif axis == "both":
        rows = blocks.reshape(-1, 8)
        cols = blocks.transpose(0, 2, 1).reshape(-1, 8)
        samples = np.concatenate([rows, cols], axis=0)
    else:
        raise ValueError(f"Unknown axis={axis}")

    mean = samples.mean(axis=0)
    xc = samples - mean[None, :]
    cov = (xc.T @ xc) / max(1, samples.shape[0])
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]
    T = eigvecs.T.copy()
    for k in range(8):
        j = int(np.argmax(np.abs(T[k])))
        if T[k, j] < 0:
            T[k] *= -1
    return {
        "samples": samples,
        "mean": mean,
        "cov": cov,
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "T": T,
    }


def save_matrix_rows_txt(name: str, A: np.ndarray, out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"===== {name} =====\n")
        f.write(f"shape: {A.shape}, dtype: {A.dtype}\n")
        f.write(f"min/max: {A.min()} / {A.max()}\n")
        for i in range(A.shape[0]):
            vals = ", ".join(f"{x:.6f}" for x in A[i])
            f.write(f"row {i}: [{vals}]\n")


def save_basis_grid(Tv: np.ndarray, Th: np.ndarray, out_path: str, title: str) -> None:
    if not _HAS_MPL:
        return
    fig, axes = plt.subplots(8, 8, figsize=(10, 10))
    for v in range(8):
        for u in range(8):
            basis = np.outer(Tv[v], Th[u])
            ax = axes[v, u]
            ax.imshow(basis, cmap="gray", interpolation="nearest")
            ax.axis("off")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# =========================
# 主流程
# =========================

def infer_axis_pair(axis_map: str) -> Tuple[str, str]:
    amap = str(axis_map).lower().strip()
    if amap == "h_cols_v_rows":
        return "cols", "rows"
    if amap == "h_rows_v_cols":
        return "rows", "cols"
    if amap == "both":
        return "both", "both"
    raise ValueError(f"Unknown axis_map={axis_map}")


def process_one_image_stride8_mode_map(
    path: str,
    out_dir: str,
    select: str,
    flat_thresh: float,
    ratio_thresh: float,
    max_blocks_per_image_per_class: int,
    train_on_diff: str,
    center_128: bool,
    seed: int,
    use_luma: bool,
    crop_square: bool,
    export_per_class: int,
    block_vis_scale: int,
    make_pca_debug: bool,
    axis_map: str,
) -> None:
    rng = np.random.default_rng(seed)
    axis_h, axis_v = infer_axis_pair(axis_map)

    ensure_dir(out_dir)
    y = load_image_y(path, use_luma=use_luma, crop_square=crop_square)
    blocks = _blocks_stride8_padded(y)
    ex, ey, strength = _compute_ex_ey_strength(blocks)
    mm = _build_mode_map_from_exey(ex, ey, strength, flat_thresh=flat_thresh, ratio_thresh=ratio_thresh)

    base_name = os.path.splitext(os.path.basename(path))[0]
    save_heatmap(ex, os.path.join(out_dir, f"{base_name}_ex.png"), f"Ex: {base_name}")
    save_heatmap(ey, os.path.join(out_dir, f"{base_name}_ey.png"), f"Ey: {base_name}")
    save_heatmap(strength, os.path.join(out_dir, f"{base_name}_strength.png"), f"Strength: {base_name}")
    save_heatmap(mm, os.path.join(out_dir, f"{base_name}_mode_map.png"), f"Mode map: {base_name}", cmap="tab10")
    save_mode_map_overlay(y, mm, os.path.join(out_dir, f"{base_name}_overlay.png"))

    summary = {
        "image": path,
        "shape": list(y.shape),
        "num_mode0": int((mm == 0).sum()),
        "num_mode1": int((mm == 1).sum()),
        "num_mode2": int((mm == 2).sum()),
        "flat_thresh": float(flat_thresh),
        "ratio_thresh": float(ratio_thresh),
        "select": select,
    }
    save_json(summary, os.path.join(out_dir, f"{base_name}_summary.json"))

    for mode_id, tag in [(1, "H"), (2, "V")]:
        picked = _pick_indices_from_mode_map(
            mm=mm,
            strength_map=strength,
            mode_id=mode_id,
            K=max_blocks_per_image_per_class,
            select=select,
            rng=rng,
        )
        if picked is None:
            continue
        ys, xs, scores = picked
        class_dir = os.path.join(out_dir, tag)
        ensure_dir(class_dir)

        chosen_blocks = []
        chosen_train_blocks = []
        chosen_coords = []
        meta_rows = []
        for rank, (by, bx, score) in enumerate(zip(ys.tolist(), xs.tolist(), scores.tolist())):
            block = blocks[by, bx]
            block_train = transform_block_for_training(block, train_on_diff, center_128, mode_id)
            stem = f"{tag}_{rank:03d}_by{by:03d}_bx{bx:03d}"

            save_block_bundle(block, class_dir, stem + "_raw", vis_scale=block_vis_scale)
            save_vector_samples(block, class_dir, stem + "_raw")
            save_block_bundle(block_train, class_dir, stem + "_train", vis_scale=block_vis_scale)
            save_vector_samples(block_train, class_dir, stem + "_train")

            chosen_blocks.append(block)
            chosen_train_blocks.append(block_train)
            chosen_coords.append((int(by), int(bx)))
            meta_rows.append({
                "rank": rank,
                "block_y": int(by),
                "block_x": int(bx),
                "pixel_y": int(by * 8),
                "pixel_x": int(bx * 8),
                "mode": int(mode_id),
                "strength": float(score),
            })

            if rank + 1 >= export_per_class:
                break

        save_json(meta_rows, os.path.join(class_dir, f"{tag}_picked_meta.json"))
        save_selected_blocks_overlay(
            y,
            chosen_coords,
            os.path.join(class_dir, f"{tag}_pre_pca_overlay.png"),
            color=(255, 0, 0, 110) if mode_id == 1 else (0, 255, 0, 110),
        )
        save_selected_blocks_mask(
            mm.shape,
            chosen_coords,
            os.path.join(class_dir, f"{tag}_pre_pca_mask.png"),
        )

        if len(chosen_train_blocks) > 0:
            train_stack = np.stack(chosen_train_blocks, axis=0)
            train_sum = train_stack.sum(axis=0)
            train_mean = train_stack.mean(axis=0)
            # Aggregated views of the exact blocks fed into PCA.
            save_block_bundle(train_sum, class_dir, f"{tag}_pre_pca_sum", vis_scale=block_vis_scale)
            save_block_bundle(train_mean, class_dir, f"{tag}_pre_pca_mean", vis_scale=block_vis_scale)
            save_blocks_montage(
                train_stack,
                os.path.join(class_dir, f"{tag}_pre_pca_montage.png"),
                tile_scale=max(2, int(block_vis_scale) // 2),
                max_cols=8,
            )

        if make_pca_debug and len(chosen_train_blocks) > 0:
            pca = pca_from_blocks(np.stack(chosen_train_blocks, axis=0), axis_h if mode_id == 1 else axis_v)
            save_matrix_rows_txt(f"{tag}_T", pca["T"], os.path.join(class_dir, f"{tag}_T_rows.txt"))
            save_matrix_rows_txt(f"{tag}_cov", pca["cov"], os.path.join(class_dir, f"{tag}_cov_rows.txt"))
            np.save(os.path.join(class_dir, f"{tag}_T.npy"), pca["T"])
            np.save(os.path.join(class_dir, f"{tag}_cov.npy"), pca["cov"])
            np.save(os.path.join(class_dir, f"{tag}_eigvals.npy"), pca["eigvals"])
            np.save(os.path.join(class_dir, f"{tag}_mean.npy"), pca["mean"])
            save_heatmap(pca["cov"], os.path.join(class_dir, f"{tag}_cov.png"), f"{tag} covariance")
            save_heatmap(pca["T"], os.path.join(class_dir, f"{tag}_T.png"), f"{tag} transform kernel")

    # 若两类都有，则生成 learned / DCT 的 64 基图对比
    h_t_path = os.path.join(out_dir, "H", "H_T.npy")
    v_t_path = os.path.join(out_dir, "V", "V_T.npy")
    if make_pca_debug and os.path.exists(h_t_path) and os.path.exists(v_t_path):
        Th = np.load(h_t_path)
        Tv = np.load(v_t_path)
        save_basis_grid(Tv, Th, os.path.join(out_dir, f"{base_name}_learned_basis64.png"), f"Learned 64 basis: {base_name}")
        D = make_dct_matrix(8)
        save_basis_grid(D, D, os.path.join(out_dir, f"{base_name}_dct_basis64.png"), f"DCT 64 basis: {base_name}")
        save_matrix_rows_txt("DCT", D, os.path.join(out_dir, f"{base_name}_dct_rows.txt"))


# =========================
# CLI
# =========================

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="导出 train_modeT 训练前的重要中间数据/图，增强可解释性")
    ap.add_argument("--input", default=None, help="输入图片目录或 glob")
    ap.add_argument("--input_dir", default=None, help="输入图片文件夹（与 --input 二选一，优先该参数）")
    ap.add_argument("--outdir", required=True, help="输出目录")
    ap.add_argument("--max_images", type=int, default=1, help="最多处理多少张图")
    ap.add_argument("--select", type=str, default="topk", choices=["topk", "random"], help="stride=8 模式图分支的选块策略")
    ap.add_argument("--flat_thresh", type=float, default=8.0)
    ap.add_argument("--ratio_thresh", type=float, default=5.0)
    ap.add_argument("--max_blocks_per_image_per_class", type=int, default=32)
    ap.add_argument("--export_per_class", type=int, default=12, help="每类最多导出多少个 block 的完整图+数值")
    ap.add_argument("--block_vis_scale", type=int, default=32, help="8x8 block 可视化放大倍数（1=不放大）")
    ap.add_argument("--train_on_diff", type=str, default="none", choices=["none", "dx", "dy", "auto"])
    ap.add_argument("--center_128", type=int, default=1, help="当 train_on_diff=none 时，是否做 -128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use_luma", type=int, default=1)
    ap.add_argument("--crop_square", type=int, default=0)
    ap.add_argument("--axis_map", type=str, default="h_cols_v_rows", choices=["h_cols_v_rows", "h_rows_v_cols", "both"])
    ap.add_argument("--make_pca_debug", type=int, default=1, help="是否对导出的训练块做 PCA，并输出核/协方差/64基图")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    input_source = args.input_dir if args.input_dir else args.input
    if not input_source:
        raise ValueError("Please provide --input_dir or --input")

    files = list_images_recursive(input_source)
    if len(files) == 0:
        raise FileNotFoundError(f"No images found from: {input_source}")

    files = files[: max(1, int(args.max_images))]
    ensure_dir(args.outdir)

    meta = {
        "input": input_source,
        "input_dir": args.input_dir,
        "num_images": len(files),
        "files": files,
        "select": args.select,
        "flat_thresh": args.flat_thresh,
        "ratio_thresh": args.ratio_thresh,
        "max_blocks_per_image_per_class": args.max_blocks_per_image_per_class,
        "export_per_class": args.export_per_class,
        "block_vis_scale": int(args.block_vis_scale),
        "train_on_diff": args.train_on_diff,
        "center_128": bool(args.center_128),
        "axis_map": args.axis_map,
        "make_pca_debug": bool(args.make_pca_debug),
    }
    save_json(meta, os.path.join(args.outdir, "run_config.json"))

    for idx, p in enumerate(files):
        subdir = os.path.join(args.outdir, f"img_{idx:03d}")
        process_one_image_stride8_mode_map(
            path=p,
            out_dir=subdir,
            select=args.select,
            flat_thresh=args.flat_thresh,
            ratio_thresh=args.ratio_thresh,
            max_blocks_per_image_per_class=args.max_blocks_per_image_per_class,
            train_on_diff=args.train_on_diff,
            center_128=bool(args.center_128),
            seed=args.seed + idx,
            use_luma=bool(args.use_luma),
            crop_square=bool(args.crop_square),
            export_per_class=args.export_per_class,
            block_vis_scale=max(1, int(args.block_vis_scale)),
            make_pca_debug=bool(args.make_pca_debug),
            axis_map=args.axis_map,
        )

    print("done. outputs saved to:", args.outdir)


if __name__ == "__main__":
    main()

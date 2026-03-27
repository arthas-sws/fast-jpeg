# train_modeT.py
import argparse
import glob
import os
import numpy as np
from PIL import Image

# tqdm 可选：没装也能跑
try:
    from tqdm import tqdm
    _HAS_TQDM = True
except Exception:
    tqdm = None
    _HAS_TQDM = False


def list_images_recursive(root_or_pattern: str):
    """
    - 若传入目录：递归遍历所有子目录，收集常见图片后缀
    - 若传入 glob pattern：按 pattern 匹配（支持 **，需要 recursive=True）
    """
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
    """HxWx3 uint8 -> HxW float64 (Y luma)"""
    img = img_rgb.astype(np.float64)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.299 * r + 0.587 * g + 0.114 * b


def iter_blocks(y: np.ndarray, stride: int = 8):
    """
    生成器：按 stride 扫描取 8x8 blocks
    - stride=8：不重叠块（最快）
    - stride=16：更稀疏（更快）
    - stride=4：重叠更多（更慢但样本更丰富）
    """
    h, w = y.shape
    h8 = (h // 8) * 8
    w8 = (w // 8) * 8
    if h8 < 8 or w8 < 8:
        return
    y = y[:h8, :w8]
    for i in range(0, h8 - 7, stride):
        for j in range(0, w8 - 7, stride):
            yield y[i:i + 8, j:j + 8]


def _blocks_stride8_padded(y: np.ndarray) -> np.ndarray:
    """
    Return padded non-overlapping blocks in (Hb, Wb, 8, 8), using the SAME edge padding
    as encoder.partitioning.partition() / util.mode_map.build_mode_map_8x8().
    """
    h, w = y.shape
    padded_h = ((h + 7) // 8) * 8
    padded_w = ((w + 7) // 8) * 8
    padded = np.pad(y, ((0, padded_h - h), (0, padded_w - w)), mode="edge")
    blocks = padded.reshape(padded_h // 8, 8, padded_w // 8, 8).swapaxes(1, 2)
    return blocks.astype(np.float64)


def _compute_ex_ey_strength(blocks_hwb: np.ndarray):
    """
    blocks_hwb: (Hb,Wb,8,8) float64
    returns ex, ey, strength: (Hb,Wb) float64
    """
    dx = np.abs(blocks_hwb[..., 1:] - blocks_hwb[..., :-1])  # (Hb,Wb,8,7)
    dy = np.abs(blocks_hwb[..., 1:, :] - blocks_hwb[..., :-1, :])  # (Hb,Wb,7,8)
    ex = dx.mean(axis=(2, 3))
    ey = dy.mean(axis=(2, 3))
    return ex, ey, (ex + ey)


def _build_mode_map_from_exey(
    ex: np.ndarray,
    ey: np.ndarray,
    strength: np.ndarray,
    *,
    flat_thresh: float,
    ratio_thresh: float,
) -> np.ndarray:
    mm = np.zeros_like(ex, dtype=np.uint8)
    strong = strength >= float(flat_thresh)
    mm[strong & (ey > ex * float(ratio_thresh))] = 1
    mm[strong & (ex > ey * float(ratio_thresh))] = 2
    return mm


def _apply_block_diff(blocks: np.ndarray, kind: str) -> np.ndarray:
    """
    blocks: (B,8,8) float64
    kind: "dx" or "dy"
    """
    if kind == "dx":
        out = np.zeros_like(blocks)
        out[:, :, 1:] = blocks[:, :, 1:] - blocks[:, :, :-1]
        return out
    if kind == "dy":
        out = np.zeros_like(blocks)
        out[:, 1:, :] = blocks[:, 1:, :] - blocks[:, :-1, :]
        return out
    raise ValueError(f"Unknown diff kind: {kind}")


def classify_block_mode(block_8x8: np.ndarray, flat_thresh: float, ratio_thresh: float) -> int:
    """
    基于差分梯度的方向分类（与 util/mode_map.py 逻辑一致）

    返回：
      0 = DCT/其他/平坦（不参与训练）
      1 = HORIZONTAL（先当作 scc）
      2 = VERTICAL（先当作 sccall）
    """
    b = block_8x8
    ex = float(np.mean(np.abs(b[:, 1:] - b[:, :-1])))
    ey = float(np.mean(np.abs(b[1:, :] - b[:-1, :])))

    if (ex + ey) < flat_thresh:
        return 0
    if ey > ex * ratio_thresh:
        return 1
    if ex > ey * ratio_thresh:
        return 2
    return 0


def _reservoir_add(reservoir, seen_count: int, block: np.ndarray, k: int, rng: np.random.Generator):
    """
    经典 reservoir sampling：保证在不存全量样本的前提下，均匀抽取 k 个 block
    """
    if k <= 0:
        return reservoir, seen_count
    seen_count += 1
    if len(reservoir) < k:
        reservoir.append(block)
        return reservoir, seen_count
    j = int(rng.integers(0, seen_count))
    if j < k:
        reservoir[j] = block
    return reservoir, seen_count


def update_streaming_stats(sum_x, sum_xx, count, samples_8):
    """
    samples_8: shape (M,8) float64
    更新：
    sum_x  : (8,)
    sum_xx : (8,8)  累计 x^T x
    count  : scalar
    """
    sum_x += samples_8.sum(axis=0)
    sum_xx += samples_8.T @ samples_8
    count += samples_8.shape[0]
    return sum_x, sum_xx, count


def _pca_T_from_stream(sum_x, sum_xx, count: int):
    if count < 10:
        raise RuntimeError("有效样本数太少，训练失败：请检查 --input / 阈值 / stride 等设置。")

    mean = sum_x / count
    exx = sum_xx / count
    cov = (count / (count - 1)) * (exx - np.outer(mean, mean))

    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    T = eigvecs.T.copy()
    for k in range(8):
        j = int(np.argmax(np.abs(T[k])))
        if T[k, j] < 0:
            T[k] *= -1

    ortho_err = float(np.linalg.norm(T @ T.T - np.eye(8), ord="fro"))
    return T, mean, eigvals, ortho_err


def _blocks_to_samples(blocks_8x8: np.ndarray, axis: str):
    """
    blocks_8x8: (B,8,8) float64
    axis:
      - "rows": 取每个 block 的 8 行作为样本
      - "cols": 取每个 block 的 8 列作为样本
      - "both": 行+列
    返回 (M,8)
    """
    if blocks_8x8.size == 0:
        return np.zeros((0, 8), dtype=np.float64)
    if axis == "rows":
        return blocks_8x8.reshape(-1, 8)
    if axis == "cols":
        return blocks_8x8.transpose(0, 2, 1).reshape(-1, 8)
    if axis == "both":
        rows = blocks_8x8.reshape(-1, 8)
        cols = blocks_8x8.transpose(0, 2, 1).reshape(-1, 8)
        return np.concatenate([rows, cols], axis=0)
    raise ValueError(f"Unknown axis={axis}")
def _norm_to_u8(block_8x8: np.ndarray) -> np.ndarray:
    b = block_8x8.astype(np.float64)
    mn, mx = float(b.min()), float(b.max())
    if mx - mn < 1e-12:
        return np.zeros((8, 8), dtype=np.uint8)
    out = (b - mn) / (mx - mn) * 255.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def dump_blocks(blocks: np.ndarray, out_dir: str, prefix: str, max_dump: int = 16):
    """
    blocks: (B,8,8)
    同时保存：
      - png 可视化
      - npy 原始数值
      - txt 文本数值
    """
    os.makedirs(out_dir, exist_ok=True)
    n = min(int(blocks.shape[0]), int(max_dump))
    for i in range(n):
        b = blocks[i].astype(np.float64)

        # 保存原始数值
        np.save(os.path.join(out_dir, f"{prefix}_{i:03d}.npy"), b)
        np.savetxt(
            os.path.join(out_dir, f"{prefix}_{i:03d}.txt"),
            b,
            fmt="%.6f"
        )

        # 保存可视化图片（拉伸到 0~255）
        img_u8 = _norm_to_u8(b)
        Image.fromarray(img_u8, mode="L").save(
            os.path.join(out_dir, f"{prefix}_{i:03d}.png")
        )

def train_mode_T_streaming(
    image_files,
    *,
    out_axis: str,
    axis_map: str = "h_cols_v_rows",
    train_on_diff: str = "none",
    select: str = "reservoir",
    flat_thresh: float,
    ratio_thresh: float,
    mode_selector: str = "diff",
    lshape_t: int = 3,
    max_blocks_per_image_per_class: int,
    max_images=None,
    seed=0,
    use_luma=True,
    center_128=True,
    crop_square=False,
    stride=8,
    dump_blocks_dir=None,
    dump_blocks_per_class=16,
):
    """
    训练两套 8x8 的 1D PCA 基（separable transform kernel）：
      - 水平模式（mode=1）与垂直模式（mode=2）分别统计样本并做 PCA

    选择训练策略：A（更贴合当前代码）
      - 直接在原 block 上做方向分类，再对对应 block 做 PCA 学 T
      - 不走“预测残差”路线，因为当前 fast-jpeg 编解码链路并没有显式的预测/残差编码阶段
    """
    rng = np.random.default_rng(seed)

    if max_images is not None and max_images < len(image_files):
        idx = rng.choice(len(image_files), size=max_images, replace=False)
        image_files = [image_files[i] for i in idx]

    iterator = image_files
    if _HAS_TQDM:
        iterator = tqdm(image_files, desc="Loading images", unit="img")

    sum_x_h = np.zeros((8,), dtype=np.float64)
    sum_xx_h = np.zeros((8, 8), dtype=np.float64)
    count_h = 0
    blocks_h_total = 0

    sum_x_v = np.zeros((8,), dtype=np.float64)
    sum_xx_v = np.zeros((8, 8), dtype=np.float64)
    count_v = 0
    blocks_v_total = 0

    if out_axis == "auto":
        if axis_map == "h_cols_v_rows":
            axis_h_auto, axis_v_auto = "cols", "rows"
        elif axis_map == "h_rows_v_cols":
            axis_h_auto, axis_v_auto = "rows", "cols"
        else:
            raise ValueError(f"Unknown axis_map={axis_map}")
    else:
        axis_h_auto, axis_v_auto = out_axis, out_axis

    for p in iterator:
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            continue

        arr = np.asarray(img, dtype=np.uint8)
        if use_luma:
            y = rgb_to_y(arr)
        else:
            y = np.asarray(img.convert("L"), dtype=np.uint8).astype(np.float64)

        if crop_square:
            side = min(y.shape[0], y.shape[1])
            y = y[:side, :side]

        # decide H/V mode map source for this image
        mode_selector_l = str(mode_selector).lower().strip()
        if mode_selector_l == "diff":
            blocks_for_mm = _blocks_stride8_padded(y)
            ex, ey, strength = _compute_ex_ey_strength(blocks_for_mm)
            mm = _build_mode_map_from_exey(ex, ey, strength, flat_thresh=flat_thresh, ratio_thresh=ratio_thresh)
            strength_map = strength
            blocks_hwb = blocks_for_mm
        elif mode_selector_l == "lshape":
            from util.mode_map import build_mode_map_8x8

            blocks_hwb = _blocks_stride8_padded(y)
            mm = build_mode_map_8x8(
                y_channel=y,
                flat_thresh=flat_thresh,
                ratio_thresh=ratio_thresh,
                selector="lshape",
                lshape_t=int(lshape_t),
            )
            # for topk selection we still need a "strength" score; reuse within-block (Ex+Ey) as a proxy.
            ex, ey, strength = _compute_ex_ey_strength(blocks_hwb)
            strength_map = strength
        else:
            raise ValueError(f"Unknown mode_selector={mode_selector}")

        if int(stride) == 8 and select in ("topk", "random"):
            def _pick(mode_id: int):
                ys, xs = np.where(mm == mode_id)
                if ys.size == 0:
                    return None
                K = int(max_blocks_per_image_per_class)
                if K <= 0:
                    return None
                s = strength_map[ys, xs]
                if ys.size <= K:
                    pick = np.arange(ys.size)
                else:
                    if select == "topk":
                        pick = np.argpartition(s, -K)[-K:]
                        pick = pick[np.argsort(s[pick])[::-1]]
                    else:
                        pick = rng.choice(ys.size, size=K, replace=False)
                return blocks_hwb[ys[pick], xs[pick]]  # (K,8,8)

            bh = _pick(1)
            bv = _pick(2)

            if bh is not None and bh.size > 0:
                bh = bh.astype(np.float64)
                if train_on_diff != "none":
                    diff_kind = train_on_diff
                    if train_on_diff == "auto":
                        diff_kind = "dy"
                    bh = _apply_block_diff(bh, diff_kind)
                elif center_128:
                    bh -= 128.0
                blocks_h_total += int(bh.shape[0])
                samples_h = _blocks_to_samples(bh, axis=axis_h_auto)
                sum_x_h, sum_xx_h, count_h = update_streaming_stats(sum_x_h, sum_xx_h, count_h, samples_h)

            if bv is not None and bv.size > 0:
                bv = bv.astype(np.float64)
                if train_on_diff != "none":
                    diff_kind = train_on_diff
                    if train_on_diff == "auto":
                        diff_kind = "dx"
                    bv = _apply_block_diff(bv, diff_kind)
                elif center_128:
                    bv -= 128.0
                blocks_v_total += int(bv.shape[0])
                samples_v = _blocks_to_samples(bv, axis=axis_v_auto)
                sum_x_v, sum_xx_v, count_v = update_streaming_stats(sum_x_v, sum_xx_v, count_v, samples_v)

        else:
            if select == "topk" and int(stride) != 8:
                raise NotImplementedError("select=topk currently requires stride=8 for performance.")

            # 每张图分别做 reservoir sampling，避免大图占据过多样本
            res_h = []
            res_v = []
            seen_h = 0
            seen_v = 0

            for b in iter_blocks(y, stride=stride) or []:
                mode = classify_block_mode(b, flat_thresh=flat_thresh, ratio_thresh=ratio_thresh)
                if mode == 1:
                    res_h, seen_h = _reservoir_add(res_h, seen_h, b, max_blocks_per_image_per_class, rng)
                elif mode == 2:
                    res_v, seen_v = _reservoir_add(res_v, seen_v, b, max_blocks_per_image_per_class, rng)

            if len(res_h) > 0:
                bh = np.stack(res_h, axis=0).astype(np.float64)
                if train_on_diff != "none":
                    diff_kind = train_on_diff if train_on_diff != "auto" else "dy"
                    bh = _apply_block_diff(bh, diff_kind)
                elif center_128:
                    bh -= 128.0
                blocks_h_total += len(res_h)
                samples_h = _blocks_to_samples(bh, axis=axis_h_auto)
                sum_x_h, sum_xx_h, count_h = update_streaming_stats(sum_x_h, sum_xx_h, count_h, samples_h)

            if len(res_v) > 0:
                bv = np.stack(res_v, axis=0).astype(np.float64)
                if train_on_diff != "none":
                    diff_kind = train_on_diff if train_on_diff != "auto" else "dx"
                    bv = _apply_block_diff(bv, diff_kind)
                elif center_128:
                    bv -= 128.0
                blocks_v_total += len(res_v)
                samples_v = _blocks_to_samples(bv, axis=axis_v_auto)
                sum_x_v, sum_xx_v, count_v = update_streaming_stats(sum_x_v, sum_xx_v, count_v, samples_v)

    Th, mean_h, eig_h, ortho_h = _pca_T_from_stream(sum_x_h, sum_xx_h, count_h)
    Tv, mean_v, eig_v, ortho_v = _pca_T_from_stream(sum_x_v, sum_xx_v, count_v)

    stats = {
        "flat_thresh": float(flat_thresh),
        "ratio_thresh": float(ratio_thresh),
        "select": str(select),
        "stride": int(stride),
        "axis": str(out_axis),
        "axis_map": str(axis_map),
        "train_on_diff": str(train_on_diff),
        "mode_selector": str(mode_selector),
        "lshape_t": int(lshape_t),
        "center_128_used": bool(center_128 and train_on_diff == "none"),
        "blocks_h": int(blocks_h_total),
        "blocks_v": int(blocks_v_total),
        "row_samples_h": int(count_h),
        "row_samples_v": int(count_v),
        "ortho_err_h": float(ortho_h),
        "ortho_err_v": float(ortho_v),
        "eigvals_h": eig_h.tolist(),
        "eigvals_v": eig_v.tolist(),
        "mean_h": mean_h.tolist(),
        "mean_v": mean_v.tolist(),
    }
    return Th, Tv, stats


def main():
    ap = argparse.ArgumentParser(
        "Train horizontal/vertical 8x8 separable transform kernels (streaming PCA) for auto per-block transform."
    )
    ap.add_argument(
        "--input",
        required=True,
        help="图片目录（递归）或 glob pattern（支持 **），例如 D:/screens/ 或 D:/screens/**/*.png",
    )
    ap.add_argument("--out_h", default="T_mode_h.npy", help="输出：水平模式 kernel（mode=1）的 npy 路径")
    ap.add_argument("--out_v", default="T_mode_v.npy", help="输出：垂直模式 kernel（mode=2）的 npy 路径")
    ap.add_argument("--flat_thresh", type=float, default=2.0, help="平坦阈值：Ex+Ey < flat_thresh 视为 DCT")
    ap.add_argument("--ratio_thresh", type=float, default=2.0, help="方向阈值：Ex/Ey 或 Ey/Ex 超过该比率")
    ap.add_argument(
        "--max_blocks_per_image_per_class",
        type=int,
        default=300,
        help="每张图每个方向（H/V）最多抽多少个 8x8 block（建议 200~800）",
    )
    ap.add_argument("--max_images", type=int, default=None, help="最多使用多少张图片（不设则用全部）")
    ap.add_argument("--stride", type=int, default=8, help="扫描取块步长：8=不重叠；16=更快更稀疏；4=更多样本更慢")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_luma", action="store_true", help="不用 RGB->Y，直接用灰度")
    ap.add_argument("--no_center128", action="store_true", help="不做 -128 中心化（一般建议做）")
    ap.add_argument("--crop_square", action="store_true", help="把每张图裁成正方形再取块（一般不需要）")
    ap.add_argument(
        "--axis",
        default="auto",
        choices=["auto", "rows", "cols", "both"],
        help="训练用样本方向：auto=H用cols、V用rows；rows/cols/both=两类都用同一种",
    )
    ap.add_argument(
        "--axis_map",
        default="h_cols_v_rows",
        choices=["h_cols_v_rows", "h_rows_v_cols"],
        help="当 --axis=auto 时，指定 H/V 分别用 rows 还是 cols 来训练 1D 基（用于排查方向错配）。",
    )
    ap.add_argument(
        "--select",
        default="reservoir",
        choices=["reservoir", "topk", "random"],
        help="每张图每个方向如何挑 block：reservoir=均匀抽样；topk=按(Ex+Ey)取强边缘 top-k（推荐屏幕内容）；random=随机不放回。",
    )
    ap.add_argument(
        "--train_on_diff",
        default="none",
        choices=["none", "auto", "dx", "dy"],
        help="训练样本是否用方向差分：none=原像素；auto=H用dy、V用dx；dx/dy=两类都用同一种（更偏边缘/文字）。",
    )
    ap.add_argument(
        "--mode_selector",
        default="diff",
        choices=["diff", "lshape"],
        help="训练时用哪种方式把 block 分到 H/V：diff=块内Ex/Ey；lshape=相邻top+left L形模板Sobel。",
    )
    ap.add_argument("--lshape_t", type=int, default=3, help="L-shape thickness T for --mode_selector lshape.")
    args = ap.parse_args()

    files = list_images_recursive(args.input)
    print(f"[INFO] Found {len(files)} images.")
    if len(files) == 0:
        raise RuntimeError("未找到任何图片，请检查 --input 路径或 pattern。")

    Th, Tv, stats = train_mode_T_streaming(
        files,
        out_axis=args.axis,
        axis_map=args.axis_map,
        train_on_diff=args.train_on_diff,
        select=args.select,
        flat_thresh=args.flat_thresh,
        ratio_thresh=args.ratio_thresh,
        mode_selector=args.mode_selector,
        lshape_t=int(args.lshape_t),
        max_blocks_per_image_per_class=args.max_blocks_per_image_per_class,
        max_images=args.max_images,
        seed=args.seed,
        use_luma=not args.no_luma,
        center_128=not args.no_center128,
        crop_square=args.crop_square,
        stride=args.stride,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_h)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_v)), exist_ok=True)
    np.save(args.out_h, Th)
    np.save(args.out_v, Tv)

    print("[OK] Saved horizontal T to:", args.out_h)
    print("[OK] Saved vertical   T to:", args.out_v)
    print("T shapes:", Th.shape, Tv.shape)
    print("Stats:", {k: stats[k] for k in ["blocks_h", "blocks_v", "row_samples_h", "row_samples_v", "ortho_err_h", "ortho_err_v"]})
    if not _HAS_TQDM:
        print("[TIP] 安装 tqdm 可显示进度条：pip install tqdm")

    print("\n[USE WITH AUTO MODE]")
    print("  set FASTJPEG_TRANSFORM_MODE=auto")
    print("  set FASTJPEG_T_PATH_SCC   =", os.path.abspath(args.out_h))
    print("  set FASTJPEG_T_PATH_SCCALL=", os.path.abspath(args.out_v))
    print("  (可选) set FASTJPEG_AUTO_FLAT_THRESH =", stats["flat_thresh"])
    print("  (可选) set FASTJPEG_AUTO_RATIO_THRESH =", stats["ratio_thresh"])


if __name__ == "__main__":
    main()

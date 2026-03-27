# train_T.py
import argparse
import os
import glob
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
    else:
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
            yield y[i:i+8, j:j+8]


def update_streaming_stats(sum_x, sum_xx, count, rows_8x8):
    """
    rows_8x8: shape (M,8) float64
    更新：
    sum_x  : (8,)
    sum_xx : (8,8)  累计 x^T x
    count  : scalar
    """
    # rows: (M,8)
    sum_x += rows_8x8.sum(axis=0)
    sum_xx += rows_8x8.T @ rows_8x8
    count += rows_8x8.shape[0]
    return sum_x, sum_xx, count


def train_T_streaming(
    image_files,
    max_blocks_per_image=300,
    max_images=None,
    seed=0,
    use_luma=True,
    center_128=True,
    crop_square=False,
    stride=8,
):
    """
    流式训练 8x8 的 1D PCA 基（按行样本学习）：
    - 不保存全部样本，直接累计均值与协方差
    - 输出：T(8,8)、mean(8,)
    """
    rng = np.random.default_rng(seed)

    if max_images is not None:
        # 随机抽 max_images 张图，避免全量 1000 张都跑
        if max_images < len(image_files):
            idx = rng.choice(len(image_files), size=max_images, replace=False)
            image_files = [image_files[i] for i in idx]

    total = len(image_files)
    iterator = image_files
    if _HAS_TQDM:
        iterator = tqdm(image_files, desc="Loading images", unit="img")

    # 流式统计量
    sum_x = np.zeros((8,), dtype=np.float64)
    sum_xx = np.zeros((8, 8), dtype=np.float64)
    count = 0

    for t, p in enumerate(iterator, 1):
        if (not _HAS_TQDM) and (t == 1 or t % 20 == 0):
            print(f"[{t}/{total}] reading: {p}")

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

        # 生成所有候选 blocks（按 stride 扫描）
        blocks = list(iter_blocks(y, stride=stride))
        if len(blocks) == 0:
            continue

        # 随机抽 blocks（避免每张图样本太多）
        take = min(max_blocks_per_image, len(blocks))
        chosen = rng.choice(len(blocks), size=take, replace=False)

        # 收集本图的行样本 (take*8, 8)
        rows_list = []
        for idx in chosen:
            block = blocks[idx].astype(np.float64)
            if center_128:
                block = block - 128.0
            rows_list.append(block)  # (8,8)

        blocks_sel = np.stack(rows_list, axis=0)      # (B,8,8)
        rows = blocks_sel.reshape(-1, 8)              # (B*8,8)

        # 更新流式统计量
        sum_x, sum_xx, count = update_streaming_stats(sum_x, sum_xx, count, rows)

    if count < 10:
        raise RuntimeError("有效样本数太少，训练失败：请检查图片路径、stride、max_blocks_per_image 等设置。")

    # 均值
    mean = sum_x / count  # (8,)

    # 协方差：Cov = E[xx^T] - mean^T mean
    # 这里用无偏估计：(count/(count-1)) 修正
    Exx = sum_xx / count
    Cov = (count / (count - 1)) * (Exx - np.outer(mean, mean))

    # 特征分解
    eigvals, eigvecs = np.linalg.eigh(Cov)  # eigvecs 列向量
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # 构造 T：每一行一个 1D 基（长度8）
    T = eigvecs.T.copy()

    # 统一符号（可选）：让每行最大幅值元素为正
    for k in range(8):
        j = np.argmax(np.abs(T[k]))
        if T[k, j] < 0:
            T[k] *= -1

    ortho_err = np.linalg.norm(T @ T.T - np.eye(8), ord="fro")

    return T, mean, eigvals, ortho_err, count


def main():
    ap = argparse.ArgumentParser("Train 8x8 separable transform kernel T for screen-content images (streaming PCA).")
    ap.add_argument("--input", required=True,
                    help="图片目录（递归）或 glob pattern（支持 **），例如 D:/screens/ 或 D:/screens/**/*.png")
    ap.add_argument("--out", default="T_scc.npy", help="输出 T 的 npy 路径")
    ap.add_argument("--max_blocks_per_image", type=int, default=300,
                    help="每张图最多抽多少个 8x8 block（建议 200~500）")
    ap.add_argument("--max_images", type=int, default=None,
                    help="最多使用多少张图片（不设则用全部）")
    ap.add_argument("--stride", type=int, default=8,
                    help="扫描取块步长：8=不重叠；16=更快更稀疏；4=更多样本更慢")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_luma", action="store_true",
                    help="不用 RGB->Y，直接用灰度")
    ap.add_argument("--no_center128", action="store_true",
                    help="不做 -128 中心化（一般建议做）")
    ap.add_argument("--crop_square", action="store_true",
                    help="把每张图裁成正方形再取块（一般不需要，除非你数据很奇怪）")
    args = ap.parse_args()

    files = list_images_recursive(args.input)
    print(f"[INFO] Found {len(files)} images.")
    if len(files) == 0:
        raise RuntimeError("未找到任何图片，请检查 --input 路径或 pattern。")

    T, mean, eigvals, ortho_err, count = train_T_streaming(
        files,
        max_blocks_per_image=args.max_blocks_per_image,
        max_images=args.max_images,
        seed=args.seed,
        use_luma=not args.no_luma,
        center_128=not args.no_center128,
        crop_square=args.crop_square,
        stride=args.stride,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.save(args.out, T)

    print("[OK] Saved T to:", args.out)
    print("T shape:", T.shape)
    print("Total row-samples used:", int(count))
    print("Orthogonality error ||T T^T - I||_F =", float(ortho_err))
    print("Top-8 eigenvalues (desc):", eigvals.tolist())
    print("Mean (length-8):", mean.tolist())
    if not _HAS_TQDM:
        print("[TIP] 安装 tqdm 可显示进度条：pip install tqdm")


if __name__ == "__main__":
    main()
import os
import math
import numpy as np
from PIL import Image

from encoder.encode import encode
from decoder.decode import decode
from util.encoding_stages import STAGE_JPEG
from util import EncodingResult


def psnr_u8(img_a_u8: np.ndarray, img_b_u8: np.ndarray) -> float:
    a = img_a_u8.astype(np.float64)
    b = img_b_u8.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return 99.0
    return 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)


def load_rgb_u8(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def rgb_to_ycbcr_channels(rgb_u8: np.ndarray):
    img = Image.fromarray(rgb_u8).convert("YCbCr")   # 不再传 mode 参数
    ycbcr = np.asarray(img, dtype=np.float64)
    return ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]


def ycbcr_to_rgb_u8(ycbcr: np.ndarray) -> np.ndarray:
    ycbcr_u8 = np.clip(ycbcr, 0, 255).astype(np.uint8)
    img = Image.fromarray(ycbcr_u8, "YCbCr").convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def save_rgb(path: str, rgb_u8: np.ndarray):
    Image.fromarray(rgb_u8, "RGB").save(path)


def save_diff(path: str, rgb_in: np.ndarray, rgb_rec: np.ndarray):
    # 可视化差异：abs diff * 4（防止太暗）
    diff = np.abs(rgb_in.astype(np.int16) - rgb_rec.astype(np.int16)).astype(np.float32)
    diff = np.clip(diff * 4.0, 0, 255).astype(np.uint8)
    Image.fromarray(diff, "RGB").save(path)


def one_run(rgb_u8: np.ndarray, mode: str, adaptive: bool, t_path: str | None, out_dir: str):
    H, W = rgb_u8.shape[:2]
    y, cb, cr = rgb_to_ycbcr_channels(rgb_u8)

    # env
    os.environ["FASTJPEG_TRANSFORM_MODE"] = mode
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if adaptive else "0"
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    if t_path is not None:
        os.environ["FASTJPEG_T_PATH"] = t_path
    else:
        # avoid leaking prior run settings
        os.environ.pop("FASTJPEG_T_PATH", None)

    # For auto mode: both placeholder kernels must be available
    # Allow overriding from the outer environment for easy experiments.
    if mode == "auto":
        os.environ["FASTJPEG_T_PATH_SCC"] = os.environ.get("FASTJPEG_T_PATH_SCC", "T_scc.npy")
        os.environ["FASTJPEG_T_PATH_SCCALL"] = os.environ.get("FASTJPEG_T_PATH_SCCALL", "T_sccall.npy")
    else:
        os.environ.pop("FASTJPEG_T_PATH_SCC", None)
        os.environ.pop("FASTJPEG_T_PATH_SCCALL", None)

    tag = "adapt" if adaptive else "fixed"
    prefix = f"{mode}_{tag}"

    jpg_path = os.path.join(out_dir, f"out_{prefix}.jpg")
    rec_path = os.path.join(out_dir, f"rec_{prefix}.png")
    diff_path = os.path.join(out_dir, f"diff_{prefix}.png")
    mode_map_path = os.path.join(out_dir, f"mode_{prefix}.png")

    # encode
    enc = encode(
        y_channel=y, cb_channel=cb, cr_channel=cr,
        img_width=W, img_height=H,
        last_encoding_stage=STAGE_JPEG,
        verbose=False
    )
    with open(jpg_path, "wb") as f:
        f.write(enc.jpeg_bitstream)

    # optional: visualize mode map (auto mode only)
    if getattr(enc, "mode_map", None) is not None:
        mm = enc.mode_map.astype(np.uint8)
        # color code: DCT=black, HORIZONTAL=green, VERTICAL=red
        vis = np.zeros((mm.shape[0], mm.shape[1], 3), dtype=np.uint8)
        vis[mm == 1] = (0, 255, 0)
        vis[mm == 2] = (255, 0, 0)
        Image.fromarray(vis, "RGB").resize((W, H), resample=Image.NEAREST).save(mode_map_path)

    # decode
    er = EncodingResult(img_width=W, img_height=H)
    er.jpeg_bitstream = enc.jpeg_bitstream
    ycbcr_rec = decode(er, STAGE_JPEG)
    rgb_rec_u8 = ycbcr_to_rgb_u8(ycbcr_rec)

    # save rec + diff
    save_rgb(rec_path, rgb_rec_u8)
    save_diff(diff_path, rgb_u8, rgb_rec_u8)

    # metrics
    size_bytes = len(enc.jpeg_bitstream)
    bpp = (size_bytes * 8.0) / (W * H)
    psnr = psnr_u8(rgb_u8, rgb_rec_u8)

    return {
        "mode": mode, "adaptive": adaptive, "t_path": t_path or "",
        "jpg": os.path.abspath(jpg_path),
        "rec": os.path.abspath(rec_path),
        "diff": os.path.abspath(diff_path),
        "mode_map": os.path.abspath(mode_map_path) if getattr(enc, "mode_map", None) is not None else "",
        "bytes": size_bytes, "bpp": bpp, "psnr": psnr,
    }


def main():
    in_path = "input.tiff"  # 改成你的 tiff 路径
    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    rgb_u8 = load_rgb_u8(in_path)
    H, W = rgb_u8.shape[:2]
    print(f"[INPUT] {in_path}  shape={H}x{W}")

    # 保存输入图，便于对照
    input_copy = os.path.join(out_dir, "input_rgb.png")
    save_rgb(input_copy, rgb_u8)
    print("[WROTE]", os.path.abspath(input_copy))

    runs = [
    #     ("dct", False, None),
    #     ("hadamard", False, None),
    #     ("scc", True, "T_scc.npy"),
    #     ("sccall", True, "T_sccall.npy"),
        ("auto", True, None),
    ]

    results = []
    for mode, adaptive, t_path in runs:
        r = one_run(rgb_u8, mode, adaptive, t_path, out_dir)
        results.append(r)
        tag = "ADAPT" if adaptive else "FIXED"
        print(f"[DONE] {mode:8s} {tag:5s} bytes={r['bytes']:7d} bpp={r['bpp']:.4f} PSNR={r['psnr']:.2f}dB")
        print("       JPG :", r["jpg"])
        print("       REC :", r["rec"])
        print("       DIFF:", r["diff"])
        if r.get("mode_map"):
            print("       MODE:", r["mode_map"])

    print("\n=== Summary (bpp lower is better, PSNR higher is better) ===")
    for r in results:
        tag = "ADAPT" if r["adaptive"] else "FIXED"
        print(f"{r['mode']:8s} {tag:5s}  bpp={r['bpp']:.4f}  PSNR={r['psnr']:.2f}")


if __name__ == "__main__":
    main()

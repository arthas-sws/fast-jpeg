import os
import sys
import math
from pathlib import Path
import csv

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from util.color_conversion import rgb_to_ycbcr
from util.encoding_stages import STAGE_JPEG
from util.encoding_result import EncodingResult
from encoder.encode import encode as encode_jpeg
from decoder.decode import decode as decode_jpeg
from encoder.encode_nostream import encode_nostream
from decoder.decode_nostream import decode_nostream


OUT_ROOT = Path("outputs/blk_diag")
DATASET_DIR = Path("test-img/screentest")
IMAGE_IDS = {"012", "028", "092", "044", "060", "076"}
QS = [90, 95, 100]


def psnr_y(y0: np.ndarray, y1: np.ndarray) -> float:
    a = y0.astype(np.float64)
    b = y1.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def bpp_from_bytes(nbytes: int, w: int, h: int) -> float:
    return float((nbytes * 8.0) / max(1, w * h))


def bd_rate(R1, P1, R2, P2):
    R1 = np.array(R1, dtype=np.float64)
    R2 = np.array(R2, dtype=np.float64)
    P1 = np.array(P1, dtype=np.float64)
    P2 = np.array(P2, dtype=np.float64)
    lR1 = np.log(R1)
    lR2 = np.log(R2)
    p1 = np.polyfit(P1, lR1, 3)
    p2 = np.polyfit(P2, lR2, 3)
    pmin = max(float(np.min(P1)), float(np.min(P2)))
    pmax = min(float(np.max(P1)), float(np.max(P2)))
    if pmax <= pmin:
        return float("nan")
    ip1 = np.polyint(p1)
    ip2 = np.polyint(p2)
    int1 = np.polyval(ip1, pmax) - np.polyval(ip1, pmin)
    int2 = np.polyval(ip2, pmax) - np.polyval(ip2, pmin)
    avg_diff = (int2 - int1) / (pmax - pmin)
    return (math.exp(avg_diff) - 1.0) * 100.0


def run_one(image_path: Path, q: int, method: str):
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    ycbcr = rgb_to_ycbcr(rgb)
    y = ycbcr[..., 0]

    if method == "jpeg":
        os.environ["FASTJPEG_PREDICT_MODE"] = "off"
        os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
        enc = encode_jpeg(
            y_channel=y,
            cb_channel=ycbcr[..., 1],
            cr_channel=ycbcr[..., 2],
            img_width=rgb.shape[1],
            img_height=rgb.shape[0],
            last_encoding_stage=STAGE_JPEG,
            verbose=False,
        )
        er = EncodingResult(img_width=rgb.shape[1], img_height=rgb.shape[0])
        er.jpeg_bitstream = enc.jpeg_bitstream
        ycbcr_rec = decode_jpeg(er, STAGE_JPEG)
    else:
        os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
        for k in [
            "FASTJPEG_BRIGHT_A1_DC",
            "FASTJPEG_BRIGHT_PROXY_FALLBACK",
            "FASTJPEG_BRIGHT_PROXY_FLAT_ONLY",
            "FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX",
            "FASTJPEG_BRIGHT_PROXY_REF_SELECT",
        ]:
            os.environ.pop(k, None)
        if method == "bright_proxy_fallback":
            os.environ["FASTJPEG_BRIGHT_PROXY_FALLBACK"] = "1"
        elif method == "bright_proxy_flat_only":
            os.environ["FASTJPEG_BRIGHT_PROXY_FLAT_ONLY"] = "1"
            os.environ["FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX"] = "2.0"
        elif method == "bright_proxy_ref_select":
            os.environ["FASTJPEG_BRIGHT_PROXY_REF_SELECT"] = "1"
        os.environ["FASTJPEG_PREDICT_MODE"] = "on"
        os.environ["FASTJPEG_PRED_VARIANT"] = "hvn_det"
        os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
        os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"
        enc = encode_nostream(
            y_channel=y,
            cb_channel=ycbcr[..., 1],
            cr_channel=ycbcr[..., 2],
            img_width=rgb.shape[1],
            img_height=rgb.shape[0],
            last_encoding_stage=STAGE_JPEG,
            verbose=False,
        )
        er = EncodingResult(img_width=rgb.shape[1], img_height=rgb.shape[0])
        er.jpeg_bitstream = enc.jpeg_bitstream
        ycbcr_rec = decode_nostream(er, STAGE_JPEG)

    bpp = bpp_from_bytes(len(enc.jpeg_bitstream), rgb.shape[1], rgb.shape[0])
    y_rec = np.asarray(ycbcr_rec[..., 0], dtype=np.float64)
    psnr = psnr_y(y, y_rec)
    return bpp, psnr


def main():
    images = [p for p in sorted(DATASET_DIR.iterdir()) if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}]
    images = [p for p in images if p.stem in IMAGE_IDS]
    if not images:
        raise RuntimeError("No matching images found.")

    methods = ["baseline", "bright_proxy_fallback", "bright_proxy_flat_only", "bright_proxy_ref_select", "jpeg"]
    per_point_rows = []
    summary_rows = []

    for img_path in images:
        per_method = {m: {"bpp": [], "psnr": []} for m in methods}
        for q in QS:
            os.environ["FASTJPEG_QUALITY"] = str(q)
            for m in methods:
                bpp, psnr = run_one(img_path, q, m)
                per_method[m]["bpp"].append(bpp)
                per_method[m]["psnr"].append(psnr)
                per_point_rows.append({
                    "image_id": img_path.stem,
                    "method": m,
                    "q": q,
                    "bpp": bpp,
                    "psnr_y": psnr,
                })

        # BD-rate summary vs baseline and jpeg
        base = per_method["baseline"]
        jpeg = per_method["jpeg"]
        for m in ["baseline", "bright_proxy_fallback", "bright_proxy_flat_only", "bright_proxy_ref_select"]:
            cur = per_method[m]
            bd_vs_base = 0.0 if m == "baseline" else bd_rate(base["bpp"], base["psnr"], cur["bpp"], cur["psnr"])
            bd_vs_jpeg = bd_rate(jpeg["bpp"], jpeg["psnr"], cur["bpp"], cur["psnr"])
            summary_rows.append({
                "image_id": img_path.stem,
                "method": m,
                "bpp_q90": cur["bpp"][0],
                "psnr_y_q90": cur["psnr"][0],
                "bpp_q95": cur["bpp"][1],
                "psnr_y_q95": cur["psnr"][1],
                "bpp_q100": cur["bpp"][2],
                "psnr_y_q100": cur["psnr"][2],
                "bd_rate_vs_baseline": bd_vs_base,
                "bd_rate_vs_jpeg": bd_vs_jpeg,
            })

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    per_point_path = OUT_ROOT / "rd_points.csv"
    summary_path = OUT_ROOT / "rd_bdrate_compare.csv"
    with per_point_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_point_rows[0].keys()))
        w.writeheader()
        w.writerows(per_point_rows)
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"[DONE] per_point={per_point_path}")
    print(f"[DONE] summary={summary_path}")


if __name__ == "__main__":
    main()

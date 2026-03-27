import argparse
import csv
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util.color_conversion import rgb_to_ycbcr
from util.encoding_stages import STAGE_JPEG
from util.encoding_result import EncodingResult
from encoder.encode_nostream import encode_nostream
from decoder.decode_nostream import decode_nostream


OUT_DIR = Path("outputs/blk_diag")
DATASET_DIR = Path("test-img/screentest")
IMAGE_IDS = ["012", "028", "092"]
QS = [90, 95, 100]

FEATS = ["lt", "refp", "sum"]
THRS = [0.0, 2.0, 4.0, 8.0, 16.0, 32.0]


def psnr_y(y0: np.ndarray, y1: np.ndarray) -> float:
    a = y0.astype(np.float64)
    b = y1.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def bpp_from_bytes(nbytes: int, w: int, h: int) -> float:
    return float((nbytes * 8.0) / max(1, w * h))


def run_one(img, q: int, feat: str, thr: float) -> tuple[float, float]:
    os.environ["FASTJPEG_QUALITY"] = str(int(q))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    os.environ["FASTJPEG_PREDICT_MODE"] = "on"
    os.environ["FASTJPEG_PRED_VARIANT"] = "hvn_det"
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"
    os.environ["FASTJPEG_HVN_DC_RISK_GATE"] = "1"
    os.environ["FASTJPEG_HVN_DC_RISK_FEAT"] = str(feat)
    os.environ["FASTJPEG_HVN_DC_RISK_THRESH"] = str(float(thr))

    enc = encode_nostream(
        y_channel=img["y"],
        cb_channel=img["cb"],
        cr_channel=img["cr"],
        img_width=img["w"],
        img_height=img["h"],
        last_encoding_stage=STAGE_JPEG,
        verbose=False,
    )
    er = EncodingResult(img_width=img["w"], img_height=img["h"])
    er.jpeg_bitstream = enc.jpeg_bitstream
    ycbcr_rec = decode_nostream(er, STAGE_JPEG)
    bpp = bpp_from_bytes(len(enc.jpeg_bitstream), img["w"], img["h"])
    y_rec = np.asarray(ycbcr_rec[..., 0], dtype=np.float64)
    psnr = psnr_y(img["y"], y_rec)
    return bpp, psnr


def run_baseline(img, q: int) -> tuple[float, float]:
    os.environ["FASTJPEG_QUALITY"] = str(int(q))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    os.environ["FASTJPEG_PREDICT_MODE"] = "on"
    os.environ["FASTJPEG_PRED_VARIANT"] = "hvn_det"
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"
    os.environ["FASTJPEG_HVN_DC_RISK_GATE"] = "0"

    enc = encode_nostream(
        y_channel=img["y"],
        cb_channel=img["cb"],
        cr_channel=img["cr"],
        img_width=img["w"],
        img_height=img["h"],
        last_encoding_stage=STAGE_JPEG,
        verbose=False,
    )
    er = EncodingResult(img_width=img["w"], img_height=img["h"])
    er.jpeg_bitstream = enc.jpeg_bitstream
    ycbcr_rec = decode_nostream(er, STAGE_JPEG)
    bpp = bpp_from_bytes(len(enc.jpeg_bitstream), img["w"], img["h"])
    y_rec = np.asarray(ycbcr_rec[..., 0], dtype=np.float64)
    psnr = psnr_y(img["y"], y_rec)
    return bpp, psnr


def main():
    ap = argparse.ArgumentParser("Scan DC-risk gate thresholds for hvn_det baseline.")
    ap.add_argument("--images", default=",".join(IMAGE_IDS))
    ap.add_argument("--feats", default=",".join(FEATS))
    ap.add_argument("--thrs", default=",".join(str(t) for t in THRS))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    img_set = [s.strip() for s in str(args.images).split(",") if s.strip()]
    feats = [s.strip() for s in str(args.feats).split(",") if s.strip()]
    thrs = [float(s.strip()) for s in str(args.thrs).split(",") if s.strip()]

    images = []
    for p in sorted(DATASET_DIR.iterdir()):
        if not p.is_file():
            continue
        if p.stem not in img_set:
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        ycc = rgb_to_ycbcr(rgb)
        images.append(
            {
                "id": p.stem,
                "w": int(rgb.shape[1]),
                "h": int(rgb.shape[0]),
                "y": ycc[..., 0].astype(np.float64),
                "cb": ycc[..., 1].astype(np.float64),
                "cr": ycc[..., 2].astype(np.float64),
            }
        )
    if not images:
        raise RuntimeError("No images found.")

    out_path = OUT_DIR / "scan_dc_risk_gate.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = set()
    if args.resume and out_path.exists():
        with out_path.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                key = (row["image_id"], row["q"], row["feat"], str(row["thr"]))
                existing.add(key)

    first_write = not out_path.exists()
    with out_path.open("a", encoding="utf-8", newline="") as f:
        writer = None
        for img in images:
            for q in QS:
                key = (img["id"], str(q), "baseline", "")
                if key not in existing:
                    bpp_base, psnr_base = run_baseline(img, q)
                    row = {
                        "image_id": img["id"],
                        "q": q,
                        "feat": "baseline",
                        "thr": "",
                        "bpp": bpp_base,
                        "psnr_y": psnr_base,
                    }
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                        if first_write:
                            writer.writeheader()
                            first_write = False
                    writer.writerow(row)
                    f.flush()

                for feat in feats:
                    for thr in thrs:
                        key = (img["id"], str(q), feat, str(thr))
                        if key in existing:
                            continue
                        bpp, psnr = run_one(img, q, feat, thr)
                        row = {
                            "image_id": img["id"],
                            "q": q,
                            "feat": feat,
                            "thr": thr,
                            "bpp": bpp,
                            "psnr_y": psnr,
                        }
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                            if first_write:
                                writer.writeheader()
                                first_write = False
                        writer.writerow(row)
                        f.flush()

    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()

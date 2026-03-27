import argparse
import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from util.color_conversion import rgb_to_ycbcr
from util.encoding_stages import STAGE_JPEG
from encoder.encode_nostream import encode_nostream


OUT_DIR = Path("outputs/blk_diag")
DATASET_DIR = Path("test-img/screentest")
IMAGE_IDS = ["012", "028", "092"]
QS = [90, 95, 100]

RISK_FEATS = ["lt", "refp", "sum"]
RISK_THRS = [0.0, 4.0, 8.0]
BENEFIT_FEATS = ["var", "grad", "consistency", "corr"]
BENEFIT_THRS = {
    "var": [10.0, 50.0],
    "grad": [1.0, 4.0],
    "consistency": [0.6, 0.8],
    "corr": [0.6, 0.8],
}
FALLBACKS = ["none", "pred_dct", "dc"]


def psnr_y(y0: np.ndarray, y1: np.ndarray) -> float:
    a = y0.astype(np.float64)
    b = y1.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def bpp_from_bytes(nbytes: int, w: int, h: int) -> float:
    return float((nbytes * 8.0) / max(1, w * h))


def _blocks_to_image(blocks: np.ndarray, h: int, w: int) -> np.ndarray:
    hb = (h + 7) // 8
    wb = (w + 7) // 8
    out = np.zeros((hb * 8, wb * 8), dtype=np.float64)
    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            out[r * 8:(r + 1) * 8, c * 8:(c + 1) * 8] = blocks[i]
    return out[:h, :w]


def _recon_y_from_enc(enc, h: int, w: int) -> np.ndarray:
    recon = getattr(enc, "_predictive_recon_y", None)
    if recon is None:
        recon = getattr(enc, "mcus_y", None)
    if recon is None:
        raise RuntimeError("No recon blocks available for fast PSNR.")
    return _blocks_to_image(np.asarray(recon, dtype=np.float64), h, w)


def run_one(img, q: int, risk_feat: str, risk_th: float, benefit_feat: str, benefit_th: float, fallback: str) -> tuple[float, float]:
    os.environ["FASTJPEG_QUALITY"] = str(int(q))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    os.environ["FASTJPEG_PREDICT_MODE"] = "on"
    os.environ["FASTJPEG_PRED_VARIANT"] = "hvn_det"
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"
    os.environ["FASTJPEG_HVN_DC_RISK_GATE"] = "1"
    os.environ["FASTJPEG_HVN_DC_RISK_FEAT"] = str(risk_feat)
    os.environ["FASTJPEG_HVN_DC_RISK_THRESH"] = str(float(risk_th))
    os.environ["FASTJPEG_HVN_DC_RISK_BENEFIT"] = str(benefit_feat)
    os.environ["FASTJPEG_HVN_DC_RISK_BENEFIT_THRESH"] = str(float(benefit_th))
    os.environ["FASTJPEG_HVN_DC_RISK_FALLBACK"] = str(fallback)

    enc = encode_nostream(
        y_channel=img["y"],
        cb_channel=img["cb"],
        cr_channel=img["cr"],
        img_width=img["w"],
        img_height=img["h"],
        last_encoding_stage=STAGE_JPEG,
        verbose=False,
    )
    bpp = bpp_from_bytes(len(enc.jpeg_bitstream), img["w"], img["h"])
    y_rec = _recon_y_from_enc(enc, img["h"], img["w"])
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
    bpp = bpp_from_bytes(len(enc.jpeg_bitstream), img["w"], img["h"])
    y_rec = _recon_y_from_enc(enc, img["h"], img["w"])
    psnr = psnr_y(img["y"], y_rec)
    return bpp, psnr


def main():
    ap = argparse.ArgumentParser("Scan two-stage DC-risk gate for hvn_det baseline.")
    ap.add_argument("--images", default=",".join(IMAGE_IDS))
    ap.add_argument("--qs", default=",".join(str(q) for q in QS))
    ap.add_argument("--risk_feats", default=",".join(RISK_FEATS))
    ap.add_argument("--risk_thrs", default=",".join(str(t) for t in RISK_THRS))
    ap.add_argument("--benefit_feats", default=",".join(BENEFIT_FEATS))
    ap.add_argument("--benefit_thrs", default="")
    ap.add_argument("--fallbacks", default=",".join(FALLBACKS))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out_prefix", default="scan_dc_risk_gate2")
    args = ap.parse_args()

    img_set = [s.strip() for s in str(args.images).split(",") if s.strip()]
    qs = [int(s.strip()) for s in str(args.qs).split(",") if s.strip()]
    risk_feats = [s.strip() for s in str(args.risk_feats).split(",") if s.strip()]
    risk_thrs = [float(s.strip()) for s in str(args.risk_thrs).split(",") if s.strip()]
    benefit_feats = [s.strip() for s in str(args.benefit_feats).split(",") if s.strip()]
    fallback_modes = [s.strip() for s in str(args.fallbacks).split(",") if s.strip()]

    custom_benefit_thrs = {}
    if str(args.benefit_thrs).strip():
        for part in str(args.benefit_thrs).split(";"):
            if not part.strip():
                continue
            name, vals = part.split(":")
            custom_benefit_thrs[name.strip()] = [float(x.strip()) for x in vals.split(",") if x.strip()]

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

    out_points = OUT_DIR / f"{args.out_prefix}_points.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = set()
    if args.resume and out_points.exists():
        with out_points.open("r", encoding="utf-8", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                key = (
                    row["image_id"],
                    row["q"],
                    row["risk_feat"],
                    row["risk_th"],
                    row["benefit_feat"],
                    row["benefit_th"],
                    row["fallback"],
                )
                existing.add(key)

    first_write = not out_points.exists()
    with out_points.open("a", encoding="utf-8", newline="") as f:
        writer = None
        for img in images:
            for q in qs:
                key = (img["id"], str(q), "baseline", "", "", "", "")
                if key not in existing:
                    bpp_base, psnr_base = run_baseline(img, q)
                    row = {
                        "image_id": img["id"],
                        "q": q,
                        "risk_feat": "baseline",
                        "risk_th": "",
                        "benefit_feat": "",
                        "benefit_th": "",
                        "fallback": "",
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

                for risk_feat in risk_feats:
                    for risk_th in risk_thrs:
                        for benefit_feat in benefit_feats:
                            bths = custom_benefit_thrs.get(benefit_feat, BENEFIT_THRS.get(benefit_feat, [0.0]))
                            for benefit_th in bths:
                                for fb in fallback_modes:
                                    key = (
                                        img["id"],
                                        str(q),
                                        risk_feat,
                                        str(risk_th),
                                        benefit_feat,
                                        str(benefit_th),
                                        fb,
                                    )
                                    if key in existing:
                                        continue
                                    bpp, psnr = run_one(img, q, risk_feat, risk_th, benefit_feat, benefit_th, fb)
                                    row = {
                                        "image_id": img["id"],
                                        "q": q,
                                        "risk_feat": risk_feat,
                                        "risk_th": risk_th,
                                        "benefit_feat": benefit_feat,
                                        "benefit_th": benefit_th,
                                        "fallback": fb,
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

    # Build summary ranking
    rows = []
    with out_points.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    baseline = {(r["image_id"], r["q"]): r for r in rows if r["risk_feat"] == "baseline"}
    configs = defaultdict(list)  # cfg -> list of (img, q, dbpp, dpsnr)
    for r in rows:
        if r["risk_feat"] == "baseline":
            continue
        key = (
            r["risk_feat"],
            r["risk_th"],
            r["benefit_feat"],
            r["benefit_th"],
            r["fallback"],
        )
        b = baseline[(r["image_id"], r["q"])]
        dbpp = float(r["bpp"]) - float(b["bpp"])
        dpsnr = float(r["psnr_y"]) - float(b["psnr_y"])
        configs[key].append((r["image_id"], r["q"], dbpp, dpsnr))

    summary_rows = []
    for key, lst in configs.items():
        by_img = defaultdict(list)
        for img, q, dbpp, dpsnr in lst:
            by_img[img].append((dbpp, dpsnr))
        # per-image averages
        img_stats = {}
        for img, vals in by_img.items():
            adbpp = sum(v[0] for v in vals) / len(vals)
            adpsnr = sum(v[1] for v in vals) / len(vals)
            img_stats[img] = (adbpp, adpsnr)

        all_positive = True
        gains = []
        for img in img_set:
            adbpp, adpsnr = img_stats.get(img, (0.0, 0.0))
            # define positive as bpp not worse and psnr not worse
            if adbpp > 0.0 or adpsnr < 0.0:
                all_positive = False
            gain = -adbpp
            if adpsnr < 0.0:
                gain -= 1000.0
            gains.append(gain)

        min_gain = min(gains) if gains else -1e9
        summary_rows.append({
            "risk_feat": key[0],
            "risk_th": key[1],
            "benefit_feat": key[2],
            "benefit_th": key[3],
            "fallback": key[4],
            "all_positive": 1 if all_positive else 0,
            "min_gain": min_gain,
            "avg_dbpp_012": img_stats.get("012", (0.0, 0.0))[0],
            "avg_dpsnr_012": img_stats.get("012", (0.0, 0.0))[1],
            "avg_dbpp_028": img_stats.get("028", (0.0, 0.0))[0],
            "avg_dpsnr_028": img_stats.get("028", (0.0, 0.0))[1],
            "avg_dbpp_092": img_stats.get("092", (0.0, 0.0))[0],
            "avg_dpsnr_092": img_stats.get("092", (0.0, 0.0))[1],
        })

    summary_rows.sort(key=lambda r: (-r["all_positive"], -r["min_gain"]))

    out_summary = OUT_DIR / f"{args.out_prefix}_summary.csv"
    with out_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"[OK] wrote {out_points}")
    print(f"[OK] wrote {out_summary}")


if __name__ == "__main__":
    main()

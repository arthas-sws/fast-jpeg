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
from util.scan_order import DCT_ZIGZAG_ORDER
from encoder.encode import encode as encode_jpeg
from encoder.encode_nostream import encode_nostream


OUT_DIR = Path("outputs/blk_diag")
DATASET_DIR = Path("test-img/screentest")
IMAGE_IDS = {"012", "028", "092"}
QS = [90, 95, 100]


def bits_required(v: int) -> int:
    iv = int(v)
    if iv == 0:
        return 0
    return abs(iv).bit_length()


def y_entropy_bit_cost_per_block(enc) -> tuple[list[int], list[int], list[int]]:
    tables = getattr(enc, "huff_tables_used", None)
    if not isinstance(tables, dict):
        return [], [], []
    dc_tbl = tables.get("DC_Y", {})
    ac_tbl = tables.get("AC_Y", {})

    dc_bits = []
    for d in (getattr(enc, "dpcm_y", None) or []):
        cat = bits_required(int(d))
        dc_bits.append(len(dc_tbl.get(cat, "")) + cat)

    ac_huff_bits = []
    ac_amp_bits = []
    for blk in (getattr(enc, "rle_y", None) or []):
        hsum = 0
        asum = 0
        for tok in blk:
            run = int(tok[0])
            val = int(tok[1])
            size = bits_required(val)
            rs = ((run & 0xF) << 4) | (size & 0xF)
            hsum += len(ac_tbl.get(rs, ""))
            asum += size
        ac_huff_bits.append(hsum)
        ac_amp_bits.append(asum)

    return dc_bits, ac_huff_bits, ac_amp_bits


def run_length_hist(enc) -> dict:
    hist = defaultdict(int)
    eob = 0
    zrl = 0
    for blk in (getattr(enc, "rle_y", None) or []):
        for run, val in blk:
            run = int(run)
            val = int(val)
            if run == 0 and val == 0:
                eob += 1
            if run == 15 and val == 0:
                zrl += 1
            hist[run] += 1
    return {
        "run_hist": dict(hist),
        "eob": eob,
        "zrl": zrl,
    }


def lowfreq_energy_ratio(enc) -> list[float]:
    if getattr(enc, "dct_y", None) is None:
        return []
    dct = np.asarray(enc.dct_y, dtype=np.float64)
    zig = np.asarray(DCT_ZIGZAG_ORDER, dtype=np.int32)
    lf_idx = zig[:10]
    out = []
    for blk in dct:
        flat = blk.reshape(64)
        e_total = float(np.sum(flat * flat))
        if e_total <= 1e-12:
            out.append(0.0)
        else:
            e_lf = float(np.sum(flat[lf_idx] ** 2))
            out.append(e_lf / e_total)
    return out


def ac_nonzero_count(enc) -> list[int]:
    if getattr(enc, "ac_y", None) is None:
        return []
    ac = np.asarray(enc.ac_y)
    return [int(np.count_nonzero(a)) for a in ac]


def block_mode_map(enc, hb: int, wb: int) -> np.ndarray:
    mm = getattr(enc, "predict_mode_map", None)
    if mm is None:
        return np.full((hb, wb), 3, dtype=np.uint8)
    mm = np.asarray(mm, dtype=np.uint8)
    if mm.shape != (hb, wb):
        return np.full((hb, wb), 3, dtype=np.uint8)
    return mm


def run_method(img, q: int, method: str):
    os.environ["FASTJPEG_QUALITY"] = str(int(q))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1"
    os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"

    if method == "jpeg":
        os.environ["FASTJPEG_PREDICT_MODE"] = "off"
        os.environ.pop("FASTJPEG_HVN_FORCE_DCT_RESIDUAL", None)
        enc = encode_jpeg(
            y_channel=img["y"],
            cb_channel=img["cb"],
            cr_channel=img["cr"],
            img_width=img["w"],
            img_height=img["h"],
            last_encoding_stage=STAGE_JPEG,
            verbose=False,
        )
    elif method == "pred_dct":
        os.environ["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "1"
        enc = encode_nostream(
            y_channel=img["y"],
            cb_channel=img["cb"],
            cr_channel=img["cr"],
            img_width=img["w"],
            img_height=img["h"],
            last_encoding_stage=STAGE_JPEG,
            verbose=False,
        )
    else:
        os.environ.pop("FASTJPEG_HVN_FORCE_DCT_RESIDUAL", None)
        enc = encode_nostream(
            y_channel=img["y"],
            cb_channel=img["cb"],
            cr_channel=img["cr"],
            img_width=img["w"],
            img_height=img["h"],
            last_encoding_stage=STAGE_JPEG,
            verbose=False,
        )
    return enc


def main():
    images = []
    for p in sorted(DATASET_DIR.iterdir()):
        if not p.is_file():
            continue
        if p.stem not in IMAGE_IDS:
            continue
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        ycc = rgb_to_ycbcr(rgb)
        images.append(
            {
                "id": p.stem,
                "path": p,
                "w": int(rgb.shape[1]),
                "h": int(rgb.shape[0]),
                "y": ycc[..., 0],
                "cb": ycc[..., 1],
                "cr": ycc[..., 2],
            }
        )

    methods = ["jpeg", "baseline", "pred_dct"]
    summary_rows = []
    runlen_rows = []
    blocktype_rows = []

    for img in images:
        hb = (img["h"] + 7) // 8
        wb = (img["w"] + 7) // 8
        num_blocks = hb * wb

        for q in QS:
            encs = {}
            for m in methods:
                encs[m] = run_method(img, q, m)

            # Per-method aggregates
            for m, enc in encs.items():
                dc_bits, ac_huff_bits, ac_amp_bits = y_entropy_bit_cost_per_block(enc)
                ac_nz = ac_nonzero_count(enc)
                lf_ratio = lowfreq_energy_ratio(enc)
                rh = run_length_hist(enc)

                bits_dc = float(np.sum(dc_bits)) if dc_bits else 0.0
                bits_ac_huff = float(np.sum(ac_huff_bits)) if ac_huff_bits else 0.0
                bits_ac_amp = float(np.sum(ac_amp_bits)) if ac_amp_bits else 0.0
                bits_entropy_y = bits_dc + bits_ac_huff + bits_ac_amp
                bpp = float((len(enc.jpeg_bitstream) * 8.0) / (img["w"] * img["h"]))

                summary_rows.append({
                    "image_id": img["id"],
                    "q": q,
                    "method": m,
                    "bpp": bpp,
                    "bits_dc": bits_dc,
                    "bits_ac_huff": bits_ac_huff,
                    "bits_ac_amp": bits_ac_amp,
                    "bits_entropy_y": bits_entropy_y,
                    "ac_nonzero_mean": float(np.mean(ac_nz)) if ac_nz else 0.0,
                    "lf_energy_ratio_mean": float(np.mean(lf_ratio)) if lf_ratio else 0.0,
                    "avg_bits_per_block": float(bits_entropy_y / max(1, num_blocks)),
                    "eob_count": rh["eob"],
                    "zrl_count": rh["zrl"],
                })

                # run length histogram
                for run, cnt in sorted(rh["run_hist"].items()):
                    runlen_rows.append({
                        "image_id": img["id"],
                        "q": q,
                        "method": m,
                        "run": int(run),
                        "count": int(cnt),
                    })

            # Block-type delta vs JPEG for baseline and pred_dct
            jpeg = encs["jpeg"]
            jpeg_dc, jpeg_ac_h, jpeg_ac_a = y_entropy_bit_cost_per_block(jpeg)
            for m in ["baseline", "pred_dct"]:
                enc = encs[m]
                dc_bits, ac_huff_bits, ac_amp_bits = y_entropy_bit_cost_per_block(enc)
                mm = block_mode_map(enc, hb, wb)
                for idx in range(num_blocks):
                    bx = idx % wb
                    by = idx // wb
                    mode = int(mm[by, bx])
                    bits_j = 0.0
                    if idx < len(jpeg_dc):
                        bits_j += float(jpeg_dc[idx])
                    if idx < len(jpeg_ac_h):
                        bits_j += float(jpeg_ac_h[idx])
                    if idx < len(jpeg_ac_a):
                        bits_j += float(jpeg_ac_a[idx])
                    bits_b = 0.0
                    if idx < len(dc_bits):
                        bits_b += float(dc_bits[idx])
                    if idx < len(ac_huff_bits):
                        bits_b += float(ac_huff_bits[idx])
                    if idx < len(ac_amp_bits):
                        bits_b += float(ac_amp_bits[idx])

                    key = (img["id"], q, m, mode)
                    blocktype_rows.append({
                        "image_id": img["id"],
                        "q": q,
                        "method": m,
                        "mode": mode,
                        "delta_bits": bits_b - bits_j,
                        "worse": 1 if (bits_b - bits_j) > 0 else 0,
                    })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "black_baseline_bits_summary.csv"
    runlen_path = OUT_DIR / "black_baseline_runlen_hist.csv"
    blocktype_path = OUT_DIR / "black_baseline_blocktype_delta.csv"

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with runlen_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runlen_rows[0].keys()))
        w.writeheader()
        w.writerows(runlen_rows)

    # Aggregate blocktype rows
    agg = {}
    for r in blocktype_rows:
        key = (r["image_id"], r["q"], r["method"], r["mode"])
        a = agg.setdefault(key, {"count": 0, "worse": 0, "delta_sum": 0.0})
        a["count"] += 1
        a["worse"] += int(r["worse"])
        a["delta_sum"] += float(r["delta_bits"])

    blocktype_out = []
    for (image_id, q, method, mode), a in sorted(agg.items()):
        blocktype_out.append({
            "image_id": image_id,
            "q": q,
            "method": method,
            "mode": mode,
            "block_count": a["count"],
            "worse_block_count": a["worse"],
            "worse_ratio": float(a["worse"] / max(1, a["count"])),
            "mean_delta_bits": float(a["delta_sum"] / max(1, a["count"])),
        })

    with blocktype_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(blocktype_out[0].keys()))
        w.writeheader()
        w.writerows(blocktype_out)

    print(f"[OK] summary={summary_path}")
    print(f"[OK] runlen_hist={runlen_path}")
    print(f"[OK] blocktype_delta={blocktype_path}")


if __name__ == "__main__":
    main()

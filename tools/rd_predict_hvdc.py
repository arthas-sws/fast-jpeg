from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from decoder.decode import decode
from encoder.encode import encode
from encoder.partitioning import partition
from util import EncodingResult, logger as fj_logger
from util.color_conversion import rgb_to_ycbcr
from util.encoding_stages import STAGE_JPEG
from util.predict import choose_predict_mode_from_recon


def parse_csv_floats(s: str) -> list[float]:
    vals = []
    for x in str(s).split(","):
        t = x.strip()
        if t:
            vals.append(float(t))
    return vals


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def psnr_u8(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = a_u8.astype(np.float64)
    b = b_u8.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * math.log10(255.0) - 10.0 * math.log10(mse))


def sobel_mag_u8(img_u8: np.ndarray) -> np.ndarray:
    a = img_u8.astype(np.float32)
    p = np.pad(a, ((1, 1), (1, 1)), mode="reflect")
    tl = p[:-2, :-2]
    tc = p[:-2, 1:-1]
    tr = p[:-2, 2:]
    ml = p[1:-1, :-2]
    mr = p[1:-1, 2:]
    bl = p[2:, :-2]
    bc = p[2:, 1:-1]
    br = p[2:, 2:]
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    return np.sqrt(gx * gx + gy * gy)


def bits_required(v: int) -> int:
    iv = int(v)
    if iv == 0:
        return 0
    return abs(iv).bit_length()


def y_entropy_bit_cost(enc) -> tuple[int, int, int, int]:
    tables = getattr(enc, "huff_tables_used", None)
    if not isinstance(tables, dict):
        return 0, 0, 0, 0
    dc_tbl = tables.get("DC_Y", {})
    ac_tbl = tables.get("AC_Y", {})

    bits_dc = 0
    for d in (getattr(enc, "dpcm_y", None) or []):
        cat = bits_required(int(d))
        bits_dc += len(dc_tbl.get(cat, "")) + cat

    bits_ac_huff = 0
    bits_ac_amp = 0
    for blk in (getattr(enc, "rle_y", None) or []):
        for tok in blk:
            run = int(tok[0])
            val = int(tok[1])
            size = bits_required(val)
            rs = ((run & 0xF) << 4) | (size & 0xF)
            bits_ac_huff += len(ac_tbl.get(rs, ""))
            bits_ac_amp += size

    bits_entropy_y = bits_dc + bits_ac_huff + bits_ac_amp
    return int(bits_dc), int(bits_ac_huff), int(bits_ac_amp), int(bits_entropy_y)


def load_dataset_images(img_dir: Path, n: int) -> list[dict]:
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
    paths = sorted([p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])[: int(n)]
    if not paths:
        raise RuntimeError(f"No images found in {img_dir}")

    out = []
    for p in paths:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        ycc = rgb_to_ycbcr(rgb)
        out.append(
            {
                "path": str(p),
                "w": int(w),
                "h": int(h),
                "rgb": rgb,
                "y": ycc[..., 0].astype(np.float64),
                "cb": ycc[..., 1].astype(np.float64),
                "cr": ycc[..., 2].astype(np.float64),
            }
        )
    return out


def predictive_energy_ratio(y_channel: np.ndarray, gate: float, selector: str, lshape_t: int) -> float:
    blocks = np.asarray(partition(y_channel), dtype=np.float64)
    h, w = y_channel.shape
    hb = (h + 7) // 8
    wb = (w + 7) // 8
    n = blocks.shape[0]
    if hb * wb != n:
        raise ValueError("Block grid mismatch")

    e0 = float(np.sum(blocks * blocks))
    if e0 <= 1e-12:
        return 1.0

    ep = 0.0
    recon = np.empty_like(blocks, dtype=np.float64)
    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            left = recon[i - 1] if c > 0 else None
            top = recon[i - wb] if r > 0 else None
            mode = choose_predict_mode_from_recon(
                left,
                top,
                selector=str(selector),
                dir_gate_thresh=float(gate),
                dc_gate_thresh=float(gate),
                lshape_t=int(lshape_t),
            )

            if mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            elif mode == 0:
                if left is not None and top is not None:
                    pred = 0.5 * (left + top)
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)
            else:
                pred = np.zeros((8, 8), dtype=np.float64)

            residual = blocks[i] - pred
            ep += float(np.sum(residual * residual))
            recon[i] = blocks[i]

    return float(ep / e0)


def set_common_env(quality: int, adaptive_huffman: int, selector: str, lshape_t: int, flat: float, ratio: float) -> None:
    os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
    os.environ["FASTJPEG_QUALITY"] = str(int(quality))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if int(adaptive_huffman) == 1 else "0"
    os.environ["FASTJPEG_PRED_SELECTOR"] = str(selector)
    os.environ["FASTJPEG_LSHAPE_T"] = str(int(lshape_t))
    os.environ["FASTJPEG_PRED_LSHAPE_T"] = str(int(lshape_t))
    os.environ["FASTJPEG_PRED_FLAT_THRESH"] = str(float(flat))
    os.environ["FASTJPEG_PRED_RATIO_THRESH"] = str(float(ratio))
    os.environ["FASTJPEG_PRED_WRITE_MODEMAP"] = "0"
    os.environ["FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT"] = "1"
    os.environ["FASTJPEG_PRED_RESIDUAL_SHIFT"] = "0.0"


def run_codec_once(
    img: dict,
    predict_on: bool,
    gate: float,
    qscale: float,
    *,
    pred_variant: str = "hvdc",
    block_tau: float = 1.0,
    tau_ref: str = "abs",
    write_modemap: bool = False,
) -> dict:
    os.environ["FASTJPEG_PREDICT_MODE"] = "on" if predict_on else "off"
    if predict_on:
        os.environ["FASTJPEG_PRED_VARIANT"] = str(pred_variant)
        os.environ["FASTJPEG_PRED_DC_GATE_THRESH"] = str(float(gate))
        os.environ["FASTJPEG_PRED_HV_GATE_THRESH"] = str(float(gate))
        os.environ["FASTJPEG_RESIDUAL_QSCALE"] = str(float(qscale))
        os.environ["FASTJPEG_PRED_BLOCK_TAU"] = str(float(block_tau))
        os.environ["FASTJPEG_PRED_BLOCK_TAU_REF"] = str(tau_ref)
        os.environ["FASTJPEG_PRED_WRITE_MODEMAP"] = "1" if write_modemap else "0"
    else:
        os.environ.pop("FASTJPEG_PRED_VARIANT", None)
        os.environ.pop("FASTJPEG_PRED_DC_GATE_THRESH", None)
        os.environ.pop("FASTJPEG_PRED_HV_GATE_THRESH", None)
        os.environ.pop("FASTJPEG_RESIDUAL_QSCALE", None)
        os.environ.pop("FASTJPEG_PRED_BLOCK_TAU", None)
        os.environ.pop("FASTJPEG_PRED_BLOCK_TAU_REF", None)
        os.environ["FASTJPEG_PRED_WRITE_MODEMAP"] = "0"

    try:
        enc = encode(img["y"], img["cb"], img["cr"], img["w"], img["h"], STAGE_JPEG, False)
        er = EncodingResult(img_width=img["w"], img_height=img["h"])
        er.jpeg_bitstream = enc.jpeg_bitstream
        rec = decode(er, STAGE_JPEG)
    except Exception:
        return {}

    y_rec = np.clip(np.asarray(rec[..., 0], dtype=np.float64), 0, 255).astype(np.uint8)
    y_in = np.clip(np.asarray(img["y"], dtype=np.float64), 0, 255).astype(np.uint8)
    psnr_y = psnr_u8(y_in, y_rec)

    edge_in = sobel_mag_u8(y_in)
    edge_rec = sobel_mag_u8(y_rec)
    edge_mask = edge_in > 20.0
    if int(np.sum(edge_mask)) >= 64:
        mse_edges = float(np.mean((y_in[edge_mask].astype(np.float64) - y_rec[edge_mask].astype(np.float64)) ** 2))
        psnr_y_edges = float(20.0 * np.log10(255.0) - 10.0 * np.log10(max(mse_edges, 1e-12)))
    else:
        psnr_y_edges = float("nan")

    bpp = float((len(enc.jpeg_bitstream) * 8.0) / (img["w"] * img["h"]))
    bits_dc, bits_ac_huff, bits_ac_amp, bits_entropy_y = y_entropy_bit_cost(enc)
    return {
        "bpp": bpp,
        "psnr_y": float(psnr_y),
        "psnr_y_edges": float(psnr_y_edges),
        "bits_dc": float(bits_dc),
        "bits_ac_huff": float(bits_ac_huff),
        "bits_ac_amp": float(bits_ac_amp),
        "bits_entropy_y": float(bits_entropy_y),
    }


def mean_metrics(rows: list[dict]) -> dict:
    ks = ["bpp", "psnr_y", "psnr_y_edges", "bits_dc", "bits_ac_huff", "bits_ac_amp", "bits_entropy_y"]
    out = {}
    for k in ks:
        vals = [float(r[k]) for r in rows]
        out[k] = float(sum(vals) / len(vals))
    return out


def plot_best_dataset(best_rows: list[dict], out_png: Path) -> None:
    plt.figure(figsize=(6.8, 4.6))
    base_pts = sorted([(float(r["baseline_bpp_mean"]), float(r["baseline_psnr_y_mean"])) for r in best_rows], key=lambda t: t[0])
    opt_pts = sorted([(float(r["best_bpp_mean"]), float(r["best_psnr_y_mean"])) for r in best_rows], key=lambda t: t[0])
    bx, by = zip(*base_pts)
    ox, oy = zip(*opt_pts)
    plt.plot(bx, by, marker="o", label="baseline_dct_mean")
    plt.plot(ox, oy, marker="o", label="optimized_dataset_envelope")
    plt.xlabel("Rate (bpp)")
    plt.ylabel("psnr_y")
    plt.title("Dataset-Optimized Envelope (screentest20)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser("RD sweep and selector for HVDC predictive coding")
    ap.add_argument("--image", default="test-img/screen.jpg")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--pred_selector", default="lshape", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=8.0)
    ap.add_argument("--ratio", type=float, default=5.0)

    ap.add_argument("--pred_gates", default="2,3,4,6,8")
    ap.add_argument("--residual_qscales", default="1.00,1.03,1.05,1.08,1.10")
    ap.add_argument("--constraint_delta", type=float, default=0.2)

    ap.add_argument("--opt_on_dataset", type=int, default=0, choices=[0, 1])
    ap.add_argument("--screentest_dir", default="test-img/screentest")
    ap.add_argument("--screentest_n", type=int, default=20)
    ap.add_argument("--tau_list", default="0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--tau_ref", default="abs", choices=["abs", "dc_ref"])

    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fj_logger.setLevel("WARNING")

    gates = parse_csv_floats(args.pred_gates)
    qscales = parse_csv_floats(args.residual_qscales)
    taus = parse_csv_floats(args.tau_list)

    if int(args.opt_on_dataset) != 1:
        raise ValueError("This script mode now expects --opt_on_dataset 1 for dataset-level optimization.")

    imgs = load_dataset_images(Path(args.screentest_dir), int(args.screentest_n))
    print(f"[INFO] dataset images: {len(imgs)}")

    best_rows = []
    screentest_mean_rows = []
    grid_rows = []

    # (1) Sanity check for whole-image tau behavior in 0.2..0.6 range.
    sanity_rows = []
    for g in gates:
        ratios = [predictive_energy_ratio(im["y"], gate=g, selector=args.pred_selector, lshape_t=int(args.lshape_t)) for im in imgs]
        for tau in taus:
            on = int(sum(r < float(tau) for r in ratios))
            sanity_rows.append(
                {
                    "gate": float(g),
                    "tau": float(tau),
                    "n_pred_on": on,
                    "n_total": int(len(ratios)),
                    "on_ratio": float(on / max(len(ratios), 1)),
                    "ratio_min": float(min(ratios)),
                    "ratio_max": float(max(ratios)),
                    "ratio_mean": float(sum(ratios) / len(ratios)),
                }
            )
    write_csv(
        outdir / "tau_sanity_whole_image.csv",
        sanity_rows,
        ["gate", "tau", "n_pred_on", "n_total", "on_ratio", "ratio_min", "ratio_max", "ratio_mean"],
    )
    print("[OK] wrote", outdir / "tau_sanity_whole_image.csv")

    for q in range(int(args.q_start), int(args.q_end) + 1, int(args.q_step)):
        print(f"[Q] {q}")
        set_common_env(q, int(args.adaptive_huffman), args.pred_selector, int(args.lshape_t), float(args.flat), float(args.ratio))

        baseline_img_rows = []
        for im in imgs:
            m = run_codec_once(im, predict_on=False, gate=0.0, qscale=1.0)
            if not m:
                continue
            baseline_img_rows.append(m)
        if not baseline_img_rows:
            raise RuntimeError(f"All baseline runs failed at Q={q}")
        base_mean = mean_metrics(baseline_img_rows)

        best = None
        for gate in gates:
            for qscale in qscales:
                for tau in taus:
                    pred_img_rows = []
                    for im in imgs:
                        m = run_codec_once(
                            im,
                            predict_on=True,
                            gate=gate,
                            qscale=qscale,
                            pred_variant="hvdc_tau",
                            block_tau=float(tau),
                            tau_ref=str(args.tau_ref),
                            write_modemap=True,
                        )
                        if not m:
                            pred_img_rows = []
                            break
                        pred_img_rows.append(m)

                    if not pred_img_rows:
                        continue

                    pred_mean = mean_metrics(pred_img_rows)
                    d_bpp = float(pred_mean["bpp"] - base_mean["bpp"])
                    d_psnr = float(pred_mean["psnr_y"] - base_mean["psnr_y"])
                    d_edges = float(pred_mean["psnr_y_edges"] - base_mean["psnr_y_edges"])
                    feasible = (d_psnr >= -float(args.constraint_delta)) and (d_edges >= -float(args.constraint_delta))

                    row = {
                        "quality": q,
                        "gate": float(gate),
                        "qscale": float(qscale),
                        "tau": float(tau),
                        "mean_bpp": float(pred_mean["bpp"]),
                        "mean_psnr_y": float(pred_mean["psnr_y"]),
                        "mean_psnr_y_edges": float(pred_mean["psnr_y_edges"]),
                        "mean_dBPP": d_bpp,
                        "mean_dPSNR_y": d_psnr,
                        "mean_dPSNR_y_edges": d_edges,
                        "mean_bits_dc": float(pred_mean["bits_dc"]),
                        "mean_bits_ac_huff": float(pred_mean["bits_ac_huff"]),
                        "mean_bits_ac_amp": float(pred_mean["bits_ac_amp"]),
                        "mean_d_bits_dc": float(pred_mean["bits_dc"] - base_mean["bits_dc"]),
                        "mean_d_bits_ac_huff": float(pred_mean["bits_ac_huff"] - base_mean["bits_ac_huff"]),
                        "mean_d_bits_ac_amp": float(pred_mean["bits_ac_amp"] - base_mean["bits_ac_amp"]),
                        "feasible": int(feasible),
                    }
                    grid_rows.append(row)

                    if feasible:
                        cand = {
                            "quality": q,
                            "best_gate": float(gate),
                            "best_qscale": float(qscale),
                            "best_tau": float(tau),
                            "baseline_bpp_mean": float(base_mean["bpp"]),
                            "baseline_psnr_y_mean": float(base_mean["psnr_y"]),
                            "baseline_psnr_y_edges_mean": float(base_mean["psnr_y_edges"]),
                            "best_bpp_mean": float(pred_mean["bpp"]),
                            "best_psnr_y_mean": float(pred_mean["psnr_y"]),
                            "best_psnr_y_edges_mean": float(pred_mean["psnr_y_edges"]),
                            "mean_dBPP": d_bpp,
                            "mean_dPSNR_y": d_psnr,
                            "mean_dPSNR_y_edges": d_edges,
                            "mean_bits_dc_baseline": float(base_mean["bits_dc"]),
                            "mean_bits_ac_huff_baseline": float(base_mean["bits_ac_huff"]),
                            "mean_bits_ac_amp_baseline": float(base_mean["bits_ac_amp"]),
                            "mean_bits_dc_best": float(pred_mean["bits_dc"]),
                            "mean_bits_ac_huff_best": float(pred_mean["bits_ac_huff"]),
                            "mean_bits_ac_amp_best": float(pred_mean["bits_ac_amp"]),
                            "mean_d_bits_dc": float(pred_mean["bits_dc"] - base_mean["bits_dc"]),
                            "mean_d_bits_ac_huff": float(pred_mean["bits_ac_huff"] - base_mean["bits_ac_huff"]),
                            "mean_d_bits_ac_amp": float(pred_mean["bits_ac_amp"] - base_mean["bits_ac_amp"]),
                        }
                        if (best is None) or (cand["mean_dBPP"] < best["mean_dBPP"]):
                            best = cand

        if best is None:
            # No feasible point under both constraints.
            best = {
                "quality": q,
                "best_gate": float("nan"),
                "best_qscale": float("nan"),
                "best_tau": float("nan"),
                "baseline_bpp_mean": float(base_mean["bpp"]),
                "baseline_psnr_y_mean": float(base_mean["psnr_y"]),
                "baseline_psnr_y_edges_mean": float(base_mean["psnr_y_edges"]),
                "best_bpp_mean": float("nan"),
                "best_psnr_y_mean": float("nan"),
                "best_psnr_y_edges_mean": float("nan"),
                "mean_dBPP": float("nan"),
                "mean_dPSNR_y": float("nan"),
                "mean_dPSNR_y_edges": float("nan"),
                "mean_bits_dc_baseline": float(base_mean["bits_dc"]),
                "mean_bits_ac_huff_baseline": float(base_mean["bits_ac_huff"]),
                "mean_bits_ac_amp_baseline": float(base_mean["bits_ac_amp"]),
                "mean_bits_dc_best": float("nan"),
                "mean_bits_ac_huff_best": float("nan"),
                "mean_bits_ac_amp_best": float("nan"),
                "mean_d_bits_dc": float("nan"),
                "mean_d_bits_ac_huff": float("nan"),
                "mean_d_bits_ac_amp": float("nan"),
            }

        best_rows.append(best)
        screentest_mean_rows.append(best)

    best_csv = outdir / "best_points_dataset.csv"
    write_csv(
        best_csv,
        best_rows,
        [
            "quality", "best_gate", "best_qscale", "best_tau",
            "baseline_bpp_mean", "baseline_psnr_y_mean", "baseline_psnr_y_edges_mean",
            "best_bpp_mean", "best_psnr_y_mean", "best_psnr_y_edges_mean",
            "mean_dBPP", "mean_dPSNR_y", "mean_dPSNR_y_edges",
            "mean_bits_dc_baseline", "mean_bits_ac_huff_baseline", "mean_bits_ac_amp_baseline",
            "mean_bits_dc_best", "mean_bits_ac_huff_best", "mean_bits_ac_amp_best",
            "mean_d_bits_dc", "mean_d_bits_ac_huff", "mean_d_bits_ac_amp",
        ],
    )
    print("[OK] wrote", best_csv)

    mean_csv = outdir / "screentest20_mean.csv"
    write_csv(
        mean_csv,
        screentest_mean_rows,
        [
            "quality", "best_gate", "best_qscale", "best_tau",
            "baseline_bpp_mean", "baseline_psnr_y_mean", "baseline_psnr_y_edges_mean",
            "best_bpp_mean", "best_psnr_y_mean", "best_psnr_y_edges_mean",
            "mean_dBPP", "mean_dPSNR_y", "mean_dPSNR_y_edges",
            "mean_bits_dc_baseline", "mean_bits_ac_huff_baseline", "mean_bits_ac_amp_baseline",
            "mean_bits_dc_best", "mean_bits_ac_huff_best", "mean_bits_ac_amp_best",
            "mean_d_bits_dc", "mean_d_bits_ac_huff", "mean_d_bits_ac_amp",
        ],
    )
    print("[OK] wrote", mean_csv)

    tau_csv = outdir / "tau_sweep.csv"
    write_csv(
        tau_csv,
        grid_rows,
        [
            "quality", "gate", "qscale", "tau", "feasible",
            "mean_bpp", "mean_psnr_y", "mean_psnr_y_edges",
            "mean_dBPP", "mean_dPSNR_y", "mean_dPSNR_y_edges",
            "mean_bits_dc", "mean_bits_ac_huff", "mean_bits_ac_amp",
            "mean_d_bits_dc", "mean_d_bits_ac_huff", "mean_d_bits_ac_amp",
        ],
    )
    print("[OK] wrote", tau_csv)

    bits_csv = outdir / "bits_breakdown.csv"
    write_csv(
        bits_csv,
        best_rows,
        [
            "quality", "best_gate", "best_qscale", "best_tau",
            "mean_bits_dc_baseline", "mean_bits_ac_huff_baseline", "mean_bits_ac_amp_baseline",
            "mean_bits_dc_best", "mean_bits_ac_huff_best", "mean_bits_ac_amp_best",
            "mean_d_bits_dc", "mean_d_bits_ac_huff", "mean_d_bits_ac_amp",
            "mean_dBPP", "mean_dPSNR_y", "mean_dPSNR_y_edges",
        ],
    )
    print("[OK] wrote", bits_csv)

    plot_best_dataset(best_rows, outdir / "best_rd_plot_dataset.png")
    print("[OK] wrote", outdir / "best_rd_plot_dataset.png")


if __name__ == "__main__":
    main()

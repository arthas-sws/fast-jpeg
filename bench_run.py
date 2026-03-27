# bench_run.py
"""
Fast-JPEG Benchmark Script (Step 3/4)

Run order:
  1) python select_100.py ...
  2) python train_grid.py ...
  3) python bench_run.py ...
  4) python aggregate_report.py ...

What it does:
  - Runs a baseline (DCT) benchmark on a fixed image list
  - Runs AUTO (per-block transform) benchmarks for each trained kernel pair
  - Collects per-image metrics and aggregated summaries for easy comparison

Inputs:
  --selected     Path to dataset/selected_100.txt from Step 1
  --kernels_dir  Path to kernels/ from Step 2 (default: <bench_root>/kernels)

Core knobs (recommended to keep fixed within one study):
  --quality            Sets FASTJPEG_QUALITY (quant strength)
  --adaptive_huffman   Sets FASTJPEG_ADAPTIVE_HUFFMAN (0/1)

AUTO knobs (what you compare):
  - Kernels (T_h/T_v) from each kernels/k_tf*_tr*/ directory
  - Thresholds used during ENCODE classification:
      FASTJPEG_AUTO_FLAT_THRESH
      FASTJPEG_AUTO_RATIO_THRESH
    By default, this script uses the SAME thresholds as kernel training (from train_meta.json).

Outputs (default under <bench_root>/runs/):
  - runs/baseline_dct/metrics.csv + summary.json + config.json
  - runs/auto_<tag>/metrics.csv + summary.json + config.json
    where <tag> matches kernels/k_tf*_tr*

Useful comparisons you can get by changing one thing at a time:
  - Quality curve: rerun with different --quality (keep everything else fixed)
  - Huffman impact: rerun with --adaptive_huffman 0 vs 1
  - Threshold impact: override --test_flat / --test_ratio to decouple from training thresholds
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
from PIL import Image

from encoder.encode import encode
from decoder.decode import decode
from util.encoding_stages import STAGE_JPEG
from util import EncodingResult, logger as fj_logger
from util.color_conversion import rgb_to_ycbcr as _rgb_to_ycbcr_u8, ycbcr_to_rgb as _ycbcr_to_rgb_u8_numeric


def _read_selected_list(path: Path) -> list[str]:
    lines = [ln.strip().lstrip("\ufeff") for ln in path.read_text(encoding="utf-8").splitlines()]
    return [ln for ln in lines if ln and not ln.startswith("#")]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _sha256_if_exists(path_str: str) -> str:
    if not path_str:
        return ""
    try:
        p = Path(path_str)
        if not p.exists() or not p.is_file():
            return ""
        return _sha256_file(p)
    except Exception:
        return ""


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _psnr_u8(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = a_u8.astype(np.float64)
    b = b_u8.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def _sobel_mag_u8(img_u8: np.ndarray) -> np.ndarray:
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


def _ssim_y_8x8_mean(y0_u8: np.ndarray, y1_u8: np.ndarray) -> float:
    """
    Fast SSIM approximation using non-overlapping 8x8 windows (good for screen content diagnostics).
    """
    H, W = y0_u8.shape
    h8 = (H // 8) * 8
    w8 = (W // 8) * 8
    if h8 <= 0 or w8 <= 0:
        return float("nan")

    a = y0_u8[:h8, :w8].astype(np.float64)
    b = y1_u8[:h8, :w8].astype(np.float64)

    a = a.reshape(h8 // 8, 8, w8 // 8, 8)
    b = b.reshape(h8 // 8, 8, w8 // 8, 8)

    mu_a = a.mean(axis=(1, 3))
    mu_b = b.mean(axis=(1, 3))
    var_a = (a * a).mean(axis=(1, 3)) - mu_a * mu_a
    var_b = (b * b).mean(axis=(1, 3)) - mu_b * mu_b
    cov_ab = (a * b).mean(axis=(1, 3)) - mu_a * mu_b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
    ssim = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim))


def _rgb_to_ycbcr_channels(rgb_u8: np.ndarray):
    ycbcr_u8 = _rgb_to_ycbcr_u8(rgb_u8)
    ycbcr = ycbcr_u8.astype(np.float64)
    return ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]


def _ycbcr_to_rgb_u8(ycbcr: np.ndarray) -> np.ndarray:
    ycbcr_u8 = np.clip(ycbcr, 0, 255).astype(np.uint8)
    return _ycbcr_to_rgb_u8_numeric(ycbcr_u8)


@dataclass
class KernelConfig:
    tag: str
    t_h_path: Path
    t_v_path: Path
    train_flat: float
    train_ratio: float


def _discover_kernels(kernels_dir: Path) -> list[KernelConfig]:
    out: list[KernelConfig] = []
    if not kernels_dir.exists():
        return out
    for d in sorted([p for p in kernels_dir.iterdir() if p.is_dir()]):
        meta_path = d / "train_meta.json"
        th = d / "T_h.npy"
        tv = d / "T_v.npy"
        if not meta_path.exists() or not th.exists() or not tv.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        out.append(
            KernelConfig(
                tag=str(meta.get("tag", d.name)),
                t_h_path=th,
                t_v_path=tv,
                train_flat=float(meta.get("train_flat_thresh", 2.0)),
                train_ratio=float(meta.get("train_ratio_thresh", 2.0)),
            )
        )
    return out


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _summarize(rows: list[dict[str, Any]], *, restrict_paths: Optional[set[str]] = None) -> dict[str, Any]:
    if restrict_paths is not None:
        rows = [r for r in rows if str(r.get("path", "")) in restrict_paths]

    ok = [r for r in rows if r.get("status") == "ok"]
    summary: dict[str, Any] = {
        "n_total": int(len(rows)),
        "n_ok": int(len(ok)),
        "n_fail": int(len(rows) - len(ok)),
    }
    if not ok:
        return summary

    def col(name: str) -> np.ndarray:
        return np.array([float(r[name]) for r in ok], dtype=np.float64)

    def stats(v: np.ndarray) -> Optional[dict[str, float]]:
        if v.size == 0:
            return None
        if np.all(np.isnan(v)):
            return None
        return {
            "mean": float(np.nanmean(v)),
            "median": float(np.nanmedian(v)),
            "p10": float(np.nanquantile(v, 0.10)),
            "p90": float(np.nanquantile(v, 0.90)),
        }

    for name in ["bpp", "psnr_rgb", "psnr_y", "ssim_y", "edge_psnr_y", "psnr_y_edges", "enc_ms", "dec_ms", "total_ms"]:
        v = col(name)
        s = stats(v)
        if s is not None:
            summary[name] = s

    # Mode ratios exist only for auto; for baseline they'll be blank/NaN.
    for name in ["mode_dct_pct", "mode_h_pct", "mode_v_pct"]:
        vals = []
        for r in ok:
            try:
                vals.append(float(r[name]))
            except Exception:
                pass
        if vals:
            v = np.array(vals, dtype=np.float64)
            summary[name] = {"mean": float(np.mean(v)), "median": float(np.median(v))}

    return summary


def _classify_exception(e: Exception) -> Tuple[str, str]:
    et = type(e).__name__
    msg = str(e)

    if isinstance(e, FileNotFoundError):
        return "file_not_found", f"{et}: {msg}"
    if "APP15 segment too large" in msg:
        return "app15_too_large", f"{et}: {msg}"
    if "Huffman code not found" in msg:
        return "huff_decode", f"{et}: {msg}"
    if "Bogus Huffman" in msg or "Huffman table" in msg:
        return "huff_table", f"{et}: {msg}"
    if "Missing quantization tables" in msg or "No entropy-coded scan data" in msg or "Truncated JPEG" in msg:
        return "jpeg_parse", f"{et}: {msg}"
    if "shape" in msg or "broadcast" in msg:
        return "shape_mismatch", f"{et}: {msg}"
    if isinstance(e, OverflowError):
        return "overflow", f"{et}: {msg}"
    if isinstance(e, ValueError):
        return "value_error", f"{et}: {msg}"
    return "unknown", f"{et}: {msg}"


def _write_fail_list(run_dir: Path, rows: list[dict[str, Any]], *, config: dict[str, Any]) -> None:
    fail_rows = [r for r in rows if r.get("status") == "fail"]
    if not fail_rows:
        return
    out = run_dir / "fail_list.csv"
    fields = ["image_path", "error_stage", "error_type", "error_msg", "kernel_tag", "test_flat", "test_ratio"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in fail_rows:
            w.writerow(
                {
                    "image_path": r.get("path", ""),
                    "error_stage": r.get("error_stage", ""),
                    "error_type": r.get("error_type", ""),
                    "error_msg": r.get("error_msg", ""),
                    "kernel_tag": config.get("kernel_tag", ""),
                    "test_flat": config.get("test_flat_thresh", ""),
                    "test_ratio": config.get("test_ratio_thresh", ""),
                }
            )


def _run_one_config(
    *,
    run_dir: Path,
    files: list[str],
    config: dict[str, Any],
    save_first_n: int,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.json", config)

    metrics_path = run_dir / "metrics.csv"
    fieldnames = [
        "idx",
        "path",
        "w",
        "h",
        "bytes",
        "bpp",
        "psnr_rgb",
        "psnr_y",
        "ssim_y",
        "edge_psnr_y",
        "psnr_y_edges",
        "enc_ms",
        "dec_ms",
        "total_ms",
        "mode_dct_pct",
        "mode_h_pct",
        "mode_v_pct",
        "status",
        "error_stage",
        "error_type",
        "error_msg",
    ]

    rows: list[dict[str, Any]] = []
    ok_paths: set[str] = set()

    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for i, p in enumerate(files):
            row: dict[str, Any] = {k: "" for k in fieldnames}
            row["idx"] = int(i)
            row["path"] = p

            try:
                rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                H, W = rgb.shape[:2]
                row["w"] = int(W)
                row["h"] = int(H)

                try:
                    y, cb, cr = _rgb_to_ycbcr_channels(rgb)
                except Exception as e:
                    error_type, error_msg = _classify_exception(e)
                    row["status"] = "fail"
                    row["error_stage"] = "preprocess"
                    row["error_type"] = error_type
                    row["error_msg"] = error_msg
                    rows.append(row)
                    w.writerow(row)
                    continue

                t0 = time.perf_counter()
                try:
                    enc = encode(
                        y_channel=y,
                        cb_channel=cb,
                        cr_channel=cr,
                        img_width=W,
                        img_height=H,
                        last_encoding_stage=STAGE_JPEG,
                        verbose=False,
                    )
                except Exception as e:
                    error_type, error_msg = _classify_exception(e)
                    row["status"] = "fail"
                    row["error_stage"] = "encode"
                    row["error_type"] = error_type
                    row["error_msg"] = error_msg
                    rows.append(row)
                    w.writerow(row)
                    continue
                t1 = time.perf_counter()

                try:
                    er = EncodingResult(img_width=W, img_height=H)
                    er.jpeg_bitstream = enc.jpeg_bitstream
                    ycbcr_rec = decode(er, STAGE_JPEG)
                except Exception as e:
                    error_type, error_msg = _classify_exception(e)
                    row["status"] = "fail"
                    row["error_stage"] = "decode"
                    row["error_type"] = error_type
                    row["error_msg"] = error_msg
                    rows.append(row)
                    w.writerow(row)
                    continue
                t2 = time.perf_counter()

                try:
                    rgb_rec = _ycbcr_to_rgb_u8(ycbcr_rec)
                except Exception as e:
                    error_type, error_msg = _classify_exception(e)
                    row["status"] = "fail"
                    row["error_stage"] = "metric"
                    row["error_type"] = error_type
                    row["error_msg"] = error_msg
                    rows.append(row)
                    w.writerow(row)
                    continue

                size_bytes = int(len(enc.jpeg_bitstream))
                bpp = (size_bytes * 8.0) / (W * H)
                psnr_rgb = _psnr_u8(rgb, rgb_rec)

                # PSNR on luma only (Y channel)
                y_rec = np.asarray(ycbcr_rec[..., 0], dtype=np.float64)
                y_in = np.asarray(y, dtype=np.float64)
                y_in_u8 = np.clip(y_in, 0, 255).astype(np.uint8)
                y_rec_u8 = np.clip(y_rec, 0, 255).astype(np.uint8)
                psnr_y = _psnr_u8(y_in_u8, y_rec_u8)

                # Screen-content diagnostics
                ssim_y = _ssim_y_8x8_mean(y_in_u8, y_rec_u8)
                edge_in = _sobel_mag_u8(y_in_u8)
                edge_rec = _sobel_mag_u8(y_rec_u8)
                edge_in_u8 = np.clip(edge_in, 0, 255).astype(np.uint8)
                edge_rec_u8 = np.clip(edge_rec, 0, 255).astype(np.uint8)
                edge_psnr_y = _psnr_u8(edge_in_u8, edge_rec_u8)
                edge_mask = edge_in > 20.0
                if int(np.sum(edge_mask)) >= 64:
                    mse_edges = float(
                        np.mean(
                            (y_in_u8[edge_mask].astype(np.float64) - y_rec_u8[edge_mask].astype(np.float64)) ** 2
                        )
                    )
                    psnr_y_edges = float(20.0 * np.log10(255.0) - 10.0 * np.log10(max(mse_edges, 1e-12)))
                else:
                    psnr_y_edges = float("nan")

                enc_ms = (t1 - t0) * 1000.0
                dec_ms = (t2 - t1) * 1000.0
                total_ms = (t2 - t0) * 1000.0

                row["bytes"] = size_bytes
                row["bpp"] = float(bpp)
                row["psnr_rgb"] = float(psnr_rgb)
                row["psnr_y"] = float(psnr_y)
                row["ssim_y"] = float(ssim_y)
                row["edge_psnr_y"] = float(edge_psnr_y)
                row["psnr_y_edges"] = float(psnr_y_edges)
                row["enc_ms"] = float(enc_ms)
                row["dec_ms"] = float(dec_ms)
                row["total_ms"] = float(total_ms)

                mm = getattr(enc, "mode_map", None)
                if mm is not None:
                    mm = np.asarray(mm, dtype=np.uint8)
                    tot = float(mm.size)
                    row["mode_dct_pct"] = float(100.0 * np.sum(mm == 0) / tot)
                    row["mode_h_pct"] = float(100.0 * np.sum(mm == 1) / tot)
                    row["mode_v_pct"] = float(100.0 * np.sum(mm == 2) / tot)

                row["status"] = "ok"
                row["error_stage"] = ""
                row["error_type"] = ""
                row["error_msg"] = ""
                ok_paths.add(str(p))

                if save_first_n > 0 and i < save_first_n:
                    # Keep artifacts minimal: save bitstream + mode map only (if any)
                    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
                    sample_id = f"{i:03d}"
                    (run_dir / "samples" / f"{sample_id}.jpg").write_bytes(enc.jpeg_bitstream)
                    if mm is not None:
                        vis = np.zeros((mm.shape[0], mm.shape[1], 3), dtype=np.uint8)
                        vis[mm == 1] = (0, 255, 0)
                        vis[mm == 2] = (255, 0, 0)
                        Image.fromarray(vis).save(run_dir / "samples" / f"{sample_id}_mode.png")

            except Exception as e:
                error_type, error_msg = _classify_exception(e)
                row["status"] = "fail"
                row["error_stage"] = "load"
                row["error_type"] = error_type
                row["error_msg"] = error_msg

            rows.append(row)
            w.writerow(row)

    summary = _summarize(rows)
    summary["created_at"] = _now_iso()
    _write_json(run_dir / "summary.json", summary)
    _write_fail_list(run_dir, rows, config=config)
    (run_dir / "ok_list.txt").write_text("\n".join(sorted(ok_paths)) + "\n", encoding="utf-8")

    fail_type_counts: dict[str, int] = {}
    fail_stage_counts: dict[str, int] = {}
    for r in rows:
        if r.get("status") != "fail":
            continue
        ft = str(r.get("error_type", ""))
        fs = str(r.get("error_stage", ""))
        fail_type_counts[ft] = int(fail_type_counts.get(ft, 0)) + 1
        fail_stage_counts[fs] = int(fail_stage_counts.get(fs, 0)) + 1
    if fail_type_counts or fail_stage_counts:
        _write_json(
            run_dir / "fail_stats.json",
            {"created_at": _now_iso(), "fail_type_counts": fail_type_counts, "fail_stage_counts": fail_stage_counts},
        )

    print(
        f"[DONE] {run_dir.name} ok={summary['n_ok']}/{summary['n_total']} "
        f"mean_bpp={summary.get('bpp', {}).get('mean', 'NA')} "
        f"mean_psnr={summary.get('psnr_rgb', {}).get('mean', 'NA')}"
    )

    return {"rows": rows, "ok_paths": ok_paths, "run_dir": str(run_dir.resolve())}


def main() -> None:
    ap = argparse.ArgumentParser("Run baseline DCT and AUTO kernel-grid benchmarks.")
    ap.add_argument("--selected", required=True, help="Path to dataset/selected_100.txt from Step 1.")
    ap.add_argument("--kernels_dir", default=None, help="Kernels directory from Step 2 (default: <bench_root>/kernels).")
    ap.add_argument("--runs_dir", default=None, help="Runs output directory (default: <bench_root>/runs).")
    ap.add_argument("--quality", type=int, default=75, help="FASTJPEG_QUALITY (quant strength).")
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1], help="FASTJPEG_ADAPTIVE_HUFFMAN 0/1.")
    ap.add_argument("--save_first_n", type=int, default=0, help="Save first N samples' bitstreams (debug).")
    ap.add_argument("--max_images", type=int, default=None, help="Limit number of images (debug).")
    ap.add_argument("--skip_baseline", action="store_true", help="Skip baseline DCT run.")
    ap.add_argument(
        "--auto_selector",
        default="diff",
        choices=["diff", "lshape"],
        help="Auto per-block mode selector: diff=within-block Ex/Ey; lshape=top+left L-shape Sobel energies.",
    )
    ap.add_argument("--lshape_t", type=int, default=3, help="L-shape thickness T (pixels) for --auto_selector lshape.")
    ap.add_argument("--qscale_h", type=float, default=1.0, help="FASTJPEG_QSCALE_H (per-block quant compensation for mode=H).")
    ap.add_argument("--qscale_v", type=float, default=1.0, help="FASTJPEG_QSCALE_V (per-block quant compensation for mode=V).")
    ap.add_argument(
        "--scan_mode",
        default="dct",
        choices=["dct", "per_mode"],
        help="Zigzag scan mode: dct=classic zigzag for all; per_mode=use scan_h/scan_v for H/V blocks.",
    )
    ap.add_argument("--scan_h", default="", help="Path to scan_h.npy (used when --scan_mode per_mode).")
    ap.add_argument("--scan_v", default="", help="Path to scan_v.npy (used when --scan_mode per_mode).")
    ap.add_argument("--qy_h", default="", help="Path to QY_h.npy (per-mode quant table for H blocks).")
    ap.add_argument("--qy_v", default="", help="Path to QY_v.npy (per-mode quant table for V blocks).")
    ap.add_argument(
        "--test_flat",
        type=float,
        default=None,
        help="Override FASTJPEG_AUTO_FLAT_THRESH for ALL auto runs (otherwise use training threshold).",
    )
    ap.add_argument(
        "--test_ratio",
        type=float,
        default=None,
        help="Override FASTJPEG_AUTO_RATIO_THRESH for ALL auto runs (otherwise use training threshold).",
    )
    args = ap.parse_args()

    fj_logger.setLevel(logging.WARNING)

    selected_path = Path(args.selected)
    files = _read_selected_list(selected_path)
    if args.max_images is not None:
        files = files[: int(args.max_images)]
    if not files:
        raise RuntimeError("No images to run.")

    bench_root = selected_path.parent.parent if selected_path.parent.name == "dataset" else selected_path.parent
    kernels_dir = Path(args.kernels_dir) if args.kernels_dir else (bench_root / "kernels")
    runs_dir = Path(args.runs_dir) if args.runs_dir else (bench_root / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    kernels = _discover_kernels(kernels_dir)
    if not kernels:
        print("[WARN] No kernels discovered under:", str(kernels_dir.resolve()))

    common = {
        "created_at": _now_iso(),
        "selected_list": str(selected_path.resolve()),
        "selected_sha256": _sha256_file(selected_path),
        "n_images_in_list": int(len(files)),
        "quality": int(args.quality),
        "adaptive_huffman": int(args.adaptive_huffman),
    }

    # Common env for fair timing and deterministic outputs.
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    os.environ["FASTJPEG_QUALITY"] = str(int(args.quality))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if int(args.adaptive_huffman) == 1 else "0"
    os.environ["FASTJPEG_AUTO_SELECTOR"] = str(args.auto_selector)
    os.environ["FASTJPEG_LSHAPE_T"] = str(int(args.lshape_t))
    os.environ["FASTJPEG_QSCALE_H"] = str(float(args.qscale_h))
    os.environ["FASTJPEG_QSCALE_V"] = str(float(args.qscale_v))
    os.environ["FASTJPEG_SCAN_MODE"] = str(args.scan_mode)
    if str(args.scan_h).strip():
        os.environ["FASTJPEG_SCAN_H_PATH"] = str(args.scan_h)
    else:
        os.environ.pop("FASTJPEG_SCAN_H_PATH", None)
    if str(args.scan_v).strip():
        os.environ["FASTJPEG_SCAN_V_PATH"] = str(args.scan_v)
    else:
        os.environ.pop("FASTJPEG_SCAN_V_PATH", None)
    if str(args.qy_h).strip():
        os.environ["FASTJPEG_QY_H_PATH"] = str(args.qy_h)
    else:
        os.environ.pop("FASTJPEG_QY_H_PATH", None)
    if str(args.qy_v).strip():
        os.environ["FASTJPEG_QY_V_PATH"] = str(args.qy_v)
    else:
        os.environ.pop("FASTJPEG_QY_V_PATH", None)

    baseline_res: Optional[dict[str, Any]] = None
    baseline_cfg: Optional[dict[str, Any]] = None
    auto_runs: list[tuple[dict[str, Any], dict[str, Any]]] = []  # (cfg, res)

    if not args.skip_baseline:
        # Baseline: fixed DCT everywhere.
        os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
        os.environ.pop("FASTJPEG_T_PATH", None)
        os.environ.pop("FASTJPEG_T_PATH_SCC", None)
        os.environ.pop("FASTJPEG_T_PATH_SCCALL", None)
        os.environ.pop("FASTJPEG_AUTO_FLAT_THRESH", None)
        os.environ.pop("FASTJPEG_AUTO_RATIO_THRESH", None)

        baseline_cfg = {
            **common,
            "run_type": "baseline",
            "transform_mode": "dct",
            "auto_selector": str(args.auto_selector),
            "lshape_t": int(args.lshape_t),
            "qscale_h": float(args.qscale_h),
            "qscale_v": float(args.qscale_v),
            "scan_mode": str(args.scan_mode),
            "scan_h_path": str(args.scan_h),
            "scan_v_path": str(args.scan_v),
            "scan_h_sha256": _sha256_if_exists(str(args.scan_h)),
            "scan_v_sha256": _sha256_if_exists(str(args.scan_v)),
            "qy_h_path": str(args.qy_h),
            "qy_v_path": str(args.qy_v),
            "qy_h_sha256": _sha256_if_exists(str(args.qy_h)),
            "qy_v_sha256": _sha256_if_exists(str(args.qy_v)),
        }
        baseline_res = _run_one_config(
            run_dir=runs_dir / "baseline_dct",
            files=files,
            config=baseline_cfg,
            save_first_n=int(args.save_first_n),
        )

    # Auto runs: one per kernel pair.
    for k in kernels:
        os.environ["FASTJPEG_TRANSFORM_MODE"] = "auto"
        os.environ["FASTJPEG_T_PATH_SCC"] = str(k.t_h_path.resolve())
        os.environ["FASTJPEG_T_PATH_SCCALL"] = str(k.t_v_path.resolve())

        flat = float(args.test_flat) if args.test_flat is not None else float(k.train_flat)
        ratio = float(args.test_ratio) if args.test_ratio is not None else float(k.train_ratio)
        os.environ["FASTJPEG_AUTO_FLAT_THRESH"] = str(flat)
        os.environ["FASTJPEG_AUTO_RATIO_THRESH"] = str(ratio)

        cfg = {
            **common,
            "run_type": "auto",
            "transform_mode": "auto",
            "kernel_tag": k.tag,
            "T_h_path": str(k.t_h_path.resolve()),
            "T_v_path": str(k.t_v_path.resolve()),
            "train_flat_thresh": float(k.train_flat),
            "train_ratio_thresh": float(k.train_ratio),
            "test_flat_thresh": float(flat),
            "test_ratio_thresh": float(ratio),
            "auto_selector": str(args.auto_selector),
            "lshape_t": int(args.lshape_t),
            "qscale_h": float(args.qscale_h),
            "qscale_v": float(args.qscale_v),
            "scan_mode": str(args.scan_mode),
            "scan_h_path": str(args.scan_h),
            "scan_v_path": str(args.scan_v),
            "scan_h_sha256": _sha256_if_exists(str(args.scan_h)),
            "scan_v_sha256": _sha256_if_exists(str(args.scan_v)),
            "qy_h_path": str(args.qy_h),
            "qy_v_path": str(args.qy_v),
            "qy_h_sha256": _sha256_if_exists(str(args.qy_h)),
            "qy_v_sha256": _sha256_if_exists(str(args.qy_v)),
        }

        res = _run_one_config(
            run_dir=runs_dir / f"auto_{k.tag}",
            files=files,
            config=cfg,
            save_first_n=int(args.save_first_n),
        )
        auto_runs.append((cfg, res))

    # Global fail classification & list
    global_fail_rows: list[dict[str, Any]] = []
    fail_type_counts: dict[str, int] = {}
    fail_stage_counts: dict[str, int] = {}

    def _acc_fail(cfg: dict[str, Any], r: dict[str, Any]) -> None:
        if r.get("status") != "fail":
            return
        ft = str(r.get("error_type", ""))
        fs = str(r.get("error_stage", ""))
        fail_type_counts[ft] = int(fail_type_counts.get(ft, 0)) + 1
        fail_stage_counts[fs] = int(fail_stage_counts.get(fs, 0)) + 1
        global_fail_rows.append(
            {
                "image_path": r.get("path", ""),
                "error_stage": fs,
                "error_type": ft,
                "error_msg": r.get("error_msg", ""),
                "run_type": cfg.get("run_type", ""),
                "kernel_tag": cfg.get("kernel_tag", ""),
                "test_flat": cfg.get("test_flat_thresh", ""),
                "test_ratio": cfg.get("test_ratio_thresh", ""),
                "run_dir": "",
            }
        )

    if baseline_res is not None and baseline_cfg is not None:
        for r in baseline_res["rows"]:
            _acc_fail(baseline_cfg, r)
    for cfg, res in auto_runs:
        for r in res["rows"]:
            _acc_fail(cfg, r)

    if global_fail_rows:
        out = runs_dir / "fail_list.csv"
        fields = [
            "image_path",
            "error_stage",
            "error_type",
            "error_msg",
            "run_type",
            "kernel_tag",
            "test_flat",
            "test_ratio",
        ]
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in global_fail_rows:
                w.writerow({k: r.get(k, "") for k in fields})

        _write_json(
            runs_dir / "fail_stats.json",
            {
                "created_at": _now_iso(),
                "fail_type_counts": fail_type_counts,
                "fail_stage_counts": fail_stage_counts,
                "n_fail_rows": int(len(global_fail_rows)),
            },
        )

    # Intersection sets & intersection summaries (to compare fairly)
    if baseline_res is not None:
        baseline_ok: set[str] = set(baseline_res["ok_paths"])
        all_ok: set[str] = set(baseline_ok)
        for _, res in auto_runs:
            all_ok &= set(res["ok_paths"])

        (runs_dir / "intersection_all_ok.txt").write_text("\n".join(sorted(all_ok)) + "\n", encoding="utf-8")

        # Per-run summaries on the common set
        base_dir = runs_dir / "baseline_dct"
        base_rows = baseline_res["rows"]
        base_all_ok = _summarize(base_rows, restrict_paths=all_ok)
        base_all_ok["created_at"] = _now_iso()
        _write_json(base_dir / "summary_intersection_all_ok.json", base_all_ok)

        for cfg, res in auto_runs:
            run_dir = Path(res["run_dir"])
            rows = res["rows"]
            # Intersection with baseline for this run
            this_ok = set(res["ok_paths"])
            inter = baseline_ok & this_ok
            (run_dir / "intersection_with_baseline.txt").write_text("\n".join(sorted(inter)) + "\n", encoding="utf-8")

            summ_inter = _summarize(rows, restrict_paths=inter)
            summ_inter["created_at"] = _now_iso()
            _write_json(run_dir / "summary_intersection_with_baseline.json", summ_inter)

            summ_all = _summarize(rows, restrict_paths=all_ok)
            summ_all["created_at"] = _now_iso()
            _write_json(run_dir / "summary_intersection_all_ok.json", summ_all)

        print(f"[INFO] intersection_all_ok: {len(all_ok)} images")

    # Study-level metadata snapshot.
    study_meta = {
        **common,
        "created_at": _now_iso(),
        "bench_root": str(bench_root.resolve()),
        "kernels_dir": str(kernels_dir.resolve()),
        "runs_dir": str(runs_dir.resolve()),
        "n_kernel_configs": int(len(kernels)),
        "n_auto_runs": int(len(auto_runs)),
        "has_baseline": bool(baseline_res is not None),
    }
    _write_json(runs_dir / "_study_meta.json", study_meta)


if __name__ == "__main__":
    main()

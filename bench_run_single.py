# bench_run_single.py
"""
Fast-JPEG Single-Image Benchmark Script

- Runs baseline (DCT) and AUTO (per-block transform) on ONE image only.
- Keeps output layout consistent with bench_run.py:
    runs/baseline_dct/{metrics.csv, summary.json, config.json, ...}
    runs/auto_<tag>/{metrics.csv, summary.json, config.json, ...}
    runs/{fail_list.csv, fail_stats.json, intersection_all_ok.txt, _study_meta.json, ...}

Example:
  python bench_run_single.py --image test-img/monkey.tiff --kernels_dir outputs/bench_xxx/kernels --quality 75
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
from encoder.encode_nostream import encode_nostream
from decoder.decode import decode
from decoder.decode_nostream import decode_nostream
from util.encoding_stages import STAGE_JPEG
from util import EncodingResult, logger as fj_logger
from util.color_conversion import rgb_to_ycbcr as _rgb_to_ycbcr_u8, ycbcr_to_rgb as _ycbcr_to_rgb_u8_numeric


def _bits_required(v: int) -> int:
    iv = int(v)
    if iv == 0:
        return 0
    return abs(iv).bit_length()


def _y_entropy_bit_cost(enc: Any) -> tuple[int, int, int, int]:
    """Estimate Y entropy payload bits from DPCM/RLE and active Huffman tables."""
    tables = getattr(enc, "huff_tables_used", None)
    if not isinstance(tables, dict):
        return 0, 0, 0, 0
    dc_tbl = tables.get("DC_Y", {})
    ac_tbl = tables.get("AC_Y", {})

    bits_dc = 0
    for d in (getattr(enc, "dpcm_y", None) or []):
        cat = _bits_required(int(d))
        bits_dc += len(dc_tbl.get(cat, "")) + cat

    bits_ac_huff = 0
    bits_ac_amp = 0
    for blk in (getattr(enc, "rle_y", None) or []):
        for tok in blk:
            run = int(tok[0])
            val = int(tok[1])
            size = _bits_required(val)
            rs = ((run & 0xF) << 4) | (size & 0xF)
            bits_ac_huff += len(ac_tbl.get(rs, ""))
            bits_ac_amp += size

    bits_entropy_y = bits_dc + bits_ac_huff + bits_ac_amp
    return int(bits_dc), int(bits_ac_huff), int(bits_ac_amp), int(bits_entropy_y)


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
    """Fast SSIM approximation using non-overlapping 8x8 windows."""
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


_PRED_MODE_LABELS = {
    0: "dc",
    1: "h",
    2: "v",
    3: "none",
}


def _mode_distribution_stats(mm: np.ndarray, *, prefix: str) -> dict[str, float | int]:
    arr = np.asarray(mm, dtype=np.uint8)
    if arr.size <= 0:
        return {}
    total = float(arr.size)
    out: dict[str, float | int] = {}
    for mid, name in _PRED_MODE_LABELS.items():
        cnt = int(np.sum(arr == int(mid)))
        out[f"{prefix}_{name}_count"] = cnt
        out[f"{prefix}_{name}_pct"] = float(100.0 * cnt / total)
    return out


def _mode_transition_stats(base_mm: np.ndarray, final_mm: np.ndarray, *, prefix: str) -> dict[str, float | int]:
    b = np.asarray(base_mm, dtype=np.uint8).reshape(-1)
    f = np.asarray(final_mm, dtype=np.uint8).reshape(-1)
    if b.size != f.size or b.size <= 0:
        return {}
    total = float(b.size)
    out: dict[str, float | int] = {f"{prefix}_total": int(b.size)}
    for bmid, bname in _PRED_MODE_LABELS.items():
        for fmid, fname in _PRED_MODE_LABELS.items():
            k = (b == int(bmid)) & (f == int(fmid))
            cnt = int(np.sum(k))
            out[f"{prefix}_{bname}_to_{fname}_count"] = cnt
            out[f"{prefix}_{bname}_to_{fname}_pct"] = float(100.0 * cnt / total)
    return out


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


def _first_ok_row(rows: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    for r in rows:
        if r.get("status") == "ok":
            return r
    return None


def _f(row: dict[str, Any], key: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(key, default))
    except Exception:
        return default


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
        vals: list[float] = []
        for r in ok:
            try:
                vals.append(float(r.get(name, float("nan"))))
            except Exception:
                vals.append(float("nan"))
        return np.array(vals, dtype=np.float64)

    def stats(v: np.ndarray) -> Optional[dict[str, float]]:
        if v.size == 0 or np.all(np.isnan(v)):
            return None
        return {
            "mean": float(np.nanmean(v)),
            "median": float(np.nanmedian(v)),
            "p10": float(np.nanquantile(v, 0.10)),
            "p90": float(np.nanquantile(v, 0.90)),
        }

    for name in [
        "bpp", "psnr_rgb", "psnr_y", "ssim_y", "edge_psnr_y", "psnr_y_edges", "enc_ms", "dec_ms", "total_ms",
        "avg_eob_pos_y", "avg_ac_tokens_y", "bits_dc", "bits_ac_huff", "bits_ac_amp", "bits_entropy_y",
        "final_mode_mismatch_rate",
        "h_block_count", "v_block_count", "none_block_count", "kernel_used_block_ratio",
    ]:
        s = stats(col(name))
        if s is not None:
            summary[name] = s

    for name in ["residual_nz_rate_y"]:
        vals = []
        for r in ok:
            try:
                vals.append(float(r[name]))
            except Exception:
                pass
        if vals:
            v = np.array(vals, dtype=np.float64)
            summary[name] = {"mean": float(np.mean(v)), "median": float(np.median(v))}

    for name in ["pred_sideinfo_bits", "pred_sideinfo_bpp", "pred_mode_dc_pct", "pred_mode_h_pct", "pred_mode_v_pct"]:
        vals = []
        for r in ok:
            try:
                vals.append(float(r[name]))
            except Exception:
                pass
        if vals:
            v = np.array(vals, dtype=np.float64)
            summary[name] = {
                "mean": float(np.mean(v)),
                "median": float(np.median(v)),
            }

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

    dynamic_names: set[str] = set()
    for r in ok:
        for k in r.keys():
            if (
                k.startswith("base_mode_")
                or k.startswith("final_mode_")
                or k.startswith("mode_transition_")
                or k in ("keep_ratio", "fallback_ratio")
            ):
                dynamic_names.add(k)

    for name in sorted(dynamic_names):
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


def _run_one_config(*, run_dir: Path, files: list[str], config: dict[str, Any], save_first_n: int) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(run_dir / "config.json", config)

    metrics_path = run_dir / "metrics.csv"
    mode_dist_fields = [
        f"base_mode_{name}_{suffix}"
        for name in ("dc", "h", "v", "none")
        for suffix in ("count", "pct")
    ] + [
        f"final_mode_{name}_{suffix}"
        for name in ("dc", "h", "v", "none")
        for suffix in ("count", "pct")
    ]
    mode_transition_fields = ["mode_transition_total"] + [
        f"mode_transition_{bname}_to_{fname}_{suffix}"
        for bname in ("dc", "h", "v", "none")
        for fname in ("dc", "h", "v", "none")
        for suffix in ("count", "pct")
    ]

    fieldnames = [
        "idx", "path", "w", "h", "bytes", "bpp", "psnr_rgb", "psnr_y", "ssim_y",
        "edge_psnr_y", "psnr_y_edges", "enc_ms", "dec_ms", "total_ms",
        "avg_eob_pos_y", "avg_ac_tokens_y",
        "bits_dc", "bits_ac_huff", "bits_ac_amp", "bits_entropy_y",
        "residual_nz_rate_y",
        "pred_sideinfo_bits", "pred_sideinfo_bpp",
        "pred_mode_dc_pct", "pred_mode_h_pct", "pred_mode_v_pct",
        "h_block_count", "v_block_count", "none_block_count", "kernel_used_block_ratio",
        "sobel_h_candidate_block_count", "sobel_v_candidate_block_count",
        "consensus_h_block_count", "consensus_v_block_count", "consensus_fail_block_count",
        "cov_degenerate_block_count", "adaptive_kernel_success_block_count",
        "keep_ratio", "fallback_ratio",
        "final_mode_mismatch_rate",
        *mode_dist_fields,
        *mode_transition_fields,
        "mode_dct_pct", "mode_h_pct", "mode_v_pct",
        "status", "error_stage", "error_type", "error_msg",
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
                    et, em = _classify_exception(e)
                    row.update(status="fail", error_stage="preprocess", error_type=et, error_msg=em)
                    rows.append(row); w.writerow(row)
                    continue

                t0 = time.perf_counter()
                try:
                    pred_variant_now = str(os.environ.get("FASTJPEG_PRED_VARIANT", "dc_only")).lower().strip()
                    use_nostream = (
                        str(os.environ.get("FASTJPEG_PREDICT_MODE", "off")).lower().strip() in ("on", "1", "true", "yes")
                        and pred_variant_now == "hvn_det_nostream"
                    )
                    encode_fn = encode_nostream if use_nostream else encode
                    decode_fn = decode_nostream if use_nostream else decode

                    enc = encode_fn(
                        y_channel=y,
                        cb_channel=cb,
                        cr_channel=cr,
                        img_width=W,
                        img_height=H,
                        last_encoding_stage=STAGE_JPEG,
                        verbose=False,
                    )
                except Exception as e:
                    et, em = _classify_exception(e)
                    row.update(status="fail", error_stage="encode", error_type=et, error_msg=em)
                    rows.append(row); w.writerow(row)
                    continue
                t1 = time.perf_counter()

                try:
                    er = EncodingResult(img_width=W, img_height=H)
                    er.jpeg_bitstream = enc.jpeg_bitstream
                    ycbcr_rec = decode_fn(er, STAGE_JPEG)
                except Exception as e:
                    et, em = _classify_exception(e)
                    row.update(status="fail", error_stage="decode", error_type=et, error_msg=em)
                    rows.append(row); w.writerow(row)
                    continue
                t2 = time.perf_counter()

                try:
                    rgb_rec = _ycbcr_to_rgb_u8(ycbcr_rec)
                except Exception as e:
                    et, em = _classify_exception(e)
                    row.update(status="fail", error_stage="metric", error_type=et, error_msg=em)
                    rows.append(row); w.writerow(row)
                    continue

                size_bytes = int(len(enc.jpeg_bitstream))
                bpp = (size_bytes * 8.0) / (W * H)
                psnr_rgb = _psnr_u8(rgb, rgb_rec)

                y_rec = np.asarray(ycbcr_rec[..., 0], dtype=np.float64)
                y_in = np.asarray(y, dtype=np.float64)
                y_in_u8 = np.clip(y_in, 0, 255).astype(np.uint8)
                y_rec_u8 = np.clip(y_rec, 0, 255).astype(np.uint8)
                psnr_y = _psnr_u8(y_in_u8, y_rec_u8)

                ssim_y = _ssim_y_8x8_mean(y_in_u8, y_rec_u8)
                edge_in = _sobel_mag_u8(y_in_u8)
                edge_rec = _sobel_mag_u8(y_rec_u8)
                edge_in_u8 = np.clip(edge_in, 0, 255).astype(np.uint8)
                edge_rec_u8 = np.clip(edge_rec, 0, 255).astype(np.uint8)
                edge_psnr_y = _psnr_u8(edge_in_u8, edge_rec_u8)

                edge_mask = edge_in > 20.0
                if int(np.sum(edge_mask)) >= 64:
                    mse_edges = float(np.mean((y_in_u8[edge_mask].astype(np.float64) - y_rec_u8[edge_mask].astype(np.float64)) ** 2))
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

                # RLE-related evidence metrics on Y AC sequence.
                ac_y = np.asarray(enc.ac_y)
                if ac_y.ndim == 2 and ac_y.shape[1] == 63 and ac_y.shape[0] > 0:
                    nz = ac_y != 0
                    ac_tokens = np.sum(nz, axis=1).astype(np.float64)
                    any_nz = np.any(nz, axis=1)
                    last_ac = np.full((ac_y.shape[0],), -1, dtype=np.int16)
                    if np.any(any_nz):
                        last_ac[any_nz] = 62 - np.argmax(nz[any_nz, ::-1], axis=1)
                    eob_pos = (last_ac + 1).astype(np.float64)
                    row["avg_eob_pos_y"] = float(np.mean(eob_pos))
                    row["avg_ac_tokens_y"] = float(np.mean(ac_tokens))

                bits_dc, bits_ac_huff, bits_ac_amp, bits_entropy_y = _y_entropy_bit_cost(enc)
                row["bits_dc"] = int(bits_dc)
                row["bits_ac_huff"] = int(bits_ac_huff)
                row["bits_ac_amp"] = int(bits_ac_amp)
                row["bits_entropy_y"] = int(bits_entropy_y)

                qy = np.asarray(enc.quant_y)
                if qy.ndim == 3 and qy.shape[1:] == (8, 8) and qy.shape[0] > 0:
                    row["residual_nz_rate_y"] = float(np.count_nonzero(qy) / qy.size)

                mm = getattr(enc, "mode_map", None)
                if mm is not None:
                    mm = np.asarray(mm, dtype=np.uint8)
                    tot = float(mm.size)
                    row["mode_dct_pct"] = float(100.0 * np.sum(mm == 0) / tot)
                    row["mode_h_pct"] = float(100.0 * np.sum(mm == 1) / tot)
                    row["mode_v_pct"] = float(100.0 * np.sum(mm == 2) / tot)

                pmm = getattr(enc, "predict_mode_map", None)
                if pmm is not None:
                    pmm = np.asarray(pmm, dtype=np.uint8)
                    tot = float(pmm.size)
                    row["pred_mode_dc_pct"] = float(100.0 * np.sum(pmm == 0) / tot)
                    row["pred_mode_h_pct"] = float(100.0 * np.sum(pmm == 1) / tot)
                    row["pred_mode_v_pct"] = float(100.0 * np.sum(pmm == 2) / tot)
                pred_bits = int(getattr(enc, "pred_sideinfo_bits", 0) or 0)
                row["pred_sideinfo_bits"] = pred_bits
                row["pred_sideinfo_bpp"] = float(pred_bits / (W * H))

                hvn_tf_stats = getattr(enc, "hvn_transform_stats_enc", None)
                if not isinstance(hvn_tf_stats, dict):
                    hvn_tf_stats = getattr(er, "hvn_transform_stats_dec", None)
                if isinstance(hvn_tf_stats, dict):
                    row["h_block_count"] = int(hvn_tf_stats.get("h_block_count", 0))
                    row["v_block_count"] = int(hvn_tf_stats.get("v_block_count", 0))
                    row["none_block_count"] = int(hvn_tf_stats.get("none_block_count", 0))
                    row["kernel_used_block_ratio"] = float(hvn_tf_stats.get("kernel_used_block_ratio", 0.0))
                    row["sobel_h_candidate_block_count"] = int(hvn_tf_stats.get("sobel_h_candidate_block_count", 0))
                    row["sobel_v_candidate_block_count"] = int(hvn_tf_stats.get("sobel_v_candidate_block_count", 0))
                    row["consensus_h_block_count"] = int(hvn_tf_stats.get("consensus_h_block_count", 0))
                    row["consensus_v_block_count"] = int(hvn_tf_stats.get("consensus_v_block_count", 0))
                    row["consensus_fail_block_count"] = int(hvn_tf_stats.get("consensus_fail_block_count", 0))
                    row["cov_degenerate_block_count"] = int(hvn_tf_stats.get("cov_degenerate_block_count", 0))
                    row["adaptive_kernel_success_block_count"] = int(hvn_tf_stats.get("adaptive_kernel_success_block_count", 0))

                keep_ratio = getattr(enc, "keep_ratio", None)
                fallback_ratio = getattr(enc, "fallback_ratio", None)
                if keep_ratio is None and getattr(enc, "predict_override_map", None) is not None:
                    keep_ratio = float(np.mean(np.asarray(enc.predict_override_map, dtype=np.uint8) != 0))
                    fallback_ratio = float(1.0 - keep_ratio)
                if keep_ratio is not None:
                    row["keep_ratio"] = float(keep_ratio)
                if fallback_ratio is not None:
                    row["fallback_ratio"] = float(fallback_ratio)

                base_mm_enc = getattr(enc, "base_mode_map_enc", None)
                final_mm_enc = getattr(enc, "final_mode_map_enc", None)
                if final_mm_enc is None:
                    final_mm_enc = getattr(enc, "predict_mode_map", None)
                if base_mm_enc is None:
                    base_mm_enc = final_mm_enc

                if base_mm_enc is not None:
                    row.update(_mode_distribution_stats(np.asarray(base_mm_enc, dtype=np.uint8), prefix="base_mode"))
                if final_mm_enc is not None:
                    row.update(_mode_distribution_stats(np.asarray(final_mm_enc, dtype=np.uint8), prefix="final_mode"))
                if base_mm_enc is not None and final_mm_enc is not None:
                    row.update(
                        _mode_transition_stats(
                            np.asarray(base_mm_enc, dtype=np.uint8),
                            np.asarray(final_mm_enc, dtype=np.uint8),
                            prefix="mode_transition",
                        )
                    )

                enc_mm = getattr(enc, "final_mode_map_enc", None)
                if enc_mm is None:
                    enc_mm = getattr(enc, "predict_mode_map", None)
                dec_mm = getattr(er, "final_mode_map_dec", None)
                if dec_mm is None:
                    dec_mm = getattr(er, "predict_mode_map", None)

                if enc_mm is not None and dec_mm is not None:
                    enc_mm = np.asarray(enc_mm, dtype=np.uint8)
                    dec_mm = np.asarray(dec_mm, dtype=np.uint8)
                    if enc_mm.shape == dec_mm.shape and enc_mm.size > 0:
                        mismatch_rate = float(np.mean(enc_mm != dec_mm))
                        row["final_mode_mismatch_rate"] = mismatch_rate
                        er.final_mode_mismatch_rate = mismatch_rate

                        np.save(run_dir / f"final_mode_map_enc_{i:03d}.npy", enc_mm)
                        np.save(run_dir / f"final_mode_map_dec_{i:03d}.npy", dec_mm)
                        if i == 0:
                            np.save(run_dir / "final_mode_map_enc.npy", enc_mm)
                            np.save(run_dir / "final_mode_map_dec.npy", dec_mm)

                enc_dbg = getattr(enc, "predict_debug_stats_enc", None)
                dec_dbg = getattr(er, "predict_debug_stats_dec", None)
                if isinstance(enc_dbg, dict) and isinstance(dec_dbg, dict) and enc_dbg and dec_dbg:
                    common_blk = sorted(set(enc_dbg.keys()) & set(dec_dbg.keys()), key=lambda s: int(s))
                    for blk in common_blk[:3]:
                        e = enc_dbg[blk]
                        d = dec_dbg[blk]
                        print(
                            "[PRED-DBG][CHK] "
                            f"blk={blk} mode_enc={e.get('mode')} mode_dec={d.get('mode')} "
                            f"pred_mean(enc/dec)={e['pred']['mean']:.4f}/{d['pred']['mean']:.4f} "
                            f"res_std(enc/dec)={e['residual']['std']:.4f}/{d['residual']['std']:.4f} "
                            f"recon_minmax(enc/dec)=({e['recon']['min']:.2f},{e['recon']['max']:.2f})/({d['recon']['min']:.2f},{d['recon']['max']:.2f})"
                        )

                row.update(status="ok", error_stage="", error_type="", error_msg="")
                ok_paths.add(str(p))

                if save_first_n > 0 and i < save_first_n:
                    (run_dir / "samples").mkdir(parents=True, exist_ok=True)
                    sample_id = f"{i:03d}"
                    (run_dir / "samples" / f"{sample_id}.jpg").write_bytes(enc.jpeg_bitstream)
                    if mm is not None:
                        vis = np.zeros((mm.shape[0], mm.shape[1], 3), dtype=np.uint8)
                        vis[mm == 1] = (0, 255, 0)
                        vis[mm == 2] = (255, 0, 0)
                        Image.fromarray(vis).save(run_dir / "samples" / f"{sample_id}_mode.png")

            except Exception as e:
                et, em = _classify_exception(e)
                row.update(status="fail", error_stage="load", error_type=et, error_msg=em)

            rows.append(row)
            w.writerow(row)

    summary = _summarize(rows)
    summary["created_at"] = _now_iso()
    _write_json(run_dir / "summary.json", summary)
    _write_fail_list(run_dir, rows, config=config)
    (run_dir / "ok_list.txt").write_text("\n".join(sorted(ok_paths)) + "\n", encoding="utf-8")

    # per-run fail stats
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
        f"mean_psnr={summary.get('psnr_rgb', {}).get('mean', 'NA')} "
        f"pred_sideinfo_bpp={summary.get('pred_sideinfo_bpp', {}).get('mean', 0.0)} "
        f"mismatch={summary.get('final_mode_mismatch_rate', {}).get('mean', 'NA')}"
    )
    return {"rows": rows, "ok_paths": ok_paths, "run_dir": str(run_dir.resolve())}


def main() -> None:
    ap = argparse.ArgumentParser("Run baseline DCT and AUTO kernel-grid benchmarks on ONE image.")
    ap.add_argument("--image", default="test-img/monkey.tiff", help="Single image path (default: test-img/monkey.tiff).")
    ap.add_argument("--kernels_dir", default=None, help="Kernels directory (default: <bench_root>/kernels).")
    ap.add_argument("--runs_dir", default=None, help="Runs output directory (default: <bench_root>/runs).")
    ap.add_argument("--quality", type=int, default=75, help="FASTJPEG_QUALITY (quant strength).")
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1], help="FASTJPEG_ADAPTIVE_HUFFMAN 0/1.")
    ap.add_argument("--save_first_n", type=int, default=1, help="Save first N samples' bitstreams (debug).")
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
    ap.add_argument("--dct_directional_scan", type=int, default=0, choices=[0, 1], help="1=build direction mode_map even for DCT mode.")
    ap.add_argument("--dct_dir_flat", type=float, default=2.0, help="Direction bucket flat threshold for DCT mode.")
    ap.add_argument("--dct_dir_ratio", type=float, default=2.0, help="Direction bucket ratio threshold for DCT mode.")
    ap.add_argument("--predict_mode", default="off", choices=["off", "on"], help="FASTJPEG_PREDICT_MODE for DCT runs.")
    ap.add_argument("--pred_variant", default="dc_only", choices=["dc_only", "hvdc", "hvdc_tau", "hvn_det", "hvn_det_nostream", "dir3"], help="Predictor variant for Y blocks.")
    ap.add_argument("--pred_dc_gate", type=float, default=2.0, help="DC-only gating threshold on |mean(left)-mean(top)|.")
    ap.add_argument("--pred_hv_gate", type=float, default=2.0, help="Directional gating threshold for hvdc predictor mode selection.")
    ap.add_argument("--pred_fallback_mode", type=int, default=3, choices=[0, 3], help="hvdc_tau fallback mode for keep=0 blocks: 0=DC, 3=NONE.")
    ap.add_argument("--pred_use_keep_fallback", type=int, default=1, choices=[0, 1], help="hvdc_tau: 1=enable keep/fallback mask; 0=disable and use direct base_mode.")
    ap.add_argument("--pred_tau", type=float, default=1.0, help="hvdc_tau keep threshold multiplier (keep when ep < tau * e0).")
    ap.add_argument("--pred_residual_level_shift", type=int, default=1, choices=[0, 1], help="1=apply residual level shift before DCT.")
    ap.add_argument("--pred_residual_shift", type=float, default=0.0, help="Residual shift value used when residual level shift is enabled.")
    ap.add_argument("--residual_qscale", type=float, default=1.0, help="Scale QY by this factor when prediction is enabled.")
    ap.add_argument("--residual_qy", default="", help="Path to residual-specific 8x8 QY table (.npy) used when prediction is enabled.")
    ap.add_argument("--pred_selector", default="diff", choices=["diff", "lshape"], help="Predict mode selector.")
    ap.add_argument("--pred_flat", type=float, default=2.0, help="Predict mode flat threshold.")
    ap.add_argument("--pred_ratio", type=float, default=2.0, help="Predict mode ratio threshold.")
    ap.add_argument(
        "--hvn_gate_variant",
        default="ratio",
        choices=["ratio", "grad_consistency", "edge_sensitive"],
        help="hvn_det deterministic mode gate variant.",
    )
    ap.add_argument(
        "--hvn_grad_consist_thresh",
        type=float,
        default=0.15,
        help="Gradient consistency threshold for hvn gate variant=grad_consistency.",
    )
    ap.add_argument(
        "--hvn_edge_thresh",
        type=float,
        default=2.0,
        help="Edge strength threshold for hvn gate variant=edge_sensitive.",
    )
    ap.add_argument(
        "--hvn_none_fallback_thresh",
        type=float,
        default=0.0,
        help="Extra strictness for ratio gate to fallback to NONE.",
    )
    ap.add_argument(
        "--hvn_edge_reject_thresh",
        type=float,
        default=0.0,
        help="Directional dominance reject threshold used in grad_consistency gate.",
    )
    ap.add_argument(
        "--hvn_edge_consistency_thresh",
        type=float,
        default=0.15,
        help="Neighbor consistency threshold used in edge_sensitive gate.",
    )
    ap.add_argument(
        "--hvn_predictor_variant",
        default="copy",
        choices=["copy", "mean", "linear", "grad_clipped"],
        help="hvn_det deterministic H/V predictor kernel variant.",
    )
    ap.add_argument(
        "--hvn_linear_clip",
        type=float,
        default=10.0,
        help="Linear extrapolation clip for hvn predictor variants using gradients.",
    )
    ap.add_argument(
        "--hvn_transform_experiment",
        default="A",
        choices=["A", "B", "C", "D", "E", "S", "T"],
        help="hvn_det residual transform experiment: A/B/C/D/E/S/T.",
    )
    ap.add_argument(
        "--hvn_t_h_path",
        default="",
        help="Path to horizontal directional kernel T_h.npy used by hvn transform experiment B/C/D/E.",
    )
    ap.add_argument(
        "--hvn_t_v_path",
        default="",
        help="Path to vertical directional kernel T_v.npy used by hvn transform experiment B/C/D/E.",
    )
    ap.add_argument("--hvn_sobel_energy_min", type=float, default=2.0, help="Sobel minimum edge energy for candidate selection (experiment S).")
    ap.add_argument("--hvn_sobel_ratio_th", type=float, default=1.2, help="Sobel directional ratio threshold (experiment S).")
    ap.add_argument("--hvn_sobel_margin_th", type=float, default=0.08, help="Sobel directional margin threshold (experiment S).")
    ap.add_argument("--hvn_cov_eps", type=float, default=1e-3, help="Diagonal regularization for covariance eigendecomposition (experiment S).")
    ap.add_argument(
        "--hvn_axis_mixed",
        type=int,
        default=0,
        choices=[0, 1],
        help="Use axis-mixed residual transform for S/T: one axis adaptive kernel + other axis DCT.",
    )
    ap.add_argument("--test_flat", type=float, default=None, help="Override FASTJPEG_AUTO_FLAT_THRESH for ALL auto runs.")
    ap.add_argument("--test_ratio", type=float, default=None, help="Override FASTJPEG_AUTO_RATIO_THRESH for ALL auto runs.")
    args = ap.parse_args()

    fj_logger.setLevel(logging.WARNING)

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Single-file list
    files = [str(image_path.resolve())]

    # Keep similar bench_root inference:
    # - If image is under <bench_root>/dataset/... or test-img/... it still works.
    bench_root = image_path.parent.parent if image_path.parent.name == "dataset" else image_path.parent.parent

    hvn_experiment = str(args.hvn_transform_experiment).upper()
    kernels_dir = Path(args.kernels_dir) if args.kernels_dir else (bench_root / "kernels")
    runs_dir = Path(args.runs_dir) if args.runs_dir else (bench_root / "runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Experiment S/T uses adaptive kernels derived from local neighbors and does not
    # require offline kernel banks under test-img/kernels.
    kernels: list[KernelConfig] = []
    should_discover_kernels = not (hvn_experiment in ("S", "T") and args.kernels_dir is None)
    if should_discover_kernels:
        kernels = _discover_kernels(kernels_dir)
        if not kernels:
            print("[WARN] No kernels discovered under:", str(kernels_dir.resolve()))
    else:
        print("[INFO] hvn_transform_experiment in {S,T}: skip kernel discovery (offline kernels not required).")

    common = {
        "created_at": _now_iso(),
        "selected_list": str(image_path.resolve()),      # keep key name for compatibility
        "selected_sha256": _sha256_file(image_path),     # now hashes the image itself
        "n_images_in_list": int(len(files)),             # == 1
        "quality": int(args.quality),
        "adaptive_huffman": int(args.adaptive_huffman),
    }

    # Common env
    os.environ["FASTJPEG_PRINT_HUFF_STATS"] = "0"
    os.environ["FASTJPEG_QUALITY"] = str(int(args.quality))
    os.environ["FASTJPEG_ADAPTIVE_HUFFMAN"] = "1" if int(args.adaptive_huffman) == 1 else "0"
    os.environ["FASTJPEG_AUTO_SELECTOR"] = str(args.auto_selector)
    os.environ["FASTJPEG_LSHAPE_T"] = str(int(args.lshape_t))
    os.environ["FASTJPEG_DCT_DIRECTIONAL_SCAN"] = "1" if int(args.dct_directional_scan) == 1 else "0"
    os.environ["FASTJPEG_QSCALE_H"] = str(float(args.qscale_h))
    os.environ["FASTJPEG_QSCALE_V"] = str(float(args.qscale_v))
    os.environ["FASTJPEG_SCAN_MODE"] = str(args.scan_mode)
    os.environ["FASTJPEG_PREDICT_MODE"] = "off"
    os.environ["FASTJPEG_PRED_VARIANT"] = str(args.pred_variant)
    os.environ["FASTJPEG_PRED_DC_GATE_THRESH"] = str(float(args.pred_dc_gate))
    os.environ["FASTJPEG_PRED_HV_GATE_THRESH"] = str(float(args.pred_hv_gate))
    os.environ["FASTJPEG_PRED_FALLBACK_MODE"] = str(int(args.pred_fallback_mode))
    os.environ["FASTJPEG_PRED_USE_KEEP_FALLBACK"] = "1" if int(args.pred_use_keep_fallback) == 1 else "0"
    os.environ["FASTJPEG_PRED_BLOCK_TAU"] = str(float(args.pred_tau))
    os.environ["FASTJPEG_PRED_WRITE_MODEMAP"] = "0"
    os.environ["FASTJPEG_PRED_MODEMAP_VERSION"] = "auto"
    os.environ["FASTJPEG_PRED_DEBUG_SYMMETRY"] = "1"
    os.environ["FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT"] = "1" if int(args.pred_residual_level_shift) == 1 else "0"
    os.environ["FASTJPEG_PRED_RESIDUAL_SHIFT"] = str(float(args.pred_residual_shift))
    os.environ["FASTJPEG_RESIDUAL_QSCALE"] = str(float(args.residual_qscale))
    if str(args.residual_qy).strip():
        os.environ["FASTJPEG_RESIDUAL_QY_PATH"] = str(args.residual_qy)
    else:
        os.environ.pop("FASTJPEG_RESIDUAL_QY_PATH", None)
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
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = str(args.hvn_transform_experiment).upper()
    if str(args.hvn_t_h_path).strip():
        os.environ["FASTJPEG_HVN_T_H_PATH"] = str(args.hvn_t_h_path)
    else:
        os.environ.pop("FASTJPEG_HVN_T_H_PATH", None)
    if str(args.hvn_t_v_path).strip():
        os.environ["FASTJPEG_HVN_T_V_PATH"] = str(args.hvn_t_v_path)
    else:
        os.environ.pop("FASTJPEG_HVN_T_V_PATH", None)
    os.environ["FASTJPEG_HVN_SOBEL_ENERGY_MIN"] = str(float(args.hvn_sobel_energy_min))
    os.environ["FASTJPEG_HVN_SOBEL_RATIO_TH"] = str(float(args.hvn_sobel_ratio_th))
    os.environ["FASTJPEG_HVN_SOBEL_MARGIN_TH"] = str(float(args.hvn_sobel_margin_th))
    os.environ["FASTJPEG_HVN_COV_EPS"] = str(float(args.hvn_cov_eps))
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1" if int(args.hvn_axis_mixed) == 1 else "0"

    baseline_res: Optional[dict[str, Any]] = None
    pred_dct_res: Optional[dict[str, Any]] = None
    baseline_cfg: Optional[dict[str, Any]] = None
    pred_dct_cfg: Optional[dict[str, Any]] = None
    auto_runs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    if not args.skip_baseline:
        os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
        os.environ.pop("FASTJPEG_T_PATH", None)
        os.environ.pop("FASTJPEG_T_PATH_SCC", None)
        os.environ.pop("FASTJPEG_T_PATH_SCCALL", None)
        if int(args.dct_directional_scan) == 1:
            os.environ["FASTJPEG_AUTO_FLAT_THRESH"] = str(float(args.dct_dir_flat))
            os.environ["FASTJPEG_AUTO_RATIO_THRESH"] = str(float(args.dct_dir_ratio))
        else:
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
            "dct_directional_scan": int(args.dct_directional_scan),
            "dct_dir_flat": float(args.dct_dir_flat),
            "dct_dir_ratio": float(args.dct_dir_ratio),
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

        if str(args.predict_mode).lower().strip() == "on":
            os.environ["FASTJPEG_TRANSFORM_MODE"] = "dct"
            os.environ["FASTJPEG_PREDICT_MODE"] = "on"
            os.environ["FASTJPEG_PRED_SELECTOR"] = str(args.pred_selector)
            os.environ["FASTJPEG_PRED_FLAT_THRESH"] = str(float(args.pred_flat))
            os.environ["FASTJPEG_PRED_RATIO_THRESH"] = str(float(args.pred_ratio))
            os.environ["FASTJPEG_HVN_GATE_VARIANT"] = str(args.hvn_gate_variant)
            os.environ["FASTJPEG_HVN_GRAD_CONSIST_THRESH"] = str(float(args.hvn_grad_consist_thresh))
            os.environ["FASTJPEG_HVN_EDGE_THRESH"] = str(float(args.hvn_edge_thresh))
            os.environ["FASTJPEG_HVN_NONE_FALLBACK_THRESH"] = str(float(args.hvn_none_fallback_thresh))
            os.environ["FASTJPEG_HVN_EDGE_REJECT_THRESH"] = str(float(args.hvn_edge_reject_thresh))
            os.environ["FASTJPEG_HVN_EDGE_CONSIST_THRESH"] = str(float(args.hvn_edge_consistency_thresh))
            os.environ["FASTJPEG_HVN_PREDICTOR_VARIANT"] = str(args.hvn_predictor_variant)
            os.environ["FASTJPEG_HVN_LINEAR_CLIP"] = str(float(args.hvn_linear_clip))
            os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = str(args.hvn_transform_experiment).upper()
            if str(args.hvn_t_h_path).strip():
                os.environ["FASTJPEG_HVN_T_H_PATH"] = str(args.hvn_t_h_path)
            else:
                os.environ.pop("FASTJPEG_HVN_T_H_PATH", None)
            if str(args.hvn_t_v_path).strip():
                os.environ["FASTJPEG_HVN_T_V_PATH"] = str(args.hvn_t_v_path)
            else:
                os.environ.pop("FASTJPEG_HVN_T_V_PATH", None)

            if str(args.hvn_transform_experiment).upper() in ("B", "C", "D", "E"):
                if (not str(args.hvn_t_h_path).strip()) or (not str(args.hvn_t_v_path).strip()):
                    raise ValueError("--hvn_transform_experiment B/C/D/E requires both --hvn_t_h_path and --hvn_t_v_path")

            pred_dct_cfg = {
                **common,
                "run_type": "pred_dct",
                "transform_mode": "dct",
                "predict_mode": "on",
                "pred_variant": str(args.pred_variant),
                "pred_dc_gate_thresh": float(args.pred_dc_gate),
                "pred_hv_gate_thresh": float(args.pred_hv_gate),
                "pred_fallback_mode": int(args.pred_fallback_mode),
                "pred_use_keep_fallback": int(args.pred_use_keep_fallback),
                "pred_tau": float(args.pred_tau),
                "pred_residual_level_shift": int(args.pred_residual_level_shift),
                "pred_residual_shift": float(args.pred_residual_shift),
                "residual_qscale": float(args.residual_qscale),
                "residual_qy_path": str(args.residual_qy),
                "residual_qy_sha256": _sha256_if_exists(str(args.residual_qy)),
                "pred_selector": str(args.pred_selector),
                "pred_flat_thresh": float(args.pred_flat),
                "pred_ratio_thresh": float(args.pred_ratio),
                "hvn_gate_variant": str(args.hvn_gate_variant),
                "hvn_grad_consist_thresh": float(args.hvn_grad_consist_thresh),
                "hvn_edge_thresh": float(args.hvn_edge_thresh),
                "hvn_none_fallback_thresh": float(args.hvn_none_fallback_thresh),
                "hvn_edge_reject_thresh": float(args.hvn_edge_reject_thresh),
                "hvn_edge_consistency_thresh": float(args.hvn_edge_consistency_thresh),
                "hvn_predictor_variant": str(args.hvn_predictor_variant),
                "hvn_linear_clip": float(args.hvn_linear_clip),
                "hvn_transform_experiment": str(args.hvn_transform_experiment).upper(),
                "hvn_t_h_path": str(args.hvn_t_h_path),
                "hvn_t_v_path": str(args.hvn_t_v_path),
                "hvn_t_h_sha256": _sha256_if_exists(str(args.hvn_t_h_path)),
                "hvn_t_v_sha256": _sha256_if_exists(str(args.hvn_t_v_path)),
                "hvn_sobel_energy_min": float(args.hvn_sobel_energy_min),
                "hvn_sobel_ratio_th": float(args.hvn_sobel_ratio_th),
                "hvn_sobel_margin_th": float(args.hvn_sobel_margin_th),
                "hvn_cov_eps": float(args.hvn_cov_eps),
            }
            pred_dct_res = _run_one_config(
                run_dir=runs_dir / "pred_dct",
                files=files,
                config=pred_dct_cfg,
                save_first_n=int(args.save_first_n),
            )
            os.environ["FASTJPEG_PREDICT_MODE"] = "off"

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

    # Global fail list/stats (same as bench_run)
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
            }
        )

    if baseline_res is not None and baseline_cfg is not None:
        for r in baseline_res["rows"]:
            _acc_fail(baseline_cfg, r)
    if pred_dct_res is not None and pred_dct_cfg is not None:
        for r in pred_dct_res["rows"]:
            _acc_fail(pred_dct_cfg, r)
    for cfg, res in auto_runs:
        for r in res["rows"]:
            _acc_fail(cfg, r)

    if global_fail_rows:
        out = runs_dir / "fail_list.csv"
        fields = ["image_path", "error_stage", "error_type", "error_msg", "run_type", "kernel_tag", "test_flat", "test_ratio"]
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

    # Intersection summaries (still produced; with 1 image it's trivial but keeps compatibility)
    if baseline_res is not None:
        baseline_ok: set[str] = set(baseline_res["ok_paths"])
        all_ok: set[str] = set(baseline_ok)
        for _, res in auto_runs:
            all_ok &= set(res["ok_paths"])

        (runs_dir / "intersection_all_ok.txt").write_text("\n".join(sorted(all_ok)) + "\n", encoding="utf-8")

        base_dir = runs_dir / "baseline_dct"
        base_all_ok = _summarize(baseline_res["rows"], restrict_paths=all_ok)
        base_all_ok["created_at"] = _now_iso()
        _write_json(base_dir / "summary_intersection_all_ok.json", base_all_ok)

        for cfg, res in auto_runs:
            run_dir = Path(res["run_dir"])
            inter = baseline_ok & set(res["ok_paths"])
            (run_dir / "intersection_with_baseline.txt").write_text("\n".join(sorted(inter)) + "\n", encoding="utf-8")

            summ_inter = _summarize(res["rows"], restrict_paths=inter)
            summ_inter["created_at"] = _now_iso()
            _write_json(run_dir / "summary_intersection_with_baseline.json", summ_inter)

            summ_all = _summarize(res["rows"], restrict_paths=all_ok)
            summ_all["created_at"] = _now_iso()
            _write_json(run_dir / "summary_intersection_all_ok.json", summ_all)

        print(f"[INFO] intersection_all_ok: {len(all_ok)} images")

    study_meta = {
        **common,
        "created_at": _now_iso(),
        "bench_root": str(bench_root.resolve()),
        "kernels_dir": str(kernels_dir.resolve()),
        "runs_dir": str(runs_dir.resolve()),
        "n_kernel_configs": int(len(kernels)),
        "n_auto_runs": int(len(auto_runs)),
        "has_baseline": bool(baseline_res is not None),
        "has_pred_dct": bool(pred_dct_res is not None),
    }

    # Single-image attribution summary for predictor runs vs baseline.
    if baseline_res is not None and pred_dct_res is not None:
        b = _first_ok_row(baseline_res["rows"])
        p = _first_ok_row(pred_dct_res["rows"])
        if b is not None and p is not None:
            pixels = max(1.0, _f(p, "w", 0.0) * _f(p, "h", 0.0))
            d_bpp = _f(p, "bpp") - _f(b, "bpp")
            d_psnr_y = _f(p, "psnr_y") - _f(b, "psnr_y")
            d_psnr_y_edges = _f(p, "psnr_y_edges") - _f(b, "psnr_y_edges")
            side_bits = _f(p, "pred_sideinfo_bits", 0.0)
            side_bpp = _f(p, "pred_sideinfo_bpp", 0.0)
            d_bits_dc = _f(p, "bits_dc") - _f(b, "bits_dc")
            d_bits_ac_huff = _f(p, "bits_ac_huff") - _f(b, "bits_ac_huff")
            d_bits_ac_amp = _f(p, "bits_ac_amp") - _f(b, "bits_ac_amp")
            d_bits_entropy_y = _f(p, "bits_entropy_y") - _f(b, "bits_entropy_y")
            d_bpp_entropy_y = d_bits_entropy_y / pixels

            # Estimate non-entropy overhead contribution from predictor side-info.
            sideinfo_share_vs_dbpp = float(side_bpp / d_bpp) if abs(d_bpp) > 1e-12 else float("nan")

            pred_vs_baseline = {
                "created_at": _now_iso(),
                "image": str(image_path.resolve()),
                "quality": int(args.quality),
                "baseline": {
                    "bpp": _f(b, "bpp"),
                    "psnr_y": _f(b, "psnr_y"),
                    "psnr_y_edges": _f(b, "psnr_y_edges"),
                    "bits_dc": _f(b, "bits_dc"),
                    "bits_ac_huff": _f(b, "bits_ac_huff"),
                    "bits_ac_amp": _f(b, "bits_ac_amp"),
                },
                "predict": {
                    "bpp": _f(p, "bpp"),
                    "psnr_y": _f(p, "psnr_y"),
                    "psnr_y_edges": _f(p, "psnr_y_edges"),
                    "pred_sideinfo_bits": side_bits,
                    "pred_sideinfo_bpp": side_bpp,
                    "bits_dc": _f(p, "bits_dc"),
                    "bits_ac_huff": _f(p, "bits_ac_huff"),
                    "bits_ac_amp": _f(p, "bits_ac_amp"),
                    "final_mode_mismatch_rate": _f(p, "final_mode_mismatch_rate", float("nan")),
                },
                "delta_pred_minus_baseline": {
                    "dBPP": d_bpp,
                    "dPSNR_y": d_psnr_y,
                    "dPSNR_y_edges": d_psnr_y_edges,
                    "d_bits_dc": d_bits_dc,
                    "d_bits_ac_huff": d_bits_ac_huff,
                    "d_bits_ac_amp": d_bits_ac_amp,
                    "d_bits_entropy_y": d_bits_entropy_y,
                    "d_bpp_entropy_y": d_bpp_entropy_y,
                    "pred_sideinfo_bits": side_bits,
                    "pred_sideinfo_bpp": side_bpp,
                    "sideinfo_share_vs_dBPP": sideinfo_share_vs_dbpp,
                },
            }
            _write_json(runs_dir / "pred_vs_baseline_summary.json", pred_vs_baseline)

            print("[ATTR] pred-vs-baseline")
            print(f"  dBPP={d_bpp:.6f} dPSNR_y={d_psnr_y:.4f} dPSNR_y_edges={d_psnr_y_edges:.4f}")
            print(f"  pred_sideinfo_bits={int(side_bits)} pred_sideinfo_bpp={side_bpp:.6f}")
            print(f"  final_mode_mismatch_rate={_f(p, 'final_mode_mismatch_rate', float('nan')):.6f}")
            print(f"  delta_bits_ac_huff={d_bits_ac_huff:.1f} delta_bits_ac_amp={d_bits_ac_amp:.1f} delta_bits_dc={d_bits_dc:.1f}")
            print(f"  sideinfo_share_vs_dBPP={sideinfo_share_vs_dbpp:.3f}")

    _write_json(runs_dir / "_study_meta.json", study_meta)


if __name__ == "__main__":
    main()

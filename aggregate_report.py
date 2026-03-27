# aggregate_report.py
"""
Fast-JPEG Benchmark Script (Step 4/4)

Run order:
  1) python select_100.py ...
  2) python train_grid.py ...
  3) python bench_run.py ...
  4) python aggregate_report.py ...

What it does:
  - Reads all runs/*/config.json and runs/*/summary.json
  - Produces a single summary CSV for easy sorting/comparison
  - Computes deltas vs baseline_dct when available

Inputs:
  --bench_root  The bench folder created by select_100.py (e.g. outputs/bench_YYYYMMDD_HHMMSS)
    or
  --runs_dir    Direct path to runs/ (overrides --bench_root)

Outputs (default under <bench_root>/report/):
  - report/summary_table.csv
  - report/best_configs.json

How to change comparisons:
  - Re-run after new kernels/runs exist; the report is purely an aggregation step.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_get_mean(summary: dict[str, Any], key: str):
    try:
        return float(summary[key]["mean"])
    except Exception:
        return None


def _collect_runs(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for d in sorted([p for p in runs_dir.iterdir() if p.is_dir()]):
        cfg_p = d / "config.json"
        sum_p = d / "summary.json"
        if not cfg_p.exists() or not sum_p.exists():
            continue
        cfg = _read_json(cfg_p)
        summ = _read_json(sum_p)

        summ_all_ok = None
        if (d / "summary_intersection_all_ok.json").exists():
            summ_all_ok = _read_json(d / "summary_intersection_all_ok.json")
        summ_with_base = None
        if (d / "summary_intersection_with_baseline.json").exists():
            summ_with_base = _read_json(d / "summary_intersection_with_baseline.json")

        rows.append(
            {
                "run_name": d.name,
                "run_dir": str(d.resolve()),
                "run_type": cfg.get("run_type", ""),
                "transform_mode": cfg.get("transform_mode", ""),
                "kernel_tag": cfg.get("kernel_tag", ""),
                "quality": cfg.get("quality", ""),
                "adaptive_huffman": cfg.get("adaptive_huffman", ""),
                "scan_mode": cfg.get("scan_mode", ""),
                "scan_h_sha256": cfg.get("scan_h_sha256", ""),
                "scan_v_sha256": cfg.get("scan_v_sha256", ""),
                "qy_h_sha256": cfg.get("qy_h_sha256", ""),
                "qy_v_sha256": cfg.get("qy_v_sha256", ""),
                "train_flat_thresh": cfg.get("train_flat_thresh", ""),
                "train_ratio_thresh": cfg.get("train_ratio_thresh", ""),
                "test_flat_thresh": cfg.get("test_flat_thresh", ""),
                "test_ratio_thresh": cfg.get("test_ratio_thresh", ""),
                "n_total": summ.get("n_total", ""),
                "n_ok": summ.get("n_ok", ""),
                "n_fail": summ.get("n_fail", ""),
                "mean_bpp": _safe_get_mean(summ, "bpp"),
                "mean_psnr_rgb": _safe_get_mean(summ, "psnr_rgb"),
                "mean_psnr_y": _safe_get_mean(summ, "psnr_y"),
                "mean_ssim_y": _safe_get_mean(summ, "ssim_y"),
                "mean_edge_psnr_y": _safe_get_mean(summ, "edge_psnr_y"),
                "mean_psnr_y_edges": _safe_get_mean(summ, "psnr_y_edges"),
                "mean_enc_ms": _safe_get_mean(summ, "enc_ms"),
                "mean_dec_ms": _safe_get_mean(summ, "dec_ms"),
                "mean_total_ms": _safe_get_mean(summ, "total_ms"),
                "mean_mode_dct_pct": _safe_get_mean(summ, "mode_dct_pct"),
                "mean_mode_h_pct": _safe_get_mean(summ, "mode_h_pct"),
                "mean_mode_v_pct": _safe_get_mean(summ, "mode_v_pct"),

                "n_ok_all_ok": (summ_all_ok or {}).get("n_ok", ""),
                "mean_bpp_all_ok": _safe_get_mean(summ_all_ok or {}, "bpp") if summ_all_ok else "",
                "mean_psnr_rgb_all_ok": _safe_get_mean(summ_all_ok or {}, "psnr_rgb") if summ_all_ok else "",
                "mean_psnr_y_all_ok": _safe_get_mean(summ_all_ok or {}, "psnr_y") if summ_all_ok else "",
                "mean_ssim_y_all_ok": _safe_get_mean(summ_all_ok or {}, "ssim_y") if summ_all_ok else "",
                "mean_edge_psnr_y_all_ok": _safe_get_mean(summ_all_ok or {}, "edge_psnr_y") if summ_all_ok else "",
                "mean_psnr_y_edges_all_ok": _safe_get_mean(summ_all_ok or {}, "psnr_y_edges") if summ_all_ok else "",

                "n_ok_with_baseline": (summ_with_base or {}).get("n_ok", ""),
                "mean_bpp_with_baseline": _safe_get_mean(summ_with_base or {}, "bpp") if summ_with_base else "",
                "mean_psnr_rgb_with_baseline": _safe_get_mean(summ_with_base or {}, "psnr_rgb") if summ_with_base else "",
                "mean_psnr_y_with_baseline": _safe_get_mean(summ_with_base or {}, "psnr_y") if summ_with_base else "",
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    ap = argparse.ArgumentParser("Aggregate Fast-JPEG benchmark runs into a single summary table.")
    ap.add_argument("--bench_root", default=None, help="Bench root folder (e.g. outputs/bench_YYYYMMDD_HHMMSS).")
    ap.add_argument("--runs_dir", default=None, help="Direct path to runs/ (overrides --bench_root).")
    ap.add_argument("--out_dir", default=None, help="Output report directory (default: <bench_root>/report).")
    args = ap.parse_args()

    if args.runs_dir:
        runs_dir = Path(args.runs_dir)
        bench_root = runs_dir.parent
    else:
        if not args.bench_root:
            raise ValueError("Provide --bench_root or --runs_dir")
        bench_root = Path(args.bench_root)
        runs_dir = bench_root / "runs"

    if not runs_dir.exists():
        raise RuntimeError(f"runs_dir does not exist: {runs_dir}")

    out_dir = Path(args.out_dir) if args.out_dir else (bench_root / "report")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = _collect_runs(runs_dir)
    if not rows:
        raise RuntimeError(f"No runs found under: {runs_dir}")

    # Identify baseline row (by convention: baseline_dct).
    baseline = None
    for r in rows:
        if r["run_name"] == "baseline_dct" or (r["run_type"] == "baseline" and r["transform_mode"] == "dct"):
            baseline = r
            break

    base_bpp = baseline["mean_bpp"] if baseline else None
    base_psnr = baseline["mean_psnr_rgb"] if baseline else None
    base_enc = baseline["mean_enc_ms"] if baseline else None
    base_dec = baseline["mean_dec_ms"] if baseline else None

    base_bpp_all_ok = baseline.get("mean_bpp_all_ok") if baseline else None
    base_psnr_all_ok = baseline.get("mean_psnr_rgb_all_ok") if baseline else None
    base_bpp_with_base = baseline.get("mean_bpp_with_baseline") if baseline else None
    base_psnr_with_base = baseline.get("mean_psnr_rgb_with_baseline") if baseline else None

    for r in rows:
        r["delta_bpp"] = (r["mean_bpp"] - base_bpp) if (base_bpp is not None and r["mean_bpp"] is not None) else ""
        r["delta_psnr_rgb"] = (
            (r["mean_psnr_rgb"] - base_psnr) if (base_psnr is not None and r["mean_psnr_rgb"] is not None) else ""
        )
        r["delta_enc_ms"] = (r["mean_enc_ms"] - base_enc) if (base_enc is not None and r["mean_enc_ms"] is not None) else ""
        r["delta_dec_ms"] = (r["mean_dec_ms"] - base_dec) if (base_dec is not None and r["mean_dec_ms"] is not None) else ""

        r["delta_bpp_all_ok"] = (
            (float(r["mean_bpp_all_ok"]) - float(base_bpp_all_ok))
            if (base_bpp_all_ok not in (None, "") and r.get("mean_bpp_all_ok") not in (None, ""))
            else ""
        )
        r["delta_psnr_rgb_all_ok"] = (
            (float(r["mean_psnr_rgb_all_ok"]) - float(base_psnr_all_ok))
            if (base_psnr_all_ok not in (None, "") and r.get("mean_psnr_rgb_all_ok") not in (None, ""))
            else ""
        )
        r["delta_bpp_with_baseline"] = (
            (float(r["mean_bpp_with_baseline"]) - float(base_bpp_with_base))
            if (base_bpp_with_base not in (None, "") and r.get("mean_bpp_with_baseline") not in (None, ""))
            else ""
        )
        r["delta_psnr_rgb_with_baseline"] = (
            (float(r["mean_psnr_rgb_with_baseline"]) - float(base_psnr_with_base))
            if (base_psnr_with_base not in (None, "") and r.get("mean_psnr_rgb_with_baseline") not in (None, ""))
            else ""
        )

    fieldnames = [
        "run_name",
        "run_type",
        "transform_mode",
        "kernel_tag",
        "quality",
        "adaptive_huffman",
        "scan_mode",
        "scan_h_sha256",
        "scan_v_sha256",
        "qy_h_sha256",
        "qy_v_sha256",
        "train_flat_thresh",
        "train_ratio_thresh",
        "test_flat_thresh",
        "test_ratio_thresh",
        "n_total",
        "n_ok",
        "n_fail",
        "mean_bpp",
        "mean_psnr_rgb",
        "mean_psnr_y",
        "mean_ssim_y",
        "mean_edge_psnr_y",
        "mean_psnr_y_edges",
        "mean_enc_ms",
        "mean_dec_ms",
        "mean_total_ms",
        "mean_mode_dct_pct",
        "mean_mode_h_pct",
        "mean_mode_v_pct",
        "delta_bpp",
        "delta_psnr_rgb",
        "delta_enc_ms",
        "delta_dec_ms",
        "n_ok_all_ok",
        "mean_bpp_all_ok",
        "mean_psnr_rgb_all_ok",
        "mean_psnr_y_all_ok",
        "mean_ssim_y_all_ok",
        "mean_edge_psnr_y_all_ok",
        "mean_psnr_y_edges_all_ok",
        "delta_bpp_all_ok",
        "delta_psnr_rgb_all_ok",
        "n_ok_with_baseline",
        "mean_bpp_with_baseline",
        "mean_psnr_rgb_with_baseline",
        "mean_psnr_y_with_baseline",
        "delta_bpp_with_baseline",
        "delta_psnr_rgb_with_baseline",
        "run_dir",
    ]

    out_csv = out_dir / "summary_table.csv"
    _write_csv(out_csv, rows, fieldnames)

    # Simple "best configs" helpers.
    best: dict[str, Any] = {"created_at": _now_iso(), "baseline": baseline}
    autos = [r for r in rows if r.get("run_type") == "auto" and r.get("mean_bpp") is not None and r.get("mean_psnr_rgb") is not None]
    if autos:
        best_bpp = min(autos, key=lambda r: float(r["mean_bpp"]))
        best_psnr = max(autos, key=lambda r: float(r["mean_psnr_rgb"]))
        best["best_bpp"] = best_bpp
        best["best_psnr"] = best_psnr

        # "Balanced" heuristic: among those within 0.2dB of best_psnr, pick lowest bpp.
        top_psnr = float(best_psnr["mean_psnr_rgb"])
        near = [r for r in autos if float(r["mean_psnr_rgb"]) >= (top_psnr - 0.2)]
        if near:
            best["best_balanced"] = min(near, key=lambda r: float(r["mean_bpp"]))

    (out_dir / "best_configs.json").write_text(json.dumps(best, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] Wrote:", str(out_csv.resolve()))
    print("[OK] Wrote:", str((out_dir / "best_configs.json").resolve()))
    if baseline:
        print("[INFO] Baseline:", baseline["run_name"], "mean_bpp=", base_bpp, "mean_psnr_rgb=", base_psnr)


if __name__ == "__main__":
    main()

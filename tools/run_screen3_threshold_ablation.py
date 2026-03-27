from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

Q_POINTS = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
THRESHOLDS = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
IMAGES = ["001.png", "002.png", "012.png"]


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def fget(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, "")
        if v is None or str(v).strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def find_baseline_metrics(
    out_root: Path,
    q: int,
    stem: str,
    extra_roots: list[Path],
) -> Path | None:
    candidates: list[Path] = []
    candidates.append(out_root / "runs" / "jpeg_std" / f"q{q:03d}" / stem / "baseline_dct" / "metrics.csv")
    for r in extra_roots:
        candidates.append(r / f"q{q:03d}" / stem / "baseline_dct" / "metrics.csv")
    for p in candidates:
        if p.exists():
            return p
    return None


def ensure_baseline(
    py: str,
    image_path: Path,
    q: int,
    out_root: Path,
    extra_roots: list[Path],
    force_rerun: bool,
) -> dict[str, str]:
    stem = image_path.stem
    p = find_baseline_metrics(out_root, q, stem, extra_roots)
    if p is not None and not force_rerun:
        return read_metrics(p)

    run_dir = out_root / "runs" / "jpeg_std" / f"q{q:03d}" / stem
    metrics_path = run_dir / "baseline_dct" / "metrics.csv"
    cmd = [
        py,
        "bench_run_single.py",
        "--image",
        str(image_path),
        "--runs_dir",
        str(run_dir),
        "--quality",
        str(int(q)),
        "--save_first_n",
        "0",
        "--predict_mode",
        "off",
    ]
    env = os.environ.copy()
    env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "0"
    run_cmd(cmd, env)
    return read_metrics(metrics_path)


def ensure_method_metrics(
    py: str,
    image_path: Path,
    q: int,
    th: float,
    method: str,
    out_root: Path,
    force_rerun: bool,
) -> dict[str, str]:
    stem = image_path.stem
    run_dir = out_root / "runs" / method / f"e{th:.1f}" / f"q{q:03d}" / stem
    metrics_path = run_dir / "pred_dct" / "metrics.csv"
    if metrics_path.exists() and not force_rerun:
        return read_metrics(metrics_path)

    cmd = [
        py,
        "bench_run_single.py",
        "--image",
        str(image_path),
        "--runs_dir",
        str(run_dir),
        "--quality",
        str(int(q)),
        "--save_first_n",
        "0",
        "--predict_mode",
        "on",
        "--pred_variant",
        "hvn_det_nostream",
        "--hvn_transform_experiment",
        "T",
        "--hvn_sobel_energy_min",
        str(float(th)),
        "--hvn_sobel_ratio_th",
        "1.58",
        "--hvn_sobel_margin_th",
        "0.14",
        "--hvn_cov_eps",
        "0.001",
        "--hvn_axis_mixed",
        "0",
    ]
    env = os.environ.copy()
    if method == "T_pred_dct":
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "1"
    else:
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "0"
    run_cmd(cmd, env)
    if not metrics_path.exists():
        raise FileNotFoundError(f"pred metrics not found after run: {metrics_path}")
    return read_metrics(metrics_path)


def bd_rate_psnr(curve_a: list[tuple[float, float]], curve_b: list[tuple[float, float]]) -> float:
    # Returns average bitrate difference of B vs A.
    # Positive means B needs more bitrate; negative means B saves bitrate.
    if len(curve_a) < 2 or len(curve_b) < 2:
        return float("nan")

    a = sorted([(float(p), float(b)) for p, b in curve_a if p > 0 and b > 0], key=lambda x: x[0])
    b = sorted([(float(p), float(bw)) for p, bw in curve_b if p > 0 and bw > 0], key=lambda x: x[0])
    if len(a) < 2 or len(b) < 2:
        return float("nan")

    p_min = max(a[0][0], b[0][0])
    p_max = min(a[-1][0], b[-1][0])
    if not (p_max > p_min):
        return float("nan")

    import numpy as np

    xa = np.array([x[0] for x in a], dtype=np.float64)
    ya = np.log(np.array([x[1] for x in a], dtype=np.float64))
    xb = np.array([x[0] for x in b], dtype=np.float64)
    yb = np.log(np.array([x[1] for x in b], dtype=np.float64))

    grid = np.linspace(p_min, p_max, 300)
    ia = np.interp(grid, xa, ya)
    ib = np.interp(grid, xb, yb)

    int_a = float(np.trapezoid(ia, grid))
    int_b = float(np.trapezoid(ib, grid))
    avg_diff = (int_b - int_a) / (p_max - p_min)
    return float(math.exp(avg_diff) - 1.0)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    headers = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser("screen3 threshold sweep + transform ablation")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screen3")
    ap.add_argument("--out_root", default="outputs/screen3_threshold_ablation")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    images: list[Path] = []
    for name in IMAGES:
        p = dataset / name
        if not p.exists():
            raise FileNotFoundError(f"Missing image: {p}")
        images.append(p)

    # Candidate baseline roots from prior screen3 sweeps.
    old_roots = [
        Path("outputs/t_screen3_sweep_0p5_1p2_w0/runs/t_e1.0"),
        Path("outputs/t_screen3_sweep_0p5_1p2_w1/runs/t_e1.0"),
        Path("outputs/t_screen3_sweep_0p5_1p2_w2/runs/t_e1.0"),
        Path("outputs/t_screen3_sweep_0p5_1p2_w3/runs/t_e1.0"),
    ]

    lock = threading.Lock()
    status_path = out_root / "status" / "progress.json"
    started = time.time()

    baseline_tasks = [(img, q) for img in images for q in Q_POINTS]
    method_tasks = [(img, q, th, m) for img in images for q in Q_POINTS for th in THRESHOLDS for m in ("T_pred_dct", "T_pred_adaptive")]
    total = len(baseline_tasks) + len(method_tasks)
    done = 0

    def write_status(stage: str, note: str) -> None:
        elapsed = max(time.time() - started, 1e-9)
        ppm = done / elapsed * 60.0
        rem = max(total - done, 0)
        eta = (rem / ppm) if ppm > 1e-9 else None
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "stage": stage,
                    "done": done,
                    "total": total,
                    "ppm": ppm,
                    "eta_min": eta,
                    "jobs": int(args.jobs),
                    "note": note,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def tick(note: str) -> None:
        nonlocal done
        with lock:
            done += 1
            if done % 5 == 0 or done == total:
                write_status("running", note)

    write_status("running", "start baseline")

    baseline_map: dict[tuple[str, int], dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(ensure_baseline, py, img, q, out_root, old_roots, bool(args.force_rerun)): (img.name, q) for img, q in baseline_tasks}
        for fut in as_completed(futs):
            img_name, q = futs[fut]
            baseline_map[(img_name, int(q))] = fut.result()
            tick(f"baseline {img_name} q={q}")

    write_status("running", "start methods")

    method_map: dict[tuple[str, int, float, str], dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {
            ex.submit(ensure_method_metrics, py, img, q, th, m, out_root, bool(args.force_rerun)): (img.name, q, th, m)
            for img, q, th, m in method_tasks
        }
        for fut in as_completed(futs):
            img_name, q, th, m = futs[fut]
            method_map[(img_name, int(q), float(th), m)] = fut.result()
            tick(f"{m} {img_name} q={q} th={th:.1f}")

    # Build detail rows.
    rows: list[dict] = []

    # Baseline rows (once per image/q).
    for img in images:
        for q in Q_POINTS:
            b = baseline_map[(img.name, int(q))]
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "sobel_energy_min": "",
                    "method": "JPEG_STD",
                    "bpp": fget(b, "bpp", float("nan")),
                    "psnr_y": fget(b, "psnr_y", float("nan")),
                    "psnr_rgb": fget(b, "psnr_rgb", float("nan")),
                    "dBPP_vs_J": 0.0,
                    "dPSNR_Y_vs_J": 0.0,
                    "dPSNR_RGB_vs_J": 0.0,
                    "dBPP_vs_pred_dct": "",
                    "dPSNR_Y_vs_pred_dct": "",
                    "dPSNR_RGB_vs_pred_dct": "",
                    "mode_h_count": fget(b, "mode_h_count", fget(b, "final_mode_h_count", 0.0)),
                    "mode_v_count": fget(b, "mode_v_count", fget(b, "final_mode_v_count", 0.0)),
                    "mode_none_count": fget(b, "mode_none_count", fget(b, "final_mode_none_count", 0.0)),
                    "decision_ratio": 0.0,
                    "h_ratio": 0.0,
                    "v_ratio": 0.0,
                    "adaptive_kernel_success_rate": 0.0,
                    "cov_degenerate_block_count": 0.0,
                    "final_mode_mismatch_rate": fget(b, "final_mode_mismatch_rate", float("nan")),
                }
            )

    # Method rows.
    for img in images:
        for q in Q_POINTS:
            base = baseline_map[(img.name, int(q))]
            jbpp = fget(base, "bpp", float("nan"))
            jy = fget(base, "psnr_y", float("nan"))
            jrgb = fget(base, "psnr_rgb", float("nan"))
            for th in THRESHOLDS:
                p_dct = method_map[(img.name, int(q), float(th), "T_pred_dct")]
                p_adp = method_map[(img.name, int(q), float(th), "T_pred_adaptive")]

                def append_one(method: str, r: dict[str, str], ref_dct: dict[str, str] | None) -> None:
                    h = fget(r, "mode_h_count", fget(r, "final_mode_h_count", 0.0))
                    v = fget(r, "mode_v_count", fget(r, "final_mode_v_count", 0.0))
                    n = fget(r, "mode_none_count", fget(r, "final_mode_none_count", 0.0))
                    tot = max(h + v + n, 1.0)
                    succ = fget(r, "adaptive_kernel_success_block_count", 0.0)

                    if ref_dct is not None:
                        d_bpp_vs_pred_dct = fget(r, "bpp", float("nan")) - fget(ref_dct, "bpp", float("nan"))
                        d_y_vs_pred_dct = fget(r, "psnr_y", float("nan")) - fget(ref_dct, "psnr_y", float("nan"))
                        d_rgb_vs_pred_dct = fget(r, "psnr_rgb", float("nan")) - fget(ref_dct, "psnr_rgb", float("nan"))
                    else:
                        d_bpp_vs_pred_dct = ""
                        d_y_vs_pred_dct = ""
                        d_rgb_vs_pred_dct = ""

                    rows.append(
                        {
                            "image": img.name,
                            "quality": int(q),
                            "sobel_energy_min": float(th),
                            "method": method,
                            "bpp": fget(r, "bpp", float("nan")),
                            "psnr_y": fget(r, "psnr_y", float("nan")),
                            "psnr_rgb": fget(r, "psnr_rgb", float("nan")),
                            "dBPP_vs_J": fget(r, "bpp", float("nan")) - jbpp,
                            "dPSNR_Y_vs_J": fget(r, "psnr_y", float("nan")) - jy,
                            "dPSNR_RGB_vs_J": fget(r, "psnr_rgb", float("nan")) - jrgb,
                            "dBPP_vs_pred_dct": d_bpp_vs_pred_dct,
                            "dPSNR_Y_vs_pred_dct": d_y_vs_pred_dct,
                            "dPSNR_RGB_vs_pred_dct": d_rgb_vs_pred_dct,
                            "mode_h_count": h,
                            "mode_v_count": v,
                            "mode_none_count": n,
                            "decision_ratio": float((h + v) / tot),
                            "h_ratio": float(h / tot),
                            "v_ratio": float(v / tot),
                            "adaptive_kernel_success_rate": float(succ / tot),
                            "cov_degenerate_block_count": fget(r, "cov_degenerate_block_count", 0.0),
                            "final_mode_mismatch_rate": fget(r, "final_mode_mismatch_rate", float("nan")),
                        }
                    )

                append_one("T_pred_dct", p_dct, None)
                append_one("T_pred_adaptive", p_adp, p_dct)

    rows_sorted = sorted(rows, key=lambda x: (x["method"], str(x["sobel_energy_min"]), int(x["quality"]), str(x["image"])))
    write_csv(out_root / "detail_rows.csv", rows_sorted)

    # Aggregations.
    def key_m_t_q(r: dict) -> tuple[str, float, int]:
        return (str(r["method"]), float(r["sobel_energy_min"]), int(r["quality"]))

    pred_rows = [r for r in rows_sorted if str(r["method"]) in ("T_pred_dct", "T_pred_adaptive")]

    agg_mtq: dict[tuple[str, float, int], list[dict]] = {}
    for r in pred_rows:
        k = key_m_t_q(r)
        agg_mtq.setdefault(k, []).append(r)

    summary_mtq: list[dict] = []
    for (m, th, q), grp in sorted(agg_mtq.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        summary_mtq.append(
            {
                "method": m,
                "sobel_energy_min": float(th),
                "quality": int(q),
                "n": len(grp),
                "mean_bpp": mean([float(x["bpp"]) for x in grp]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in grp]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in grp]),
                "mean_dBPP_vs_J": mean([float(x["dBPP_vs_J"]) for x in grp]),
                "mean_dPSNR_Y_vs_J": mean([float(x["dPSNR_Y_vs_J"]) for x in grp]),
                "mean_dPSNR_RGB_vs_J": mean([float(x["dPSNR_RGB_vs_J"]) for x in grp]),
                "mean_dBPP_vs_pred_dct": mean([float(x["dBPP_vs_pred_dct"]) for x in grp if str(x["dBPP_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_dPSNR_Y_vs_pred_dct": mean([float(x["dPSNR_Y_vs_pred_dct"]) for x in grp if str(x["dPSNR_Y_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_dPSNR_RGB_vs_pred_dct": mean([float(x["dPSNR_RGB_vs_pred_dct"]) for x in grp if str(x["dPSNR_RGB_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_decision_ratio": mean([float(x["decision_ratio"]) for x in grp]),
                "mean_h_ratio": mean([float(x["h_ratio"]) for x in grp]),
                "mean_v_ratio": mean([float(x["v_ratio"]) for x in grp]),
                "mean_adaptive_kernel_success_rate": mean([float(x["adaptive_kernel_success_rate"]) for x in grp]),
                "mean_cov_degenerate_block_count": mean([float(x["cov_degenerate_block_count"]) for x in grp]),
                "mean_final_mode_mismatch_rate": mean([float(x["final_mode_mismatch_rate"]) for x in grp]),
            }
        )
    write_csv(out_root / "summary_method_threshold_quality.csv", summary_mtq)

    agg_mt: dict[tuple[str, float], list[dict]] = {}
    for r in pred_rows:
        k = (str(r["method"]), float(r["sobel_energy_min"]))
        agg_mt.setdefault(k, []).append(r)

    summary_mt: list[dict] = []
    for (m, th), grp in sorted(agg_mt.items(), key=lambda x: (x[0][0], x[0][1])):
        mean_dbpp_j = mean([float(x["dBPP_vs_J"]) for x in grp])
        mean_dy_j = mean([float(x["dPSNR_Y_vs_J"]) for x in grp])
        mean_dec = mean([float(x["decision_ratio"]) for x in grp])

        if mean_dy_j > 0.0 and mean_dbpp_j <= 0.0:
            grade = "A"
        elif mean_dy_j > 0.0 and 0.0 < mean_dbpp_j <= 0.001:
            grade = "B"
        else:
            grade = "C"

        low_decision_flag = int(mean_dec < 0.005)
        aggressive_flag = int(mean_dec > 0.03 and mean_dbpp_j > 0.0)

        summary_mt.append(
            {
                "method": m,
                "sobel_energy_min": float(th),
                "n": len(grp),
                "mean_bpp": mean([float(x["bpp"]) for x in grp]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in grp]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in grp]),
                "mean_dBPP_vs_J": mean_dbpp_j,
                "mean_dPSNR_Y_vs_J": mean_dy_j,
                "mean_dPSNR_RGB_vs_J": mean([float(x["dPSNR_RGB_vs_J"]) for x in grp]),
                "mean_dBPP_vs_pred_dct": mean([float(x["dBPP_vs_pred_dct"]) for x in grp if str(x["dBPP_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_dPSNR_Y_vs_pred_dct": mean([float(x["dPSNR_Y_vs_pred_dct"]) for x in grp if str(x["dPSNR_Y_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_dPSNR_RGB_vs_pred_dct": mean([float(x["dPSNR_RGB_vs_pred_dct"]) for x in grp if str(x["dPSNR_RGB_vs_pred_dct"]) != ""])
                if m == "T_pred_adaptive"
                else float("nan"),
                "mean_decision_ratio": mean_dec,
                "mean_h_ratio": mean([float(x["h_ratio"]) for x in grp]),
                "mean_v_ratio": mean([float(x["v_ratio"]) for x in grp]),
                "mean_adaptive_kernel_success_rate": mean([float(x["adaptive_kernel_success_rate"]) for x in grp]),
                "mean_cov_degenerate_block_count": mean([float(x["cov_degenerate_block_count"]) for x in grp]),
                "mean_final_mode_mismatch_rate": mean([float(x["final_mode_mismatch_rate"]) for x in grp]),
                "grade": grade,
                "flag_over_conservative": low_decision_flag,
                "flag_over_aggressive": aggressive_flag,
            }
        )
    write_csv(out_root / "summary_method_threshold.csv", summary_mt)

    # BD-rate per threshold using quality-level mean curves.
    by_mtq: dict[tuple[str, float], list[tuple[float, float]]] = {}
    # Baseline curve aggregated over images by quality.
    base_q_map: dict[int, list[dict[str, str]]] = {}
    for img in images:
        for q in Q_POINTS:
            base_q_map.setdefault(int(q), []).append(baseline_map[(img.name, int(q))])
    base_curve = sorted(
        [
            (
                mean([fget(r, "psnr_y", float("nan")) for r in grp]),
                mean([fget(r, "bpp", float("nan")) for r in grp]),
            )
            for q, grp in base_q_map.items()
        ],
        key=lambda x: x[0],
    )

    # Curves for each method+threshold from summary_mtq.
    for m in ("T_pred_dct", "T_pred_adaptive"):
        for th in THRESHOLDS:
            pts = [(float(r["mean_psnr_y"]), float(r["mean_bpp"])) for r in summary_mtq if str(r["method"]) == m and float(r["sobel_energy_min"]) == float(th)]
            by_mtq[(m, float(th))] = sorted(pts, key=lambda x: x[0])

    bdr_rows: list[dict] = []
    for th in THRESHOLDS:
        c_dct = by_mtq[("T_pred_dct", float(th))]
        c_adp = by_mtq[("T_pred_adaptive", float(th))]
        bd_dct_vs_j = bd_rate_psnr(base_curve, c_dct)
        bd_adp_vs_j = bd_rate_psnr(base_curve, c_adp)
        bd_adp_vs_dct = bd_rate_psnr(c_dct, c_adp)
        bdr_rows.append(
            {
                "sobel_energy_min": float(th),
                "bd_rate_T_pred_dct_vs_JPEG_STD": bd_dct_vs_j,
                "bd_rate_T_pred_adaptive_vs_JPEG_STD": bd_adp_vs_j,
                "bd_rate_T_pred_adaptive_vs_T_pred_dct": bd_adp_vs_dct,
                "bd_rate_T_pred_dct_vs_JPEG_STD_pct": bd_dct_vs_j * 100.0 if bd_dct_vs_j == bd_dct_vs_j else float("nan"),
                "bd_rate_T_pred_adaptive_vs_JPEG_STD_pct": bd_adp_vs_j * 100.0 if bd_adp_vs_j == bd_adp_vs_j else float("nan"),
                "bd_rate_T_pred_adaptive_vs_T_pred_dct_pct": bd_adp_vs_dct * 100.0 if bd_adp_vs_dct == bd_adp_vs_dct else float("nan"),
            }
        )
    write_csv(out_root / "bd_rate_by_threshold.csv", bdr_rows)

    # Plot data suggestions.
    trend_rows: list[dict] = []
    for th in THRESHOLDS:
        for m in ("T_pred_dct", "T_pred_adaptive"):
            grp = [r for r in pred_rows if str(r["method"]) == m and float(r["sobel_energy_min"]) == float(th)]
            trend_rows.append(
                {
                    "method": m,
                    "sobel_energy_min": float(th),
                    "mean_decision_ratio": mean([float(x["decision_ratio"]) for x in grp]),
                    "mean_dPSNR_Y_vs_J": mean([float(x["dPSNR_Y_vs_J"]) for x in grp]),
                    "mean_dBPP_vs_J": mean([float(x["dBPP_vs_J"]) for x in grp]),
                    "mean_dPSNR_Y_vs_pred_dct": mean([float(x["dPSNR_Y_vs_pred_dct"]) for x in grp if str(x["dPSNR_Y_vs_pred_dct"]) != ""])
                    if m == "T_pred_adaptive"
                    else 0.0,
                }
            )
    write_csv(out_root / "plot_data_threshold_trends.csv", trend_rows)

    rep_thresholds = [0.4, 1.0, 1.8]
    rd_rows: list[dict] = []
    # Baseline RD points.
    for q, grp in sorted(base_q_map.items(), key=lambda x: x[0]):
        rd_rows.append(
            {
                "method": "JPEG_STD",
                "sobel_energy_min": "",
                "quality": int(q),
                "mean_bpp": mean([fget(r, "bpp", float("nan")) for r in grp]),
                "mean_psnr_y": mean([fget(r, "psnr_y", float("nan")) for r in grp]),
            }
        )
    for th in rep_thresholds:
        for m in ("T_pred_dct", "T_pred_adaptive"):
            for r in summary_mtq:
                if str(r["method"]) == m and float(r["sobel_energy_min"]) == float(th):
                    rd_rows.append(
                        {
                            "method": m,
                            "sobel_energy_min": float(th),
                            "quality": int(r["quality"]),
                            "mean_bpp": float(r["mean_bpp"]),
                            "mean_psnr_y": float(r["mean_psnr_y"]),
                        }
                    )
    write_csv(out_root / "rd_curve_data_representative_thresholds.csv", rd_rows)

    # Export grading-only table (quick view).
    grading_rows = [
        {
            "method": r["method"],
            "sobel_energy_min": r["sobel_energy_min"],
            "grade": r["grade"],
            "mean_dPSNR_Y_vs_J": r["mean_dPSNR_Y_vs_J"],
            "mean_dBPP_vs_J": r["mean_dBPP_vs_J"],
            "mean_decision_ratio": r["mean_decision_ratio"],
            "flag_over_conservative": r["flag_over_conservative"],
            "flag_over_aggressive": r["flag_over_aggressive"],
        }
        for r in summary_mt
    ]
    write_csv(out_root / "grading_by_threshold.csv", grading_rows)

    write_status("done", "completed")
    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] detail_rows={len(rows_sorted)}")


if __name__ == "__main__":
    main()

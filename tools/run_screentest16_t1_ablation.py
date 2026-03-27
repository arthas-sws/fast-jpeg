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

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
DEFAULT_IMAGE_IDS_6 = ["012", "028", "092", "044", "060", "076"]


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def read_or_rerun(path: Path, cmd: list[str], env: dict[str, str], force_rerun: bool) -> dict[str, str]:
    if force_rerun or not path.exists():
        run_cmd(cmd, env)
    try:
        return read_metrics(path)
    except Exception:
        run_cmd(cmd, env)
        return read_metrics(path)


def fget(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, "")
        if v is None or str(v).strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def bd_rate_psnr(curve_ref: list[tuple[float, float]], curve_test: list[tuple[float, float]]) -> float:
    # Average bitrate difference of test vs ref under equal PSNR_Y.
    if len(curve_ref) < 2 or len(curve_test) < 2:
        return float("nan")

    try:
        import numpy as np
    except Exception:
        return float("nan")

    ref = sorted([(float(p), float(b)) for p, b in curve_ref if p > 0 and b > 0], key=lambda x: x[0])
    test = sorted([(float(p), float(b)) for p, b in curve_test if p > 0 and b > 0], key=lambda x: x[0])
    if len(ref) < 2 or len(test) < 2:
        return float("nan")

    p_min = max(ref[0][0], test[0][0])
    p_max = min(ref[-1][0], test[-1][0])
    if not (p_max > p_min):
        return float("nan")

    xr = np.array([x[0] for x in ref], dtype=np.float64)
    yr = np.log(np.array([x[1] for x in ref], dtype=np.float64))
    xt = np.array([x[0] for x in test], dtype=np.float64)
    yt = np.log(np.array([x[1] for x in test], dtype=np.float64))

    grid = np.linspace(p_min, p_max, 300)
    ir = np.interp(grid, xr, yr)
    it = np.interp(grid, xt, yt)

    int_r = float(np.trapezoid(ir, grid))
    int_t = float(np.trapezoid(it, grid))
    avg = (int_t - int_r) / (p_max - p_min)
    return float(math.exp(avg) - 1.0)


def update_status(path: Path, started_at: float, done: int, total: int, note: str) -> None:
    elapsed = max(time.time() - started_at, 1e-9)
    ppm = done / elapsed * 60.0
    rem = max(total - done, 0)
    eta = (rem / ppm) if ppm > 1e-9 else None
    write_json(
        path,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": "running" if done < total else "done",
            "done": done,
            "total": total,
            "ppm": ppm,
            "eta_min": eta,
            "note": note,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser("screentest T-line ablation with optional fallback")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/screentest6_t_fallback")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument(
        "--image_ids",
        default=",".join(DEFAULT_IMAGE_IDS_6),
        help="Comma-separated image stems to evaluate (default: 6-image cohort used in blk_diag).",
    )
    ap.add_argument("--hvn_dc_risk_feat", default="lt")
    ap.add_argument("--hvn_dc_risk_thresh", type=float, default=4.0)
    ap.add_argument("--hvn_dc_risk_benefit", default="grad")
    ap.add_argument("--hvn_dc_risk_benefit_thresh", type=float, default=1.0)
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    image_ids = {s.strip() for s in str(args.image_ids).split(",") if s.strip()}
    images_all = sorted(
        [p for p in dataset.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}]
    )
    images = [p for p in images_all if p.stem in image_ids]
    if not images:
        raise RuntimeError(f"No images matched image_ids under {dataset}: {sorted(image_ids)}")
    if len(images) != len(image_ids):
        got = {p.stem for p in images}
        miss = sorted(image_ids - got)
        raise RuntimeError(f"Missing requested images: {miss}")

    methods = [
        # Pred enabled, adaptive transform disabled: residual DCT only.
        {"name": "T_pred_dct", "force_dct": "1", "axis_mixed": "0"},
        # T-line fallback: keep H/V/NONE only (no DC mode), force risky blocks to NONE.
        {
            "name": "T_pred_fallback_none",
            "force_dct": "0",
            "axis_mixed": "0",
            "hvn_dc_risk_gate": "1",
            "hvn_dc_risk_fallback": "none",
        },
    ]

    baseline_tasks = [(img, q) for img in images for q in Q_POINTS_20]
    method_tasks = [(img, q, m) for img in images for q in Q_POINTS_20 for m in methods]
    total = len(baseline_tasks) + len(method_tasks)

    status_path = out_root / "status" / "progress.json"
    started = time.time()
    lock = threading.Lock()
    done = 0

    def tick(note: str) -> None:
        nonlocal done
        with lock:
            done += 1
            if done % 5 == 0 or done == total:
                update_status(status_path, started, done, total, note)

    update_status(status_path, started, done, total, "start")

    baseline_map: dict[tuple[str, int], dict[str, str]] = {}

    def run_baseline(img: Path, q: int) -> tuple[tuple[str, int], dict[str, str]]:
        run_dir = out_root / "runs" / "JPEG_STD" / f"q{q:03d}" / img.stem
        metrics = run_dir / "baseline_dct" / "metrics.csv"
        cmd = [
            py,
            "bench_run_single.py",
            "--image",
            str(img),
            "--runs_dir",
            str(run_dir),
            "--quality",
            str(q),
            "--save_first_n",
            "0",
            "--predict_mode",
            "off",
        ]
        env = os.environ.copy()
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "0"
        row = read_or_rerun(metrics, cmd, env, bool(args.force_rerun))
        return (img.name, int(q)), row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_baseline, img, q): (img.name, q) for img, q in baseline_tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            baseline_map[key] = row
            img_name, q = futs[fut]
            tick(f"baseline {img_name} q={q}")

    method_map: dict[tuple[str, int, str], dict[str, str]] = {}

    def run_method(img: Path, q: int, m: dict[str, str]) -> tuple[tuple[str, int, str], dict[str, str]]:
        run_dir = out_root / "runs" / m["name"] / "e1.0" / f"q{q:03d}" / img.stem
        metrics = run_dir / "pred_dct" / "metrics.csv"
        cmd = [
            py,
            "bench_run_single.py",
            "--image",
            str(img),
            "--runs_dir",
            str(run_dir),
            "--quality",
            str(q),
            "--save_first_n",
            "0",
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--hvn_transform_experiment",
            "T",
            "--hvn_sobel_energy_min",
            "1.0",
            "--hvn_sobel_ratio_th",
            "1.58",
            "--hvn_sobel_margin_th",
            "0.14",
            "--hvn_cov_eps",
            "0.001",
            "--hvn_axis_mixed",
            m["axis_mixed"],
        ]
        env = os.environ.copy()
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = m["force_dct"]
        if m.get("hvn_dc_risk_gate") == "1":
            env["FASTJPEG_HVN_DC_RISK_GATE"] = "1"
            env["FASTJPEG_HVN_DC_RISK_FEAT"] = str(args.hvn_dc_risk_feat)
            env["FASTJPEG_HVN_DC_RISK_THRESH"] = str(float(args.hvn_dc_risk_thresh))
            env["FASTJPEG_HVN_DC_RISK_BENEFIT"] = str(args.hvn_dc_risk_benefit)
            env["FASTJPEG_HVN_DC_RISK_BENEFIT_THRESH"] = str(float(args.hvn_dc_risk_benefit_thresh))
            env["FASTJPEG_HVN_DC_RISK_FALLBACK"] = str(m.get("hvn_dc_risk_fallback", "none"))
        else:
            env.pop("FASTJPEG_HVN_DC_RISK_GATE", None)
            env.pop("FASTJPEG_HVN_DC_RISK_FEAT", None)
            env.pop("FASTJPEG_HVN_DC_RISK_THRESH", None)
            env.pop("FASTJPEG_HVN_DC_RISK_BENEFIT", None)
            env.pop("FASTJPEG_HVN_DC_RISK_BENEFIT_THRESH", None)
            env.pop("FASTJPEG_HVN_DC_RISK_FALLBACK", None)
        row = read_or_rerun(metrics, cmd, env, bool(args.force_rerun))
        return (img.name, int(q), m["name"]), row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_method, img, q, m): (img.name, q, m["name"]) for img, q, m in method_tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            method_map[key] = row
            img_name, q, m_name = futs[fut]
            tick(f"{m_name} {img_name} q={q}")

    rows: list[dict] = []

    for img in images:
        for q in Q_POINTS_20:
            b = baseline_map[(img.name, int(q))]
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "method": "JPEG_STD",
                    "bpp": fget(b, "bpp", float("nan")),
                    "psnr_y": fget(b, "psnr_y", float("nan")),
                    "psnr_rgb": fget(b, "psnr_rgb", float("nan")),
                    "dBPP_vs_J": 0.0,
                    "dPSNR_Y_vs_J": 0.0,
                    "dPSNR_RGB_vs_J": 0.0,
                    "decision_ratio": 0.0,
                }
            )

    for img in images:
        for q in Q_POINTS_20:
            b = baseline_map[(img.name, int(q))]
            jbpp = fget(b, "bpp", float("nan"))
            jy = fget(b, "psnr_y", float("nan"))
            jrgb = fget(b, "psnr_rgb", float("nan"))
            for m in methods:
                row = method_map[(img.name, int(q), m["name"])]
                h = fget(row, "mode_h_count", fget(row, "final_mode_h_count", 0.0))
                v = fget(row, "mode_v_count", fget(row, "final_mode_v_count", 0.0))
                n = fget(row, "mode_none_count", fget(row, "final_mode_none_count", 0.0))
                tot = max(h + v + n, 1.0)
                rows.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "method": m["name"],
                        "bpp": fget(row, "bpp", float("nan")),
                        "psnr_y": fget(row, "psnr_y", float("nan")),
                        "psnr_rgb": fget(row, "psnr_rgb", float("nan")),
                        "dBPP_vs_J": fget(row, "bpp", float("nan")) - jbpp,
                        "dPSNR_Y_vs_J": fget(row, "psnr_y", float("nan")) - jy,
                        "dPSNR_RGB_vs_J": fget(row, "psnr_rgb", float("nan")) - jrgb,
                        "decision_ratio": float((h + v) / tot),
                    }
                )

    rows.sort(key=lambda r: (r["method"], int(r["quality"]), r["image"]))
    write_csv(out_root / "detail_rows.csv", rows)

    # Summaries for allQ and highQ.
    def summarize_slice(method: str, q_min: int) -> dict:
        g = [r for r in rows if r["method"] == method and int(r["quality"]) >= q_min]
        return {
            "method": method,
            "quality_slice": "highQ" if q_min >= 90 else "allQ",
            "n": len(g),
            "mean_bpp": mean([float(x["bpp"]) for x in g]),
            "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
            "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in g]),
            "mean_decision_ratio": mean([float(x["decision_ratio"]) for x in g]),
        }

    summary_slice: list[dict] = []
    for m_name in ["JPEG_STD"] + [m["name"] for m in methods]:
        summary_slice.append(summarize_slice(m_name, 10))
        summary_slice.append(summarize_slice(m_name, 90))
    write_csv(out_root / "summary_allq_highq.csv", summary_slice)

    # Mean RD by quality for plotting.
    by_mq: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_mq.setdefault((str(r["method"]), int(r["quality"])), []).append(r)

    rd_rows: list[dict] = []
    for (m_name, q), grp in sorted(by_mq.items(), key=lambda x: (x[0][0], x[0][1])):
        rd_rows.append(
            {
                "method": m_name,
                "quality": int(q),
                "mean_bpp": mean([float(x["bpp"]) for x in grp]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in grp]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in grp]),
            }
        )
    write_csv(out_root / "rd_curve_data.csv", rd_rows)

    # BD-rate vs JPEG and pairwise vs T_pred_dct.
    by_method_curve: dict[str, list[tuple[float, float]]] = {}
    for m_name in ["JPEG_STD"] + [m["name"] for m in methods]:
        pts = [
            (float(r["mean_psnr_y"]), float(r["mean_bpp"]))
            for r in rd_rows
            if str(r["method"]) == m_name
        ]
        by_method_curve[m_name] = sorted(pts, key=lambda x: x[0])

    base = by_method_curve["JPEG_STD"]
    bdr_rows = []
    for m_name in [m["name"] for m in methods]:
        bd_vs_j = bd_rate_psnr(base, by_method_curve[m_name])
        bdr_rows.append(
            {
                "method": m_name,
                "bd_rate_vs_jpeg": bd_vs_j,
                "bd_rate_vs_jpeg_pct": bd_vs_j * 100.0 if bd_vs_j == bd_vs_j else float("nan"),
            }
        )

    bd_fb_vs_dct = bd_rate_psnr(by_method_curve["T_pred_dct"], by_method_curve["T_pred_fallback_none"])
    bdr_rows.append(
        {
            "method": "T_pred_fallback_none_vs_T_pred_dct",
            "bd_rate_vs_jpeg": bd_fb_vs_dct,
            "bd_rate_vs_jpeg_pct": bd_fb_vs_dct * 100.0 if bd_fb_vs_dct == bd_fb_vs_dct else float("nan"),
        }
    )
    write_csv(out_root / "bd_rate.csv", bdr_rows)

    update_status(status_path, started, total, total, "completed")
    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] detail_rows={len(rows)}")


if __name__ == "__main__":
    main()

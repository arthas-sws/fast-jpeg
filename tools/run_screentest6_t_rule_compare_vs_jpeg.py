from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]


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


def fget(row: dict[str, str], key: str, default: float = float("nan")) -> float:
    try:
        v = row.get(key, "")
        if v is None or str(v).strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)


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


def main() -> None:
    ap = argparse.ArgumentParser("screentest6: JPEG_STD vs T_pred_dct_T2/T3 (20Q)")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/rd_t_rule_20q")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    names = ["012.png", "028.png", "092.png", "044.png", "060.png", "076.png"]
    images = [dataset / n for n in names]
    for p in images:
        if not p.exists():
            raise RuntimeError(f"Missing image: {p}")

    methods = [
        {"name": "T_pred_dct_T2", "rule": "loose2"},
        {"name": "T_pred_dct_T3", "rule": "top_left_priority"},
    ]

    q_points = list(Q_POINTS_20)
    baseline_tasks = [(img, q) for img in images for q in q_points]
    pred_tasks = [(m, img, q) for m in methods for img in images for q in q_points]

    baseline_map: dict[tuple[str, int], dict[str, str]] = {}
    pred_map: dict[tuple[str, int, str], dict[str, str]] = {}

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

    def run_pred(m: dict, img: Path, q: int) -> tuple[tuple[str, int, str], dict[str, str]]:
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
            "0",
        ]
        env = os.environ.copy()
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "1"
        env["FASTJPEG_HVN_T_MODE_RULE"] = str(m["rule"])
        row = read_or_rerun(metrics, cmd, env, bool(args.force_rerun))
        return (img.name, int(q), m["name"]), row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_baseline, img, q): (img.name, q) for img, q in baseline_tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            baseline_map[key] = row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_pred, m, img, q): (img.name, q, m["name"]) for m, img, q in pred_tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            pred_map[key] = row

    rows: list[dict] = []
    for img in images:
        for q in q_points:
            b = baseline_map[(img.name, int(q))]
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "method": "JPEG_STD",
                    "bpp": fget(b, "bpp"),
                    "psnr_y": fget(b, "psnr_y"),
                    "psnr_rgb": fget(b, "psnr_rgb"),
                }
            )
            for m in methods:
                p = pred_map[(img.name, int(q), m["name"])]
                rows.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "method": m["name"],
                        "bpp": fget(p, "bpp"),
                        "psnr_y": fget(p, "psnr_y"),
                        "psnr_rgb": fget(p, "psnr_rgb"),
                    }
                )

    rows.sort(key=lambda r: (r["image"], r["quality"], r["method"]))
    write_csv(out_root / "detail_rows.csv", rows)

    # Summary by method
    summary_rows: list[dict] = []
    for m in ["JPEG_STD"] + [x["name"] for x in methods]:
        g = [r for r in rows if r["method"] == m]
        summary_rows.append(
            {
                "method": m,
                "n": len(g),
                "mean_bpp": mean([float(x["bpp"]) for x in g]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in g]),
            }
        )
    write_csv(out_root / "summary_method.csv", summary_rows)

    # BD-rate vs JPEG (per image and average)
    bd_rows: list[dict] = []
    for img in images:
        jpeg_curve = [(float(r["psnr_y"]), float(r["bpp"])) for r in rows if r["image"] == img.name and r["method"] == "JPEG_STD"]
        for m in methods:
            test_curve = [(float(r["psnr_y"]), float(r["bpp"])) for r in rows if r["image"] == img.name and r["method"] == m["name"]]
            bd = bd_rate_psnr(jpeg_curve, test_curve)
            bd_rows.append(
                {
                    "image": img.name,
                    "method": m["name"],
                    "bd_rate_vs_jpeg": bd,
                }
            )

    # average bd
    for m in methods:
        vals = [float(r["bd_rate_vs_jpeg"]) for r in bd_rows if r["method"] == m["name"] and not math.isnan(float(r["bd_rate_vs_jpeg"]))]
        bd_rows.append(
            {
                "image": "ALL_6_MEAN",
                "method": m["name"],
                "bd_rate_vs_jpeg": mean(vals) if vals else float("nan"),
            }
        )

    write_csv(out_root / "bd_rate_vs_jpeg.csv", bd_rows)

    print(f"[DONE] out_root={out_root}")


if __name__ == "__main__":
    main()

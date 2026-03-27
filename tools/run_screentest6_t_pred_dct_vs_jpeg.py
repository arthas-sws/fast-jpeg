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
    ap = argparse.ArgumentParser("screentest6: JPEG_STD vs T_pred_dct (T line)")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/rd_after_none_fix")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Use the six specified images only.
    names = ["012.png", "028.png", "092.png", "044.png", "060.png", "076.png"]
    images = [dataset / n for n in names]
    for p in images:
        if not p.exists():
            raise RuntimeError(f"Missing image: {p}")

    q_points = list(Q_POINTS_20)
    baseline_tasks = [(img, q) for img in images for q in q_points]
    pred_tasks = [(img, q) for img in images for q in q_points]

    baseline_map: dict[tuple[str, int], dict[str, str]] = {}
    pred_map: dict[tuple[str, int], dict[str, str]] = {}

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

    def run_pred(img: Path, q: int) -> tuple[tuple[str, int], dict[str, str]]:
        run_dir = out_root / "runs" / "T_pred_dct" / "e1.0" / f"q{q:03d}" / img.stem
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
        row = read_or_rerun(metrics, cmd, env, bool(args.force_rerun))
        return (img.name, int(q)), row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_baseline, img, q): (img.name, q) for img, q in baseline_tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            baseline_map[key] = row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_pred, img, q): (img.name, q) for img, q in pred_tasks}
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
            p = pred_map[(img.name, int(q))]
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "method": "T_pred_dct",
                    "bpp": fget(p, "bpp"),
                    "psnr_y": fget(p, "psnr_y"),
                    "psnr_rgb": fget(p, "psnr_rgb"),
                }
            )

    rows.sort(key=lambda r: (r["image"], r["quality"], r["method"]))
    write_csv(out_root / "detail_rows.csv", rows)

    # Summary by method (overall average across all images/Q)
    summary_rows: list[dict] = []
    for m in ("JPEG_STD", "T_pred_dct"):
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

    # Summary by group (dark_images / bright_images / all)
    dark_set = {"012.png", "028.png", "092.png"}
    bright_set = {"044.png", "060.png", "076.png"}
    group_rows: list[dict] = []
    for m in ("JPEG_STD", "T_pred_dct"):
        for grp, name in ((dark_set, "dark_images"), (bright_set, "bright_images")):
            g = [r for r in rows if r["method"] == m and r["image"] in grp]
            group_rows.append(
                {
                    "group": name,
                    "method": m,
                    "n": len(g),
                    "mean_bpp": mean([float(x["bpp"]) for x in g]),
                    "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
                    "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in g]),
                }
            )
        g = [r for r in rows if r["method"] == m]
        group_rows.append(
            {
                "group": "all_images",
                "method": m,
                "n": len(g),
                "mean_bpp": mean([float(x["bpp"]) for x in g]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in g]),
            }
        )
    write_csv(out_root / "summary_group.csv", group_rows)

    # BD-rate vs JPEG per image
    bdr_rows: list[dict] = []
    for img in images:
        pts_j = [(float(r["psnr_y"]), float(r["bpp"])) for r in rows if r["image"] == img.name and r["method"] == "JPEG_STD"]
        pts_p = [(float(r["psnr_y"]), float(r["bpp"])) for r in rows if r["image"] == img.name and r["method"] == "T_pred_dct"]
        bd = bd_rate_psnr(pts_j, pts_p)
        bdr_rows.append(
            {
                "image": img.name,
                "bd_rate_vs_jpeg": bd,
                "bd_rate_vs_jpeg_pct": bd * 100.0 if bd == bd else float("nan"),
            }
        )
    write_csv(out_root / "bd_rate_vs_jpeg.csv", bdr_rows)

    # RD curves per image
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        plt = None

    if plt is not None:
        for img in images:
            pj = sorted(
                [(float(r["bpp"]), float(r["psnr_y"])) for r in rows if r["image"] == img.name and r["method"] == "JPEG_STD"],
                key=lambda x: x[0],
            )
            pp = sorted(
                [(float(r["bpp"]), float(r["psnr_y"])) for r in rows if r["image"] == img.name and r["method"] == "T_pred_dct"],
                key=lambda x: x[0],
            )
            if not pj or not pp:
                continue
            plt.figure(figsize=(5, 4))
            plt.plot([x[0] for x in pj], [x[1] for x in pj], "-o", label="JPEG_STD")
            plt.plot([x[0] for x in pp], [x[1] for x in pp], "-o", label="T_pred_dct")
            plt.xlabel("bpp")
            plt.ylabel("PSNR_Y")
            plt.title(f"RD curve: {img.name}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            out_png = out_root / f"rd_curve_{img.stem}.png"
            plt.tight_layout()
            plt.savefig(out_png, dpi=140)
            plt.close()

        # Group average curves (dark, bright, all)
        def _avg_curve(img_set: set[str]) -> list[tuple[float, float]]:
            pts: list[tuple[float, float]] = []
            for q in q_points:
                grp = [r for r in rows if r["quality"] == q and r["image"] in img_set and r["method"] == "T_pred_dct"]
                if not grp:
                    continue
                pts.append((mean([float(r["bpp"]) for r in grp]), mean([float(r["psnr_y"]) for r in grp])))
            return pts

        def _avg_curve_j(img_set: set[str]) -> list[tuple[float, float]]:
            pts: list[tuple[float, float]] = []
            for q in q_points:
                grp = [r for r in rows if r["quality"] == q and r["image"] in img_set and r["method"] == "JPEG_STD"]
                if not grp:
                    continue
                pts.append((mean([float(r["bpp"]) for r in grp]), mean([float(r["psnr_y"]) for r in grp])))
            return pts

        for grp_set, name in ((dark_set, "dark_images"), (bright_set, "bright_images"), (dark_set | bright_set, "all_images")):
            pj = sorted(_avg_curve_j(grp_set), key=lambda x: x[0])
            pp = sorted(_avg_curve(grp_set), key=lambda x: x[0])
            if not pj or not pp:
                continue
            plt.figure(figsize=(5, 4))
            plt.plot([x[0] for x in pj], [x[1] for x in pj], "-o", label="JPEG_STD")
            plt.plot([x[0] for x in pp], [x[1] for x in pp], "-o", label="T_pred_dct")
            plt.xlabel("bpp")
            plt.ylabel("PSNR_Y")
            plt.title(f"RD curve: {name}")
            plt.legend()
            plt.grid(True, alpha=0.3)
            out_png = out_root / f"rd_curve_{name}.png"
            plt.tight_layout()
            plt.savefig(out_png, dpi=140)
            plt.close()

    print(f"[DONE] out_root={out_root}")


if __name__ == "__main__":
    main()

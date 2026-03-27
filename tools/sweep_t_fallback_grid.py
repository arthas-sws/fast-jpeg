from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


IMAGES = ["012", "028", "092", "044", "060", "076"]
BLACK = {"012.png", "028.png", "092.png"}
WHITE = {"044.png", "060.png", "076.png"}
DEFAULT_QS = [90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]


def parse_qs(s: str) -> list[int]:
    out: list[int] = []
    for x in s.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return sorted(set(out))


def parse_grid(s: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        a, b = item.split(":")
        out.append((float(a), float(b)))
    return out


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def update_status(path: Path, started_at: float, done: int, total: int, note: str) -> None:
    elapsed = max(time.time() - started_at, 1e-9)
    ppm = done / elapsed * 60.0
    rem = max(total - done, 0)
    eta = (rem / ppm) if ppm > 1e-9 else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (
            "{\n"
            f"  \"timestamp\": \"{time.strftime('%Y-%m-%d %H:%M:%S')}\",\n"
            f"  \"done\": {done},\n"
            f"  \"total\": {total},\n"
            f"  \"ppm\": {ppm:.6f},\n"
            f"  \"eta_min\": {('null' if eta is None else f'{eta:.3f}')},\n"
            f"  \"note\": \"{note}\"\n"
            "}\n"
        ),
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser("Sweep T fallback gate params (highQ fast)")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--cache_detail", default="outputs/screentest6_t_fallback/detail_rows.csv")
    ap.add_argument("--out_root", default="outputs/screentest6_t_fallback_grid_highq")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--qualities", default=",".join(str(x) for x in DEFAULT_QS))
    ap.add_argument(
        "--grid",
        default="2:1,2:2,4:1,4:2,6:1,6:2",
        help="Comma list of risk_th:benefit_th pairs, e.g. '2:1,4:2'.",
    )
    ap.add_argument("--risk_feat", default="lt")
    ap.add_argument("--benefit_feat", default="grad")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    qs = parse_qs(str(args.qualities))
    grid = parse_grid(str(args.grid))

    images = [dataset / f"{x}.png" for x in IMAGES]
    for p in images:
        if not p.exists():
            raise RuntimeError(f"missing image: {p}")

    cached_rows = read_csv(Path(args.cache_detail))

    # Build cached JPEG/TDCT mean curves by (group, method, q)
    group_sets = {"black": BLACK, "white": WHITE}
    cache_curve: dict[tuple[str, str, int], tuple[float, float]] = {}
    for gname, gset in group_sets.items():
        for method in ("JPEG_STD", "T_pred_dct"):
            for q in qs:
                grp = [
                    r
                    for r in cached_rows
                    if r.get("image") in gset and r.get("method") == method and int(r.get("quality", "0")) == int(q)
                ]
                if not grp:
                    continue
                mean_psnr = float(np.mean([float(x["psnr_y"]) for x in grp]))
                mean_bpp = float(np.mean([float(x["bpp"]) for x in grp]))
                cache_curve[(gname, method, int(q))] = (mean_psnr, mean_bpp)

    tasks: list[tuple[Path, int, float, float]] = []
    for risk_th, benefit_th in grid:
        for img in images:
            for q in qs:
                tasks.append((img, int(q), float(risk_th), float(benefit_th)))

    total = len(tasks)
    done = 0
    lock = threading.Lock()
    started = time.time()
    status_path = out_root / "status" / "progress.json"
    update_status(status_path, started, 0, total, "start")

    run_rows: list[dict] = []

    def worker(img: Path, q: int, risk_th: float, benefit_th: float) -> dict:
        tag = f"r{risk_th:g}_b{benefit_th:g}".replace(".", "p")
        run_dir = out_root / "runs" / tag / f"q{q:03d}" / img.stem
        metrics_path = run_dir / "pred_dct" / "metrics.csv"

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
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "0"
        env["FASTJPEG_HVN_DC_RISK_GATE"] = "1"
        env["FASTJPEG_HVN_DC_RISK_FEAT"] = str(args.risk_feat)
        env["FASTJPEG_HVN_DC_RISK_THRESH"] = str(float(risk_th))
        env["FASTJPEG_HVN_DC_RISK_BENEFIT"] = str(args.benefit_feat)
        env["FASTJPEG_HVN_DC_RISK_BENEFIT_THRESH"] = str(float(benefit_th))
        env["FASTJPEG_HVN_DC_RISK_FALLBACK"] = "none"

        run_cmd(cmd, env)
        row = read_metrics(metrics_path)
        return {
            "tag": tag,
            "image": img.name,
            "quality": int(q),
            "risk_th": float(risk_th),
            "benefit_th": float(benefit_th),
            "bpp": float(row.get("bpp", "nan")),
            "psnr_y": float(row.get("psnr_y", "nan")),
            "h2n": float(row.get("mode_transition_h_to_none_count", "0") or 0.0),
            "v2n": float(row.get("mode_transition_v_to_none_count", "0") or 0.0),
            "mode_total": float(row.get("mode_transition_total", "0") or 0.0),
            "base_h": float(row.get("base_mode_h_count", "0") or 0.0),
            "base_v": float(row.get("base_mode_v_count", "0") or 0.0),
        }

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(worker, img, q, risk_th, benefit_th): (img.name, q, risk_th, benefit_th) for (img, q, risk_th, benefit_th) in tasks}
        for fut in as_completed(futs):
            run_rows.append(fut.result())
            with lock:
                done += 1
                if done % 5 == 0 or done == total:
                    i, q, rt, bt = futs[fut]
                    update_status(status_path, started, done, total, f"{i} q={q} r={rt} b={bt}")

    write_csv(out_root / "fallback_points.csv", run_rows)

    # Aggregate per config and compute group BD-rates.
    summary_rows: list[dict] = []
    tags = sorted(set(r["tag"] for r in run_rows))
    for tag in tags:
        rtag = [r for r in run_rows if r["tag"] == tag]
        risk_th = float(rtag[0]["risk_th"])
        benefit_th = float(rtag[0]["benefit_th"])

        for gname, gset in group_sets.items():
            rg = [r for r in rtag if r["image"] in gset]

            fb_blocks = float(sum(r["h2n"] + r["v2n"] for r in rg))
            total_blocks = float(sum(r["mode_total"] for r in rg))
            base_hv = float(sum(r["base_h"] + r["base_v"] for r in rg))

            fb_ratio_all = float(fb_blocks / total_blocks) if total_blocks > 0 else float("nan")
            fb_ratio_hv = float(fb_blocks / base_hv) if base_hv > 0 else float("nan")

            curve_fb = []
            curve_j = []
            curve_t = []
            for q in qs:
                qgrp = [x for x in rg if int(x["quality"]) == int(q)]
                if not qgrp:
                    continue
                ps = float(np.mean([float(x["psnr_y"]) for x in qgrp]))
                bp = float(np.mean([float(x["bpp"]) for x in qgrp]))
                curve_fb.append((ps, bp))

                if (gname, "JPEG_STD", int(q)) in cache_curve:
                    curve_j.append(cache_curve[(gname, "JPEG_STD", int(q))])
                if (gname, "T_pred_dct", int(q)) in cache_curve:
                    curve_t.append(cache_curve[(gname, "T_pred_dct", int(q))])

            bd_vs_j = bd_rate_psnr(curve_j, curve_fb)
            bd_vs_t = bd_rate_psnr(curve_t, curve_fb)

            summary_rows.append(
                {
                    "tag": tag,
                    "risk_th": risk_th,
                    "benefit_th": benefit_th,
                    "group": gname,
                    "n_points": len(rg),
                    "fallback_blocks": fb_blocks,
                    "fallback_ratio_all_blocks": fb_ratio_all,
                    "fallback_ratio_among_base_hv": fb_ratio_hv,
                    "bd_rate_vs_jpeg_pct": bd_vs_j * 100.0 if bd_vs_j == bd_vs_j else float("nan"),
                    "bd_rate_vs_tdct_pct": bd_vs_t * 100.0 if bd_vs_t == bd_vs_t else float("nan"),
                }
            )

    write_csv(out_root / "grid_summary_by_group.csv", summary_rows)

    # Quick ranking: prioritize higher white fallback ratio with non-worse white BD vs TDCT.
    white = [r for r in summary_rows if r["group"] == "white"]
    white.sort(
        key=lambda x: (
            0 if float(x["bd_rate_vs_tdct_pct"]) <= 0.0 else 1,
            float(x["bd_rate_vs_tdct_pct"]),
            -float(x["fallback_ratio_among_base_hv"]),
        )
    )
    write_csv(out_root / "grid_white_ranked.csv", white)

    update_status(status_path, started, total, total, "completed")
    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] points={len(run_rows)}")
    print(f"[DONE] configs={len(tags)}")


if __name__ == "__main__":
    main()

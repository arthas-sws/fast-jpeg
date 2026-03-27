from __future__ import annotations

import csv
import math
import os
import subprocess
from pathlib import Path

import numpy as np


py = "d:/jpeg/fast-jpeg/.venv/Scripts/python.exe"
img = "test-img/screen.jpg"
out_root = Path("outputs/screen_hv_order_single")
out_root.mkdir(parents=True, exist_ok=True)

qualities = [30, 50, 70, 85, 90, 91, 95, 98, 100]

methods = [
    (
        "jpeg",
        {
            "args": ["--predict_mode", "off"],
            "env": {},
        },
    ),
    (
        "full_dct",
        {
            "args": [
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
            ],
            "env": {"FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "1"},
        },
    ),
    (
        "axis_mixed",
        {
            "args": [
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
                "1",
            ],
            "env": {
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "0",
                "FASTJPEG_HVN_AXIS_MIXED_SWAP": "0",
            },
        },
    ),
    (
        "axis_mixed_swapped",
        {
            "args": [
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
                "1",
            ],
            "env": {
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "0",
                "FASTJPEG_HVN_AXIS_MIXED_SWAP": "1",
            },
        },
    ),
    (
        "full_adapt_txxt",
        {
            "args": [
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
            ],
            "env": {
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "0",
                "FASTJPEG_HVN_FULL2D_ORDER": "txxt",
            },
        },
    ),
    (
        "full_adapt_hvsplit",
        {
            "args": [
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
            ],
            "env": {
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "0",
                "FASTJPEG_HVN_FULL2D_ORDER": "hv_split",
            },
        },
    ),
    (
        "full_adapt_hvsplit_rev",
        {
            "args": [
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
            ],
            "env": {
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "0",
                "FASTJPEG_HVN_FULL2D_ORDER": "hv_split_rev",
            },
        },
    ),
]

rows: list[dict] = []
for q in qualities:
    for name, cfg in methods:
        run_dir = out_root / name / f"q{q:03d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            py,
            "bench_run_single.py",
            "--image",
            img,
            "--runs_dir",
            str(run_dir),
            "--quality",
            str(q),
            "--save_first_n",
            "0",
            *cfg["args"],
        ]
        env = os.environ.copy()
        env.update(cfg["env"])
        subprocess.run(cmd, check=True, env=env)
        metrics_path = (run_dir / "baseline_dct" / "metrics.csv") if name == "jpeg" else (run_dir / "pred_dct" / "metrics.csv")
        with metrics_path.open("r", encoding="utf-8", newline="") as f:
            m = next(csv.DictReader(f))
        rows.append({"method": name, "quality": q, "bpp": float(m["bpp"]), "psnr_y": float(m["psnr_y"])})

with (out_root / "detail.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "quality", "bpp", "psnr_y"])
    w.writeheader()
    w.writerows(rows)

by_method: dict[str, list[tuple[float, float]]] = {}
for r in rows:
    by_method.setdefault(str(r["method"]), []).append((float(r["bpp"]), float(r["psnr_y"])))

base = sorted(by_method["jpeg"], key=lambda x: x[1])


def bdrate(anchor: list[tuple[float, float]], test: list[tuple[float, float]]) -> float:
    a = sorted(anchor, key=lambda x: x[1])
    b = sorted(test, key=lambda x: x[1])
    ya = np.array([p for _, p in a], dtype=float)
    xa = np.log(np.array([max(v, 1e-12) for v, _ in a], dtype=float))
    yb = np.array([p for _, p in b], dtype=float)
    xb = np.log(np.array([max(v, 1e-12) for v, _ in b], dtype=float))
    y0 = max(float(np.min(ya)), float(np.min(yb)))
    y1 = min(float(np.max(ya)), float(np.max(yb)))
    if not (y1 > y0):
        return math.nan
    ys = np.linspace(y0, y1, 200)
    xa_i = np.interp(ys, ya, xa)
    xb_i = np.interp(ys, yb, xb)
    return float(np.mean(np.exp(xb_i - xa_i) - 1.0) * 100.0)

jpeg_by_q = {int(r["quality"]): (float(r["bpp"]), float(r["psnr_y"])) for r in rows if r["method"] == "jpeg"}
summary: list[dict] = []
for m in sorted(by_method.keys()):
    dbpp_vals = []
    dpy_vals = []
    for q in qualities:
        cur = next(x for x in rows if x["method"] == m and int(x["quality"]) == q)
        jb, jp = jpeg_by_q[q]
        dbpp_vals.append(float(cur["bpp"]) - jb)
        dpy_vals.append(float(cur["psnr_y"]) - jp)
    summary.append(
        {
            "method": m,
            "mean_dBPP_vs_jpeg": float(np.mean(dbpp_vals)),
            "mean_dPSNRY_vs_jpeg": float(np.mean(dpy_vals)),
            "bd_rate_vs_jpeg_percent": 0.0 if m == "jpeg" else bdrate(base, by_method[m]),
        }
    )

with (out_root / "summary.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "method",
            "mean_dBPP_vs_jpeg",
            "mean_dPSNRY_vs_jpeg",
            "bd_rate_vs_jpeg_percent",
        ],
    )
    w.writeheader()
    w.writerows(summary)

print("DONE")
for s in summary:
    print(
        f"{s['method']}, dBPP={s['mean_dBPP_vs_jpeg']:.6f}, "
        f"dPSNRY={s['mean_dPSNRY_vs_jpeg']:.6f}, "
        f"BDrate={s['bd_rate_vs_jpeg_percent']:.4f}%"
    )
print((out_root / "summary.csv").as_posix())

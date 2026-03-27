from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

import numpy as np


Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
IMAGE_IDS = ["012", "028", "092", "044", "060", "076"]
BLACK = {"012.png", "028.png", "092.png"}
WHITE = {"044.png", "060.png", "076.png"}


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


def load_cache_rows(cache_detail: Path) -> list[dict[str, str]]:
    with cache_detail.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser("Compare T with migrated S-style fallback on Q20 x 6 images")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/screentest6_t_sfallback_q20")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cache_detail", default="outputs/screentest6_t_fallback/detail_rows.csv")
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    images = [dataset / f"{x}.png" for x in IMAGE_IDS]
    for p in images:
        if not p.exists():
            raise RuntimeError(f"missing image: {p}")

    cache_rows = load_cache_rows(Path(args.cache_detail))

    baseline_map: dict[tuple[str, int], dict[str, str]] = {}
    tdct_map: dict[tuple[str, int], dict[str, str]] = {}
    for r in cache_rows:
        img = str(r.get("image", "")).strip()
        q = int(r.get("quality", "0"))
        method = str(r.get("method", "")).strip()
        if method == "JPEG_STD":
            baseline_map[(img, q)] = r
        elif method == "T_pred_dct":
            tdct_map[(img, q)] = r

    need_keys = {(f"{x}.png", q) for x in IMAGE_IDS for q in Q_POINTS_20}
    if not need_keys.issubset(set(baseline_map.keys())):
        raise RuntimeError("cache_detail does not contain complete JPEG_STD points for 6xQ20")
    if not need_keys.issubset(set(tdct_map.keys())):
        raise RuntimeError("cache_detail does not contain complete T_pred_dct points for 6xQ20")

    methods = [
        {
            "name": "T_no_fallback",
            "bright_proxy_fallback": "0",
            "bright_proxy_fallback_mode": "none",
        },
        {
            "name": "T_sfallback_3mode_dct",
            "bright_proxy_fallback": "1",
            "bright_proxy_fallback_mode": "none",
        },
        {
            "name": "T_sfallback_4mode_dc",
            "bright_proxy_fallback": "1",
            "bright_proxy_fallback_mode": "dc",
        },
    ]

    tasks = [(img, q, m) for img in images for q in Q_POINTS_20 for m in methods]
    method_map: dict[tuple[str, int, str], dict[str, str]] = {}

    def run_method(img: Path, q: int, m: dict[str, str]) -> tuple[tuple[str, int, str], dict[str, str]]:
        run_dir = out_root / "runs" / m["name"] / f"q{q:03d}" / img.stem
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
        env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "0"
        env["FASTJPEG_BRIGHT_PROXY_FALLBACK"] = str(m["bright_proxy_fallback"])
        env["FASTJPEG_BRIGHT_PROXY_FALLBACK_MODE"] = str(m["bright_proxy_fallback_mode"])
        env["FASTJPEG_BRIGHT_PROXY_FLAT_ONLY"] = "0"
        env["FASTJPEG_BRIGHT_PROXY_REF_SELECT"] = "0"
        env["FASTJPEG_BRIGHT_A1_DC"] = "0"
        env["FASTJPEG_BRIGHT_HIGH"] = "192"

        if bool(args.force_rerun) or not metrics.exists():
            run_cmd(cmd, env)
        row = read_metrics(metrics)
        return (img.name, int(q), m["name"]), row

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = {ex.submit(run_method, img, q, m): (img.name, q, m["name"]) for img, q, m in tasks}
        for fut in as_completed(futs):
            key, row = fut.result()
            method_map[key] = row

    rows: list[dict] = []

    for img in images:
        for q in Q_POINTS_20:
            b = baseline_map[(img.name, int(q))]
            t = tdct_map[(img.name, int(q))]
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "method": "JPEG_STD",
                    "bpp": fget(b, "bpp", float("nan")),
                    "psnr_y": fget(b, "psnr_y", float("nan")),
                    "dBPP_vs_J": 0.0,
                    "dPSNR_Y_vs_J": 0.0,
                    "dBPP_vs_TDCT": - (fget(t, "bpp", float("nan")) - fget(b, "bpp", float("nan"))),
                    "dPSNR_Y_vs_TDCT": - (fget(t, "psnr_y", float("nan")) - fget(b, "psnr_y", float("nan"))),
                    "fallback_blocks": 0.0,
                    "fallback_ratio_among_base_hv": 0.0,
                }
            )
            rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "method": "T_pred_dct",
                    "bpp": fget(t, "bpp", float("nan")),
                    "psnr_y": fget(t, "psnr_y", float("nan")),
                    "dBPP_vs_J": fget(t, "bpp", float("nan")) - fget(b, "bpp", float("nan")),
                    "dPSNR_Y_vs_J": fget(t, "psnr_y", float("nan")) - fget(b, "psnr_y", float("nan")),
                    "dBPP_vs_TDCT": 0.0,
                    "dPSNR_Y_vs_TDCT": 0.0,
                    "fallback_blocks": 0.0,
                    "fallback_ratio_among_base_hv": 0.0,
                }
            )

    for img in images:
        for q in Q_POINTS_20:
            b = baseline_map[(img.name, int(q))]
            t = tdct_map[(img.name, int(q))]
            for m in methods:
                row = method_map[(img.name, int(q), m["name"])]
                h2n = fget(row, "mode_transition_h_to_none_count", 0.0)
                v2n = fget(row, "mode_transition_v_to_none_count", 0.0)
                h2d = fget(row, "mode_transition_h_to_dc_count", 0.0)
                v2d = fget(row, "mode_transition_v_to_dc_count", 0.0)
                fb = float(h2n + v2n + h2d + v2d)
                bhv = float(fget(row, "base_mode_h_count", 0.0) + fget(row, "base_mode_v_count", 0.0))
                fb_ratio_hv = float(fb / bhv) if bhv > 0 else 0.0

                rows.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "method": m["name"],
                        "bpp": fget(row, "bpp", float("nan")),
                        "psnr_y": fget(row, "psnr_y", float("nan")),
                        "dBPP_vs_J": fget(row, "bpp", float("nan")) - fget(b, "bpp", float("nan")),
                        "dPSNR_Y_vs_J": fget(row, "psnr_y", float("nan")) - fget(b, "psnr_y", float("nan")),
                        "dBPP_vs_TDCT": fget(row, "bpp", float("nan")) - fget(t, "bpp", float("nan")),
                        "dPSNR_Y_vs_TDCT": fget(row, "psnr_y", float("nan")) - fget(t, "psnr_y", float("nan")),
                        "fallback_blocks": fb,
                        "fallback_ratio_among_base_hv": fb_ratio_hv,
                    }
                )

    rows.sort(key=lambda r: (str(r["method"]), int(r["quality"]), str(r["image"])))
    write_csv(out_root / "detail_rows.csv", rows)

    summary_rows: list[dict] = []
    groups = {
        "all": set([f"{x}.png" for x in IMAGE_IDS]),
        "black": BLACK,
        "white": WHITE,
    }

    method_names = ["JPEG_STD", "T_pred_dct"] + [m["name"] for m in methods]
    for gname, gset in groups.items():
        for q_min, q_name in [(10, "allQ"), (90, "highQ")]:
            for m_name in method_names:
                g = [
                    r
                    for r in rows
                    if r["method"] == m_name and r["image"] in gset and int(r["quality"]) >= q_min
                ]
                summary_rows.append(
                    {
                        "group": gname,
                        "quality_slice": q_name,
                        "method": m_name,
                        "n": len(g),
                        "mean_bpp": mean([float(x["bpp"]) for x in g]),
                        "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
                        "mean_dBPP_vs_TDCT": mean([float(x["dBPP_vs_TDCT"]) for x in g]),
                        "mean_dPSNR_vs_TDCT": mean([float(x["dPSNR_Y_vs_TDCT"]) for x in g]),
                        "mean_fallback_blocks": mean([float(x["fallback_blocks"]) for x in g]),
                        "mean_fallback_ratio_among_base_hv": mean([float(x["fallback_ratio_among_base_hv"]) for x in g]),
                    }
                )
    write_csv(out_root / "summary_group_allq_highq.csv", summary_rows)

    # BD-rate by group/slice vs JPEG and vs TDCT.
    bdr_rows: list[dict] = []
    for gname, gset in groups.items():
        for q_min, q_name in [(10, "allQ"), (90, "highQ")]:
            curve_by_method: dict[str, list[tuple[float, float]]] = {}
            for m_name in method_names:
                pts = []
                for q in [x for x in Q_POINTS_20 if x >= q_min]:
                    g = [
                        r
                        for r in rows
                        if r["method"] == m_name and r["image"] in gset and int(r["quality"]) == int(q)
                    ]
                    if not g:
                        continue
                    pts.append((mean([float(x["psnr_y"]) for x in g]), mean([float(x["bpp"]) for x in g])))
                curve_by_method[m_name] = sorted(pts, key=lambda x: x[0])

            ref_j = curve_by_method["JPEG_STD"]
            ref_t = curve_by_method["T_pred_dct"]
            for m_name in [m["name"] for m in methods]:
                bd_vs_j = bd_rate_psnr(ref_j, curve_by_method[m_name])
                bd_vs_t = bd_rate_psnr(ref_t, curve_by_method[m_name])
                bdr_rows.append(
                    {
                        "group": gname,
                        "quality_slice": q_name,
                        "method": m_name,
                        "bd_rate_vs_jpeg_pct": bd_vs_j * 100.0 if bd_vs_j == bd_vs_j else float("nan"),
                        "bd_rate_vs_tdct_pct": bd_vs_t * 100.0 if bd_vs_t == bd_vs_t else float("nan"),
                    }
                )
    write_csv(out_root / "bd_rate_group_allq_highq.csv", bdr_rows)

    print(f"[DONE] out_root={out_root}")
    print(f"[DONE] detail_rows={len(rows)}")


if __name__ == "__main__":
    main()

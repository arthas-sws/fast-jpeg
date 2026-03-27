from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def update_status(path: Path, stage: str, done: int, total: int, started_at: float, note: str = "") -> None:
    elapsed_sec = max(0.0, time.time() - started_at)
    ppm = (done / elapsed_sec * 60.0) if elapsed_sec > 0 else 0.0
    remaining = max(0, total - done)
    eta_min = (remaining / ppm) if ppm > 0 else None
    write_json(
        path,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "done": done,
            "total": total,
            "elapsed_sec": elapsed_sec,
            "points_per_min": ppm,
            "eta_min": eta_min,
            "note": note,
        },
    )


def topn_rows(rows: list[dict], key: str, n: int, reverse: bool) -> list[dict]:
    return sorted(rows, key=lambda x: float(x[key]), reverse=reverse)[:n]


def main() -> None:
    ap = argparse.ArgumentParser("Run T threshold sweep on one image with 20 Q points.")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--image", default="test-img/screen.jpg")
    ap.add_argument("--out_root", default="outputs/t_screen_qgrid")
    ap.add_argument("--energy_start", type=float, default=1.0)
    ap.add_argument("--energy_step", type=float, default=0.1)
    ap.add_argument("--num_thresholds", type=int, default=15)
    ap.add_argument(
        "--qualities",
        default=",".join(str(x) for x in Q_POINTS_20),
        help="Comma-separated quality list. Default is 20 points.",
    )
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    image_path = Path(args.image)
    if not image_path.exists():
        raise RuntimeError(f"Image not found: {image_path}")

    out_root = Path(args.out_root)
    runs_root = out_root / "runs"
    status_path = out_root / "status" / "progress.json"
    rows_csv = out_root / "rows_all.csv"
    summary_csv = out_root / "summary_by_threshold.csv"
    top5_dpp_csv = out_root / "top5_mean_dBPP_least_reduction.csv"
    top5_psnr_csv = out_root / "top5_mean_dPSNRY_most_gain.csv"

    qualities = [int(x.strip()) for x in str(args.qualities).split(",") if x.strip()]
    energies = [round(args.energy_start + i * args.energy_step, 1) for i in range(args.num_thresholds)]
    total = len(qualities) * (1 + len(energies))
    done = 0
    started_at = time.time()
    update_status(status_path, "running", done, total, started_at, "start")

    rows: list[dict] = []

    try:
        for q in qualities:
            ref_dir = runs_root / "jpeg_std" / f"q{q:03d}" / image_path.stem
            ref_metrics = ref_dir / "baseline_dct" / "metrics.csv"
            if args.force_rerun or not ref_metrics.exists():
                cmd = [
                    py,
                    "bench_run_single.py",
                    "--image",
                    str(image_path),
                    "--runs_dir",
                    str(ref_dir),
                    "--quality",
                    str(q),
                    "--save_first_n",
                    "0",
                    "--predict_mode",
                    "off",
                ]
                run_cmd(cmd)
            done += 1
            update_status(status_path, "running", done, total, started_at, f"jpeg q={q}")

            j = read_metrics(ref_metrics)
            jbpp = float(j["bpp"])
            jy = float(j["psnr_y"])
            jrgb = float(j["psnr_rgb"])

            for e in energies:
                run_dir = runs_root / f"t_e{e:.1f}" / f"q{q:03d}" / image_path.stem
                t_metrics = run_dir / "pred_dct" / "metrics.csv"
                if args.force_rerun or not t_metrics.exists():
                    cmd = [
                        py,
                        "bench_run_single.py",
                        "--image",
                        str(image_path),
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
                        str(e),
                        "--hvn_sobel_ratio_th",
                        "1.58",
                        "--hvn_sobel_margin_th",
                        "0.14",
                        "--hvn_cov_eps",
                        "0.001",
                    ]
                    run_cmd(cmd)

                m = read_metrics(t_metrics)
                h = float(m.get("mode_h_count") or m.get("final_mode_h_count") or 0.0)
                v = float(m.get("mode_v_count") or m.get("final_mode_v_count") or 0.0)
                n = float(m.get("mode_none_count") or m.get("final_mode_none_count") or 0.0)
                tot = max(h + v + n, 1.0)

                rows.append(
                    {
                        "image": image_path.name,
                        "quality": q,
                        "sobel_energy_min": e,
                        "bpp": float(m["bpp"]),
                        "psnr_y": float(m["psnr_y"]),
                        "psnr_rgb": float(m["psnr_rgb"]),
                        "dBPP_vs_J": float(m["bpp"]) - jbpp,
                        "dPSNR_Y_vs_J": float(m["psnr_y"]) - jy,
                        "dPSNR_RGB_vs_J": float(m["psnr_rgb"]) - jrgb,
                        "final_mode_mismatch_rate": float(m.get("final_mode_mismatch_rate") or 0.0),
                        "mode_h_count": h,
                        "mode_v_count": v,
                        "mode_none_count": n,
                        "decision_ratio": (h + v) / tot,
                    }
                )
                done += 1
                update_status(status_path, "running", done, total, started_at, f"T q={q} e={e:.1f}")
    except Exception as exc:
        update_status(status_path, "failed", done, total, started_at, f"{type(exc).__name__}: {exc}")
        raise

    rows_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with rows_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    by_e: dict[float, dict[str, float]] = {}
    cnt: dict[float, int] = {}
    for r in rows:
        e = float(r["sobel_energy_min"])
        cnt[e] = cnt.get(e, 0) + 1
        a = by_e.setdefault(
            e,
            {
                "mean_dBPP_vs_J": 0.0,
                "mean_dPSNR_Y_vs_J": 0.0,
                "mean_dPSNR_RGB_vs_J": 0.0,
                "mean_decision_ratio": 0.0,
                "max_mismatch": 0.0,
            },
        )
        a["mean_dBPP_vs_J"] += float(r["dBPP_vs_J"])
        a["mean_dPSNR_Y_vs_J"] += float(r["dPSNR_Y_vs_J"])
        a["mean_dPSNR_RGB_vs_J"] += float(r["dPSNR_RGB_vs_J"])
        a["mean_decision_ratio"] += float(r["decision_ratio"])
        a["max_mismatch"] = max(a["max_mismatch"], float(r["final_mode_mismatch_rate"]))

    summary_rows: list[dict] = []
    for e in sorted(by_e.keys()):
        n = float(cnt[e])
        a = by_e[e]
        summary_rows.append(
            {
                "sobel_energy_min": e,
                "samples": int(n),
                "mean_dBPP_vs_J": a["mean_dBPP_vs_J"] / n,
                "mean_dPSNR_Y_vs_J": a["mean_dPSNR_Y_vs_J"] / n,
                "mean_dPSNR_RGB_vs_J": a["mean_dPSNR_RGB_vs_J"] / n,
                "mean_decision_ratio": a["mean_decision_ratio"] / n,
                "max_mismatch": a["max_mismatch"],
            }
        )

    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # As requested: choose 5 thresholds with least average dBPP reduction (closest to zero / largest dBPP delta).
    top5_dpp = topn_rows(summary_rows, "mean_dBPP_vs_J", 5, reverse=True)
    with top5_dpp_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(top5_dpp[0].keys()))
        w.writeheader()
        w.writerows(top5_dpp)

    # As requested: choose 5 thresholds with maximum average PSNR-Y increase vs JPEG.
    top5_psnr = topn_rows(summary_rows, "mean_dPSNR_Y_vs_J", 5, reverse=True)
    with top5_psnr_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(top5_psnr[0].keys()))
        w.writeheader()
        w.writerows(top5_psnr)

    write_json(
        out_root / "selected_top5.json",
        {
            "top5_mean_dBPP_least_reduction": [r["sobel_energy_min"] for r in top5_dpp],
            "top5_mean_dPSNRY_most_gain": [r["sobel_energy_min"] for r in top5_psnr],
        },
    )

    update_status(status_path, "done", total, total, started_at, "all done")
    print("done")
    print("rows:", rows_csv)
    print("summary:", summary_csv)
    print("top5 dBPP least reduction:", top5_dpp_csv)
    print("top5 dPSNR-Y most gain:", top5_psnr_csv)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
DEFAULT_THRESHOLDS = [1.2, 1.6, 2.4]


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        row = next(reader, None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def load_or_rerun_metrics(path: Path, cmd: list[str], force_rerun: bool) -> dict[str, str]:
    # Robust against interrupted previous runs leaving an empty metrics.csv.
    if force_rerun or not path.exists():
        run_cmd(cmd)
    try:
        return read_metrics(path)
    except Exception:
        run_cmd(cmd)
        return read_metrics(path)


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def update_status(path: Path, stage: str, done_all: int, total_all: int, done_pred: int, total_pred: int, started_at: float, note: str = "") -> None:
    elapsed_sec = max(0.0, time.time() - started_at)
    ppm_all = (done_all / elapsed_sec * 60.0) if elapsed_sec > 0 else 0.0
    ppm_pred = (done_pred / elapsed_sec * 60.0) if elapsed_sec > 0 else 0.0
    rem_all = max(0, total_all - done_all)
    rem_pred = max(0, total_pred - done_pred)
    eta_all = (rem_all / ppm_all) if ppm_all > 0 else None
    eta_pred = (rem_pred / ppm_pred) if ppm_pred > 0 else None
    write_json(
        path,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "done_all": done_all,
            "total_all": total_all,
            "done_pred": done_pred,
            "total_pred": total_pred,
            "elapsed_sec": elapsed_sec,
            "points_per_min_all": ppm_all,
            "points_per_min_pred": ppm_pred,
            "eta_min_all": eta_all,
            "eta_min_pred": eta_pred,
            "note": note,
        },
    )


def parse_floats_csv(text: str) -> list[float]:
    out: list[float] = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def parse_ints_csv(text: str) -> list[int]:
    out: list[int] = []
    for x in text.split(","):
        x = x.strip()
        if not x:
            continue
        out.append(int(x))
    return out


def main() -> None:
    ap = argparse.ArgumentParser("Run screentest 16 images at 3 thresholds x 20 qualities.")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/t_screentest_3thr_20q")
    ap.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS))
    ap.add_argument("--qualities", default=",".join(str(x) for x in Q_POINTS_20))
    ap.add_argument("--max_images", type=int, default=0, help="0 means use all images")
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    data_root = Path(args.dataset)
    if not data_root.exists():
        raise RuntimeError(f"Dataset not found: {data_root}")

    images = sorted(
        [p for p in data_root.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}]
    )
    if args.max_images > 0:
        images = images[: args.max_images]
    if not images:
        raise RuntimeError(f"No images found under {data_root}")

    thresholds = parse_floats_csv(args.thresholds)
    qualities = parse_ints_csv(args.qualities)

    out_root = Path(args.out_root)
    runs_root = out_root / "runs"
    status_path = out_root / "status" / "progress.json"
    rows_csv = out_root / "rows_all.csv"
    summary_thr_csv = out_root / "summary_by_threshold.csv"
    summary_q_csv = out_root / "summary_by_quality_threshold.csv"

    total_pred = len(images) * len(qualities) * len(thresholds)
    total_all = len(images) * len(qualities) * (1 + len(thresholds))
    done_pred = 0
    done_all = 0
    started_at = time.time()
    update_status(status_path, "running", done_all, total_all, done_pred, total_pred, started_at, "start")

    rows: list[dict] = []

    try:
        for img in images:
            for q in qualities:
                ref_dir = runs_root / "jpeg_std" / f"q{q:03d}" / img.stem
                ref_metrics = ref_dir / "baseline_dct" / "metrics.csv"
                ref_cmd = [
                    py,
                    "bench_run_single.py",
                    "--image",
                    str(img),
                    "--runs_dir",
                    str(ref_dir),
                    "--quality",
                    str(q),
                    "--save_first_n",
                    "0",
                    "--predict_mode",
                    "off",
                ]
                done_all += 1
                update_status(status_path, "running", done_all, total_all, done_pred, total_pred, started_at, f"jpeg {img.name} q={q}")

                j = load_or_rerun_metrics(ref_metrics, ref_cmd, args.force_rerun)
                jbpp = float(j["bpp"])
                jy = float(j["psnr_y"])
                jrgb = float(j["psnr_rgb"])

                for e in thresholds:
                    run_dir = runs_root / f"t_e{e:.1f}" / f"q{q:03d}" / img.stem
                    t_metrics = run_dir / "pred_dct" / "metrics.csv"
                    t_cmd = [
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
                        str(e),
                        "--hvn_sobel_ratio_th",
                        "1.58",
                        "--hvn_sobel_margin_th",
                        "0.14",
                        "--hvn_cov_eps",
                        "0.001",
                    ]

                    m = load_or_rerun_metrics(t_metrics, t_cmd, args.force_rerun)
                    h = float(m.get("mode_h_count") or m.get("final_mode_h_count") or 0.0)
                    v = float(m.get("mode_v_count") or m.get("final_mode_v_count") or 0.0)
                    n = float(m.get("mode_none_count") or m.get("final_mode_none_count") or 0.0)
                    tot = max(h + v + n, 1.0)

                    rows.append(
                        {
                            "image": img.name,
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

                    done_all += 1
                    done_pred += 1
                    update_status(
                        status_path,
                        "running",
                        done_all,
                        total_all,
                        done_pred,
                        total_pred,
                        started_at,
                        f"T {img.name} q={q} e={e:.1f}",
                    )

    except Exception as exc:
        update_status(
            status_path,
            "failed",
            done_all,
            total_all,
            done_pred,
            total_pred,
            started_at,
            f"{type(exc).__name__}: {exc}",
        )
        raise

    rows_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with rows_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # summary by threshold
    by_thr: dict[float, dict[str, float]] = {}
    cnt_thr: dict[float, int] = {}
    for r in rows:
        e = float(r["sobel_energy_min"])
        cnt_thr[e] = cnt_thr.get(e, 0) + 1
        a = by_thr.setdefault(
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

    summary_thr_rows: list[dict] = []
    for e in sorted(by_thr.keys()):
        n = float(cnt_thr[e])
        a = by_thr[e]
        summary_thr_rows.append(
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

    with summary_thr_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_thr_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_thr_rows)

    # summary by quality x threshold
    by_qe: dict[tuple[int, float], dict[str, float]] = {}
    cnt_qe: dict[tuple[int, float], int] = {}
    for r in rows:
        key = (int(r["quality"]), float(r["sobel_energy_min"]))
        cnt_qe[key] = cnt_qe.get(key, 0) + 1
        a = by_qe.setdefault(
            key,
            {
                "mean_dBPP_vs_J": 0.0,
                "mean_dPSNR_Y_vs_J": 0.0,
                "mean_decision_ratio": 0.0,
            },
        )
        a["mean_dBPP_vs_J"] += float(r["dBPP_vs_J"])
        a["mean_dPSNR_Y_vs_J"] += float(r["dPSNR_Y_vs_J"])
        a["mean_decision_ratio"] += float(r["decision_ratio"])

    summary_q_rows: list[dict] = []
    for (q, e), a in sorted(by_qe.items(), key=lambda x: (x[0][0], x[0][1])):
        n = float(cnt_qe[(q, e)])
        summary_q_rows.append(
            {
                "quality": q,
                "sobel_energy_min": e,
                "samples": int(n),
                "mean_dBPP_vs_J": a["mean_dBPP_vs_J"] / n,
                "mean_dPSNR_Y_vs_J": a["mean_dPSNR_Y_vs_J"] / n,
                "mean_decision_ratio": a["mean_decision_ratio"] / n,
            }
        )

    with summary_q_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_q_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_q_rows)

    update_status(status_path, "done", total_all, total_all, total_pred, total_pred, started_at, "all done")
    print("done")
    print("rows:", rows_csv)
    print("summary threshold:", summary_thr_csv)
    print("summary quality-threshold:", summary_q_csv)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
DEFAULT_IMAGES = ["001.png", "002.png", "012.png"]


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def ensure_metrics(path: Path, cmd: list[str], force_rerun: bool) -> dict[str, str]:
    if force_rerun or not path.exists():
        run_cmd(cmd)
    try:
        return read_metrics(path)
    except Exception:
        run_cmd(cmd)
        return read_metrics(path)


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


def mean(xs: list[float]) -> float:
    return float(sum(xs) / max(len(xs), 1))


def parse_ints_csv(text: str) -> list[int]:
    out: list[int] = []
    for x in text.split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    return out


def parse_images_csv(text: str) -> list[str]:
    out: list[str] = []
    for x in text.split(","):
        x = x.strip()
        if x:
            out.append(x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser("Run 3-image x 20Q x axis_mixed(0/1) compare at fixed sobel_energy_min=1.0 with parallel workers")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--images", default=",".join(DEFAULT_IMAGES), help="Comma-separated image filenames under dataset")
    ap.add_argument("--qualities", default=",".join(str(x) for x in Q_POINTS_20))
    ap.add_argument("--sobel_energy_min", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out_root", default="outputs/t_3img_q20_e1_axis_compare")
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    data_root = Path(args.dataset)
    if not data_root.exists():
        raise RuntimeError(f"Dataset not found: {data_root}")

    image_names = parse_images_csv(args.images)
    images: list[Path] = []
    for name in image_names:
        p = data_root / name
        if not p.exists():
            raise RuntimeError(f"Image not found: {p}")
        images.append(p)

    qualities = parse_ints_csv(args.qualities)
    out_root = Path(args.out_root)
    runs_root = out_root / "runs"
    status_path = out_root / "status" / "progress.json"

    baseline_tasks: list[tuple[Path, int]] = [(img, q) for img in images for q in qualities]
    pred_tasks: list[tuple[Path, int, int]] = [(img, q, axis) for img in images for q in qualities for axis in (0, 1)]

    total = len(baseline_tasks) + len(pred_tasks)
    done = 0
    started = time.time()

    def write_status(stage: str, note: str) -> None:
        elapsed = max(time.time() - started, 1e-9)
        ppm = done / elapsed * 60.0
        rem = max(total - done, 0)
        eta = rem / ppm if ppm > 1e-9 else None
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
                    "note": note,
                    "jobs": int(args.jobs),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def run_baseline(task: tuple[Path, int]) -> tuple[str, int, dict[str, str]]:
        img, q = task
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
        metrics = ensure_metrics(ref_metrics, ref_cmd, args.force_rerun)
        return (img.name, int(q), metrics)

    def run_pred(task: tuple[Path, int, int]) -> tuple[str, int, int]:
        img, q, axis = task
        run_dir = runs_root / f"axis{axis}" / f"q{q:03d}" / img.stem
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
            str(float(args.sobel_energy_min)),
            "--hvn_sobel_ratio_th",
            "1.58",
            "--hvn_sobel_margin_th",
            "0.14",
            "--hvn_cov_eps",
            "0.001",
            "--hvn_axis_mixed",
            str(axis),
        ]
        ensure_metrics(t_metrics, t_cmd, args.force_rerun)
        return (img.name, int(q), int(axis))

    write_status("running", "start-baseline")

    refs: dict[tuple[str, int], dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = [ex.submit(run_baseline, t) for t in baseline_tasks]
        for fut in as_completed(futs):
            img_name, q, metrics = fut.result()
            refs[(img_name, q)] = metrics
            done += 1
            if done % 3 == 0 or done == total:
                write_status("running", f"baseline {img_name} q={q}")

    write_status("running", "start-pred")

    with ThreadPoolExecutor(max_workers=max(1, int(args.jobs))) as ex:
        futs = [ex.submit(run_pred, t) for t in pred_tasks]
        for fut in as_completed(futs):
            img_name, q, axis = fut.result()
            done += 1
            if done % 3 == 0 or done == total:
                write_status("running", f"pred axis={axis} {img_name} q={q}")

    rows: list[dict] = []
    for img in images:
        for q in qualities:
            j = refs[(img.name, int(q))]
            jbpp = float(j["bpp"])
            jy = float(j["psnr_y"])
            jrgb = float(j["psnr_rgb"])
            for axis in (0, 1):
                p = runs_root / f"axis{axis}" / f"q{q:03d}" / img.stem / "pred_dct" / "metrics.csv"
                m = read_metrics(p)
                h = float(m.get("mode_h_count") or m.get("final_mode_h_count") or 0.0)
                v = float(m.get("mode_v_count") or m.get("final_mode_v_count") or 0.0)
                n = float(m.get("mode_none_count") or m.get("final_mode_none_count") or 0.0)
                tot = max(h + v + n, 1.0)
                rows.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "axis_mixed": int(axis),
                        "sobel_energy_min": float(args.sobel_energy_min),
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
                        "decision_ratio": float((h + v) / tot),
                    }
                )

    rows_sorted = sorted(rows, key=lambda r: (r["image"], int(r["quality"]), int(r["axis_mixed"])))
    write_csv(out_root / "rows_all.csv", rows_sorted)

    summary_axis: list[dict] = []
    for axis in (0, 1):
        sub = [r for r in rows_sorted if int(r["axis_mixed"]) == axis]
        summary_axis.append(
            {
                "axis_mixed": axis,
                "n": len(sub),
                "avg_bpp": mean([float(r["bpp"]) for r in sub]),
                "avg_psnr_y": mean([float(r["psnr_y"]) for r in sub]),
                "avg_psnr_rgb": mean([float(r["psnr_rgb"]) for r in sub]),
                "avg_dBPP_vs_J": mean([float(r["dBPP_vs_J"]) for r in sub]),
                "avg_dPSNR_Y_vs_J": mean([float(r["dPSNR_Y_vs_J"]) for r in sub]),
                "avg_dPSNR_RGB_vs_J": mean([float(r["dPSNR_RGB_vs_J"]) for r in sub]),
                "avg_final_mode_mismatch_rate": mean([float(r["final_mode_mismatch_rate"]) for r in sub]),
                "avg_decision_ratio": mean([float(r["decision_ratio"]) for r in sub]),
            }
        )
    write_csv(out_root / "summary_by_axis.csv", summary_axis)

    summary_axis_q: list[dict] = []
    for axis in (0, 1):
        for q in qualities:
            sub = [r for r in rows_sorted if int(r["axis_mixed"]) == axis and int(r["quality"]) == int(q)]
            summary_axis_q.append(
                {
                    "axis_mixed": axis,
                    "quality": int(q),
                    "n": len(sub),
                    "avg_dBPP_vs_J": mean([float(r["dBPP_vs_J"]) for r in sub]),
                    "avg_dPSNR_Y_vs_J": mean([float(r["dPSNR_Y_vs_J"]) for r in sub]),
                    "avg_dPSNR_RGB_vs_J": mean([float(r["dPSNR_RGB_vs_J"]) for r in sub]),
                    "avg_decision_ratio": mean([float(r["decision_ratio"]) for r in sub]),
                }
            )
    write_csv(out_root / "summary_by_axis_quality.csv", summary_axis_q)

    summary_axis_img: list[dict] = []
    for axis in (0, 1):
        for img in image_names:
            sub = [r for r in rows_sorted if int(r["axis_mixed"]) == axis and str(r["image"]) == img]
            summary_axis_img.append(
                {
                    "axis_mixed": axis,
                    "image": img,
                    "n": len(sub),
                    "avg_dBPP_vs_J": mean([float(r["dBPP_vs_J"]) for r in sub]),
                    "avg_dPSNR_Y_vs_J": mean([float(r["dPSNR_Y_vs_J"]) for r in sub]),
                    "avg_dPSNR_RGB_vs_J": mean([float(r["dPSNR_RGB_vs_J"]) for r in sub]),
                    "avg_decision_ratio": mean([float(r["decision_ratio"]) for r in sub]),
                }
            )
    write_csv(out_root / "summary_by_axis_image.csv", summary_axis_img)

    write_status("done", "completed")
    print(f"[DONE] rows={len(rows_sorted)}")
    print(f"[OUT] {out_root}")


if __name__ == "__main__":
    main()

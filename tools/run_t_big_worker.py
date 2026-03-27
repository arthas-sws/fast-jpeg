from __future__ import annotations

import argparse
import csv
import json
import math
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


def main() -> None:
    ap = argparse.ArgumentParser("Worker for overnight T-vs-JPEG_STD run on screentest dataset.")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/t_overnight")
    ap.add_argument("--shard_id", type=int, required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--wait_ready", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    out_root = Path(args.out_root)
    ready_json = out_root / "selected_thresholds.json"

    if args.wait_ready:
        while not ready_json.exists():
            time.sleep(5)

    if not ready_json.exists():
        raise RuntimeError(f"Missing ready file: {ready_json}")
    cfg = json.loads(ready_json.read_text(encoding="utf-8"))
    thresholds = [float(x) for x in cfg.get("selected_thresholds", [])]
    if not thresholds:
        raise RuntimeError("selected_thresholds is empty")

    images = sorted([p for p in Path(args.dataset).iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}])
    shard_images = [img for i, img in enumerate(images) if (i % args.num_shards) == args.shard_id]
    if not shard_images:
        print(f"[DONE] worker {args.shard_id}: no assigned images")
        return

    run_root = out_root / "big_screentest" / "runs"
    rows_csv = out_root / "big_screentest" / f"rows_worker_{args.shard_id}.csv"
    status_json = out_root / "status" / f"worker_{args.shard_id}.json"

    total = len(shard_images) * len(Q_POINTS_20) * (1 + len(thresholds))
    done = 0
    t0 = time.time()
    rows: list[dict] = []

    for img in shard_images:
        for q in Q_POINTS_20:
            ref_dir = run_root / "jpeg_std" / f"q{q:03d}" / img.stem
            ref_m = ref_dir / "baseline_dct" / "metrics.csv"
            if not ref_m.exists():
                cmd = [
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
                run_cmd(cmd)
            done += 1

            j = read_metrics(ref_m)
            jbpp = float(j["bpp"])
            jy = float(j["psnr_y"])
            jrgb = float(j["psnr_rgb"])

            elapsed = max(time.time() - t0, 1e-6)
            rate = done / (elapsed / 60.0)
            eta = (total - done) / max(rate, 1e-9)
            write_json(
                status_json,
                {
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "worker": args.shard_id,
                    "done": done,
                    "total": total,
                    "points_per_min": rate,
                    "eta_min": eta,
                    "stage": f"ref {img.name} q{q}",
                },
            )

            for e in thresholds:
                run_dir = run_root / f"t_e{e:.1f}" / f"q{q:03d}" / img.stem
                mpath = run_dir / "pred_dct" / "metrics.csv"
                if not mpath.exists():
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
                        str(e),
                        "--hvn_sobel_ratio_th",
                        "1.58",
                        "--hvn_sobel_margin_th",
                        "0.14",
                        "--hvn_cov_eps",
                        "0.001",
                    ]
                    run_cmd(cmd)

                m = read_metrics(mpath)
                h = float(m.get("mode_h_count") or m.get("final_mode_h_count") or 0.0)
                v = float(m.get("mode_v_count") or m.get("final_mode_v_count") or 0.0)
                n = float(m.get("mode_none_count") or m.get("final_mode_none_count") or 0.0)
                tot = max(h + v + n, 1.0)

                rows.append(
                    {
                        "worker": args.shard_id,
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

                done += 1
                elapsed = max(time.time() - t0, 1e-6)
                rate = done / (elapsed / 60.0)
                eta = (total - done) / max(rate, 1e-9)
                write_json(
                    status_json,
                    {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "worker": args.shard_id,
                        "done": done,
                        "total": total,
                        "points_per_min": rate,
                        "eta_min": eta,
                        "stage": f"T {img.name} q{q} e{e:.1f}",
                    },
                )

    rows_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = list(rows[0].keys())
        with rows_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    write_json(
        status_json,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "worker": args.shard_id,
            "done": done,
            "total": total,
            "points_per_min": 0.0,
            "eta_min": 0.0,
            "stage": "done",
            "rows_csv": str(rows_csv).replace("\\", "/"),
        },
    )
    print(f"[DONE] worker={args.shard_id} rows={len(rows)}")


if __name__ == "__main__":
    main()

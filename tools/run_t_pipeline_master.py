from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path


Q_POINTS = [90, 95, 100]
ENERGY_GRID = [x / 10.0 for x in range(5, 81, 5)]  # 0.5 .. 8.0


def run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def update_master_status(status_path: Path, stage: str, done: int, total: int, note: str = "") -> None:
    elapsed = time.time()
    write_json(
        status_path,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "done": done,
            "total": total,
            "note": note,
            "epoch": elapsed,
        },
    )


def select_thresholds(rows: list[dict]) -> list[float]:
    by_q: dict[int, list[dict]] = {}
    for r in rows:
        q = int(r["quality"])
        by_q.setdefault(q, []).append(r)

    knees: list[float] = []
    for q, arr in by_q.items():
        arr = sorted(arr, key=lambda x: float(x["sobel_energy_min"]))
        prev = None
        best_drop = -1e9
        best_th = float(arr[0]["sobel_energy_min"])
        for it in arr:
            cur = float(it["decision_ratio"])
            if prev is not None:
                drop = prev - cur
                if drop > best_drop:
                    best_drop = drop
                    best_th = float(it["sobel_energy_min"])
            prev = cur
        knees.append(round(best_th, 1))

    selected = sorted(set(knees))
    # Keep exactly 3 thresholds for overnight big run.
    if len(selected) > 3:
        selected = [selected[0], selected[len(selected) // 2], selected[-1]]
    if len(selected) < 3:
        for x in [2.0, 3.0, 4.0, 5.0, 6.0]:
            if x not in selected:
                selected.append(x)
            if len(selected) >= 3:
                break
        selected = sorted(selected[:3])
    return selected


def main() -> None:
    ap = argparse.ArgumentParser("Run small screen3 sweep then emit thresholds for big overnight run.")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--small_dataset", default="test-img/screen3")
    ap.add_argument("--out_root", default="outputs/t_overnight")
    args = ap.parse_args()

    py = str(args.python_exe)
    out_root = Path(args.out_root)
    small_root = out_root / "small_screen3"
    runs_root = small_root / "runs"
    status_path = out_root / "status" / "master.json"
    rows_csv = small_root / "rows_small.csv"
    selected_json = out_root / "selected_thresholds.json"

    images = sorted([p for p in Path(args.small_dataset).iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}])
    if not images:
        raise RuntimeError(f"No images found under {args.small_dataset}")

    total = len(images) * len(Q_POINTS) * (1 + len(ENERGY_GRID))
    done = 0
    update_master_status(status_path, "small_running", done, total, "start")

    rows: list[dict] = []
    for img in images:
        for q in Q_POINTS:
            ref_dir = runs_root / f"jpeg_std_q{q}" / img.stem
            ref_metrics = ref_dir / "baseline_dct" / "metrics.csv"
            if not ref_metrics.exists():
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
            update_master_status(status_path, "small_running", done, total, f"ref {img.name} q{q}")

            j = read_metrics(ref_metrics)
            jbpp = float(j["bpp"])
            jy = float(j["psnr_y"])
            jrgb = float(j["psnr_rgb"])

            for e in ENERGY_GRID:
                run_dir = runs_root / f"t_q{q}_e{e:.1f}" / img.stem
                t_metrics = run_dir / "pred_dct" / "metrics.csv"
                if not t_metrics.exists():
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
                done += 1
                update_master_status(status_path, "small_running", done, total, f"T {img.name} q{q} e{e:.1f}")

                m = read_metrics(t_metrics)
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

    rows_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with rows_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Aggregate for threshold selection.
    agg: dict[tuple[int, float], dict[str, float]] = {}
    cnt: dict[tuple[int, float], int] = {}
    for r in rows:
        key = (int(r["quality"]), float(r["sobel_energy_min"]))
        cnt[key] = cnt.get(key, 0) + 1
        a = agg.setdefault(key, {"decision_ratio": 0.0, "dBPP_vs_J": 0.0, "dPSNR_Y_vs_J": 0.0, "dPSNR_RGB_vs_J": 0.0})
        a["decision_ratio"] += float(r["decision_ratio"])
        a["dBPP_vs_J"] += float(r["dBPP_vs_J"])
        a["dPSNR_Y_vs_J"] += float(r["dPSNR_Y_vs_J"])
        a["dPSNR_RGB_vs_J"] += float(r["dPSNR_RGB_vs_J"])

    agg_rows = []
    for key, a in agg.items():
        n = float(cnt[key])
        agg_rows.append(
            {
                "quality": key[0],
                "sobel_energy_min": key[1],
                "decision_ratio": a["decision_ratio"] / n,
                "dBPP_vs_J": a["dBPP_vs_J"] / n,
                "dPSNR_Y_vs_J": a["dPSNR_Y_vs_J"] / n,
                "dPSNR_RGB_vs_J": a["dPSNR_RGB_vs_J"] / n,
            }
        )

    selected = select_thresholds(agg_rows)
    write_json(
        selected_json,
        {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "selected_thresholds": selected,
            "qualities": Q_POINTS,
            "small_rows_csv": str(rows_csv).replace("\\", "/"),
            "notes": "Selected from per-Q decision-ratio knees on screen3 small sweep.",
        },
    )

    update_master_status(status_path, "small_done", done, total, f"selected={selected}")
    print(f"[DONE] small sweep rows={len(rows)}")
    print(f"[DONE] selected thresholds: {selected}")
    print(f"[DONE] ready file: {selected_json}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean


OUT_ROOT = Path("outputs/screentest_multiq")
DATASET_DIR = Path("test-img/screentest")

Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]

S_METHODS = [
    "s_e3.5_r1.58_m0.14",
    "s_e3.5_r1.58_m0.13",
    "s_e3.5_r1.58_m0.15",
    "s_e3.4_r1.58_m0.14",
    "s_e3.4_r1.55_m0.14",
]

DRY_RUN_METHODS = ["jpeg_std", "scheme_c", "s_e3.5_r1.58_m0.14"]

# Current C baseline uses explicit threshold-based gating (edge_sensitive)
# instead of relying on ratio-gate defaults from bench_run_single.
C_DIR_RATIO_THRESH = 1.5
C_GATE_VARIANT = "edge_sensitive"
C_EDGE_THRESH = 12.0
C_EDGE_CONSIST_THRESH = 0.2


@dataclass(frozen=True)
class Task:
    method: str
    image: Path
    quality: int


def parse_s_method(method: str) -> tuple[float, float, float]:
    # Example: s_e3.5_r1.58_m0.14
    parts = method.split("_")
    e = float(parts[1][1:])
    r = float(parts[2][1:])
    m = float(parts[3][1:])
    return e, r, m


def method_metrics_path(method: str, q: int, image: Path) -> Path:
    run_dir = OUT_ROOT / method / f"q{q:03d}" / image.stem
    if method == "jpeg_std":
        return run_dir / "baseline_dct" / "metrics.csv"
    return run_dir / "pred_dct" / "metrics.csv"


def run_task(python_exe: str, task: Task) -> Path:
    run_dir = OUT_ROOT / task.method / f"q{task.quality:03d}" / task.image.stem
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = method_metrics_path(task.method, task.quality, task.image)
    if metrics_csv.exists():
        return metrics_csv

    base_cmd = [
        python_exe,
        "bench_run_single.py",
        "--image",
        str(task.image),
        "--runs_dir",
        str(run_dir),
        "--quality",
        str(task.quality),
        "--save_first_n",
        "0",
    ]

    if task.method == "jpeg_std":
        cmd = base_cmd + ["--predict_mode", "off"]
    elif task.method == "scheme_c":
        cmd = base_cmd + [
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--pred_ratio",
            str(C_DIR_RATIO_THRESH),
            "--hvn_gate_variant",
            C_GATE_VARIANT,
            "--hvn_edge_thresh",
            str(C_EDGE_THRESH),
            "--hvn_edge_consistency_thresh",
            str(C_EDGE_CONSIST_THRESH),
            "--hvn_transform_experiment",
            "C",
            "--hvn_t_h_path",
            "outputs/T_mode_h.npy",
            "--hvn_t_v_path",
            "outputs/T_mode_v.npy",
        ]
    elif task.method.startswith("s_"):
        e, r, m = parse_s_method(task.method)
        cmd = base_cmd + [
            "--predict_mode",
            "on",
            "--pred_variant",
            "hvn_det_nostream",
            "--hvn_transform_experiment",
            "S",
            "--hvn_sobel_energy_min",
            str(e),
            "--hvn_sobel_ratio_th",
            str(r),
            "--hvn_sobel_margin_th",
            str(m),
            "--hvn_cov_eps",
            "0.001",
        ]
    else:
        raise ValueError(f"Unknown method: {task.method}")

    subprocess.run(cmd, check=True)
    if not metrics_csv.exists():
        raise RuntimeError(f"Missing metrics after run: {metrics_csv}")
    return metrics_csv


def read_metrics_row(path: Path) -> dict:
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def fget(row: dict, key: str, default: float = 0.0) -> float:
    val = row.get(key, "")
    if val is None or val == "":
        return float(default)
    return float(val)


def iget(row: dict, key: str, default: int = 0) -> int:
    val = row.get(key, "")
    if val is None or val == "":
        return int(default)
    return int(float(val))


def discover_images(dataset_dir: Path) -> list[Path]:
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
    out = [p for p in sorted(dataset_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]
    if not out:
        raise RuntimeError(f"No images found under {dataset_dir}")
    return out


def write_failed_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "image", "quality", "error_message", "retry_count", "timestamp"]
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row)


def build_tasks(methods: list[str], images: list[Path], qualities: list[int]) -> list[Task]:
    # Interleave methods for each (quality, image) pair so all methods advance
    # together and dynamic workers avoid method-level starvation.
    return [Task(m, img, q) for q in qualities for img in images for m in methods]


def progress_snapshot(
    started_at: float,
    total_tasks: int,
    done_tasks: int,
    failed_tasks: int,
    by_method_done: dict[str, int],
    by_method_total: dict[str, int],
) -> dict:
    elapsed_sec = max(time.time() - started_at, 1e-6)
    rate = float(done_tasks / (elapsed_sec / 60.0))
    remaining = max(total_tasks - done_tasks, 0)
    eta_min = float(remaining / rate) if rate > 1e-9 else math.inf
    eta_ts = None if math.isinf(eta_min) else time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() + eta_min * 60.0))
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_minutes": elapsed_sec / 60.0,
        "global": {
            "done": done_tasks,
            "total": total_tasks,
            "failed": failed_tasks,
            "points_per_min": rate,
            "eta_minutes": None if math.isinf(eta_min) else eta_min,
            "eta_timestamp": eta_ts,
        },
        "by_method": {
            m: {
                "done": int(by_method_done.get(m, 0)),
                "total": int(by_method_total.get(m, 0)),
            }
            for m in sorted(by_method_total.keys())
        },
    }


def write_progress(path: Path, snap: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snap, indent=2), encoding="utf-8")


def collect_all_rows(methods: list[str], images: list[Path], qualities: list[int]) -> list[dict]:
    refs_j: dict[tuple[str, int], dict] = {}
    refs_c: dict[tuple[str, int], dict] = {}
    for img in images:
        for q in qualities:
            refs_j[(str(img), q)] = read_metrics_row(method_metrics_path("jpeg_std", q, img))
            refs_c[(str(img), q)] = read_metrics_row(method_metrics_path("scheme_c", q, img))

    rows: list[dict] = []
    for m in methods:
        for img in images:
            for q in qualities:
                p = method_metrics_path(m, q, img)
                if not p.exists():
                    continue
                row = read_metrics_row(p)
                j = refs_j[(str(img), q)]
                c = refs_c[(str(img), q)]

                h = iget(row, "h_block_count")
                v = iget(row, "v_block_count")
                n = iget(row, "none_block_count")
                total = h + v + n
                if total <= 0:
                    total = 4096

                success_cnt = iget(row, "adaptive_kernel_success_block_count")
                ch = iget(row, "consensus_h_block_count")
                cv = iget(row, "consensus_v_block_count")

                out = {
                    "method": m,
                    "image": str(img),
                    "quality": q,
                    "bpp": fget(row, "bpp"),
                    "psnr_y": fget(row, "psnr_y"),
                    "psnr_rgb": fget(row, "psnr_rgb"),
                    "enc_ms": fget(row, "enc_ms"),
                    "dec_ms": fget(row, "dec_ms"),
                    "dPSNR_Y_vs_C": fget(row, "psnr_y") - fget(c, "psnr_y"),
                    "dPSNR_RGB_vs_C": fget(row, "psnr_rgb") - fget(c, "psnr_rgb"),
                    "dBPP_vs_C": fget(row, "bpp") - fget(c, "bpp"),
                    "dPSNR_Y_vs_J": fget(row, "psnr_y") - fget(j, "psnr_y"),
                    "dPSNR_RGB_vs_J": fget(row, "psnr_rgb") - fget(j, "psnr_rgb"),
                    "dBPP_vs_J": fget(row, "bpp") - fget(j, "bpp"),
                    "sobel_h_candidate_block_count": iget(row, "sobel_h_candidate_block_count"),
                    "sobel_v_candidate_block_count": iget(row, "sobel_v_candidate_block_count"),
                    "consensus_h_block_count": ch,
                    "consensus_v_block_count": cv,
                    "consensus_fail_block_count": iget(row, "consensus_fail_block_count"),
                    "adaptive_kernel_success_block_count": success_cnt,
                    "adaptive_kernel_success_rate": float(success_cnt / total),
                    "consensus_pass_rate": float((ch + cv) / total),
                }
                rows.append(out)
    return rows


def group_mean(rows: list[dict], by: list[str], val: str) -> float:
    raise RuntimeError("unused")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    # by method + q
    by_mq: dict[tuple[str, int], list[dict]] = {}
    by_m: dict[str, list[dict]] = {}
    for r in rows:
        by_mq.setdefault((str(r["method"]), int(r["quality"])), []).append(r)
        by_m.setdefault(str(r["method"]), []).append(r)

    summary_mq: list[dict] = []
    for (m, q), g in sorted(by_mq.items(), key=lambda x: (x[0][0], x[0][1])):
        summary_mq.append(
            {
                "method": m,
                "quality": q,
                "mean_bpp": mean(float(x["bpp"]) for x in g),
                "mean_psnr_y": mean(float(x["psnr_y"]) for x in g),
                "mean_psnr_rgb": mean(float(x["psnr_rgb"]) for x in g),
                "mean_enc_ms": mean(float(x["enc_ms"]) for x in g),
                "mean_dec_ms": mean(float(x["dec_ms"]) for x in g),
                "mean_dPSNR_Y_vs_C": mean(float(x["dPSNR_Y_vs_C"]) for x in g),
                "mean_dPSNR_RGB_vs_C": mean(float(x["dPSNR_RGB_vs_C"]) for x in g),
                "mean_dBPP_vs_C": mean(float(x["dBPP_vs_C"]) for x in g),
                "mean_dPSNR_Y_vs_J": mean(float(x["dPSNR_Y_vs_J"]) for x in g),
                "mean_dPSNR_RGB_vs_J": mean(float(x["dPSNR_RGB_vs_J"]) for x in g),
                "mean_dBPP_vs_J": mean(float(x["dBPP_vs_J"]) for x in g),
            }
        )

    summary_m: list[dict] = []
    for m, g in sorted(by_m.items(), key=lambda x: x[0]):
        imp_y = [1.0 if float(x["dPSNR_Y_vs_C"]) > 0.0 else 0.0 for x in g]
        imp_rgb = [1.0 if float(x["dPSNR_RGB_vs_C"]) > 0.0 else 0.0 for x in g]
        summary_m.append(
            {
                "method": m,
                "mean_bpp": mean(float(x["bpp"]) for x in g),
                "mean_psnr_y": mean(float(x["psnr_y"]) for x in g),
                "mean_psnr_rgb": mean(float(x["psnr_rgb"]) for x in g),
                "mean_enc_ms": mean(float(x["enc_ms"]) for x in g),
                "mean_dec_ms": mean(float(x["dec_ms"]) for x in g),
                "mean_dPSNR_Y_vs_C": mean(float(x["dPSNR_Y_vs_C"]) for x in g),
                "mean_dPSNR_RGB_vs_C": mean(float(x["dPSNR_RGB_vs_C"]) for x in g),
                "mean_dBPP_vs_C": mean(float(x["dBPP_vs_C"]) for x in g),
                "mean_dPSNR_Y_vs_J": mean(float(x["dPSNR_Y_vs_J"]) for x in g),
                "mean_dPSNR_RGB_vs_J": mean(float(x["dPSNR_RGB_vs_J"]) for x in g),
                "mean_dBPP_vs_J": mean(float(x["dBPP_vs_J"]) for x in g),
                "improve_ratio_psnr_y_vs_c": mean(imp_y),
                "improve_ratio_psnr_rgb_vs_c": mean(imp_rgb),
                "mean_adaptive_kernel_success_rate": mean(float(x["adaptive_kernel_success_rate"]) for x in g),
                "mean_consensus_pass_rate": mean(float(x["consensus_pass_rate"]) for x in g),
            }
        )

    vs_c = [
        {
            "method": r["method"],
            "mean_dPSNR_Y_vs_C": r["mean_dPSNR_Y_vs_C"],
            "mean_dPSNR_RGB_vs_C": r["mean_dPSNR_RGB_vs_C"],
            "mean_dBPP_vs_C": r["mean_dBPP_vs_C"],
            "improve_ratio_psnr_y_vs_c": r["improve_ratio_psnr_y_vs_c"],
            "improve_ratio_psnr_rgb_vs_c": r["improve_ratio_psnr_rgb_vs_c"],
        }
        for r in summary_m
    ]
    vs_j = [
        {
            "method": r["method"],
            "mean_dPSNR_Y_vs_J": r["mean_dPSNR_Y_vs_J"],
            "mean_dPSNR_RGB_vs_J": r["mean_dPSNR_RGB_vs_J"],
            "mean_dBPP_vs_J": r["mean_dBPP_vs_J"],
        }
        for r in summary_m
    ]
    return summary_mq, summary_m, vs_c, vs_j


def main() -> None:
    ap = argparse.ArgumentParser("Run screentest multi-Q experiment with queue workers and summaries.")
    ap.add_argument("--python_exe", required=True)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--max_retries", type=int, default=2)
    ap.add_argument("--phase", choices=["dry-run", "refs", "s", "all"], default="all")
    ap.add_argument("--dry_run_images", type=int, default=2)
    ap.add_argument("--dry_run_q", type=int, default=3)
    args = ap.parse_args()

    images_all = discover_images(DATASET_DIR)
    qualities_all = list(Q_POINTS_20)

    if args.phase == "dry-run":
        methods = list(DRY_RUN_METHODS)
        images = images_all[: int(args.dry_run_images)]
        qualities = qualities_all[: int(args.dry_run_q)]
    elif args.phase == "refs":
        methods = ["jpeg_std", "scheme_c"]
        images = images_all
        qualities = qualities_all
    elif args.phase == "s":
        methods = list(S_METHODS)
        images = images_all
        qualities = qualities_all
    else:
        methods = ["jpeg_std", "scheme_c"] + list(S_METHODS)
        images = images_all
        qualities = qualities_all

    tasks = build_tasks(methods, images, qualities)

    by_method_total = {m: 0 for m in methods}
    for t in tasks:
        by_method_total[t.method] = by_method_total.get(t.method, 0) + 1

    q_tasks: queue.Queue[Task] = queue.Queue()
    for t in tasks:
        q_tasks.put(t)

    lock = threading.Lock()
    started_at = time.time()
    done_count = 0
    fail_count = 0
    by_method_done = {m: 0 for m in methods}

    progress_path = OUT_ROOT / "progress.json"
    failed_csv = OUT_ROOT / "failed_tasks.csv"

    def bump_progress(task: Task, ok: bool) -> None:
        nonlocal done_count, fail_count
        with lock:
            done_count += 1
            by_method_done[task.method] = by_method_done.get(task.method, 0) + 1
            if not ok:
                fail_count += 1
            snap = progress_snapshot(started_at, len(tasks), done_count, fail_count, by_method_done, by_method_total)
            write_progress(progress_path, snap)

    def worker() -> None:
        while True:
            try:
                t = q_tasks.get_nowait()
            except queue.Empty:
                return

            ok = False
            err_msg = ""
            for retry in range(args.max_retries + 1):
                try:
                    run_task(args.python_exe, t)
                    ok = True
                    break
                except Exception as ex:
                    err_msg = str(ex)
                    if retry >= args.max_retries:
                        write_failed_row(
                            failed_csv,
                            {
                                "method": t.method,
                                "image": str(t.image),
                                "quality": t.quality,
                                "error_message": err_msg,
                                "retry_count": retry,
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            },
                        )
                    else:
                        time.sleep(0.2)
            bump_progress(t, ok=ok)
            q_tasks.task_done()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, int(args.workers)))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    # Build unified rows and summaries for methods that belong to this phase.
    rows = collect_all_rows(methods, images, qualities)
    write_csv(OUT_ROOT / "all_rows.csv", rows)

    summary_mq, summary_m, vs_c, vs_j = summarize(rows)
    write_csv(OUT_ROOT / "summary_by_method_q.csv", summary_mq)
    write_csv(OUT_ROOT / "summary_by_method.csv", summary_m)
    write_csv(OUT_ROOT / "summary_vs_c.csv", vs_c)
    write_csv(OUT_ROOT / "summary_vs_jpeg_std.csv", vs_j)

    snap = progress_snapshot(started_at, len(tasks), len(tasks), fail_count, by_method_done, by_method_total)
    write_progress(progress_path, snap)

    print(f"[DONE] phase={args.phase} methods={len(methods)} images={len(images)} q={len(qualities)}")
    print(f"[DONE] rows={OUT_ROOT / 'all_rows.csv'}")
    print(f"[DONE] summary={OUT_ROOT / 'summary_by_method.csv'}")
    print(f"[DONE] progress={progress_path}")


if __name__ == "__main__":
    main()

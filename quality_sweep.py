import argparse
import csv
import json
import subprocess
from pathlib import Path

def read_one_metric(metrics_csv: Path) -> dict:
    # bench_run_single 每个 run 只有一行数据
    with metrics_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty metrics.csv: {metrics_csv}")
    return rows[0]

def main():
    ap = argparse.ArgumentParser("Sweep JPEG quality and collect baseline vs auto metrics into one CSV.")
    ap.add_argument("--image", required=True, help="Single image path, e.g. test-img/screen.jpg")
    ap.add_argument("--kernels_dir", required=True, help="Dir that contains only k_tf6_tr4 (kernels_one).")
    ap.add_argument("--outdir", required=True, help="Output dir for all runs and the merged CSV.")
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--auto_selector", default="diff", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--test_flat", type=float, default=None)
    ap.add_argument("--test_ratio", type=float, default=None)
    args = ap.parse_args()

    image = Path(args.image)
    kernels_dir = Path(args.kernels_dir)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    merged_csv = outdir / "quality_sweep_summary.csv"
    rows_out = []

    qualities = list(range(args.q_start, args.q_end + 1, args.q_step))

    for q in qualities:
        run_root = outdir / f"q{q:03d}"
        run_root.mkdir(parents=True, exist_ok=True)

        cmd = [
            "python", "bench_run_single.py",
            "--image", str(image),
            "--kernels_dir", str(kernels_dir),
            "--runs_dir", str(run_root),
            "--quality", str(q),
            "--adaptive_huffman", str(args.adaptive_huffman),
            "--auto_selector", str(args.auto_selector),
            "--lshape_t", str(args.lshape_t),
            "--save_first_n", "0",

            # 明确“不启用Q表优化/scan优化/标量补偿”
            "--scan_mode", "dct",
            "--qscale_h", "1.0",
            "--qscale_v", "1.0",
            "--qy_h", "",
            "--qy_v", "",
            "--scan_h", "",
            "--scan_v", "",
        ]
        if args.test_flat is not None:
            cmd += ["--test_flat", str(args.test_flat)]
        if args.test_ratio is not None:
            cmd += ["--test_ratio", str(args.test_ratio)]

        print("[RUN]", " ".join(cmd))
        subprocess.run(cmd, check=True)

        # 读取 baseline 和 auto 的 metrics.csv（每个只有一行）
        base_metrics = run_root / "baseline_dct" / "metrics.csv"
        auto_metrics = run_root / "auto_k_tf6_tr4" / "metrics.csv"

        b = read_one_metric(base_metrics)
        a = read_one_metric(auto_metrics)

        def pick(d: dict, keys: list[str]) -> dict:
            return {k: d.get(k, "") for k in keys}

        keys = [
            "bpp", "psnr_rgb", "psnr_y", "ssim_y", "edge_psnr_y", "psnr_y_edges",
            "enc_ms", "dec_ms", "total_ms",
            "mode_dct_pct", "mode_h_pct", "mode_v_pct",
            "bytes", "w", "h",
        ]

        rows_out.append({
            "quality": q,
            "run": "baseline_dct",
            **pick(b, keys),
            "runs_dir": str(run_root),
        })
        rows_out.append({
            "quality": q,
            "run": "auto_k_tf6_tr4",
            **pick(a, keys),
            "runs_dir": str(run_root),
        })

    # 写总表（同一张CSV里 baseline+auto 交替两行）
    fieldnames = ["quality", "run"] + [
        "bpp", "psnr_rgb", "psnr_y", "ssim_y", "edge_psnr_y", "psnr_y_edges",
        "enc_ms", "dec_ms", "total_ms",
        "mode_dct_pct", "mode_h_pct", "mode_v_pct",
        "bytes", "w", "h",
        "runs_dir",
    ]
    with merged_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    print(f"[OK] Wrote: {merged_csv}")

if __name__ == "__main__":
    main()
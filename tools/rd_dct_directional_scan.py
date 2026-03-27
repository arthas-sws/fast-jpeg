"""rd_dct_directional_scan.py

Step C:
Run RD curve for quality=10..100 step=10, comparing:
  - baseline: DCT + zigzag
  - proposed: DCT + directional per-mode scan

Outputs:
  - <outdir>/rd_points.csv
  - <outdir>/rd_plot.png
  - <outdir>/rd_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt


def _run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _read_summary(run_root: Path) -> dict:
    p = run_root / "baseline_dct" / "summary.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing summary: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _mean(s: dict, key: str):
    return s.get(key, {}).get("mean")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--scan_h", required=True)
    ap.add_argument("--scan_v", required=True)
    ap.add_argument("--outdir", default="outputs/rd_dct_directional")
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--selector", default="diff", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=2.0)
    ap.add_argument("--ratio", type=float, default=2.0)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    bench = repo_root / "bench_run_single.py"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for q in range(int(args.q_start), int(args.q_end) + 1, int(args.q_step)):
        run_base = outdir / f"q{q:03d}" / "baseline"
        run_prop = outdir / f"q{q:03d}" / "proposed"

        cmd_base = [
            sys.executable,
            str(bench),
            "--image",
            str(Path(args.image).resolve()),
            "--quality",
            str(int(q)),
            "--adaptive_huffman",
            str(int(args.adaptive_huffman)),
            "--save_first_n",
            "0",
            "--runs_dir",
            str(run_base.resolve()),
            "--scan_mode",
            "dct",
            "--dct_directional_scan",
            "0",
        ]
        _run(cmd_base)

        cmd_prop = [
            sys.executable,
            str(bench),
            "--image",
            str(Path(args.image).resolve()),
            "--quality",
            str(int(q)),
            "--adaptive_huffman",
            str(int(args.adaptive_huffman)),
            "--save_first_n",
            "0",
            "--runs_dir",
            str(run_prop.resolve()),
            "--scan_mode",
            "per_mode",
            "--scan_h",
            str(Path(args.scan_h).resolve()),
            "--scan_v",
            str(Path(args.scan_v).resolve()),
            "--dct_directional_scan",
            "1",
            "--auto_selector",
            str(args.selector),
            "--lshape_t",
            str(int(args.lshape_t)),
            "--dct_dir_flat",
            str(float(args.flat)),
            "--dct_dir_ratio",
            str(float(args.ratio)),
        ]
        _run(cmd_prop)

        s0 = _read_summary(run_base)
        s1 = _read_summary(run_prop)

        row = {
            "quality": int(q),
            "bpp_base": _mean(s0, "bpp"),
            "bpp_prop": _mean(s1, "bpp"),
            "psnr_y_base": _mean(s0, "psnr_y"),
            "psnr_y_prop": _mean(s1, "psnr_y"),
            "psnr_rgb_base": _mean(s0, "psnr_rgb"),
            "psnr_rgb_prop": _mean(s1, "psnr_rgb"),
            "eob_base": _mean(s0, "avg_eob_pos_y"),
            "eob_prop": _mean(s1, "avg_eob_pos_y"),
            "ac_base": _mean(s0, "avg_ac_tokens_y"),
            "ac_prop": _mean(s1, "avg_ac_tokens_y"),
        }
        rows.append(row)

    # Save CSV
    csv_path = outdir / "rd_points.csv"
    fields = [
        "quality",
        "bpp_base",
        "bpp_prop",
        "psnr_y_base",
        "psnr_y_prop",
        "psnr_rgb_base",
        "psnr_rgb_prop",
        "eob_base",
        "eob_prop",
        "ac_base",
        "ac_prop",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # Plot: bpp-psnr_y
    xs0 = [r["bpp_base"] for r in rows]
    ys0 = [r["psnr_y_base"] for r in rows]
    xs1 = [r["bpp_prop"] for r in rows]
    ys1 = [r["psnr_y_prop"] for r in rows]

    plt.figure(figsize=(6.5, 4.0))
    plt.plot(xs0, ys0, "o-", label="DCT+zigzag")
    plt.plot(xs1, ys1, "s-", label="DCT+directional scan")
    plt.xlabel("bpp")
    plt.ylabel("PSNR-Y (dB)")
    plt.title("RD Curve: DCT Zigzag vs Directional Scan")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plot_path = outdir / "rd_plot.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    summary = {
        "n_points": int(len(rows)),
        "qualities": [int(r["quality"]) for r in rows],
        "avg_delta_bpp": float(sum((r["bpp_prop"] - r["bpp_base"]) for r in rows) / max(len(rows), 1)),
        "avg_delta_psnr_y": float(sum((r["psnr_y_prop"] - r["psnr_y_base"]) for r in rows) / max(len(rows), 1)),
        "csv": str(csv_path.resolve()),
        "plot": str(plot_path.resolve()),
    }
    summary_path = outdir / "rd_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] wrote", str(csv_path.resolve()))
    print("[OK] wrote", str(plot_path.resolve()))
    print("[OK] wrote", str(summary_path.resolve()))


if __name__ == "__main__":
    main()

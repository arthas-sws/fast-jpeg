"""bench_dct_directional_scan.py

Step B:
Compare baseline zigzag vs directional scan in pure DCT mode.

It runs bench_run_single.py twice with the same quality and quant settings:
  1) baseline: DCT + zigzag
  2) proposed: DCT + directional scan (mode_map buckets + scan_dct_h/scan_dct_v)

Outputs:
  - <outdir>/baseline/...
  - <outdir>/proposed/...
  - <outdir>/compare_stepB.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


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
    ap.add_argument("--scan_h", required=True, help="Path to scan_dct_h.npy")
    ap.add_argument("--scan_v", required=True, help="Path to scan_dct_v.npy")
    ap.add_argument("--outdir", default="outputs/dct_directional_compare")
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--selector", default="diff", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=2.0)
    ap.add_argument("--ratio", type=float, default=2.0)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    bench = repo_root / "bench_run_single.py"

    outdir = Path(args.outdir)
    out_base = outdir / "baseline"
    out_prop = outdir / "proposed"

    # Baseline: DCT + zigzag
    cmd_base2 = [
        sys.executable,
        str(bench),
        "--image",
        str(Path(args.image).resolve()),
        "--quality",
        str(int(args.quality)),
        "--adaptive_huffman",
        str(int(args.adaptive_huffman)),
        "--save_first_n",
        "0",
        "--runs_dir",
        str(out_base.resolve()),
        "--scan_mode",
        "dct",
        "--dct_directional_scan",
        "0",
    ]
    _run(cmd_base2)

    # Proposed: DCT + directional scan
    cmd_prop = [
        sys.executable,
        str(bench),
        "--image",
        str(Path(args.image).resolve()),
        "--quality",
        str(int(args.quality)),
        "--adaptive_huffman",
        str(int(args.adaptive_huffman)),
        "--save_first_n",
        "0",
        "--runs_dir",
        str(out_prop.resolve()),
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

    s0 = _read_summary(out_base)
    s1 = _read_summary(out_prop)

    result = {
        "quality": int(args.quality),
        "baseline": {
            "bpp": _mean(s0, "bpp"),
            "psnr_rgb": _mean(s0, "psnr_rgb"),
            "psnr_y": _mean(s0, "psnr_y"),
            "avg_eob_pos_y": _mean(s0, "avg_eob_pos_y"),
            "avg_ac_tokens_y": _mean(s0, "avg_ac_tokens_y"),
        },
        "proposed": {
            "bpp": _mean(s1, "bpp"),
            "psnr_rgb": _mean(s1, "psnr_rgb"),
            "psnr_y": _mean(s1, "psnr_y"),
            "avg_eob_pos_y": _mean(s1, "avg_eob_pos_y"),
            "avg_ac_tokens_y": _mean(s1, "avg_ac_tokens_y"),
        },
    }
    result["delta"] = {
        "bpp": None if result["baseline"]["bpp"] is None or result["proposed"]["bpp"] is None else result["proposed"]["bpp"] - result["baseline"]["bpp"],
        "psnr_rgb": None if result["baseline"]["psnr_rgb"] is None or result["proposed"]["psnr_rgb"] is None else result["proposed"]["psnr_rgb"] - result["baseline"]["psnr_rgb"],
        "psnr_y": None if result["baseline"]["psnr_y"] is None or result["proposed"]["psnr_y"] is None else result["proposed"]["psnr_y"] - result["baseline"]["psnr_y"],
        "avg_eob_pos_y": None if result["baseline"]["avg_eob_pos_y"] is None or result["proposed"]["avg_eob_pos_y"] is None else result["proposed"]["avg_eob_pos_y"] - result["baseline"]["avg_eob_pos_y"],
        "avg_ac_tokens_y": None if result["baseline"]["avg_ac_tokens_y"] is None or result["proposed"]["avg_ac_tokens_y"] is None else result["proposed"]["avg_ac_tokens_y"] - result["baseline"]["avg_ac_tokens_y"],
    }

    out_json = outdir / "compare_stepB.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("[OK] wrote", str(out_json.resolve()))
    print("[INFO] delta_bpp=", result["delta"]["bpp"])
    print("[INFO] delta_psnr_y=", result["delta"]["psnr_y"])
    print("[INFO] delta_avg_eob_pos_y=", result["delta"]["avg_eob_pos_y"])
    print("[INFO] delta_avg_ac_tokens_y=", result["delta"]["avg_ac_tokens_y"])


if __name__ == "__main__":
    main()

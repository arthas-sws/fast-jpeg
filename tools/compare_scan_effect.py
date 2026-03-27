"""compare_scan_effect.py

Wrapper to run `bench_run_single.py` twice and compare performance:
  - run A: using default DCT scan (`--scan_mode dct`)
  - run B: using learned scan files (`--scan_mode per_mode` + --scan_h/--scan_v/--qy_h/--qy_v)

Usage example:
  python tools/compare_scan_effect.py --image test-img/monkey.tiff --scan_dir outputs/scans --outdir outputs/compare_scan --quality 75

Outputs a small CSV and prints a summary table comparing mean bpp / psnr between runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any


def run_bench(runs_dir: Path, image: str, kernels_dir: str | None, extra_args: list[str]):
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "bench_run_single.py")]
    cmd += ["--image", image, "--runs_dir", str(runs_dir), "--save_first_n", "0", "--skip_baseline"]
    if kernels_dir:
        cmd += ["--kernels_dir", kernels_dir]
    cmd += extra_args
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def read_summary(run_dir: Path) -> Dict[str, Any]:
    s = run_dir / "summary.json"
    if not s.exists():
        # try _study_meta or per-run summary
        raise FileNotFoundError(f"summary.json not found under {run_dir}")
    return json.loads(s.read_text(encoding="utf-8"))


def collect_auto_summaries(runs_root: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    for d in runs_root.iterdir():
        if not d.is_dir():
            continue
        name = d.name
        if name.startswith("auto_"):
            summ = read_summary(d)
            tag = name[len("auto_"):]
            out[tag] = summ
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--scan_dir", required=True, help="Directory produced by learn_scan_order (contains scan_h.npy and scan_v.npy)")
    ap.add_argument("--outdir", default="outputs/compare_scan")
    ap.add_argument("--kernels_dir", default=None, help="kernels directory to use for auto runs (optional)")
    ap.add_argument("--quality", type=int, default=75)
    args = ap.parse_args()

    scan_dir = Path(args.scan_dir)
    s_h = scan_dir / "scan_h.npy"
    s_v = scan_dir / "scan_v.npy"
    qy_h = scan_dir / "QY_h.npy"
    qy_v = scan_dir / "QY_v.npy"
    if not s_h.exists() or not s_v.exists():
        raise FileNotFoundError(f"scan_h.npy or scan_v.npy missing in {scan_dir}")

    outdir = Path(args.outdir)
    base_a = outdir / "run_dct"
    base_b = outdir / "run_learned_scan"

    # Run A: DCT scan (per-mode off)
    extra_a = ["--quality", str(int(args.quality)), "--scan_mode", "dct"]
    run_bench(base_a, args.image, args.kernels_dir, extra_a)

    # Run B: learned scan (per_mode)
    extra_b = [
        "--quality",
        str(int(args.quality)),
        "--scan_mode",
        "per_mode",
        "--scan_h",
        str(s_h.resolve()),
        "--scan_v",
        str(s_v.resolve()),
    ]
    if qy_h.exists():
        extra_b += ["--qy_h", str(qy_h.resolve())]
    if qy_v.exists():
        extra_b += ["--qy_v", str(qy_v.resolve())]

    run_bench(base_b, args.image, args.kernels_dir, extra_b)

    # Collect summaries
    summ_a = collect_auto_summaries(base_a)
    summ_b = collect_auto_summaries(base_b)

    # Compare per-kernel
    rows = []
    tags = sorted(set(list(summ_a.keys()) + list(summ_b.keys())))
    print(f"Found kernels: {tags}")
    for tag in tags:
        sa = summ_a.get(tag)
        sb = summ_b.get(tag)
        mean_bpp_a = sa.get("bpp", {}).get("mean") if sa else None
        mean_psnr_a = sa.get("psnr_rgb", {}).get("mean") if sa else None
        mean_bpp_b = sb.get("bpp", {}).get("mean") if sb else None
        mean_psnr_b = sb.get("psnr_rgb", {}).get("mean") if sb else None
        rows.append((tag, mean_bpp_a, mean_bpp_b, mean_psnr_a, mean_psnr_b))

    # Print simple table
    print("\nComparison (tag, bpp_dct -> bpp_learned, psnr_dct -> psnr_learned):")
    for r in rows:
        tag, a_bpp, b_bpp, a_psnr, b_psnr = r
        print(f"{tag}: bpp {a_bpp} -> {b_bpp}  |  psnr {a_psnr} -> {b_psnr}")

    # Write JSON summary
    out_json = outdir / "compare_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": [dict(tag=t, bpp_dct=a, bpp_learned=b, psnr_dct=c, psnr_learned=d) for (t, a, b, c, d) in rows]}, out_json.open("w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("Wrote:", str(out_json.resolve()))


if __name__ == "__main__":
    main()

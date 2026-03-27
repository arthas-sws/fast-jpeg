from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path


MODE_NAMES = ["dc", "h", "v", "none"]


def _to_float(v):
    try:
        if v is None:
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def _get_num(dct: dict, path: list[str]) -> float:
    cur = dct
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return float("nan")
        cur = cur[k]
    return _to_float(cur)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_fieldnames() -> list[str]:
    fields = [
        "quality",
        "pred_use_keep_fallback",
        "runs_dir",
        "dBPP",
        "dPSNR_y",
        "dPSNR_y_edges",
        "pred_sideinfo_bpp",
        "bits_dc",
        "bits_ac_huff",
        "bits_ac_amp",
        "baseline_bits_dc",
        "baseline_bits_ac_huff",
        "baseline_bits_ac_amp",
        "d_bits_dc",
        "d_bits_ac_huff",
        "d_bits_ac_amp",
        "final_mode_mismatch_rate",
        "keep_ratio",
        "fallback_ratio",
        "feasible_constraint_delta_0p2",
    ]

    for prefix in ["base_mode", "final_mode"]:
        for name in MODE_NAMES:
            fields.append(f"{prefix}_{name}_count")
            fields.append(f"{prefix}_{name}_pct")

    fields.append("mode_transition_total")
    for src in MODE_NAMES:
        for dst in MODE_NAMES:
            fields.append(f"mode_transition_{src}_to_{dst}_count")
            fields.append(f"mode_transition_{src}_to_{dst}_pct")

    return fields


def _run_one_q(
    *,
    python_exe: str,
    repo_root: Path,
    image: str,
    out_runs_dir: Path,
    quality: int,
    pred_use_keep_fallback: int,
    pred_selector: str,
    lshape_t: int,
    flat: float,
    ratio: float,
    pred_gates: float,
    residual_qscale: float,
    tau: float,
    tau_ref: str,
    adaptive_huffman: int,
    pred_fallback_mode: int,
    constraint_delta: float,
) -> dict:
    cmd = [
        python_exe,
        "bench_run_single.py",
        "--image",
        image,
        "--runs_dir",
        str(out_runs_dir),
        "--quality",
        str(int(quality)),
        "--adaptive_huffman",
        str(int(adaptive_huffman)),
        "--predict_mode",
        "on",
        "--pred_variant",
        "hvdc_tau",
        "--pred_use_keep_fallback",
        str(int(pred_use_keep_fallback)),
        "--pred_tau",
        str(float(tau)),
        "--pred_dc_gate",
        str(float(pred_gates)),
        "--pred_hv_gate",
        str(float(pred_gates)),
        "--pred_fallback_mode",
        str(int(pred_fallback_mode)),
        "--pred_selector",
        str(pred_selector),
        "--lshape_t",
        str(int(lshape_t)),
        "--pred_flat",
        str(float(flat)),
        "--pred_ratio",
        str(float(ratio)),
        "--residual_qscale",
        str(float(residual_qscale)),
        "--save_first_n",
        "0",
    ]

    env = os.environ.copy()
    env["FASTJPEG_PRED_BLOCK_TAU_REF"] = str(tau_ref)

    subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)

    pvb = _load_json(out_runs_dir / "pred_vs_baseline_summary.json")
    pred_summary = _load_json(out_runs_dir / "pred_dct" / "summary.json")

    row = {
        "quality": int(quality),
        "pred_use_keep_fallback": int(pred_use_keep_fallback),
        "runs_dir": str(out_runs_dir),
        "dBPP": _get_num(pvb, ["delta_pred_minus_baseline", "dBPP"]),
        "dPSNR_y": _get_num(pvb, ["delta_pred_minus_baseline", "dPSNR_y"]),
        "dPSNR_y_edges": _get_num(pvb, ["delta_pred_minus_baseline", "dPSNR_y_edges"]),
        "pred_sideinfo_bpp": _get_num(pvb, ["predict", "pred_sideinfo_bpp"]),
        "bits_dc": _get_num(pvb, ["predict", "bits_dc"]),
        "bits_ac_huff": _get_num(pvb, ["predict", "bits_ac_huff"]),
        "bits_ac_amp": _get_num(pvb, ["predict", "bits_ac_amp"]),
        "baseline_bits_dc": _get_num(pvb, ["baseline", "bits_dc"]),
        "baseline_bits_ac_huff": _get_num(pvb, ["baseline", "bits_ac_huff"]),
        "baseline_bits_ac_amp": _get_num(pvb, ["baseline", "bits_ac_amp"]),
        "d_bits_dc": _get_num(pvb, ["delta_pred_minus_baseline", "d_bits_dc"]),
        "d_bits_ac_huff": _get_num(pvb, ["delta_pred_minus_baseline", "d_bits_ac_huff"]),
        "d_bits_ac_amp": _get_num(pvb, ["delta_pred_minus_baseline", "d_bits_ac_amp"]),
        "final_mode_mismatch_rate": _get_num(pvb, ["predict", "final_mode_mismatch_rate"]),
        "keep_ratio": _get_num(pred_summary, ["keep_ratio", "mean"]),
        "fallback_ratio": _get_num(pred_summary, ["fallback_ratio", "mean"]),
    }

    dpsnr = row["dPSNR_y"]
    dedges = row["dPSNR_y_edges"]
    if not math.isnan(dpsnr) and not math.isnan(dedges):
        row["feasible_constraint_delta_0p2"] = int((dpsnr >= -float(constraint_delta)) and (dedges >= -float(constraint_delta)))
    else:
        row["feasible_constraint_delta_0p2"] = ""

    for prefix in ["base_mode", "final_mode"]:
        for name in MODE_NAMES:
            row[f"{prefix}_{name}_count"] = _get_num(pred_summary, [f"{prefix}_{name}_count", "mean"])
            row[f"{prefix}_{name}_pct"] = _get_num(pred_summary, [f"{prefix}_{name}_pct", "mean"])

    row["mode_transition_total"] = _get_num(pred_summary, ["mode_transition_total", "mean"])
    for src in MODE_NAMES:
        for dst in MODE_NAMES:
            row[f"mode_transition_{src}_to_{dst}_count"] = _get_num(pred_summary, [f"mode_transition_{src}_to_{dst}_count", "mean"])
            row[f"mode_transition_{src}_to_{dst}_pct"] = _get_num(pred_summary, [f"mode_transition_{src}_to_{dst}_pct", "mean"])

    return row


def main() -> None:
    ap = argparse.ArgumentParser("RD keep/fallback scan for single image")
    ap.add_argument("--image", default="test-img/screen.jpg")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)

    ap.add_argument("--pred_selector", default="lshape", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--flat", type=float, default=8.0)
    ap.add_argument("--ratio", type=float, default=5.0)
    ap.add_argument("--pred_gates", type=float, default=2.0)
    ap.add_argument("--residual_qscale", type=float, default=1.03)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--tau_ref", default="abs", choices=["abs", "dc_ref"])
    ap.add_argument("--constraint_delta", type=float, default=0.2)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--pred_fallback_mode", type=int, default=3, choices=[0, 3])

    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    qualities = list(range(int(args.q_start), int(args.q_end) + 1, int(args.q_step)))
    rows: list[dict] = []

    for keep_flag in [1, 0]:
        for q in qualities:
            run_dir = outdir / f"q{int(q):03d}_keep{int(keep_flag)}"
            print(f"[RUN] Q={q} keep_fallback={keep_flag}")
            row = _run_one_q(
                python_exe=sys.executable,
                repo_root=repo_root,
                image=str(args.image),
                out_runs_dir=run_dir,
                quality=int(q),
                pred_use_keep_fallback=int(keep_flag),
                pred_selector=str(args.pred_selector),
                lshape_t=int(args.lshape_t),
                flat=float(args.flat),
                ratio=float(args.ratio),
                pred_gates=float(args.pred_gates),
                residual_qscale=float(args.residual_qscale),
                tau=float(args.tau),
                tau_ref=str(args.tau_ref),
                adaptive_huffman=int(args.adaptive_huffman),
                pred_fallback_mode=int(args.pred_fallback_mode),
                constraint_delta=float(args.constraint_delta),
            )
            rows.append(row)

    fields = _build_fieldnames()
    _write_csv(outdir / "rd_keepfallback_scan.csv", rows, fields)

    by_q = {}
    for r in rows:
        q = int(r["quality"])
        by_q.setdefault(q, {})
        by_q[q][int(r["pred_use_keep_fallback"])] = r

    compare_rows = []
    for q in sorted(by_q.keys()):
        on = by_q[q].get(1, {})
        off = by_q[q].get(0, {})
        comp = {"quality": q}
        for k in ["dBPP", "dPSNR_y", "dPSNR_y_edges", "bits_dc", "bits_ac_huff", "bits_ac_amp", "pred_sideinfo_bpp", "keep_ratio", "fallback_ratio"]:
            on_v = _to_float(on.get(k))
            off_v = _to_float(off.get(k))
            comp[f"keep1_{k}"] = on_v
            comp[f"keep0_{k}"] = off_v
            comp[f"delta_keep1_minus_keep0_{k}"] = (on_v - off_v) if (not math.isnan(on_v) and not math.isnan(off_v)) else float("nan")
        compare_rows.append(comp)

    compare_fields = sorted({k for r in compare_rows for k in r.keys()}, key=lambda x: (x != "quality", x))
    _write_csv(outdir / "rd_keepfallback_compare_by_q.csv", compare_rows, compare_fields)

    summary = {
        "config": {
            "image": str(args.image),
            "q_start": int(args.q_start),
            "q_end": int(args.q_end),
            "q_step": int(args.q_step),
            "pred_selector": str(args.pred_selector),
            "lshape_t": int(args.lshape_t),
            "flat": float(args.flat),
            "ratio": float(args.ratio),
            "pred_gates": float(args.pred_gates),
            "residual_qscale": float(args.residual_qscale),
            "tau": float(args.tau),
            "tau_ref": str(args.tau_ref),
            "constraint_delta": float(args.constraint_delta),
            "adaptive_huffman": int(args.adaptive_huffman),
            "pred_fallback_mode": int(args.pred_fallback_mode),
            "groups": [1, 0],
        },
        "rows_count": int(len(rows)),
        "scan_csv": str(outdir / "rd_keepfallback_scan.csv"),
        "compare_csv": str(outdir / "rd_keepfallback_compare_by_q.csv"),
        "rows": rows,
        "compare_by_quality": compare_rows,
    }
    with (outdir / "rd_keepfallback_scan_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[OK] wrote", outdir / "rd_keepfallback_scan.csv")
    print("[OK] wrote", outdir / "rd_keepfallback_compare_by_q.csv")
    print("[OK] wrote", outdir / "rd_keepfallback_scan_summary.json")


if __name__ == "__main__":
    main()

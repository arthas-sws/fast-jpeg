from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

MODE_NAMES = ["h", "v", "none"]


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


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _build_fields() -> list[str]:
    fields = [
        "quality",
        "runs_dir",
        "hvn_gate_variant",
        "hvn_predictor_variant",
        "hvn_none_fallback_thresh",
        "hvn_edge_reject_thresh",
        "hvn_edge_consistency_thresh",
        "dBPP",
        "dPSNR_y",
        "dPSNR_y_edges",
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
        "pred_sideinfo_bits",
        "pred_sideinfo_bpp",
        "edge_block_count",
        "edge_block_ratio",
        "edge_mode_h_pct",
        "edge_mode_v_pct",
        "edge_mode_none_pct",
        "edge_pref_h_pct",
        "edge_pref_v_pct",
        "edge_pref_ambiguous_pct",
        "edge_mode_pref_match_pct",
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
    pred_selector: str,
    lshape_t: int,
    pred_gate: float,
    residual_qscale: float,
    adaptive_huffman: int,
    pred_variant: str,
    hvn_gate_variant: str,
    hvn_grad_consist_thresh: float,
    hvn_edge_thresh: float,
    hvn_none_fallback_thresh: float,
    hvn_edge_reject_thresh: float,
    hvn_edge_consistency_thresh: float,
    hvn_predictor_variant: str,
    hvn_linear_clip: float,
    edge_pixel_thresh: float,
    edge_dir_margin: float,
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
        str(pred_variant),
        "--pred_use_keep_fallback",
        "0",
        "--pred_tau",
        "1.0",
        "--pred_dc_gate",
        str(float(pred_gate)),
        "--pred_hv_gate",
        str(float(pred_gate)),
        "--pred_selector",
        str(pred_selector),
        "--lshape_t",
        str(int(lshape_t)),
        "--residual_qscale",
        str(float(residual_qscale)),
        "--hvn_gate_variant",
        str(hvn_gate_variant),
        "--hvn_grad_consist_thresh",
        str(float(hvn_grad_consist_thresh)),
        "--hvn_edge_thresh",
        str(float(hvn_edge_thresh)),
        "--hvn_none_fallback_thresh",
        str(float(hvn_none_fallback_thresh)),
        "--hvn_edge_reject_thresh",
        str(float(hvn_edge_reject_thresh)),
        "--hvn_edge_consistency_thresh",
        str(float(hvn_edge_consistency_thresh)),
        "--hvn_predictor_variant",
        str(hvn_predictor_variant),
        "--hvn_linear_clip",
        str(float(hvn_linear_clip)),
        "--save_first_n",
        "0",
    ]

    env = os.environ.copy()
    env["FASTJPEG_PRED_WRITE_MODEMAP"] = "0"

    subprocess.run(cmd, cwd=str(repo_root), env=env, check=True)

    pvb = _load_json(out_runs_dir / "pred_vs_baseline_summary.json")
    pred_summary = _load_json(out_runs_dir / "pred_dct" / "summary.json")
    edge_stats = _edge_heavy_mode_stats(
        image_path=Path(image),
        mode_map_path=out_runs_dir / "pred_dct" / "final_mode_map_enc.npy",
        edge_pixel_thresh=float(edge_pixel_thresh),
        edge_dir_margin=float(edge_dir_margin),
    )

    row = {
        "quality": int(quality),
        "runs_dir": str(out_runs_dir),
        "hvn_gate_variant": str(hvn_gate_variant),
        "hvn_predictor_variant": str(hvn_predictor_variant),
        "hvn_none_fallback_thresh": float(hvn_none_fallback_thresh),
        "hvn_edge_reject_thresh": float(hvn_edge_reject_thresh),
        "hvn_edge_consistency_thresh": float(hvn_edge_consistency_thresh),
        "dBPP": _get_num(pvb, ["delta_pred_minus_baseline", "dBPP"]),
        "dPSNR_y": _get_num(pvb, ["delta_pred_minus_baseline", "dPSNR_y"]),
        "dPSNR_y_edges": _get_num(pvb, ["delta_pred_minus_baseline", "dPSNR_y_edges"]),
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
        "pred_sideinfo_bits": _get_num(pvb, ["predict", "pred_sideinfo_bits"]),
        "pred_sideinfo_bpp": _get_num(pvb, ["predict", "pred_sideinfo_bpp"]),
        "edge_block_count": edge_stats.get("edge_block_count", float("nan")),
        "edge_block_ratio": edge_stats.get("edge_block_ratio", float("nan")),
        "edge_mode_h_pct": edge_stats.get("edge_mode_h_pct", float("nan")),
        "edge_mode_v_pct": edge_stats.get("edge_mode_v_pct", float("nan")),
        "edge_mode_none_pct": edge_stats.get("edge_mode_none_pct", float("nan")),
        "edge_pref_h_pct": edge_stats.get("edge_pref_h_pct", float("nan")),
        "edge_pref_v_pct": edge_stats.get("edge_pref_v_pct", float("nan")),
        "edge_pref_ambiguous_pct": edge_stats.get("edge_pref_ambiguous_pct", float("nan")),
        "edge_mode_pref_match_pct": edge_stats.get("edge_mode_pref_match_pct", float("nan")),
    }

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


def _sobel_xy_u8(img_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = img_u8.astype(np.float32)
    p = np.pad(a, ((1, 1), (1, 1)), mode="reflect")
    tl = p[:-2, :-2]
    tc = p[:-2, 1:-1]
    tr = p[:-2, 2:]
    ml = p[1:-1, :-2]
    mr = p[1:-1, 2:]
    bl = p[2:, :-2]
    bc = p[2:, 1:-1]
    br = p[2:, 2:]
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    return gx, gy


def _block_reduce_mean(arr: np.ndarray, hb: int, wb: int) -> np.ndarray:
    return arr[: hb * 8, : wb * 8].reshape(hb, 8, wb, 8).mean(axis=(1, 3))


def _edge_heavy_mode_stats(
    *,
    image_path: Path,
    mode_map_path: Path,
    edge_pixel_thresh: float,
    edge_dir_margin: float,
) -> dict:
    if not image_path.exists() or not mode_map_path.exists():
        return {}
    rgb = np.asarray(Image.open(str(image_path)).convert("RGB"), dtype=np.uint8)
    y = (0.299 * rgb[..., 0].astype(np.float32) + 0.587 * rgb[..., 1].astype(np.float32) + 0.114 * rgb[..., 2].astype(np.float32))
    mode_map = np.asarray(np.load(str(mode_map_path)), dtype=np.uint8)
    hb, wb = mode_map.shape
    gx, gy = _sobel_xy_u8(np.clip(y, 0, 255).astype(np.uint8))
    mag = np.sqrt(gx * gx + gy * gy)

    bmag = _block_reduce_mean(mag, hb, wb)
    bgx = _block_reduce_mean(np.abs(gx), hb, wb)
    bgy = _block_reduce_mean(np.abs(gy), hb, wb)

    edge_mask = bmag >= float(edge_pixel_thresh)
    edge_count = int(np.sum(edge_mask))
    total = int(mode_map.size)
    if edge_count <= 0 or total <= 0:
        return {
            "edge_block_count": 0,
            "edge_block_ratio": 0.0,
        }

    mm = mode_map[edge_mask]
    out = {
        "edge_block_count": edge_count,
        "edge_block_ratio": float(100.0 * edge_count / float(total)),
        "edge_mode_h_pct": float(100.0 * np.mean(mm == 1)),
        "edge_mode_v_pct": float(100.0 * np.mean(mm == 2)),
        "edge_mode_none_pct": float(100.0 * np.mean(mm == 3)),
    }

    gx_e = bgx[edge_mask]
    gy_e = bgy[edge_mask]
    prefer_h = gx_e > (1.0 + float(edge_dir_margin)) * gy_e
    prefer_v = gy_e > (1.0 + float(edge_dir_margin)) * gx_e
    ambiguous = ~(prefer_h | prefer_v)
    out["edge_pref_h_pct"] = float(100.0 * np.mean(prefer_h))
    out["edge_pref_v_pct"] = float(100.0 * np.mean(prefer_v))
    out["edge_pref_ambiguous_pct"] = float(100.0 * np.mean(ambiguous))

    directional = prefer_h | prefer_v
    if np.any(directional):
        mm_d = mm[directional]
        ph = prefer_h[directional]
        pv = prefer_v[directional]
        match = (ph & (mm_d == 1)) | (pv & (mm_d == 2))
        out["edge_mode_pref_match_pct"] = float(100.0 * np.mean(match))
    else:
        out["edge_mode_pref_match_pct"] = float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser("RD scan for deterministic hvn_det predictor")
    ap.add_argument("--image", default="test-img/screen.jpg")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)
    ap.add_argument("--pred_selector", default="lshape", choices=["diff", "lshape"])
    ap.add_argument("--lshape_t", type=int, default=3)
    ap.add_argument("--pred_gate", type=float, default=2.0)
    ap.add_argument("--residual_qscale", type=float, default=1.0)
    ap.add_argument("--adaptive_huffman", type=int, default=1, choices=[0, 1])
    ap.add_argument("--pred_variant", default="hvn_det_nostream", choices=["hvn_det", "hvn_det_nostream"])
    ap.add_argument("--hvn_gate_variant", default="ratio", choices=["ratio", "grad_consistency", "edge_sensitive"])
    ap.add_argument("--hvn_grad_consist_thresh", type=float, default=0.15)
    ap.add_argument("--hvn_edge_thresh", type=float, default=2.0)
    ap.add_argument("--hvn_none_fallback_thresh", type=float, default=0.0)
    ap.add_argument("--hvn_edge_reject_thresh", type=float, default=0.0)
    ap.add_argument("--hvn_edge_consistency_thresh", type=float, default=0.15)
    ap.add_argument("--hvn_predictor_variant", default="copy", choices=["copy", "mean", "linear", "grad_clipped"])
    ap.add_argument("--hvn_linear_clip", type=float, default=10.0)
    ap.add_argument("--edge_pixel_thresh", type=float, default=20.0, help="Edge-heavy threshold on block mean Sobel magnitude.")
    ap.add_argument("--edge_dir_margin", type=float, default=0.15, help="Directional confidence margin for edge preference analysis.")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for q in range(int(args.q_start), int(args.q_end) + 1, int(args.q_step)):
        run_dir = outdir / f"q{int(q):03d}"
        print(f"[RUN] Q={q} {args.pred_variant}")
        row = _run_one_q(
            python_exe=sys.executable,
            repo_root=repo_root,
            image=str(args.image),
            out_runs_dir=run_dir,
            quality=int(q),
            pred_selector=str(args.pred_selector),
            lshape_t=int(args.lshape_t),
            pred_gate=float(args.pred_gate),
            residual_qscale=float(args.residual_qscale),
            adaptive_huffman=int(args.adaptive_huffman),
            pred_variant=str(args.pred_variant),
            hvn_gate_variant=str(args.hvn_gate_variant),
            hvn_grad_consist_thresh=float(args.hvn_grad_consist_thresh),
            hvn_edge_thresh=float(args.hvn_edge_thresh),
            hvn_none_fallback_thresh=float(args.hvn_none_fallback_thresh),
            hvn_edge_reject_thresh=float(args.hvn_edge_reject_thresh),
            hvn_edge_consistency_thresh=float(args.hvn_edge_consistency_thresh),
            hvn_predictor_variant=str(args.hvn_predictor_variant),
            hvn_linear_clip=float(args.hvn_linear_clip),
            edge_pixel_thresh=float(args.edge_pixel_thresh),
            edge_dir_margin=float(args.edge_dir_margin),
        )
        rows.append(row)

    fields = _build_fields()
    _write_csv(outdir / "rd_hvn_det_scan.csv", rows, fields)

    summary = {
        "config": {
            "image": str(args.image),
            "q_start": int(args.q_start),
            "q_end": int(args.q_end),
            "q_step": int(args.q_step),
            "pred_selector": str(args.pred_selector),
            "lshape_t": int(args.lshape_t),
            "pred_gate": float(args.pred_gate),
            "residual_qscale": float(args.residual_qscale),
            "adaptive_huffman": int(args.adaptive_huffman),
            "pred_variant": str(args.pred_variant),
            "hvn_gate_variant": str(args.hvn_gate_variant),
            "hvn_grad_consist_thresh": float(args.hvn_grad_consist_thresh),
            "hvn_edge_thresh": float(args.hvn_edge_thresh),
            "hvn_none_fallback_thresh": float(args.hvn_none_fallback_thresh),
            "hvn_edge_reject_thresh": float(args.hvn_edge_reject_thresh),
            "hvn_edge_consistency_thresh": float(args.hvn_edge_consistency_thresh),
            "hvn_predictor_variant": str(args.hvn_predictor_variant),
            "hvn_linear_clip": float(args.hvn_linear_clip),
            "edge_pixel_thresh": float(args.edge_pixel_thresh),
            "edge_dir_margin": float(args.edge_dir_margin),
            "sideinfo": "none",
        },
        "rows_count": int(len(rows)),
        "scan_csv": str(outdir / "rd_hvn_det_scan.csv"),
        "rows": rows,
    }
    with (outdir / "rd_hvn_det_scan_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[OK] wrote", outdir / "rd_hvn_det_scan.csv")
    print("[OK] wrote", outdir / "rd_hvn_det_scan_summary.json")


if __name__ == "__main__":
    main()

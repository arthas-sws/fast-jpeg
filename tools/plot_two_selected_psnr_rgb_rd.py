from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _safe(v):
    try:
        return float(v)
    except Exception:
        return float("nan")


def _read_psnr_rgb(summary_json: Path) -> float:
    if not summary_json.exists():
        return float("nan")
    with summary_json.open("r", encoding="utf-8") as f:
        js = json.load(f)
    return _safe(((js.get("psnr_rgb") or {}).get("mean")))


def _resolve_run_dir(row: pd.Series, fallback_root: Path) -> Path:
    raw = str(row.get("runs_dir", "")).strip()
    if raw:
        p = Path(raw)
        if p.exists():
            return p
    img_name = str(row["image"])
    stem = Path(img_name).stem
    q = int(row["quality"])
    cfg = str(row["config_key"])
    p = fallback_root / cfg / f"q{q:03d}" / stem
    return p


def main() -> None:
    ap = argparse.ArgumentParser("Plot two selected configs on one PSNR_RGB RD chart")
    ap.add_argument("--rows_csv", required=True)
    ap.add_argument("--config_a", required=True)
    ap.add_argument("--config_b", required=True)
    ap.add_argument("--fallback_root", default="outputs/rd_hvn_det_nostream_two_stage_formal/phase2_subset")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.rows_csv)
    df = df[df["config_key"].isin([args.config_a, args.config_b])].copy()
    if df.empty:
        raise RuntimeError("No rows found for selected configs")

    df["quality"] = df["quality"].astype(int)

    fallback_root = Path(args.fallback_root)

    base_rgb = []
    pred_rgb = []
    resolved = []
    for _, row in df.iterrows():
        run_dir = _resolve_run_dir(row, fallback_root)
        resolved.append(str(run_dir))
        base_rgb.append(_read_psnr_rgb(run_dir / "baseline_dct" / "summary.json"))
        pred_rgb.append(_read_psnr_rgb(run_dir / "pred_dct" / "summary.json"))

    df["resolved_runs_dir"] = resolved
    df["base_psnr_rgb"] = base_rgb
    df["pred_psnr_rgb"] = pred_rgb

    # Use absolute bpp from rows (already available).
    df["base_bpp"] = df["base_bpp"].astype(float)
    df["pred_bpp"] = df["pred_bpp"].astype(float)

    q_cfg = (
        df.groupby(["quality", "config_key"], as_index=False)
        .agg(
            base_bpp=("base_bpp", "mean"),
            base_psnr_rgb=("base_psnr_rgb", "mean"),
            pred_bpp=("pred_bpp", "mean"),
            pred_psnr_rgb=("pred_psnr_rgb", "mean"),
        )
    )

    baseline = (
        df.groupby("quality", as_index=False)
        .agg(base_bpp=("base_bpp", "mean"), base_psnr_rgb=("base_psnr_rgb", "mean"))
        .sort_values("base_bpp")
    )

    q_cfg.to_csv(out_dir / "two_configs_psnr_rgb_q_summary.csv", index=False, encoding="utf-8-sig")

    label_map = {
        args.config_a: "edge_sensitive",
        args.config_b: "ratio",
    }

    plt.figure(figsize=(8, 6), dpi=160)
    plt.plot(baseline["base_bpp"], baseline["base_psnr_rgb"], marker="o", linewidth=2.0, label="baseline")

    for cfg in [args.config_a, args.config_b]:
        g = q_cfg[q_cfg["config_key"] == cfg].sort_values("pred_bpp")
        label = label_map.get(cfg, cfg)
        plt.plot(g["pred_bpp"], g["pred_psnr_rgb"], marker="o", linewidth=1.8, label=label)

    plt.xlabel("BPP")
    plt.ylabel("PSNR_RGB (dB)")
    plt.title("PSNR_RGB RD (Q10-Q100, 16 images): edge_sensitive vs ratio")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "psnr_rgb_rd_edge_vs_ratio.png")
    plt.close()

    # Data integrity report
    missing_base = int(pd.isna(df["base_psnr_rgb"]).sum())
    missing_pred = int(pd.isna(df["pred_psnr_rgb"]).sum())
    with (out_dir / "two_configs_psnr_rgb_integrity.txt").open("w", encoding="utf-8") as f:
        f.write(f"rows={len(df)}\n")
        f.write(f"missing_base_psnr_rgb={missing_base}\n")
        f.write(f"missing_pred_psnr_rgb={missing_pred}\n")
        f.write("fallback_root=" + str(fallback_root) + "\n")

    print("[DONE]", out_dir)


if __name__ == "__main__":
    main()

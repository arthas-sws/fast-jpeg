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


def _read_metric(summary_json: Path, key: str) -> float:
    if not summary_json.exists():
        return float("nan")
    with summary_json.open("r", encoding="utf-8") as f:
        js = json.load(f)
    return _safe(((js.get(key) or {}).get("mean")))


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
    return fallback_root / cfg / f"q{q:03d}" / stem


def main() -> None:
    ap = argparse.ArgumentParser("Plot encoding-time comparison for two configs vs baseline")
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
    df["base_bpp"] = df["base_bpp"].astype(float)
    df["pred_bpp"] = df["pred_bpp"].astype(float)

    fallback_root = Path(args.fallback_root)

    base_enc = []
    pred_enc = []
    resolved = []
    for _, row in df.iterrows():
        run_dir = _resolve_run_dir(row, fallback_root)
        resolved.append(str(run_dir))
        base_enc.append(_read_metric(run_dir / "baseline_dct" / "summary.json", "enc_ms"))
        pred_enc.append(_read_metric(run_dir / "pred_dct" / "summary.json", "enc_ms"))

    df["resolved_runs_dir"] = resolved
    df["base_enc_ms"] = base_enc
    df["pred_enc_ms"] = pred_enc

    q_cfg = (
        df.groupby(["quality", "config_key"], as_index=False)
        .agg(
            base_enc_ms=("base_enc_ms", "mean"),
            pred_enc_ms=("pred_enc_ms", "mean"),
            base_bpp=("base_bpp", "mean"),
            pred_bpp=("pred_bpp", "mean"),
        )
    )

    baseline = (
        df.groupby("quality", as_index=False)
        .agg(base_enc_ms=("base_enc_ms", "mean"), base_bpp=("base_bpp", "mean"))
        .sort_values("quality")
    )

    label_map = {
        args.config_a: "edge_sensitive",
        args.config_b: "ratio",
    }

    # Plot 1: Encoding time vs Quality
    plt.figure(figsize=(8, 6), dpi=160)
    plt.plot(baseline["quality"], baseline["base_enc_ms"], marker="o", linewidth=2.0, label="baseline")
    for cfg in [args.config_a, args.config_b]:
        g = q_cfg[q_cfg["config_key"] == cfg].sort_values("quality")
        plt.plot(g["quality"], g["pred_enc_ms"], marker="o", linewidth=1.8, label=label_map.get(cfg, cfg))
    plt.xlabel("Quality (Q)")
    plt.ylabel("Encoding Time (ms)")
    plt.title("Encoding Time vs Q (16 images): baseline vs edge_sensitive vs ratio")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "enc_time_vs_q_edge_vs_ratio.png")
    plt.close()

    # Plot 2: Encoding time vs BPP (absolute)
    plt.figure(figsize=(8, 6), dpi=160)
    b = baseline.sort_values("base_bpp")
    plt.plot(b["base_bpp"], b["base_enc_ms"], marker="o", linewidth=2.0, label="baseline")
    for cfg in [args.config_a, args.config_b]:
        g = q_cfg[q_cfg["config_key"] == cfg].sort_values("pred_bpp")
        plt.plot(g["pred_bpp"], g["pred_enc_ms"], marker="o", linewidth=1.8, label=label_map.get(cfg, cfg))
    plt.xlabel("BPP")
    plt.ylabel("Encoding Time (ms)")
    plt.title("Encoding Time vs BPP (16 images): baseline vs edge_sensitive vs ratio")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "enc_time_vs_bpp_edge_vs_ratio.png")
    plt.close()

    # Delta table by Q
    rows = []
    for cfg in [args.config_a, args.config_b]:
        g = q_cfg[q_cfg["config_key"] == cfg].merge(baseline, on="quality", how="left", suffixes=("", "_bl"))
        g["delta_enc_ms"] = g["pred_enc_ms"] - g["base_enc_ms_bl"]
        g["ratio_enc"] = g["pred_enc_ms"] / g["base_enc_ms_bl"]
        for _, r in g.iterrows():
            rows.append(
                {
                    "config": label_map.get(cfg, cfg),
                    "quality": int(r["quality"]),
                    "baseline_enc_ms": float(r["base_enc_ms_bl"]),
                    "pred_enc_ms": float(r["pred_enc_ms"]),
                    "delta_enc_ms": float(r["delta_enc_ms"]),
                    "ratio_enc": float(r["ratio_enc"]),
                }
            )

    delta_df = pd.DataFrame(rows).sort_values(["config", "quality"])
    delta_df.to_csv(out_dir / "enc_time_delta_vs_baseline_q.csv", index=False, encoding="utf-8-sig")
    q_cfg.to_csv(out_dir / "enc_time_q_summary.csv", index=False, encoding="utf-8-sig")

    missing_base = int(pd.isna(df["base_enc_ms"]).sum())
    missing_pred = int(pd.isna(df["pred_enc_ms"]).sum())
    with (out_dir / "enc_time_integrity.txt").open("w", encoding="utf-8") as f:
        f.write(f"rows={len(df)}\n")
        f.write(f"missing_base_enc_ms={missing_base}\n")
        f.write(f"missing_pred_enc_ms={missing_pred}\n")
        f.write("fallback_root=" + str(fallback_root) + "\n")

    print("[DONE]", out_dir)


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


QUALITIES = [90, 91, 92, 93, 94, 95, 96, 97, 98, 100]
QUALITY_SET = set(QUALITIES)

OUT_DIR = Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_compare_ABCDE")

SOURCES: dict[str, list[Path]] = {
    "A": [
        Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_A/runs"),
        Path("outputs/rd_hvn_det_nostream_stable16_rd_q10_100/runs"),
    ],
    "B": [Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_B/runs")],
    "C": [Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_C/runs")],
    "D": [Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_D/runs")],
    "E": [Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_E/runs")],
}

SELECTED_CONFIG_CSV = Path("outputs/rd_hvn_det_nostream_two_selected_q10_100_check/selected_two_configs.csv")


def collect_strategy(tag: str, roots: list[Path]) -> pd.DataFrame:
    rows: dict[tuple[str, int, str], dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for m in root.rglob("pred_dct/metrics.csv"):
            try:
                rel = m.relative_to(root)
            except Exception:
                continue
            parts = rel.parts
            # <cfg>/qXXX/<img>/pred_dct/metrics.csv
            if len(parts) < 5:
                continue
            cfg = parts[0]
            qstr = parts[1]
            img = parts[2]
            if not qstr.startswith("q"):
                continue
            q = int(qstr[1:])
            if q not in QUALITY_SET:
                continue
            key = (cfg, q, img)
            if key in rows:
                continue
            try:
                df = pd.read_csv(m)
                if df.empty:
                    continue
                r = df.iloc[0]
                rows[key] = {
                    "strategy": tag,
                    "config_key": cfg,
                    "quality": q,
                    "image": img,
                    "bpp": float(r["bpp"]),
                    "psnr_y": float(r["psnr_y"]),
                    "psnr_rgb": float(r["psnr_rgb"]),
                    "enc_ms": float(r["enc_ms"]),
                    "dec_ms": float(r["dec_ms"]),
                    "source_root": str(root),
                }
            except Exception:
                continue
    return pd.DataFrame(list(rows.values()))


def load_selected_configs() -> set[str]:
    if not SELECTED_CONFIG_CSV.exists():
        return set()
    df = pd.read_csv(SELECTED_CONFIG_CSV)
    if "config_key" not in df.columns:
        return set()
    return {str(x) for x in df["config_key"].dropna().tolist()}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_cfgs = load_selected_configs()

    frames = []
    for tag, roots in SOURCES.items():
        df = collect_strategy(tag, roots)
        print(f"{tag} rows={len(df)}")
        frames.append(df)

    all_rows = pd.concat(frames, ignore_index=True)
    if selected_cfgs:
        all_rows = all_rows[all_rows["config_key"].isin(selected_cfgs)].copy()
    all_rows.to_csv(OUT_DIR / "all_case_metrics_ABCDE.csv", index=False, encoding="utf-8-sig")

    agg = (
        all_rows.groupby(["strategy", "quality"], as_index=False)
        .agg(
            mean_bpp=("bpp", "mean"),
            mean_psnr_y=("psnr_y", "mean"),
            mean_psnr_rgb=("psnr_rgb", "mean"),
            mean_enc_ms=("enc_ms", "mean"),
            mean_dec_ms=("dec_ms", "mean"),
            n=("image", "count"),
        )
    )
    agg.to_csv(OUT_DIR / "agg_strategy_quality_ABCDE.csv", index=False, encoding="utf-8-sig")

    agg_gt1 = agg[agg["mean_bpp"] > 1.0].copy().sort_values(["strategy", "quality"])
    agg_gt1.to_csv(OUT_DIR / "agg_strategy_quality_bpp_gt1_ABCDE.csv", index=False, encoding="utf-8-sig")

    a_q = agg_gt1[agg_gt1["strategy"] == "A"][
        ["quality", "mean_bpp", "mean_psnr_y", "mean_psnr_rgb", "mean_enc_ms", "mean_dec_ms"]
    ].rename(
        columns={
            "mean_bpp": "A_bpp",
            "mean_psnr_y": "A_psnr_y",
            "mean_psnr_rgb": "A_psnr_rgb",
            "mean_enc_ms": "A_enc_ms",
            "mean_dec_ms": "A_dec_ms",
        }
    )

    cand_rows = []
    for s in ["B", "C", "D", "E"]:
        s_q = agg_gt1[agg_gt1["strategy"] == s][
            ["quality", "mean_bpp", "mean_psnr_y", "mean_psnr_rgb", "mean_enc_ms", "mean_dec_ms"]
        ].rename(
            columns={
                "mean_bpp": "S_bpp",
                "mean_psnr_y": "S_psnr_y",
                "mean_psnr_rgb": "S_psnr_rgb",
                "mean_enc_ms": "S_enc_ms",
                "mean_dec_ms": "S_dec_ms",
            }
        )
        m = s_q.merge(a_q, on="quality", how="inner")
        if m.empty:
            continue
        cand_rows.append(
            {
                "strategy": s,
                "n_q": int(len(m)),
                "mean_dBPP_vs_A": float((m["S_bpp"] - m["A_bpp"]).mean()),
                "mean_dPSNRY_vs_A": float((m["S_psnr_y"] - m["A_psnr_y"]).mean()),
                "mean_dPSNRRGB_vs_A": float((m["S_psnr_rgb"] - m["A_psnr_rgb"]).mean()),
                "mean_dEnc_ms_vs_A": float((m["S_enc_ms"] - m["A_enc_ms"]).mean()),
                "mean_dDec_ms_vs_A": float((m["S_dec_ms"] - m["A_dec_ms"]).mean()),
                "nonworse_rate_y_vs_A": float(((m["S_bpp"] <= m["A_bpp"]) & (m["S_psnr_y"] >= m["A_psnr_y"])).mean()),
                "nonworse_rate_rgb_vs_A": float(((m["S_bpp"] <= m["A_bpp"]) & (m["S_psnr_rgb"] >= m["A_psnr_rgb"])).mean()),
            }
        )

    cand = pd.DataFrame(cand_rows)
    if cand.empty:
        raise RuntimeError("No comparable B/C/D/E points vs A after bpp>1 filter")

    cand_sorted = cand.sort_values(
        ["nonworse_rate_y_vs_A", "mean_dBPP_vs_A", "mean_dPSNRY_vs_A"],
        ascending=[False, True, False],
    ).reset_index(drop=True)
    best = cand_sorted.iloc[0]
    best_strategy = str(best["strategy"])
    cand_sorted.to_csv(OUT_DIR / "strategy_vs_A_summary_bpp_gt1.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "best_strategy_bpp_gt1.txt").write_text(best_strategy + "\n", encoding="utf-8")

    order = ["A", "B", "C", "D", "E"]
    colors = {
        "A": "#222222",
        "B": "#1f77b4",
        "C": "#2ca02c",
        "D": "#d62728",
        "E": "#ff7f0e",
    }

    for ycol, fname, ylabel in [
        ("mean_psnr_y", "rd_psnr_y_ABCDE_bpp_gt1.png", "PSNR_Y (dB)"),
        ("mean_psnr_rgb", "rd_psnr_rgb_ABCDE_bpp_gt1.png", "PSNR_RGB (dB)"),
    ]:
        plt.figure(figsize=(8, 6), dpi=160)
        for s in order:
            g = agg_gt1[agg_gt1["strategy"] == s].sort_values("mean_bpp")
            if g.empty:
                continue
            plt.plot(g["mean_bpp"], g[ycol], marker="o", linewidth=1.8, label=s, color=colors[s])
        plt.xlabel("BPP")
        plt.ylabel(ylabel)
        plt.title("A-E RD Comparison (mean BPP > 1)")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / fname)
        plt.close()

    for ycol, fname, ylabel in [
        ("mean_psnr_y", "rd_best_vs_A_psnr_y_bpp_gt1.png", "PSNR_Y (dB)"),
        ("mean_psnr_rgb", "rd_best_vs_A_psnr_rgb_bpp_gt1.png", "PSNR_RGB (dB)"),
    ]:
        plt.figure(figsize=(8, 6), dpi=160)
        for s in ["A", best_strategy]:
            g = agg_gt1[agg_gt1["strategy"] == s].sort_values("mean_bpp")
            if g.empty:
                continue
            plt.plot(g["mean_bpp"], g[ycol], marker="o", linewidth=2.0, label=s, color=colors.get(s, None))
        plt.xlabel("BPP")
        plt.ylabel(ylabel)
        plt.title(f"Best ({best_strategy}) vs A (mean BPP > 1)")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / fname)
        plt.close()

    time_df = agg_gt1[agg_gt1["strategy"].isin(["A", best_strategy])].copy().sort_values(["strategy", "quality"])
    time_df.to_csv(OUT_DIR / "time_best_vs_A_bpp_gt1.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 6), dpi=160)
    for s, col in [("A", "#222222"), (best_strategy, "#2ca02c")]:
        g = time_df[time_df["strategy"] == s].sort_values("quality")
        if g.empty:
            continue
        plt.plot(g["quality"], g["mean_enc_ms"], marker="o", linewidth=1.8, label=f"{s} enc_ms", color=col)
        plt.plot(g["quality"], g["mean_dec_ms"], marker="s", linewidth=1.6, linestyle="--", label=f"{s} dec_ms", color=col)
    plt.xlabel("Quality")
    plt.ylabel("Time (ms)")
    plt.title(f"Encode/Decode Time: Best ({best_strategy}) vs A (BPP>1)")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "time_best_vs_A_bpp_gt1.png")
    plt.close()

    lines = [
        "# A-E Comparison (BPP > 1)",
        "",
        f"- Best strategy: **{best_strategy}**",
        "- A is used as reference strategy in this report.",
        "",
        "## Strategy-vs-A (BPP>1)",
        "",
        cand_sorted.to_string(index=False),
    ]
    (OUT_DIR / "final_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("best_strategy", best_strategy)
    print("out_dir", OUT_DIR)
    print(cand_sorted.to_string(index=False))


if __name__ == "__main__":
    main()

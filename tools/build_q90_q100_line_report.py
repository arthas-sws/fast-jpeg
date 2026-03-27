from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


QUALITIES = [90, 91, 92, 93, 94, 95, 96, 97, 98, 100]
QUALITY_SET = set(QUALITIES)

SELECTED_CONFIG_CSV = Path("outputs/rd_hvn_det_nostream_two_selected_q10_100_check/selected_two_configs.csv")

# Roots used to complete missing A entries due historical reuse.
A_ROOTS = [
    Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_A/runs"),
    Path("outputs/rd_hvn_det_nostream_stable16_rd_q10_100/runs"),
]
C_ROOTS = [Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_C/runs")]

OUT_DIR = Path("outputs/rd_q90_q100_perf_line_report")


def load_selected_configs() -> list[str]:
    df = pd.read_csv(SELECTED_CONFIG_CSV)
    cfgs = [str(x) for x in df["config_key"].dropna().tolist()]
    if len(cfgs) != 2:
        raise RuntimeError(f"Expected 2 selected configs, got {len(cfgs)}")
    return cfgs


def parse_pred_metrics(roots: list[Path], selected_cfgs: set[str], tag: str) -> pd.DataFrame:
    rows: dict[tuple[str, int, str], dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("pred_dct/metrics.csv"):
            try:
                rel = p.relative_to(root)
            except Exception:
                continue
            parts = rel.parts
            # <config_key>/qXXX/<image>/pred_dct/metrics.csv
            if len(parts) < 5:
                continue
            cfg, qstr, img = parts[0], parts[1], parts[2]
            if cfg not in selected_cfgs:
                continue
            if not qstr.startswith("q"):
                continue
            q = int(qstr[1:])
            if q not in QUALITY_SET:
                continue
            key = (cfg, q, img)
            if key in rows:
                continue
            m = pd.read_csv(p)
            if m.empty:
                continue
            r = m.iloc[0]
            rows[key] = {
                "scheme": tag,
                "config_key": cfg,
                "quality": q,
                "image": img,
                "bpp": float(r["bpp"]),
                "psnr_rgb": float(r["psnr_rgb"]),
                "psnr_y": float(r["psnr_y"]),
                "enc_ms": float(r["enc_ms"]),
                "dec_ms": float(r["dec_ms"]),
            }
    return pd.DataFrame(list(rows.values()))


def parse_baseline_metrics(roots: list[Path], selected_cfgs: set[str]) -> pd.DataFrame:
    # baseline_dct should be config-independent; dedupe by (quality, image)
    rows: dict[tuple[int, str], dict] = {}
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("baseline_dct/metrics.csv"):
            try:
                rel = p.relative_to(root)
            except Exception:
                continue
            parts = rel.parts
            if len(parts) < 5:
                continue
            cfg, qstr, img = parts[0], parts[1], parts[2]
            if cfg not in selected_cfgs:
                continue
            if not qstr.startswith("q"):
                continue
            q = int(qstr[1:])
            if q not in QUALITY_SET:
                continue
            key = (q, img)
            if key in rows:
                continue
            m = pd.read_csv(p)
            if m.empty:
                continue
            r = m.iloc[0]
            rows[key] = {
                "scheme": "JPEG_STD",
                "quality": q,
                "image": img,
                "bpp": float(r["bpp"]),
                "psnr_rgb": float(r["psnr_rgb"]),
                "psnr_y": float(r["psnr_y"]),
                "enc_ms": float(r["enc_ms"]),
                "dec_ms": float(r["dec_ms"]),
            }
    return pd.DataFrame(list(rows.values()))


def agg_quality(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    return (
        df.groupby(group_cols, as_index=False)
        .agg(
            mean_bpp=("bpp", "mean"),
            mean_psnr_rgb=("psnr_rgb", "mean"),
            mean_psnr_y=("psnr_y", "mean"),
            mean_enc_ms=("enc_ms", "mean"),
            mean_dec_ms=("dec_ms", "mean"),
            n=("image", "count"),
        )
        .sort_values(group_cols)
    )


def plot_rd_three(three_df: pd.DataFrame, out_dir: Path) -> None:
    colors = {"JPEG_STD": "#222222", "A": "#1f77b4", "C": "#2ca02c"}
    for ycol, name, ylabel in [
        ("mean_psnr_rgb", "rd_psnr_rgb_three.png", "PSNR_RGB (dB)"),
        ("mean_psnr_y", "rd_psnr_y_three.png", "PSNR_Y (dB)"),
    ]:
        plt.figure(figsize=(8, 6), dpi=160)
        for s in ["JPEG_STD", "A", "C"]:
            g = three_df[three_df["scheme"] == s].sort_values("mean_bpp")
            if g.empty:
                continue
            plt.plot(g["mean_bpp"], g[ycol], marker="o", linewidth=2.0, label=s, color=colors[s])
        plt.xlabel("BPP")
        plt.ylabel(ylabel)
        plt.title("Q90-Q100 RD Comparison")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / name)
        plt.close()


def plot_time_three(three_df: pd.DataFrame, out_dir: Path) -> None:
    colors = {"JPEG_STD": "#222222", "A": "#1f77b4", "C": "#2ca02c"}
    plt.figure(figsize=(9, 6), dpi=160)
    for s in ["JPEG_STD", "A", "C"]:
        g = three_df[three_df["scheme"] == s].sort_values("quality")
        if g.empty:
            continue
        plt.plot(g["quality"], g["mean_enc_ms"], marker="o", linewidth=1.8, label=f"{s} enc_ms", color=colors[s])
        plt.plot(g["quality"], g["mean_dec_ms"], marker="s", linewidth=1.6, linestyle="--", label=f"{s} dec_ms", color=colors[s])
    plt.xlabel("Quality")
    plt.ylabel("Time (ms)")
    plt.title("Q90-Q100 Encode/Decode Time Comparison")
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "time_three_quality.png")
    plt.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_cfgs = set(load_selected_configs())

    a_raw = parse_pred_metrics(A_ROOTS, selected_cfgs, "A")
    c_raw = parse_pred_metrics(C_ROOTS, selected_cfgs, "C")
    base_raw = parse_baseline_metrics(A_ROOTS + C_ROOTS, selected_cfgs)

    if len(base_raw) != 160:
        print(f"[WARN] baseline expected 160 rows, got {len(base_raw)}")
    if len(a_raw) != 320:
        print(f"[WARN] A expected 320 rows, got {len(a_raw)}")
    if len(c_raw) != 320:
        print(f"[WARN] C expected 320 rows, got {len(c_raw)}")

    a_raw.to_csv(OUT_DIR / "A_raw_cases.csv", index=False, encoding="utf-8-sig")
    c_raw.to_csv(OUT_DIR / "C_raw_cases.csv", index=False, encoding="utf-8-sig")
    base_raw.to_csv(OUT_DIR / "JPEG_STD_raw_cases.csv", index=False, encoding="utf-8-sig")

    # Per-config summaries for A/C
    a_cfg_q = agg_quality(a_raw, ["config_key", "quality"])
    c_cfg_q = agg_quality(c_raw, ["config_key", "quality"])
    a_cfg_q.to_csv(OUT_DIR / "A_config_quality_summary.csv", index=False, encoding="utf-8-sig")
    c_cfg_q.to_csv(OUT_DIR / "C_config_quality_summary.csv", index=False, encoding="utf-8-sig")

    # Three-scheme view: JPEG_STD vs A(avg of 2 configs) vs C(avg of 2 configs)
    a_three = agg_quality(a_raw, ["quality"])
    a_three.insert(0, "scheme", "A")
    c_three = agg_quality(c_raw, ["quality"])
    c_three.insert(0, "scheme", "C")
    base_three = agg_quality(base_raw, ["quality"])
    base_three.insert(0, "scheme", "JPEG_STD")

    three = pd.concat([base_three, a_three, c_three], ignore_index=True).sort_values(["scheme", "quality"])
    three.to_csv(OUT_DIR / "three_scheme_quality_summary.csv", index=False, encoding="utf-8-sig")

    # Delta vs JPEG_STD by quality
    ref = base_three[["quality", "mean_bpp", "mean_psnr_rgb", "mean_psnr_y", "mean_enc_ms", "mean_dec_ms"]].rename(
        columns={
            "mean_bpp": "ref_bpp",
            "mean_psnr_rgb": "ref_psnr_rgb",
            "mean_psnr_y": "ref_psnr_y",
            "mean_enc_ms": "ref_enc_ms",
            "mean_dec_ms": "ref_dec_ms",
        }
    )
    rows = []
    for s, s_df in [("A", a_three), ("C", c_three)]:
        m = s_df.merge(ref, on="quality", how="inner")
        m["scheme"] = s
        m["d_bpp_vs_std"] = m["mean_bpp"] - m["ref_bpp"]
        m["d_psnr_rgb_vs_std"] = m["mean_psnr_rgb"] - m["ref_psnr_rgb"]
        m["d_psnr_y_vs_std"] = m["mean_psnr_y"] - m["ref_psnr_y"]
        m["d_enc_ms_vs_std"] = m["mean_enc_ms"] - m["ref_enc_ms"]
        m["d_dec_ms_vs_std"] = m["mean_dec_ms"] - m["ref_dec_ms"]
        rows.append(m)
    delta = pd.concat(rows, ignore_index=True)
    delta.to_csv(OUT_DIR / "delta_vs_JPEG_STD_quality.csv", index=False, encoding="utf-8-sig")

    # Plots
    plot_rd_three(three, OUT_DIR)
    plot_time_three(three, OUT_DIR)

    # Excel workbook
    xlsx = OUT_DIR / "Q90_Q100_three_scheme_compare.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        three.to_excel(w, index=False, sheet_name="three_scheme_quality")
        delta.to_excel(w, index=False, sheet_name="delta_vs_std")
        a_cfg_q.to_excel(w, index=False, sheet_name="A_config_quality")
        c_cfg_q.to_excel(w, index=False, sheet_name="C_config_quality")
        base_raw.to_excel(w, index=False, sheet_name="JPEG_STD_raw")
        a_raw.to_excel(w, index=False, sheet_name="A_raw")
        c_raw.to_excel(w, index=False, sheet_name="C_raw")

    md = [
        "# Q90-Q100 Performance Line Report",
        "",
        "Scope:",
        "- JPEG standard pipeline (baseline_dct)",
        "- Scheme A (ratio/edge_sensitive configs)",
        "- Scheme C (ratio/edge_sensitive configs)",
        "- Metrics: BPP, PSNR_RGB, PSNR_Y, enc_ms, dec_ms",
        "",
        "Main files:",
        "- three_scheme_quality_summary.csv",
        "- delta_vs_JPEG_STD_quality.csv",
        "- Q90_Q100_three_scheme_compare.xlsx",
        "",
        "Plots:",
        "- rd_psnr_rgb_three.png",
        "- rd_psnr_y_three.png",
        "- time_three_quality.png",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(md), encoding="utf-8")

    print(f"[DONE] report folder: {OUT_DIR}")
    print(f"[DONE] excel: {xlsx}")


if __name__ == "__main__":
    main()

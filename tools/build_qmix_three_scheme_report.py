from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# User-requested sequence deduplicated to unique Q values.
QUALITIES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]
QUALITY_SET = set(QUALITIES)

SELECTED_CONFIG_CSV = Path("outputs/rd_hvn_det_nostream_two_selected_q10_100_check/selected_two_configs.csv")

A_ROOTS = [
    Path("outputs/rd_hvn_det_nostream_two_selected_q10_100plus91_100_A/runs"),
    Path("outputs/rd_hvn_det_nostream_two_selected_q40_80_A/runs"),
    Path("outputs/rd_hvn_det_nostream_stable16_rd_q10_100/runs"),
    Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_A/runs"),
]
C_ROOTS = [
    Path("outputs/rd_hvn_det_nostream_two_selected_q10_100plus91_100_C/runs"),
    Path("outputs/rd_hvn_det_nostream_two_selected_q90_100_10pts_C/runs"),
]

OUT_DIR = Path("outputs/rd_qmix_q10_100plus91_100_three_scheme_report")


def load_selected_configs() -> list[str]:
    df = pd.read_csv(SELECTED_CONFIG_CSV)
    cfgs = [str(x) for x in df["config_key"].dropna().tolist()]
    if len(cfgs) != 2:
        raise RuntimeError(f"Expected 2 selected configs, got {len(cfgs)}")
    return cfgs


def parse_metrics(roots: list[Path], selected_cfgs: set[str], scheme: str, baseline: bool) -> pd.DataFrame:
    rows: dict[tuple, dict] = {}
    sub = "baseline_dct/metrics.csv" if baseline else "pred_dct/metrics.csv"
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob(sub):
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
            key = (q, img) if baseline else (cfg, q, img)
            if key in rows:
                continue
            df = pd.read_csv(p)
            if df.empty:
                continue
            r = df.iloc[0]
            base_row = {
                "scheme": scheme,
                "quality": q,
                "image": img,
                "bpp": float(r["bpp"]),
                "psnr_rgb": float(r["psnr_rgb"]),
                "psnr_y": float(r["psnr_y"]),
                "enc_ms": float(r["enc_ms"]),
                "dec_ms": float(r["dec_ms"]),
            }
            if baseline:
                rows[key] = base_row
            else:
                rows[key] = {"config_key": cfg, **base_row}
    return pd.DataFrame(list(rows.values()))


def expand_baseline_to_configs(std_raw: pd.DataFrame, selected_cfgs: set[str]) -> pd.DataFrame:
    if std_raw.empty:
        return std_raw
    rows = []
    for cfg in sorted(selected_cfgs):
        t = std_raw.copy()
        t["config_key"] = cfg
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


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


def plot_rd(df: pd.DataFrame, out_png: Path, y_col: str, y_label: str, title: str) -> None:
    colors = {"JPEG_STD": "#222222", "A": "#1f77b4", "C": "#2ca02c"}
    plt.figure(figsize=(8, 6), dpi=160)
    for s in ["JPEG_STD", "A", "C"]:
        g = df[df["scheme"] == s].sort_values("mean_bpp")
        if g.empty:
            continue
        plt.plot(g["mean_bpp"], g[y_col], marker="o", linewidth=2.0, label=s, color=colors[s])
    plt.xlabel("BPP")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def plot_time(df: pd.DataFrame, out_png: Path, title: str) -> None:
    colors = {"JPEG_STD": "#222222", "A": "#1f77b4", "C": "#2ca02c"}
    plt.figure(figsize=(9, 6), dpi=160)
    for s in ["JPEG_STD", "A", "C"]:
        g = df[df["scheme"] == s].sort_values("quality")
        if g.empty:
            continue
        plt.plot(g["quality"], g["mean_enc_ms"], marker="o", linewidth=1.8, label=f"{s} enc_ms", color=colors[s])
        plt.plot(g["quality"], g["mean_dec_ms"], marker="s", linewidth=1.6, linestyle="--", label=f"{s} dec_ms", color=colors[s])
    plt.xlabel("Quality")
    plt.ylabel("Time (ms)")
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_cfgs = set(load_selected_configs())

    a_raw = parse_metrics(A_ROOTS, selected_cfgs, "A", baseline=False)
    c_raw = parse_metrics(C_ROOTS, selected_cfgs, "C", baseline=False)
    std_raw_base = parse_metrics(A_ROOTS + C_ROOTS, selected_cfgs, "JPEG_STD", baseline=True)
    std_raw = expand_baseline_to_configs(std_raw_base, selected_cfgs)

    # strict sanity for requested scope
    expected_ac = len(selected_cfgs) * len(QUALITIES) * 16
    if len(a_raw) != expected_ac:
        print(f"[WARN] A rows={len(a_raw)} expected={expected_ac}")
    if len(c_raw) != expected_ac:
        print(f"[WARN] C rows={len(c_raw)} expected={expected_ac}")
    if len(std_raw) != expected_ac:
        print(f"[WARN] JPEG_STD rows={len(std_raw)} expected={expected_ac}")

    a_raw.to_csv(OUT_DIR / "A_raw_cases.csv", index=False, encoding="utf-8-sig")
    c_raw.to_csv(OUT_DIR / "C_raw_cases.csv", index=False, encoding="utf-8-sig")
    std_raw.to_csv(OUT_DIR / "JPEG_STD_raw_cases.csv", index=False, encoding="utf-8-sig")

    a_cfg_q = agg_quality(a_raw, ["config_key", "quality"])
    c_cfg_q = agg_quality(c_raw, ["config_key", "quality"])
    std_cfg_q = agg_quality(std_raw, ["config_key", "quality"])

    a_cfg_q.to_csv(OUT_DIR / "A_config_quality_summary.csv", index=False, encoding="utf-8-sig")
    c_cfg_q.to_csv(OUT_DIR / "C_config_quality_summary.csv", index=False, encoding="utf-8-sig")
    std_cfg_q.to_csv(OUT_DIR / "JPEG_STD_config_quality_summary.csv", index=False, encoding="utf-8-sig")

    # average across two configs for top-line curves
    a_three = agg_quality(a_raw, ["quality"])
    a_three.insert(0, "scheme", "A")
    c_three = agg_quality(c_raw, ["quality"])
    c_three.insert(0, "scheme", "C")
    std_three = agg_quality(std_raw, ["quality"])
    std_three.insert(0, "scheme", "JPEG_STD")

    three = pd.concat([std_three, a_three, c_three], ignore_index=True).sort_values(["scheme", "quality"])
    three.to_csv(OUT_DIR / "three_scheme_quality_summary.csv", index=False, encoding="utf-8-sig")

    # delta vs JPEG_STD by quality
    ref = std_three[["quality", "mean_bpp", "mean_psnr_rgb", "mean_psnr_y", "mean_enc_ms", "mean_dec_ms"]].rename(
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
    delta = pd.concat(rows, ignore_index=True).sort_values(["scheme", "quality"])
    delta.to_csv(OUT_DIR / "delta_vs_JPEG_STD_quality.csv", index=False, encoding="utf-8-sig")

    # plots (top-line)
    plot_rd(three, OUT_DIR / "rd_psnr_rgb_three.png", "mean_psnr_rgb", "PSNR_RGB (dB)", "Q-mix RD: JPEG_STD vs A vs C")
    plot_rd(three, OUT_DIR / "rd_psnr_y_three.png", "mean_psnr_y", "PSNR_Y (dB)", "Q-mix RD(Y): JPEG_STD vs A vs C")
    plot_time(three, OUT_DIR / "time_three_quality.png", "Q-mix Time: JPEG_STD vs A vs C")

    # per-config RD plots
    for cfg in sorted(selected_cfgs):
        cfg_df = pd.concat(
            [
                std_cfg_q[std_cfg_q["config_key"] == cfg].assign(scheme="JPEG_STD"),
                a_cfg_q[a_cfg_q["config_key"] == cfg].assign(scheme="A"),
                c_cfg_q[c_cfg_q["config_key"] == cfg].assign(scheme="C"),
            ],
            ignore_index=True,
        )
        safe = "ratio" if "gate_ratio__pred_copy" in cfg else "edge_sensitive"
        plot_rd(cfg_df, OUT_DIR / f"rd_psnr_rgb_{safe}.png", "mean_psnr_rgb", "PSNR_RGB (dB)", f"{safe}: JPEG_STD vs A vs C")
        plot_rd(cfg_df, OUT_DIR / f"rd_psnr_y_{safe}.png", "mean_psnr_y", "PSNR_Y (dB)", f"{safe}: JPEG_STD vs A vs C")
        plot_time(cfg_df, OUT_DIR / f"time_{safe}.png", f"{safe}: JPEG_STD vs A vs C")

    xlsx = OUT_DIR / "Qmix_three_scheme_compare.xlsx"
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        three.to_excel(w, index=False, sheet_name="three_scheme_quality")
        delta.to_excel(w, index=False, sheet_name="delta_vs_std")
        std_cfg_q.to_excel(w, index=False, sheet_name="std_cfg_quality")
        a_cfg_q.to_excel(w, index=False, sheet_name="A_cfg_quality")
        c_cfg_q.to_excel(w, index=False, sheet_name="C_cfg_quality")
        std_raw.to_excel(w, index=False, sheet_name="std_raw")
        a_raw.to_excel(w, index=False, sheet_name="A_raw")
        c_raw.to_excel(w, index=False, sheet_name="C_raw")

    (OUT_DIR / "README.md").write_text(
        "\n".join(
            [
                "# Q-mix Report (JPEG_STD vs A vs C)",
                "",
                "Requested Q list (unique): " + ",".join(str(q) for q in QUALITIES),
                "Main summary CSV: three_scheme_quality_summary.csv",
                "Comparison XLSX: Qmix_three_scheme_compare.xlsx",
                "Top-line plots: rd_psnr_rgb_three.png, rd_psnr_y_three.png, time_three_quality.png",
                "Per-config plots: ratio/* and edge_sensitive/* png files",
            ]
        ),
        encoding="utf-8",
    )

    print(f"[DONE] out_dir={OUT_DIR}")
    print(f"[DONE] xlsx={xlsx}")


if __name__ == "__main__":
    main()

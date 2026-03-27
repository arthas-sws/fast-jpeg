import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _slugify(label: str) -> str:
    out = []
    for ch in label.strip().lower():
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    slug = "".join(out)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "combo"


REQ_COLS = [
    "quality",
    "runs_dir",
    "dBPP",
    "dPSNR_y",
    "dPSNR_y_edges",
    "d_bits_dc",
    "d_bits_ac_huff",
    "d_bits_ac_amp",
    "final_mode_mismatch_rate",
    "pred_sideinfo_bits",
]


def _safe_float(v) -> float:
    try:
        if v is None:
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def _ensure_quality_grid(df: pd.DataFrame, q_start: int, q_end: int, q_step: int) -> pd.DataFrame:
    q_values = list(range(q_start, q_end + 1, q_step))
    return df[df["quality"].isin(q_values)].copy()


def _parse_combo_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Invalid --combo_csv spec: {spec}. Expected label=path")
    label, path = spec.split("=", 1)
    label = label.strip()
    csv_path = Path(path.strip())
    if not label:
        raise ValueError(f"Empty label in --combo_csv spec: {spec}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found for combo '{label}': {csv_path}")
    return label, csv_path


def _load_combo_frames(combo_specs: list[str], q_start: int, q_end: int, q_step: int) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for spec in combo_specs:
        label, csv_path = _parse_combo_spec(spec)
        df = pd.read_csv(csv_path)
        for col in REQ_COLS:
            if col not in df.columns:
                raise ValueError(f"Missing required column '{col}' in {csv_path}")
        df = _ensure_quality_grid(df, q_start, q_end, q_step)
        df = df.copy()
        df["combo"] = label
        frames.append(df)
    if not frames:
        raise ValueError("No combo CSVs loaded")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["combo", "quality"]).reset_index(drop=True)
    return out


def _sort_for_rd(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["combo", "dBPP"], ascending=[True, True]).copy()


def _sign_flip_count(series: pd.Series) -> int:
    vals = series.fillna(0.0).to_list()
    flips = 0
    prev = 0
    for v in vals:
        cur = 1 if v > 0 else (-1 if v < 0 else 0)
        if prev != 0 and cur != 0 and cur != prev:
            flips += 1
        if cur != 0:
            prev = cur
    return int(flips)


def _build_stability_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for combo, g in df.groupby("combo", sort=False):
        g = g.sort_values("quality")
        row = {
            "combo": combo,
            "mean_dBPP": float(g["dBPP"].mean()),
            "std_dBPP": float(g["dBPP"].std(ddof=0)),
            "mean_dPSNR_y": float(g["dPSNR_y"].mean()),
            "std_dPSNR_y": float(g["dPSNR_y"].std(ddof=0)),
            "mean_dPSNR_y_edges": float(g["dPSNR_y_edges"].mean()),
            "std_dPSNR_y_edges": float(g["dPSNR_y_edges"].std(ddof=0)),
            "mean_d_bits_dc": float(g["d_bits_dc"].mean()),
            "mean_d_bits_ac_huff": float(g["d_bits_ac_huff"].mean()),
            "mean_d_bits_ac_amp": float(g["d_bits_ac_amp"].mean()),
            "sign_flip_dBPP": _sign_flip_count(g["dBPP"]),
            "sign_flip_dPSNR_y": _sign_flip_count(g["dPSNR_y"]),
            "sign_flip_dPSNR_y_edges": _sign_flip_count(g["dPSNR_y_edges"]),
            "max_mismatch_rate": float(g["final_mode_mismatch_rate"].max()),
            "max_sideinfo_bits": float(g["pred_sideinfo_bits"].max()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def _enrich_absolute_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Load absolute baseline/predict RD values from per-Q summary JSONs."""
    out = df.copy()
    abs_cols = [
        "base_bpp",
        "base_psnr_rgb",
        "base_psnr_y",
        "base_psnr_y_edges",
        "pred_bpp",
        "pred_psnr_rgb",
        "pred_psnr_y",
        "pred_psnr_y_edges",
    ]
    for c in abs_cols:
        out[c] = float("nan")

    for idx, row in out.iterrows():
        try:
            summary_path = Path(str(row["runs_dir"])) / "pred_vs_baseline_summary.json"
            if not summary_path.exists():
                continue
            with summary_path.open("r", encoding="utf-8") as f:
                pvb = json.load(f)

            base = pvb.get("baseline", {}) if isinstance(pvb, dict) else {}
            pred = pvb.get("predict", {}) if isinstance(pvb, dict) else {}

            out.at[idx, "base_bpp"] = _safe_float(base.get("bpp"))
            out.at[idx, "base_psnr_y"] = _safe_float(base.get("psnr_y"))
            out.at[idx, "base_psnr_y_edges"] = _safe_float(base.get("psnr_y_edges"))
            out.at[idx, "pred_bpp"] = _safe_float(pred.get("bpp"))
            out.at[idx, "pred_psnr_y"] = _safe_float(pred.get("psnr_y"))
            out.at[idx, "pred_psnr_y_edges"] = _safe_float(pred.get("psnr_y_edges"))

            # PSNR_RGB is recorded in per-run summary files.
            base_sum = Path(str(row["runs_dir"])) / "baseline_dct" / "summary.json"
            pred_sum = Path(str(row["runs_dir"])) / "pred_dct" / "summary.json"
            if base_sum.exists():
                with base_sum.open("r", encoding="utf-8") as f:
                    bjs = json.load(f)
                out.at[idx, "base_psnr_rgb"] = _safe_float(((bjs.get("psnr_rgb") or {}).get("mean")))
            if pred_sum.exists():
                with pred_sum.open("r", encoding="utf-8") as f:
                    pjs = json.load(f)
                out.at[idx, "pred_psnr_rgb"] = _safe_float(((pjs.get("psnr_rgb") or {}).get("mean")))
        except Exception:
            continue

    return out


def plot_rd(df: pd.DataFrame, y_col: str, y_label: str, out_path: Path, title: str) -> None:
    plt.figure(figsize=(8, 6), dpi=150)
    for combo, g in df.groupby("combo", sort=False):
        g = _sort_for_rd(g)
        plt.plot(g["dBPP"], g[y_col], marker="o", linewidth=1.8, markersize=4.5, label=combo)
    plt.xlabel("dBPP (pred - baseline)")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_rd_vs_baseline_per_combo(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate one baseline-relative RD figure per combo for easier pairwise comparison."""
    for combo, g in df.groupby("combo", sort=False):
        g = _sort_for_rd(g)
        slug = _slugify(str(combo))

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150, sharex=True)

        # Baseline in delta space is always the origin.
        for ax, y_col, y_label in [
            (axes[0], "dPSNR_y", "dPSNR_y (dB)"),
            (axes[1], "dPSNR_y_edges", "dPSNR_y_edges (dB)"),
        ]:
            ax.plot(
                g["dBPP"],
                g[y_col],
                marker="o",
                linewidth=1.8,
                markersize=4.5,
                label=f"{combo}",
            )
            ax.scatter([0.0], [0.0], color="black", marker="x", s=36, label="baseline")
            ax.axhline(0.0, color="gray", linewidth=1.0, linestyle="--", alpha=0.5)
            ax.axvline(0.0, color="gray", linewidth=1.0, linestyle="--", alpha=0.5)
            ax.set_xlabel("dBPP (pred - baseline)")
            ax.set_ylabel(y_label)
            ax.grid(alpha=0.25)
            ax.legend()

        fig.suptitle(f"RD vs Baseline: {combo} (Q10-Q100)")
        plt.tight_layout()
        fig.savefig(out_dir / f"rd_vs_baseline_{slug}.png")
        plt.close(fig)


def plot_absolute_rd_vs_baseline_per_combo(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate true RD curves: absolute baseline curve + absolute test curve for each combo."""
    for combo, g in df.groupby("combo", sort=False):
        g = g.copy()
        slug = _slugify(str(combo))

        g1 = g.sort_values("base_bpp")
        g2 = g.sort_values("pred_bpp")

        fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

        axes[0].plot(
            g1["base_bpp"],
            g1["base_psnr_y"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label="baseline",
        )
        axes[0].plot(
            g2["pred_bpp"],
            g2["pred_psnr_y"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label=str(combo),
        )
        axes[0].set_xlabel("BPP")
        axes[0].set_ylabel("PSNR_y (dB)")
        axes[0].set_title("Absolute RD: BPP vs PSNR_y")
        axes[0].grid(alpha=0.25)
        axes[0].legend()

        axes[1].plot(
            g1["base_bpp"],
            g1["base_psnr_y_edges"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label="baseline",
        )
        axes[1].plot(
            g2["pred_bpp"],
            g2["pred_psnr_y_edges"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label=str(combo),
        )
        axes[1].set_xlabel("BPP")
        axes[1].set_ylabel("PSNR_y_edges (dB)")
        axes[1].set_title("Absolute RD: BPP vs PSNR_y_edges")
        axes[1].grid(alpha=0.25)
        axes[1].legend()

        fig.suptitle(f"Absolute RD Curves (Baseline vs Test): {combo} (Q10-Q100)")
        plt.tight_layout()
        fig.savefig(out_dir / f"absolute_rd_vs_baseline_{slug}.png")
        plt.close(fig)


def plot_absolute_rd_rgb_vs_baseline_per_combo(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate true RD curves: absolute baseline curve + absolute test curve (PSNR_RGB)."""
    for combo, g in df.groupby("combo", sort=False):
        g = g.copy()
        slug = _slugify(str(combo))

        g1 = g.sort_values("base_bpp")
        g2 = g.sort_values("pred_bpp")

        plt.figure(figsize=(8, 6), dpi=150)
        plt.plot(
            g1["base_bpp"],
            g1["base_psnr_rgb"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label="baseline",
        )
        plt.plot(
            g2["pred_bpp"],
            g2["pred_psnr_rgb"],
            marker="o",
            linewidth=1.8,
            markersize=4.5,
            label=str(combo),
        )
        plt.xlabel("BPP")
        plt.ylabel("PSNR_RGB (dB)")
        plt.title(f"Absolute RD (BPP vs PSNR_RGB): {combo} (Q10-Q100)")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"absolute_rd_rgb_vs_baseline_{slug}.png")
        plt.close()


def plot_delta_vs_q(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), dpi=150, sharex=True)

    for combo, g in df.groupby("combo", sort=False):
        g = g.sort_values("quality")
        axes[0].plot(g["quality"], g["dBPP"], marker="o", linewidth=1.8, markersize=4.0, label=combo)
        axes[1].plot(g["quality"], g["dPSNR_y"], marker="o", linewidth=1.8, markersize=4.0, label=combo)
        axes[2].plot(g["quality"], g["dPSNR_y_edges"], marker="o", linewidth=1.8, markersize=4.0, label=combo)

    axes[0].set_ylabel("dBPP")
    axes[1].set_ylabel("dPSNR_y (dB)")
    axes[2].set_ylabel("dPSNR_y_edges (dB)")
    axes[2].set_xlabel("Quality (Q)")
    axes[0].set_title(title)

    for ax in axes:
        ax.axhline(0.0, color="gray", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.grid(alpha=0.25)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def plot_bits_delta_vs_q(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), dpi=150, sharex=True)

    for combo, g in df.groupby("combo", sort=False):
        g = g.sort_values("quality")
        axes[0].plot(g["quality"], g["d_bits_dc"], marker="o", linewidth=1.8, markersize=4.0, label=combo)
        axes[1].plot(g["quality"], g["d_bits_ac_huff"], marker="o", linewidth=1.8, markersize=4.0, label=combo)
        axes[2].plot(g["quality"], g["d_bits_ac_amp"], marker="o", linewidth=1.8, markersize=4.0, label=combo)

    axes[0].set_ylabel("d_bits_dc")
    axes[1].set_ylabel("d_bits_ac_huff")
    axes[2].set_ylabel("d_bits_ac_amp")
    axes[2].set_xlabel("Quality (Q)")
    axes[0].set_title(title)

    for ax in axes:
        ax.axhline(0.0, color="gray", linewidth=1.0, linestyle="--", alpha=0.5)
        ax.grid(alpha=0.25)
        ax.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot full-Q RD and delta curves for multiple hvn_det_nostream combo CSVs."
    )
    ap.add_argument(
        "--combo_csv",
        nargs="+",
        required=True,
        help="Combo CSV specs: label=path_to_rd_hvn_det_scan.csv",
    )
    ap.add_argument("--out_dir", required=True, help="Output directory for plots and summaries")
    ap.add_argument("--q_start", type=int, default=10)
    ap.add_argument("--q_end", type=int, default=100)
    ap.add_argument("--q_step", type=int, default=10)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _load_combo_frames(args.combo_csv, args.q_start, args.q_end, args.q_step)
    if df.empty:
        raise ValueError("No rows left after filtering by Q range.")

    df = _enrich_absolute_metrics(df)

    merged_cols = [
        "combo",
        "quality",
        "runs_dir",
        "dBPP",
        "dPSNR_y",
        "dPSNR_y_edges",
        "base_bpp",
        "base_psnr_rgb",
        "base_psnr_y",
        "base_psnr_y_edges",
        "pred_bpp",
        "pred_psnr_rgb",
        "pred_psnr_y",
        "pred_psnr_y_edges",
        "d_bits_dc",
        "d_bits_ac_huff",
        "d_bits_ac_amp",
        "final_mode_mismatch_rate",
        "pred_sideinfo_bits",
    ]
    merged = df[merged_cols].copy().sort_values(["combo", "quality"])
    merged.to_csv(out_dir / "combo_fullq_metrics.csv", index=False, encoding="utf-8-sig")

    stability = _build_stability_summary(df)
    stability.to_csv(out_dir / "combo_fullq_stability_summary.csv", index=False, encoding="utf-8-sig")

    plot_rd(
        df,
        y_col="dPSNR_y",
        y_label="dPSNR_y (dB)",
        out_path=out_dir / "rd_curve_dBPP_vs_dPSNR_y.png",
        title="RD Curve: dBPP vs dPSNR_y (Q10-Q100)",
    )

    plot_rd(
        df,
        y_col="dPSNR_y_edges",
        y_label="dPSNR_y_edges (dB)",
        out_path=out_dir / "rd_curve_dBPP_vs_dPSNR_y_edges.png",
        title="RD Curve: dBPP vs dPSNR_y_edges (Q10-Q100)",
    )

    plot_rd_vs_baseline_per_combo(df, out_dir)
    plot_absolute_rd_vs_baseline_per_combo(df, out_dir)
    plot_absolute_rd_rgb_vs_baseline_per_combo(df, out_dir)

    plot_delta_vs_q(
        df,
        out_path=out_dir / "delta_curve_vs_q_main.png",
        title="Delta Curves vs Q: dBPP / dPSNR_y / dPSNR_y_edges",
    )

    plot_bits_delta_vs_q(
        df,
        out_path=out_dir / "delta_curve_vs_q_bits.png",
        title="Delta Bit Components vs Q",
    )

    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()

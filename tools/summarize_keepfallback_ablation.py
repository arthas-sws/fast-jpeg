import argparse
import csv
import json
import re
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    plt = None
    HAS_MPL = False


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fget(d: dict, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def extract_metrics(summary: dict, method: str, quality: int) -> dict:
    return {
        "quality": quality,
        "method": method,
        "bpp": float(fget(summary, "bpp", "mean", default=0.0)),
        "psnr_rgb": float(fget(summary, "psnr_rgb", "mean", default=0.0)),
        "psnr_y": float(fget(summary, "psnr_y", "mean", default=0.0)),
        "enc_ms": float(fget(summary, "enc_ms", "mean", default=0.0)),
        "dec_ms": float(fget(summary, "dec_ms", "mean", default=0.0)),
        "total_ms": float(fget(summary, "total_ms", "mean", default=0.0)),
        "pred_sideinfo_bpp": float(fget(summary, "pred_sideinfo_bpp", "mean", default=0.0)),
    }


def discover_qualities(scan_dir: Path) -> list[int]:
    qs: set[int] = set()
    pat = re.compile(r"q(\d{3})_keep[01]$")
    for p in scan_dir.iterdir():
        if not p.is_dir():
            continue
        m = pat.match(p.name)
        if m:
            qs.add(int(m.group(1)))
    return sorted(qs)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_rd(rows: list[dict], out_png: Path, y_key: str, title: str) -> None:
    if not HAS_MPL:
        return
    method_order = ["baseline_dct", "keep0", "keep1"]
    labels = {
        "baseline_dct": "DCT Baseline",
        "keep0": "base_mode (keep/fallback OFF)",
        "keep1": "base_mode + keep/fallback ON",
    }
    colors = {
        "baseline_dct": "#1f77b4",
        "keep0": "#ff7f0e",
        "keep1": "#2ca02c",
    }

    plt.figure(figsize=(8.5, 5.5))
    for method in method_order:
        pts = sorted((r for r in rows if r["method"] == method), key=lambda x: x["quality"])
        xs = [p["bpp"] for p in pts]
        ys = [p[y_key] for p in pts]
        qs = [p["quality"] for p in pts]
        plt.plot(xs, ys, marker="o", linewidth=1.8, markersize=4, label=labels[method], color=colors[method])
        for x, y, q in zip(xs, ys, qs):
            plt.text(x, y, str(q), fontsize=7, alpha=0.75)

    plt.xlabel("bpp")
    plt.ylabel(y_key)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def plot_time_vs_q(rows: list[dict], out_png: Path) -> None:
    if not HAS_MPL:
        return
    methods = ["baseline_dct", "keep0", "keep1"]
    colors = {"baseline_dct": "#1f77b4", "keep0": "#ff7f0e", "keep1": "#2ca02c"}
    labels = {"baseline_dct": "DCT", "keep0": "keep=0", "keep1": "keep=1"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for method in methods:
        pts = sorted((r for r in rows if r["method"] == method), key=lambda x: x["quality"])
        q = [p["quality"] for p in pts]
        enc = [p["enc_ms"] for p in pts]
        dec = [p["dec_ms"] for p in pts]
        axes[0].plot(q, enc, marker="o", linewidth=1.6, markersize=4, label=labels[method], color=colors[method])
        axes[1].plot(q, dec, marker="o", linewidth=1.6, markersize=4, label=labels[method], color=colors[method])

    axes[0].set_title("Encode Time vs Quality")
    axes[1].set_title("Decode Time vs Quality")
    axes[0].set_xlabel("Quality")
    axes[1].set_xlabel("Quality")
    axes[0].set_ylabel("enc_ms")
    axes[1].set_ylabel("dec_ms")
    axes[0].grid(True, alpha=0.25)
    axes[1].grid(True, alpha=0.25)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def mean(vals: list[float]) -> float:
    return sum(vals) / max(1, len(vals))


def build_report_markdown(
    report_path: Path,
    rows_long: list[dict],
    rows_compare: list[dict],
    config: dict | None,
) -> None:
    by_method = {}
    for r in rows_long:
        by_method.setdefault(r["method"], []).append(r)

    def m(method: str, key: str) -> float:
        return mean([x[key] for x in by_method.get(method, [])])

    lines: list[str] = []
    lines.append("# base_mode + keep/fallback Ablation Summary")
    lines.append("")
    lines.append("## Setup")
    lines.append(f"- Qualities: {sorted({int(r['quality']) for r in rows_long})}")
    if config:
        lines.append(f"- Image: {config.get('image', 'N/A')}")
        lines.append(f"- pred_selector={config.get('pred_selector')} lshape_t={config.get('lshape_t')} flat={config.get('flat')} ratio={config.get('ratio')}")
        lines.append(f"- pred_gates={config.get('pred_gates')} residual_qscale={config.get('residual_qscale')} tau={config.get('tau')} tau_ref={config.get('tau_ref')} constraint_delta={config.get('constraint_delta')}")
    lines.append("")
    lines.append("## Mean Metrics Across All Q")
    lines.append("- DCT: "
                 f"bpp={m('baseline_dct', 'bpp'):.6f}, "
                 f"PSNR={m('baseline_dct', 'psnr_rgb'):.4f}, "
                 f"PSNR_Y={m('baseline_dct', 'psnr_y'):.4f}, "
                 f"enc_ms={m('baseline_dct', 'enc_ms'):.2f}, dec_ms={m('baseline_dct', 'dec_ms'):.2f}")
    lines.append("- keep=0: "
                 f"bpp={m('keep0', 'bpp'):.6f}, "
                 f"PSNR={m('keep0', 'psnr_rgb'):.4f}, "
                 f"PSNR_Y={m('keep0', 'psnr_y'):.4f}, "
                 f"enc_ms={m('keep0', 'enc_ms'):.2f}, dec_ms={m('keep0', 'dec_ms'):.2f}")
    lines.append("- keep=1: "
                 f"bpp={m('keep1', 'bpp'):.6f}, "
                 f"PSNR={m('keep1', 'psnr_rgb'):.4f}, "
                 f"PSNR_Y={m('keep1', 'psnr_y'):.4f}, "
                 f"enc_ms={m('keep1', 'enc_ms'):.2f}, dec_ms={m('keep1', 'dec_ms'):.2f}")
    lines.append("")

    dbpp = [r["keep1_minus_keep0_bpp"] for r in rows_compare]
    dpsnr = [r["keep1_minus_keep0_psnr_rgb"] for r in rows_compare]
    dpsnry = [r["keep1_minus_keep0_psnr_y"] for r in rows_compare]
    denc = [r["keep1_minus_keep0_enc_ms"] for r in rows_compare]
    ddec = [r["keep1_minus_keep0_dec_ms"] for r in rows_compare]
    lines.append("## keep=1 vs keep=0 (mean delta)")
    lines.append(f"- dBPP={mean(dbpp):.6f} (negative means keep=1 lower bitrate)")
    lines.append(f"- dPSNR={mean(dpsnr):.4f}")
    lines.append(f"- dPSNR_Y={mean(dpsnry):.4f}")
    lines.append(f"- dEnc_ms={mean(denc):.2f}")
    lines.append(f"- dDec_ms={mean(ddec):.2f}")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("- ablation_metrics_long.csv")
    lines.append("- ablation_compare_by_q.csv")
    lines.append("- rd_curve_psnr.png")
    lines.append("- rd_curve_psnr_y.png")
    lines.append("- time_curve_encode_decode.png")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize base_mode + keep/fallback ablation and draw R-D curves")
    ap.add_argument("--scan_dir", default="outputs/rd_keepfallback_screen_fullq", help="Directory containing qXXX_keep{0,1} folders")
    ap.add_argument("--outdir", default=None, help="Output directory (default: <scan_dir>/ablation_report)")
    args = ap.parse_args()

    scan_dir = Path(args.scan_dir)
    outdir = Path(args.outdir) if args.outdir else (scan_dir / "ablation_report")
    outdir.mkdir(parents=True, exist_ok=True)

    qualities = discover_qualities(scan_dir)
    if not qualities:
        raise FileNotFoundError(f"No qXXX_keep0/1 folders found in {scan_dir}")

    rows_long: list[dict] = []
    rows_compare: list[dict] = []

    for q in qualities:
        d_base = read_json(scan_dir / f"q{q:03d}_keep1" / "baseline_dct" / "summary.json")
        d_keep1 = read_json(scan_dir / f"q{q:03d}_keep1" / "pred_dct" / "summary.json")
        d_keep0 = read_json(scan_dir / f"q{q:03d}_keep0" / "pred_dct" / "summary.json")

        r_base = extract_metrics(d_base, "baseline_dct", q)
        r_keep1 = extract_metrics(d_keep1, "keep1", q)
        r_keep0 = extract_metrics(d_keep0, "keep0", q)

        rows_long.extend([r_base, r_keep0, r_keep1])

        rows_compare.append({
            "quality": q,
            "keep1_minus_keep0_bpp": r_keep1["bpp"] - r_keep0["bpp"],
            "keep1_minus_keep0_psnr_rgb": r_keep1["psnr_rgb"] - r_keep0["psnr_rgb"],
            "keep1_minus_keep0_psnr_y": r_keep1["psnr_y"] - r_keep0["psnr_y"],
            "keep1_minus_keep0_enc_ms": r_keep1["enc_ms"] - r_keep0["enc_ms"],
            "keep1_minus_keep0_dec_ms": r_keep1["dec_ms"] - r_keep0["dec_ms"],
            "keep1_minus_keep0_sideinfo_bpp": r_keep1["pred_sideinfo_bpp"] - r_keep0["pred_sideinfo_bpp"],
            "keep1_minus_dct_bpp": r_keep1["bpp"] - r_base["bpp"],
            "keep1_minus_dct_psnr_rgb": r_keep1["psnr_rgb"] - r_base["psnr_rgb"],
            "keep1_minus_dct_psnr_y": r_keep1["psnr_y"] - r_base["psnr_y"],
            "keep0_minus_dct_bpp": r_keep0["bpp"] - r_base["bpp"],
            "keep0_minus_dct_psnr_rgb": r_keep0["psnr_rgb"] - r_base["psnr_rgb"],
            "keep0_minus_dct_psnr_y": r_keep0["psnr_y"] - r_base["psnr_y"],
        })

    rows_long = sorted(rows_long, key=lambda x: (x["quality"], x["method"]))
    rows_compare = sorted(rows_compare, key=lambda x: x["quality"])

    write_csv(
        outdir / "ablation_metrics_long.csv",
        rows_long,
        ["quality", "method", "bpp", "psnr_rgb", "psnr_y", "enc_ms", "dec_ms", "total_ms", "pred_sideinfo_bpp"],
    )
    write_csv(
        outdir / "ablation_compare_by_q.csv",
        rows_compare,
        [
            "quality",
            "keep1_minus_keep0_bpp",
            "keep1_minus_keep0_psnr_rgb",
            "keep1_minus_keep0_psnr_y",
            "keep1_minus_keep0_enc_ms",
            "keep1_minus_keep0_dec_ms",
            "keep1_minus_keep0_sideinfo_bpp",
            "keep1_minus_dct_bpp",
            "keep1_minus_dct_psnr_rgb",
            "keep1_minus_dct_psnr_y",
            "keep0_minus_dct_bpp",
            "keep0_minus_dct_psnr_rgb",
            "keep0_minus_dct_psnr_y",
        ],
    )

    plot_rd(rows_long, outdir / "rd_curve_psnr.png", "psnr_rgb", "R-D Curve (PSNR vs bpp)")
    plot_rd(rows_long, outdir / "rd_curve_psnr_y.png", "psnr_y", "R-D Curve (PSNR_Y vs bpp)")
    plot_time_vs_q(rows_long, outdir / "time_curve_encode_decode.png")

    cfg_path = scan_dir / "rd_keepfallback_scan_summary.json"
    config = None
    if cfg_path.exists():
        config = read_json(cfg_path).get("config")

    build_report_markdown(outdir / "ablation_report.md", rows_long, rows_compare, config)

    print(f"[OK] wrote {outdir / 'ablation_metrics_long.csv'}")
    print(f"[OK] wrote {outdir / 'ablation_compare_by_q.csv'}")
    if HAS_MPL:
        print(f"[OK] wrote {outdir / 'rd_curve_psnr.png'}")
        print(f"[OK] wrote {outdir / 'rd_curve_psnr_y.png'}")
        print(f"[OK] wrote {outdir / 'time_curve_encode_decode.png'}")
    else:
        print("[WARN] matplotlib not available; plots were skipped")
    print(f"[OK] wrote {outdir / 'ablation_report.md'}")


if __name__ == "__main__":
    main()

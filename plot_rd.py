import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

def load_rows(csv_path: Path):
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def to_float(x):
    try:
        return float(x)
    except Exception:
        return None

def extract_curve(rows, run_name, x_key="bpp", y_key="psnr_y"):
    pts = []
    for r in rows:
        if r.get("run") != run_name:
            continue
        x = to_float(r.get(x_key, ""))
        y = to_float(r.get(y_key, ""))
        q = r.get("quality", "")
        if x is None or y is None:
            continue
        pts.append((x, y, q))
    pts.sort(key=lambda t: t[0])  # 按 bpp 排序
    return pts

def plot_one(rows, out_png: Path, y_key: str, title: str):
    base = extract_curve(rows, "baseline_dct", x_key="bpp", y_key=y_key)
    auto = extract_curve(rows, "auto_k_tf6_tr4", x_key="bpp", y_key=y_key)

    plt.figure(figsize=(6.5, 4.5))
    for pts, label in [(base, "baseline_dct"), (auto, "auto_k_tf6_tr4")]:
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plt.plot(xs, ys, marker="o", label=label)
        # 标注质量点（可选）
        for x, y, q in pts:
            plt.text(x, y, str(q), fontsize=8)

    plt.xlabel("Rate (bpp)")
    plt.ylabel(f"Distortion metric: {y_key}")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close()
    print("[OK] wrote", out_png)

def main():
    ap = argparse.ArgumentParser("Plot RD curves from quality_sweep_summary.csv")
    ap.add_argument("--csv", required=True, help="Path to quality_sweep_summary.csv")
    ap.add_argument("--outdir", required=True, help="Output directory for figures")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    rows = load_rows(csv_path)

    # 画 3 张最常用的 RD 曲线：PSNR_Y / psnr_y_edges / edge_psnr_y
    plot_one(rows, outdir / "rd_psnr_y.png", "psnr_y", "RD curve (PSNR_Y)")
    plot_one(rows, outdir / "rd_psnr_y_edges.png", "psnr_y_edges", "RD curve (PSNR_Y on edges)")
    plot_one(rows, outdir / "rd_edge_psnr_y.png", "edge_psnr_y", "RD curve (Edge PSNR on Y)")

if __name__ == "__main__":
    main()
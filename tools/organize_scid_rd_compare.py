import argparse
import csv
import re
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt


Q_RE = re.compile(r"q(\d{3})", re.IGNORECASE)


def to_float(v):
    try:
        return float(v)
    except Exception:
        return None


def parse_quality(path: Path):
    for part in path.parts:
        m = Q_RE.fullmatch(part)
        if m:
            return int(m.group(1))
    return None


def collect_points(root: Path, run_leaf: str):
    metrics_files = [
        p
        for p in root.rglob("metrics.csv")
        if p.parent.name == run_leaf
    ]
    points = []
    for mf in metrics_files:
        q = parse_quality(mf)
        if q is None:
            continue
        with mf.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        row = rows[0]
        if row.get("status", "ok") != "ok":
            continue
        bpp = to_float(row.get("bpp", ""))
        psnr_y = to_float(row.get("psnr_y", ""))
        if bpp is None or psnr_y is None:
            continue
        points.append(
            {
                "quality": q,
                "bpp": bpp,
                "psnr_y": psnr_y,
                "metrics_path": str(mf),
            }
        )
    return points


def aggregate_by_quality(points):
    grouped = {}
    for p in points:
        grouped.setdefault(p["quality"], []).append(p)

    out = []
    for q in sorted(grouped):
        items = grouped[q]
        out.append(
            {
                "quality": q,
                "num_images": len(items),
                "bpp_mean": mean(i["bpp"] for i in items),
                "psnr_y_mean": mean(i["psnr_y"] for i in items),
            }
        )
    return out


def write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def plot_rd(jpeg_rows, t_rows, out_png: Path, title: str):
    plt.figure(figsize=(7.2, 5.0))

    def draw(rows, label, color):
        if not rows:
            return
        xs = [r["bpp_mean"] for r in rows]
        ys = [r["psnr_y_mean"] for r in rows]
        qs = [r["quality"] for r in rows]
        plt.plot(xs, ys, marker="o", linewidth=1.8, markersize=4.8, label=label, color=color)
        for x, y, q in zip(xs, ys, qs):
            plt.annotate(str(q), (x, y), textcoords="offset points", xytext=(3, 3), fontsize=7)

    draw(jpeg_rows, "JPEG_STD", "#2c7fb8")
    draw(t_rows, "T_pred_dct", "#d95f0e")

    plt.xlabel("Rate (bpp)")
    plt.ylabel("PSNR_Y (dB)")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180)
    plt.close()


def main():
    ap = argparse.ArgumentParser("Organize SCID experiment results and plot RD curve")
    ap.add_argument("--jpeg_root", required=True, type=Path)
    ap.add_argument("--t_root", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    args = ap.parse_args()

    jpeg_points = collect_points(args.jpeg_root, run_leaf="baseline_dct")
    t_points = collect_points(args.t_root, run_leaf="pred_dct")

    jpeg_q = aggregate_by_quality(jpeg_points)
    t_q = aggregate_by_quality(t_points)

    rows_long = [
        {
            "method": "JPEG_STD",
            "quality": p["quality"],
            "bpp": p["bpp"],
            "psnr_y": p["psnr_y"],
            "metrics_path": p["metrics_path"],
        }
        for p in jpeg_points
    ] + [
        {
            "method": "T_pred_dct",
            "quality": p["quality"],
            "bpp": p["bpp"],
            "psnr_y": p["psnr_y"],
            "metrics_path": p["metrics_path"],
        }
        for p in t_points
    ]

    rows_q = [
        {
            "method": "JPEG_STD",
            "quality": r["quality"],
            "num_images": r["num_images"],
            "bpp_mean": r["bpp_mean"],
            "psnr_y_mean": r["psnr_y_mean"],
        }
        for r in jpeg_q
    ] + [
        {
            "method": "T_pred_dct",
            "quality": r["quality"],
            "num_images": r["num_images"],
            "bpp_mean": r["bpp_mean"],
            "psnr_y_mean": r["psnr_y_mean"],
        }
        for r in t_q
    ]

    write_csv(
        args.out_dir / "rd_points_long.csv",
        rows_long,
        ["method", "quality", "bpp", "psnr_y", "metrics_path"],
    )
    write_csv(
        args.out_dir / "rd_curve_by_quality.csv",
        rows_q,
        ["method", "quality", "num_images", "bpp_mean", "psnr_y_mean"],
    )

    plot_rd(
        jpeg_q,
        t_q,
        args.out_dir / "rd_curve_psnr_y.png",
        title="SCID 1080p RD Curve (mean over images)",
    )

    print(f"[OK] JPEG points: {len(jpeg_points)}")
    print(f"[OK] T points: {len(t_points)}")
    print(f"[OK] wrote: {args.out_dir / 'rd_points_long.csv'}")
    print(f"[OK] wrote: {args.out_dir / 'rd_curve_by_quality.csv'}")
    print(f"[OK] wrote: {args.out_dir / 'rd_curve_psnr_y.png'}")


if __name__ == "__main__":
    main()

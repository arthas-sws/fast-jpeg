from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path
from statistics import mean


Q_POINTS = [90, 95, 100]
IMAGES = ["012.png", "028.png", "092.png", "044.png", "060.png", "076.png"]


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    subprocess.run(cmd, check=True, env=env)


def read_metrics(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    if row is None:
        raise RuntimeError(f"metrics.csv is empty: {path}")
    return row


def read_or_rerun(path: Path, cmd: list[str], env: dict[str, str], force_rerun: bool) -> dict[str, str]:
    if force_rerun or not path.exists():
        run_cmd(cmd, env)
    try:
        return read_metrics(path)
    except Exception:
        run_cmd(cmd, env)
        return read_metrics(path)


def fget(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        v = row.get(key, "")
        if v is None or str(v).strip() == "":
            return float(default)
        return float(v)
    except Exception:
        return float(default)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser("screentest6 T-rule compare (Q90/95/100)")
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--dataset", default="test-img/screentest")
    ap.add_argument("--out_root", default="outputs/t_rule_compare_q90_95_100")
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    py = str(args.python_exe)
    dataset = Path(args.dataset)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    images = [dataset / n for n in IMAGES]
    for p in images:
        if not p.exists():
            raise RuntimeError(f"Missing image: {p}")

    methods = [
        {"name": "T_pred_dct", "rule": "strict3"},
        {"name": "T_pred_dct_T2", "rule": "loose2"},
        {"name": "T_pred_dct_T3", "rule": "top_left_priority"},
    ]

    rows_detail: list[dict] = []
    rows_mode: list[dict] = []

    for m in methods:
        for img in images:
            for q in Q_POINTS:
                run_dir = out_root / "runs" / m["name"] / "e1.0" / f"q{q:03d}" / img.stem
                metrics = run_dir / "pred_dct" / "metrics.csv"
                cmd = [
                    py,
                    "bench_run_single.py",
                    "--image",
                    str(img),
                    "--runs_dir",
                    str(run_dir),
                    "--quality",
                    str(q),
                    "--save_first_n",
                    "0",
                    "--predict_mode",
                    "on",
                    "--pred_variant",
                    "hvn_det_nostream",
                    "--hvn_transform_experiment",
                    "T",
                    "--hvn_sobel_energy_min",
                    "1.0",
                    "--hvn_sobel_ratio_th",
                    "1.58",
                    "--hvn_sobel_margin_th",
                    "0.14",
                    "--hvn_cov_eps",
                    "0.001",
                    "--hvn_axis_mixed",
                    "0",
                ]
                env = os.environ.copy()
                env["FASTJPEG_HVN_FORCE_DCT_RESIDUAL"] = "1"
                env["FASTJPEG_HVN_T_MODE_RULE"] = str(m["rule"])
                row = read_or_rerun(metrics, cmd, env, bool(args.force_rerun))

                rows_detail.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "method": m["name"],
                        "bpp": fget(row, "bpp", float("nan")),
                        "psnr_y": fget(row, "psnr_y", float("nan")),
                        "psnr_rgb": fget(row, "psnr_rgb", float("nan")),
                    }
                )

                h = fget(row, "h_block_count", fget(row, "mode_h_count", 0.0))
                v = fget(row, "v_block_count", fget(row, "mode_v_count", 0.0))
                n = fget(row, "none_block_count", fget(row, "mode_none_count", 0.0))
                tot = max(h + v + n, 1.0)
                rows_mode.append(
                    {
                        "image": img.name,
                        "quality": int(q),
                        "method": m["name"],
                        "count_H": int(h),
                        "count_V": int(v),
                        "count_NONE": int(n),
                        "ratio_H": float(h / tot),
                        "ratio_V": float(v / tot),
                        "ratio_NONE": float(n / tot),
                    }
                )

    write_csv(out_root / "detail_rows.csv", rows_detail)
    write_csv(out_root / "mode_ratio_summary.csv", rows_mode)

    # Method summary
    summary_rows: list[dict] = []
    for m in methods:
        g = [r for r in rows_detail if r["method"] == m["name"]]
        mg = [r for r in rows_mode if r["method"] == m["name"]]
        summary_rows.append(
            {
                "method": m["name"],
                "n": len(g),
                "mean_bpp": mean([float(x["bpp"]) for x in g]),
                "mean_psnr_y": mean([float(x["psnr_y"]) for x in g]),
                "mean_psnr_rgb": mean([float(x["psnr_rgb"]) for x in g]),
                "mean_ratio_H": mean([float(x["ratio_H"]) for x in mg]),
                "mean_ratio_V": mean([float(x["ratio_V"]) for x in mg]),
                "mean_ratio_NONE": mean([float(x["ratio_NONE"]) for x in mg]),
            }
        )
    write_csv(out_root / "summary_method.csv", summary_rows)

    # Conclusion (simple, from averages)
    strict = next(r for r in summary_rows if r["method"] == "T_pred_dct")
    t2 = next(r for r in summary_rows if r["method"] == "T_pred_dct_T2")
    t3 = next(r for r in summary_rows if r["method"] == "T_pred_dct_T3")
    lines = []
    lines.append("T-rule compare (Q90/95/100) summary")
    lines.append("")
    lines.append(f"strict3 NONE ratio: {strict['mean_ratio_NONE']:.6f}")
    lines.append(f"T2 NONE ratio:      {t2['mean_ratio_NONE']:.6f}")
    lines.append(f"T3 NONE ratio:      {t3['mean_ratio_NONE']:.6f}")
    lines.append("")
    lines.append(f"T2 reduces NONE: {'YES' if t2['mean_ratio_NONE'] < strict['mean_ratio_NONE'] else 'NO'}")
    lines.append(f"T3 reduces NONE: {'YES' if t3['mean_ratio_NONE'] < strict['mean_ratio_NONE'] else 'NO'}")
    lines.append("")
    lines.append("See detail_rows.csv and mode_ratio_summary.csv for per-image/Q breakdown.")
    (out_root / "conclusion.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"[DONE] out_root={out_root}")


if __name__ == "__main__":
    main()

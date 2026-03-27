from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


RULES = {
    "CM": "strict3",
    "BM": "loose2",
    "AM": "top_left_priority",
}


def run_bench(
    *,
    python_exe: str,
    image_path: Path,
    run_dir: Path,
    quality: int,
    rule: str,
    force_rerun: bool,
) -> None:
    metrics = run_dir / "pred_dct" / "metrics.csv"
    if metrics.exists() and not force_rerun:
        return

    cmd = [
        python_exe,
        "bench_run_single.py",
        "--image",
        str(image_path),
        "--runs_dir",
        str(run_dir),
        "--quality",
        str(int(quality)),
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
    env["FASTJPEG_HVN_T_MODE_RULE"] = str(rule)
    subprocess.run(cmd, check=True, env=env)


def load_mode_map(run_dir: Path) -> np.ndarray:
    candidates = [
        run_dir / "pred_dct" / "final_mode_map_enc.npy",
        run_dir / "final_mode_map_enc.npy",
    ]
    for p in candidates:
        if p.exists():
            mm = np.load(p)
            mm = np.asarray(mm, dtype=np.uint8)
            if mm.ndim != 2:
                raise ValueError(f"mode map shape invalid: {mm.shape} @ {p}")
            return mm
    raise FileNotFoundError(f"final_mode_map_enc.npy not found under {run_dir}")


def draw_overlay(
    image_path: Path,
    mm: np.ndarray,
    out_path: Path,
    *,
    title: str,
    alpha: int,
    draw_grid: bool,
) -> dict[str, int]:
    rgb = Image.open(image_path).convert("RGB")
    w, h = rgb.size
    hb, wb = mm.shape
    bw = max(1, w // wb)
    bh = max(1, h // hb)

    base = rgb.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    color_h = (0, 220, 0, int(alpha))
    color_v = (240, 40, 40, int(alpha))
    color_none = (0, 0, 0, 50)
    grid_color = (255, 255, 255, 70)

    count_h = int(np.sum(mm == 1))
    count_v = int(np.sum(mm == 2))
    count_n = int(np.sum(mm == 3))

    for r in range(hb):
        y0 = r * bh
        y1 = h if r == hb - 1 else (r + 1) * bh
        for c in range(wb):
            x0 = c * bw
            x1 = w if c == wb - 1 else (c + 1) * bw
            m = int(mm[r, c])
            if m == 1:
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color_h)
            elif m == 2:
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color_v)
            elif m == 3:
                draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=color_none)

    if draw_grid:
        for r in range(0, h + 1, bh):
            draw.line([(0, r), (w, r)], fill=grid_color, width=1)
        for c in range(0, w + 1, bw):
            draw.line([(c, 0), (c, h)], fill=grid_color, width=1)

    out = Image.alpha_composite(base, overlay)
    # title bar
    bar = Image.new("RGBA", (w, 34), (0, 0, 0, 180))
    out_full = Image.new("RGBA", (w, h + 34), (0, 0, 0, 255))
    out_full.paste(bar, (0, 0))
    out_full.paste(out, (0, 34))
    tdraw = ImageDraw.Draw(out_full)
    tdraw.text((8, 8), title, fill=(255, 255, 255, 255))
    tdraw.text((8, 20), f"H(green)={count_h}  V(red)={count_v}  NONE={count_n}", fill=(220, 220, 220, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_full.convert("RGB").save(out_path)
    return {
        "count_H": count_h,
        "count_V": count_v,
        "count_NONE": count_n,
        "grid_h": int(hb),
        "grid_w": int(wb),
    }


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
    ap = argparse.ArgumentParser("Visualize T-rule block modes: CM/BM/AM")
    ap.add_argument("--image", required=True, help="Input image path, e.g. test-img/screentest/012.png")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--python_exe", default="d:/jpeg/fast-jpeg/.venv/Scripts/python.exe")
    ap.add_argument("--out_root", default="outputs/t_rule_block_visual")
    ap.add_argument("--alpha", type=int, default=110)
    ap.add_argument("--no_grid", action="store_true")
    ap.add_argument("--force_rerun", action="store_true")
    args = ap.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")

    out_root = Path(args.out_root)
    rows = []

    for tag, rule in RULES.items():
        run_dir = out_root / "runs" / tag / "e1.0" / f"q{int(args.quality):03d}" / image_path.stem
        run_bench(
            python_exe=str(args.python_exe),
            image_path=image_path,
            run_dir=run_dir,
            quality=int(args.quality),
            rule=rule,
            force_rerun=bool(args.force_rerun),
        )
        mm = load_mode_map(run_dir)
        vis_path = out_root / f"{image_path.stem}_Q{int(args.quality):03d}_{tag}_{rule}.png"
        stats = draw_overlay(
            image_path,
            mm,
            vis_path,
            title=f"{image_path.name}  Q={int(args.quality)}  {tag} ({rule})",
            alpha=int(args.alpha),
            draw_grid=not bool(args.no_grid),
        )
        rows.append(
            {
                "image": image_path.name,
                "quality": int(args.quality),
                "tag": tag,
                "rule": rule,
                "vis_png": str(vis_path),
                **stats,
            }
        )
        print(f"[OK] {tag} -> {vis_path}")

    write_csv(out_root / "mode_counts.csv", rows)
    print(f"[OK] wrote summary: {out_root / 'mode_counts.csv'}")


if __name__ == "__main__":
    main()

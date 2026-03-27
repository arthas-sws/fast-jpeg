from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from contextlib import contextmanager

from encoder.encode_nostream import encode_nostream
from util.encoding_stages import STAGE_QUANT
from util.color_conversion import rgb_to_ycbcr


Q_POINTS_20 = [10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100]


def _parse_qs(s: str) -> list[int]:
    if not s:
        return list(Q_POINTS_20)
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out


def _iter_images(dataset: Path) -> list[Path]:
    exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted([p for p in dataset.iterdir() if p.is_file() and p.suffix.lower() in exts])


def _parse_only(s: str) -> set[str]:
    if not s:
        return set()
    parts = [x.strip() for x in s.split(",") if x.strip()]
    # Accept either full filename or stem (e.g., "012" or "012.png").
    out: set[str] = set()
    for p in parts:
        out.add(p)
        out.add(Path(p).stem)
        if p.isdigit():
            out.add(p.zfill(3))
    return out


def _brightness_bin(m: float, low: float = 64.0, high: float = 192.0) -> str:
    if m < low:
        return "dark"
    if m > high:
        return "bright"
    return "mid"


def _block_metrics(
    blocks: np.ndarray,
    residual: np.ndarray,
    recon: np.ndarray,
    dct: np.ndarray,
    quant: np.ndarray,
    *,
    nz_thresh: float = 1.0,
) -> dict[str, np.ndarray]:
    b = np.asarray(blocks, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    rc = np.asarray(recon, dtype=np.float64)
    c = np.asarray(dct, dtype=np.float64)
    q = np.asarray(quant, dtype=np.float64)

    n = b.shape[0]
    bm = np.mean(b, axis=(1, 2))
    raw_energy = np.mean(np.abs(b - bm.reshape(n, 1, 1)), axis=(1, 2))
    pred_energy = np.mean(np.abs(r), axis=(1, 2))
    gain_ratio = pred_energy / (raw_energy + 1e-8)
    near_zero_ratio = np.mean(np.abs(r) <= float(nz_thresh), axis=(1, 2))

    coeff_energy_total = np.sum(c * c, axis=(1, 2))
    lf_energy = np.sum(c[:, :4, :4] * c[:, :4, :4], axis=(1, 2))
    lf_energy_ratio = lf_energy / np.maximum(coeff_energy_total, 1e-12)
    hf_energy_ratio = 1.0 - lf_energy_ratio

    dc = c[:, 0, 0]
    dc_energy_ratio = (dc * dc) / np.maximum(coeff_energy_total, 1e-12)
    ac_energy = coeff_energy_total - (dc * dc)

    quant_nonzero = np.count_nonzero(q, axis=(1, 2)).astype(np.float64)
    quant_zero_ratio = 1.0 - (quant_nonzero / 64.0)

    recon_error = np.mean(np.abs(rc - b), axis=(1, 2))

    return {
        "block_mean": bm,
        "raw_energy": raw_energy,
        "pred_energy": pred_energy,
        "gain_ratio": gain_ratio,
        "near_zero_ratio": near_zero_ratio,
        "coeff_energy_total": coeff_energy_total,
        "lf_energy_ratio": lf_energy_ratio,
        "hf_energy_ratio": hf_energy_ratio,
        "dc_coeff_abs": np.abs(dc),
        "dc_energy_ratio": dc_energy_ratio,
        "ac_energy": ac_energy,
        "quant_nonzero_count": quant_nonzero,
        "quant_zero_ratio": quant_zero_ratio,
        "recon_error": recon_error,
    }


def _aggregate(metrics: dict[str, np.ndarray], idxs: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    if idxs.size <= 0:
        return out
    for k, v in metrics.items():
        out[f"mean_{k}"] = float(np.mean(v[idxs]))
    out["count"] = int(idxs.size)
    return out


@contextmanager
def _temporary_env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = v
        yield
    finally:
        for k, old_v in old.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def main() -> None:
    ap = argparse.ArgumentParser("Residual stats for T_pred_dct (T line)")
    ap.add_argument("--dataset", default="SCID-Compress900/1080P/Code")
    ap.add_argument("--out", default="outputs/residual_t_pred_dct")
    ap.add_argument("--qs", default="")
    ap.add_argument("--only", default="", help="Comma list of image stems or filenames to include (e.g., 012,028,092)")
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--nz_thresh", type=float, default=1.0)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()

    dataset = Path(args.dataset)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    qs = _parse_qs(args.qs)
    images = _iter_images(dataset)
    print(f"[INFO] dataset={dataset}")
    if len(images) == 0:
        try:
            entries = [p.name for p in dataset.iterdir()]
        except Exception as e:
            entries = [f"<iterdir error: {e}>"]
        print(f"[WARN] no images found, entries={entries}")
    only = _parse_only(args.only)
    if only:
        print(f"[INFO] only={sorted(only)}")
        print(f"[INFO] image_stems={[p.stem for p in images]}")
        images = [p for p in images if p.stem in only or p.name in only]
    if args.parts > 1:
        part = max(0, min(int(args.part), int(args.parts) - 1))
        images = [p for i, p in enumerate(images) if i % int(args.parts) == part]

    detail_path = out_dir / "summary_by_image_brightness.csv"
    overall_path = out_dir / "summary_by_image.csv"
    mode_path = out_dir / "summary_by_image_mode.csv"
    bg_mode_path = out_dir / "summary_by_bgtype_mode.csv"
    ratio_path = out_dir / "summary_mode_ratio.csv"

    detail_rows: list[dict] = []
    overall_rows: list[dict] = []
    mode_rows: list[dict] = []
    ratio_rows: list[dict] = []

    for img in images:
        rgb = np.asarray(Image.open(img).convert("RGB"), dtype=np.uint8)
        ycbcr = rgb_to_ycbcr(rgb)
        y = np.asarray(ycbcr[..., 0], dtype=np.float64)
        cb = np.asarray(ycbcr[..., 1], dtype=np.float64)
        cr = np.asarray(ycbcr[..., 2], dtype=np.float64)
        H, W = y.shape

        for q in qs:
            env = {
                "FASTJPEG_QUALITY": str(int(q)),
                "FASTJPEG_HVN_TRANSFORM_EXPERIMENT": "T",
                "FASTJPEG_HVN_SOBEL_ENERGY_MIN": "1.0",
                "FASTJPEG_HVN_SOBEL_RATIO_TH": "1.58",
                "FASTJPEG_HVN_SOBEL_MARGIN_TH": "0.14",
                "FASTJPEG_HVN_COV_EPS": "0.001",
                "FASTJPEG_HVN_AXIS_MIXED": "0",
                "FASTJPEG_HVN_FORCE_DCT_RESIDUAL": "1",
                "FASTJPEG_PRED_RESIDUAL_SHIFT": "0.0",
                "FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT": "0",
            }
            with _temporary_env(env):
                enc = encode_nostream(
                    y_channel=y,
                    cb_channel=cb,
                    cr_channel=cr,
                    img_width=W,
                    img_height=H,
                    last_encoding_stage=STAGE_QUANT,
                )

            blocks = np.asarray(enc.mcus_y, dtype=np.float64)
            residual = np.asarray(getattr(enc, "_predictive_residual_y", None), dtype=np.float64)
            recon = np.asarray(getattr(enc, "_predictive_recon_y", None), dtype=np.float64)
            dct = np.asarray(enc.dct_y, dtype=np.float64)
            quant = np.asarray(enc.quant_y, dtype=np.float64)
            if residual.size == 0 or recon.size == 0:
                raise RuntimeError(f"Predictive residual missing for {img}")

            metrics = _block_metrics(
                blocks,
                residual,
                recon,
                dct,
                quant,
                nz_thresh=float(args.nz_thresh),
            )
            pmm = np.asarray(getattr(enc, "predict_mode_map", None), dtype=np.uint8)
            if pmm.ndim == 2:
                pmm = pmm.reshape(-1)
            if pmm.size != blocks.shape[0]:
                raise RuntimeError(f"predict_mode_map size mismatch for {img.name}")
            bm = metrics["block_mean"]
            bins = np.array([_brightness_bin(m) for m in bm])

            # Per-brightness rows
            for bname in ("dark", "mid", "bright"):
                idxs = np.where(bins == bname)[0]
                row = {
                    "image": img.name,
                    "quality": int(q),
                    "brightness_bin": bname,
                }
                row.update(_aggregate(metrics, idxs))
                detail_rows.append(row)

            # Overall row
            row_all = {
                "image": img.name,
                "quality": int(q),
            }
            row_all.update(_aggregate(metrics, np.arange(bm.size)))
            overall_rows.append(row_all)

            # Per-mode rows
            for mid, mname in ((1, "H"), (2, "V"), (3, "NONE")):
                idxs = np.where(pmm == mid)[0]
                row = {
                    "image": img.name,
                    "quality": int(q),
                    "mode": mname,
                }
                row.update(_aggregate(metrics, idxs))
                mode_rows.append(row)

            # Mode ratio per image/q
            total_blocks = float(pmm.size)
            ratio_rows.append(
                {
                    "image": img.name,
                    "quality": int(q),
                    "ratio_H": float(np.sum(pmm == 1) / total_blocks),
                    "ratio_V": float(np.sum(pmm == 2) / total_blocks),
                    "ratio_NONE": float(np.sum(pmm == 3) / total_blocks),
                }
            )

    print(f"[INFO] images={len(images)} qs={len(qs)} detail_rows={len(detail_rows)} overall_rows={len(overall_rows)} mode_rows={len(mode_rows)}")

    if detail_rows:
        write_mode = "a" if args.append and detail_path.exists() else "w"
        with detail_path.open(write_mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
            if write_mode == "w":
                w.writeheader()
            w.writerows(detail_rows)

    if overall_rows:
        write_mode = "a" if args.append and overall_path.exists() else "w"
        with overall_path.open(write_mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(overall_rows[0].keys()))
            if write_mode == "w":
                w.writeheader()
            w.writerows(overall_rows)

    if mode_rows:
        write_mode = "a" if args.append and mode_path.exists() else "w"
        with mode_path.open(write_mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mode_rows[0].keys()))
            if write_mode == "w":
                w.writeheader()
            w.writerows(mode_rows)

    if ratio_rows:
        write_mode = "a" if args.append and ratio_path.exists() else "w"
        with ratio_path.open(write_mode, encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ratio_rows[0].keys()))
            if write_mode == "w":
                w.writeheader()
            w.writerows(ratio_rows)

    # Aggregate by bgtype (dark_images vs bright_images) and mode
    if mode_rows:
        dark_set = {"012.png", "028.png", "092.png"}
        bright_set = {"044.png", "060.png", "076.png"}
        agg_rows: list[dict] = []
        # group by (bgtype, quality, mode)
        groups: dict[tuple[str, int, str], list[dict]] = {}
        for row in mode_rows:
            img_name = str(row.get("image", ""))
            if img_name in dark_set:
                bg = "dark_images"
            elif img_name in bright_set:
                bg = "bright_images"
            else:
                continue
            key = (bg, int(row["quality"]), str(row["mode"]))
            groups.setdefault(key, []).append(row)
        # aggregate means over rows (each row already mean over blocks)
        keys = [k for k in mode_rows[0].keys() if k not in ("image",)]
        for (bg, q, mode), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
            out = {"bgtype": bg, "quality": int(q), "mode": str(mode)}
            # average counts and metric means across images
            for k in keys:
                vals = [r.get(k, "") for r in rows]
                try:
                    nums = [float(v) for v in vals if v != ""]
                except Exception:
                    nums = []
                if nums:
                    out[f"mean_{k}"] = float(np.mean(nums))
            agg_rows.append(out)
        if agg_rows:
            write_mode = "a" if args.append and bg_mode_path.exists() else "w"
            with bg_mode_path.open(write_mode, encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
                if write_mode == "w":
                    w.writeheader()
                w.writerows(agg_rows)

    print(f"[DONE] detail={detail_path}")
    print(f"[DONE] overall={overall_path}")
    print(f"[DONE] mode={mode_path}")
    print(f"[DONE] bg_mode={bg_mode_path}")
    print(f"[DONE] ratio={ratio_path}")


if __name__ == "__main__":
    main()

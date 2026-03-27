import os
import sys
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from encoder.partitioning import partition
import importlib
enc_mod = importlib.import_module("encoder.encode")
from util.quantization_tables import quantization_table_lum
from util.color_conversion import rgb_to_ycbcr
from util.scan_order import DCT_ZIGZAG_ORDER
import util.hvn_sobel_consensus_klt as hvn_sobel

# Config
OUT_ROOT = Path("outputs/blk_diag")
DATASET_DIR = Path("test-img/screentest")
IMAGE_IDS = {"012", "028", "092", "044", "060", "076"}
QS = [90, 95, 100]

# Brightness bins
BRIGHT_THRESH = (64.0, 192.0)  # dark <64, mid <=192, bright >192


def brightness_bin(mean_val: float) -> str:
    if mean_val < BRIGHT_THRESH[0]:
        return "dark"
    if mean_val <= BRIGHT_THRESH[1]:
        return "mid"
    return "bright"


def scale_quant_table(base: np.ndarray, quality: int) -> np.ndarray:
    q = int(quality)
    if q < 1:
        q = 1
    if q > 100:
        q = 100
    if q < 50:
        scale = 5000 / q
    else:
        scale = 200 - 2 * q
    base = np.asarray(base, dtype=np.int32)
    scaled = (base * scale + 50) // 100
    return np.clip(scaled, 1, 255).astype(np.int32)


@dataclass
class KernelTrace:
    ok_list: list


orig_build = hvn_sobel.build_consensus_klt_kernel


def _make_kernel_wrapper(trace: KernelTrace):
    def build_consensus_klt_kernel_wrapped(
        left, top, top_left, *, mode, cov_eps,
        residual_left=None, residual_top=None, residual_top_left=None,
    ):
        t, ok = orig_build(
            left, top, top_left,
            mode=mode, cov_eps=cov_eps,
            residual_left=residual_left,
            residual_top=residual_top,
            residual_top_left=residual_top_left,
        )
        trace.ok_list.append(bool(ok))
        return t, ok

    return build_consensus_klt_kernel_wrapped


def compute_block_stats(
    blocks_y: np.ndarray,
    recon_y: np.ndarray,
    residual_y: np.ndarray,
    coeff_y: np.ndarray,
    quant_y: np.ndarray,
    mode_map: np.ndarray,
    kernel_ok_list: list,
    hb: int,
    wb: int,
    method: str,
    image_id: str,
    q: int,
):
    zig = np.asarray(DCT_ZIGZAG_ORDER, dtype=np.int32)
    lf_idx = zig[:10]
    hf_idx = zig[10:]

    n = blocks_y.shape[0]
    rows: list[dict] = []

    # Prepare masks
    gate_pass_mask = np.zeros((hb, wb), dtype=np.uint8)
    final_hv_mask = np.zeros((hb, wb), dtype=np.uint8)
    adaptive_success_mask = np.zeros((hb, wb), dtype=np.uint8)
    fallback_mask = np.zeros((hb, wb), dtype=np.uint8)
    brightness_map = np.zeros((hb, wb), dtype=np.uint8)

    # For S experiment: we can recompute center candidate to define gate_pass
    # Use recon neighbors in scan order (same as encoder traversal)
    recon = np.asarray(recon_y, dtype=np.float64)

    for by in range(hb):
        for bx in range(wb):
            i = by * wb + bx
            blk = np.asarray(blocks_y[i], dtype=np.float64)
            residual = np.asarray(residual_y[i], dtype=np.float64)
            coeff = np.asarray(coeff_y[i], dtype=np.float64)
            quant = np.asarray(quant_y[i], dtype=np.int16)
            recon_blk = np.asarray(recon_y[i], dtype=np.float64)

            # Basic
            mean_val = float(np.mean(blk))
            bbin = brightness_bin(mean_val)
            if bbin == "dark":
                bbin_id = 0
            elif bbin == "mid":
                bbin_id = 1
            else:
                bbin_id = 2
            brightness_map[by, bx] = bbin_id

            # Neighbor blocks from recon (same order)
            left = recon[i - 1] if bx > 0 else None
            top = recon[i - wb] if by > 0 else None
            top_left = recon[i - wb - 1] if (by > 0 and bx > 0) else None

            # Gate/consensus via S-consensus helper (uses neighbors only)
            center_proxy = hvn_sobel._proxy_center_from_neighbors(left, top, top_left)
            center_cand = hvn_sobel.sobel_mode_candidate(
                center_proxy,
                sobel_energy_min=float(os.environ.get("FASTJPEG_HVN_SOBEL_ENERGY_MIN", "2.0")),
                sobel_ratio_th=float(os.environ.get("FASTJPEG_HVN_SOBEL_RATIO_TH", "1.2")),
                sobel_margin_th=float(os.environ.get("FASTJPEG_HVN_SOBEL_MARGIN_TH", "0.08")),
            )
            gate_pass = int(center_cand in (1, 2))

            final_mode = int(mode_map.reshape(-1)[i])
            consensus_pass = int(final_mode in (1, 2))

            kernel_ok = bool(kernel_ok_list[i]) if i < len(kernel_ok_list) else False
            transform_ok = int(kernel_ok and final_mode in (1, 2))

            # Fallback if mode is NONE or kernel not ok
            fallback_used = int((final_mode == 3) or (final_mode in (1, 2) and not kernel_ok))

            gate_pass_mask[by, bx] = gate_pass
            final_hv_mask[by, bx] = 1 if final_mode in (1, 2) else 0
            adaptive_success_mask[by, bx] = 1 if kernel_ok else 0
            fallback_mask[by, bx] = fallback_used

            # Build base prediction
            pred_base = enc_mod.build_hvn_det_predict_block(
                left,
                top,
                final_mode,
                dtype=np.float64,
                predictor_variant=os.environ.get("FASTJPEG_HVN_PREDICTOR_VARIANT", "copy"),
                linear_clip=float(os.environ.get("FASTJPEG_HVN_LINEAR_CLIP", "10.0")),
            )

            bright_a1_dc = os.environ.get("FASTJPEG_BRIGHT_A1_DC", "0").lower().strip() in ("1", "true", "yes", "on")
            bright_proxy_fallback = os.environ.get("FASTJPEG_BRIGHT_PROXY_FALLBACK", "0").lower().strip() in ("1", "true", "yes", "on")
            bright_proxy_flat_only = os.environ.get("FASTJPEG_BRIGHT_PROXY_FLAT_ONLY", "0").lower().strip() in ("1", "true", "yes", "on")
            bright_proxy_flat_std_max = float(os.environ.get("FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX", "2.0"))
            bright_proxy_ref_select = os.environ.get("FASTJPEG_BRIGHT_PROXY_REF_SELECT", "0").lower().strip() in ("1", "true", "yes", "on")

            # Bright proxy (neighbors only)
            proxy = None
            proxy_mean = None
            proxy_std = None
            ref = None
            ref_mean = None
            ref_std = None
            pred_dc = None
            pred_mode_variant = "base"
            a_q = ""
            b_q = ""
            pred_sel = None
            pred_sel_name = None
            bright_proxy = False

            if left is not None and top is not None and final_mode in (1, 2):
                proxy = np.rint((np.asarray(left, dtype=np.float64) + np.asarray(top, dtype=np.float64)) * 0.5)
                proxy_mean = float(np.mean(proxy))
                proxy_std = float(np.std(proxy))
                bright_proxy = proxy_mean > BRIGHT_THRESH[1]
                ref = left if final_mode == 1 else top
                ref_mean = float(np.mean(ref))
                ref_std = float(np.std(ref))

                if bright_proxy and bright_proxy_ref_select:
                    candidates = [
                        ("left", left),
                        ("top", top),
                        ("proxy", proxy),
                    ]
                    cand_stats = []
                    for name, blk_c in candidates:
                        m = float(np.mean(blk_c))
                        s = float(np.std(blk_c))
                        cand_stats.append((name, blk_c, s, abs(m - proxy_mean)))
                    min_std = min(cs[2] for cs in cand_stats)
                    std_candidates = [cs for cs in cand_stats if abs(cs[2] - min_std) <= 1e-9]
                    min_mean_diff = min(cs[3] for cs in std_candidates)
                    mean_candidates = [cs for cs in std_candidates if abs(cs[3] - min_mean_diff) <= 1e-9]
                    if len(mean_candidates) > 1:
                        base_name = "left" if ref is left else "top"
                        prefer_order = [base_name, "proxy", "left", "top"]
                        mean_candidates.sort(key=lambda cs: prefer_order.index(cs[0]))
                    pred_sel_name = mean_candidates[0][0]
                    pred_sel = np.asarray(mean_candidates[0][1], dtype=np.float64)
                    pred_mode_variant = f"ref_{pred_sel_name}"
                elif bright_proxy and bright_a1_dc:
                    b_q_val = float(np.rint(proxy_mean - ref_mean))
                    pred_dc = np.clip(np.asarray(ref, dtype=np.float64) + b_q_val, 0.0, 255.0)
                    pred_mode_variant = "dc_comp"
                    b_q = float(b_q_val)

            # Prediction effectiveness
            raw_energy = float(np.mean(np.abs(blk - 128.0)))
            pred_energy_base = float(np.mean(np.abs(blk - pred_base)))
            pred_energy_affine = pred_energy_base
            affine_selected = 0

            pred_final = blk - residual

            if pred_sel is not None:
                pred_energy_affine = float(np.mean(np.abs(blk - pred_sel)))
                affine_selected = 1
            elif pred_dc is not None:
                pred_energy_affine = float(np.mean(np.abs(blk - pred_dc)))
                affine_selected = 1

            pred_energy = float(np.mean(np.abs(blk - pred_final)))
            gain_ratio = float(pred_energy / raw_energy) if raw_energy > 1e-9 else 0.0

            # Residual sparsity (with final pred)
            near_zero_ratio = float(np.mean(np.abs(blk - pred_final) < 0.5))

            if final_mode == 3 and bright_proxy:
                if bright_proxy_fallback:
                    pred_mode_variant = "proxy_fallback"
                elif bright_proxy_flat_only and proxy_std is not None and proxy_std > bright_proxy_flat_std_max:
                    pred_mode_variant = "proxy_flat_reject"

            # Transform energy
            coeff_flat = coeff.reshape(64)
            energy_total = float(np.sum(coeff_flat * coeff_flat))
            lf_energy = float(np.sum(coeff_flat[lf_idx] ** 2))
            hf_energy = float(np.sum(coeff_flat[hf_idx] ** 2))
            lf_energy_ratio = float(lf_energy / energy_total) if energy_total > 1e-9 else 0.0
            hf_energy_ratio = float(hf_energy / energy_total) if energy_total > 1e-9 else 0.0

            # Quant / recon
            qnz = int(np.count_nonzero(quant))
            qzero_ratio = float(1.0 - (qnz / 64.0))
            recon_error = float(np.mean(np.abs(recon_blk - blk)))

            row = {
                "image_id": image_id,
                "method": method,
                "q": int(q),
                "block_x": int(bx),
                "block_y": int(by),
                "block_mean": mean_val,
                "brightness_bin": bbin,
                "gate_pass": gate_pass,
                "consensus_pass": consensus_pass,
                "final_mode": final_mode,
                "kernel_build_ok": int(kernel_ok),
                "transform_ok": transform_ok,
                "fallback_used": fallback_used,
                "raw_energy": raw_energy,
                "pred_energy": pred_energy,
                "gain_ratio": gain_ratio,
                "near_zero_ratio": near_zero_ratio,
                "coeff_energy_total": energy_total,
                "lf_energy_ratio": lf_energy_ratio,
                "hf_energy_ratio": hf_energy_ratio,
                "quant_nonzero_count": qnz,
                "quant_zero_ratio": qzero_ratio,
                "recon_error": recon_error,
                "pred_mode_variant": pred_mode_variant,
                "proxy_mean": proxy_mean if proxy_mean is not None else "",
                "proxy_std": proxy_std if proxy_std is not None else "",
                "ref_mean": ref_mean if ref_mean is not None else "",
                "ref_std": ref_std if ref_std is not None else "",
                "a_q": a_q,
                "b_q": b_q,
                "pred_energy_base": pred_energy_base,
                "pred_energy_affine": pred_energy_affine,
                "affine_selected": affine_selected,
            }
            rows.append(row)

    masks = {
        "gate_pass_mask": gate_pass_mask,
        "final_hv_mask": final_hv_mask,
        "adaptive_success_mask": adaptive_success_mask,
        "fallback_mask": fallback_mask,
        "brightness_map": brightness_map,
    }

    return rows, masks


def summarize(rows: List[dict]) -> List[dict]:
    groups = {}
    for r in rows:
        key = (r["image_id"], r["method"], r["q"], r["brightness_bin"])
        groups.setdefault(key, []).append(r)

    out = []
    for (image_id, method, q, bbin), items in groups.items():
        n = len(items)
        def mean_of(k):
            return float(sum(float(x[k]) for x in items) / max(n, 1))
        out.append({
            "image_id": image_id,
            "method": method,
            "q": int(q),
            "brightness_bin": bbin,
            "count": n,
            "gate_pass_rate": mean_of("gate_pass"),
            "consensus_pass_rate": mean_of("consensus_pass"),
            "fallback_rate": mean_of("fallback_used"),
            "kernel_ok_rate": mean_of("kernel_build_ok"),
            "raw_energy": mean_of("raw_energy"),
            "pred_energy": mean_of("pred_energy"),
            "gain_ratio": mean_of("gain_ratio"),
            "near_zero_ratio": mean_of("near_zero_ratio"),
            "coeff_energy_total": mean_of("coeff_energy_total"),
            "lf_energy_ratio": mean_of("lf_energy_ratio"),
            "hf_energy_ratio": mean_of("hf_energy_ratio"),
            "quant_nonzero_count": mean_of("quant_nonzero_count"),
            "quant_zero_ratio": mean_of("quant_zero_ratio"),
            "recon_error": mean_of("recon_error"),
        })
    return out


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    images = [p for p in sorted(DATASET_DIR.iterdir()) if p.is_file() and p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}]
    images = [p for p in images if p.stem in IMAGE_IDS]

    if not images:
        raise RuntimeError("No matching images found.")

    # Force hvn_det S path (no bitstream change)
    os.environ["FASTJPEG_HVN_TRANSFORM_EXPERIMENT"] = "S"
    os.environ["FASTJPEG_HVN_AXIS_MIXED"] = "1"

    methods = [
        ("baseline", {}),
        ("bright_proxy_fallback", {"FASTJPEG_BRIGHT_PROXY_FALLBACK": "1"}),
        ("bright_proxy_flat_only", {"FASTJPEG_BRIGHT_PROXY_FLAT_ONLY": "1", "FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX": "2.0"}),
        ("bright_proxy_ref_select", {"FASTJPEG_BRIGHT_PROXY_REF_SELECT": "1"}),
    ]

    all_rows: list[dict] = []

    for img_path in images:
        image_id = img_path.stem
        rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
        ycbcr = rgb_to_ycbcr(rgb)
        y = ycbcr[..., 0]

        blocks_y = partition(y)
        hb = int((rgb.shape[0] + 7) // 8)
        wb = int((rgb.shape[1] + 7) // 8)

        for q in QS:
            for method, env_flags in methods:
                # Patch kernel builder to record per-block ok
                trace = KernelTrace(ok_list=[])
                hvn_sobel.build_consensus_klt_kernel = _make_kernel_wrapper(trace)

                for k in [
                    "FASTJPEG_BRIGHT_A1_DC",
                    "FASTJPEG_BRIGHT_PROXY_FALLBACK",
                    "FASTJPEG_BRIGHT_PROXY_FLAT_ONLY",
                    "FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX",
                    "FASTJPEG_BRIGHT_PROXY_REF_SELECT",
                ]:
                    os.environ.pop(k, None)
                for k, v in env_flags.items():
                    os.environ[k] = str(v)

                QY = scale_quant_table(quantization_table_lum, q)

                dct_y, quant_y, recon_y, residual_y, mode_map, _ov, _base = enc_mod._predictive_encode_quant_y_pixel_domain(
                    blocks_y,
                    np.asarray(QY, dtype=np.float64),
                    None,
                    residual_shift=0.0,
                    variant="hvn_det",
                    selector=os.environ.get("FASTJPEG_PRED_SELECTOR", "diff"),
                    dir_gate_thresh=float(os.environ.get("FASTJPEG_PRED_HV_GATE_THRESH", "2.0")),
                    lshape_t=int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3"))),
                    dc_gate_thresh=float(os.environ.get("FASTJPEG_PRED_DC_GATE_THRESH", "2.0")),
                    tau=None,
                    hb=hb,
                    wb=wb,
                )

                hvn_sobel.build_consensus_klt_kernel = orig_build

                rows, masks = compute_block_stats(
                    blocks_y,
                    recon_y,
                    residual_y,
                    dct_y,
                    quant_y,
                    mode_map,
                    trace.ok_list,
                    hb,
                    wb,
                    method,
                    image_id,
                    q,
                )

                # Save per-image per-q CSV
                out_dir = OUT_ROOT / image_id / method / f"q{q:03d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                block_csv = out_dir / "block_stats.csv"
                if block_csv.exists():
                    with block_csv.open("r", encoding="utf-8", newline="") as f:
                        r = csv.DictReader(f)
                        for row in r:
                            all_rows.append(row)
                else:
                    if rows:
                        with block_csv.open("w", encoding="utf-8", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                            w.writeheader()
                            w.writerows(rows)

                    # Save masks
                    np.save(out_dir / "gate_pass_mask.npy", masks["gate_pass_mask"])
                    np.save(out_dir / "final_hv_mask.npy", masks["final_hv_mask"])
                    np.save(out_dir / "adaptive_success_mask.npy", masks["adaptive_success_mask"])
                    np.save(out_dir / "fallback_mask.npy", masks["fallback_mask"])
                    np.save(out_dir / "brightness_map.npy", masks["brightness_map"])

                    all_rows.extend(rows)

    # Summary
    summary_rows = summarize(all_rows)
    if summary_rows:
        out_path = OUT_ROOT / "summary_by_image_method_q_brightness.csv"
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

    # Bright-only compare summary
    bright_rows = [r for r in summary_rows if r.get("brightness_bin") == "bright"]
    if bright_rows:
        out_path = OUT_ROOT / "summary_bright_affine_compare.csv"
        with out_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bright_rows[0].keys()))
            w.writeheader()
            w.writerows(bright_rows)

    print(f"[DONE] images={len(images)} q={len(QS)} methods={len(methods)}")
    print(f"[DONE] summary={OUT_ROOT / 'summary_by_image_method_q_brightness.csv'}")
    print(f"[DONE] bright_summary={OUT_ROOT / 'summary_bright_affine_compare.csv'}")


if __name__ == "__main__":
    main()

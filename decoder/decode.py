"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen
"""
import os
import numpy as np

from util import EncodingResult, logger, huffman_tables as fixed_ht
from util.predict import (
    choose_hvn_det_mode_from_recon,
    build_hvn_det_predict_block,
    _energy_diff,
    reconstruct_pixels_from_residual,
    reconstruct_pixels_from_residual_dc_only_gated,
    reconstruct_pixels_from_residual_hvdc_gated,
    reconstruct_pixels_from_residual_hvdc_tau_override,
)
from util.hvn_transform import (
    load_hvn_plan_from_env,
    inverse_residual_block,
    kernel_step_count,
)
from util.hvn_sobel_consensus_klt import (
    choose_sobel_consensus_mode_from_recon,
    choose_sobel_triplet_threshold_mode_from_recon,
    inverse_residual_block_sobel_consensus,
)
from util.encoding_stages import (
    STAGE_JPEG, STAGE_INTERLEAVER, STAGE_AC, STAGE_DC, STAGE_RLE, STAGE_DPCM,
    STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS
)

from .dpcm_decode import dpcm_decode
from .rle_decode import rle_decode_mcus
from .dezigzag import dezigzag
from .quantization_decode import dequantize
from .idct import IDCT
from .mcu_reconstruction import mcus_to_ycbcr_array, detect_errors

# IMPORTANT: use python-standard bitreader/decoder
from .huffman_decode_py import deinterleave, huffman_decode_dc, huffman_decode_ac

# IMPORTANT: parser returns scan_bytes (bytes) now
from .jpeg_parser import parse_jpeg_bitstream


# =========================
# Inverse transform helpers
# =========================
_T_CACHE_DEC: dict[str, np.ndarray] = {}


def _hadamard8() -> np.ndarray:
    H = np.array([[1, 1], [1, -1]], dtype=np.float64)
    for _ in range(2):  # 2->4->8
        H = np.block([[H, H],
                      [H, -H]])
    return H / np.sqrt(8.0)


def _load_T_dec(T_path: str) -> np.ndarray:
    T_path = os.path.normpath(T_path)
    if T_path in _T_CACHE_DEC:
        return _T_CACHE_DEC[T_path]
    if not os.path.exists(T_path):
        raise FileNotFoundError(f"T_path not found: {T_path}")
    T = np.load(T_path)
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (8, 8):
        raise ValueError(f"T must be shape (8,8), got {T.shape} from {T_path}")
    _T_CACHE_DEC[T_path] = T
    return T


def _apply_inverse_T(coeff_8x8: np.ndarray, T: np.ndarray) -> np.ndarray:
    """
    coeff_8x8: (N,8,8)
    X = T^T @ C @ T   (returns centered, i.e., do +128 outside)
    """
    coeff_8x8 = np.asarray(coeff_8x8, dtype=np.float64)
    # tmp = T^T @ C
    # NOTE: use T[i,j] (not T[j,i]) so this is actually T^T.
    tmp = np.einsum("ij,nik->njk", T, coeff_8x8, optimize=True)
    # out = tmp @ T
    out = np.einsum("nij,jk->nik", tmp, T, optimize=True)
    return out


def _idct2_blocks(coeff_8x8: np.ndarray) -> np.ndarray:
    """
    IDCT on (N,8,8). Prefer project implementation if compatible; fallback to scipy.
    """
    coeff_8x8 = np.asarray(coeff_8x8, dtype=np.float64)

    # Try project's IDCT first (some repos expose as callable/class)
    try:
        if callable(IDCT):
            out = IDCT(coeff_8x8)
            out = np.asarray(out, dtype=np.float64)
            if out.shape == coeff_8x8.shape:
                return out
        try:
            obj = IDCT()
            out = obj(coeff_8x8)
            out = np.asarray(out, dtype=np.float64)
            if out.shape == coeff_8x8.shape:
                return out
        except Exception:
            pass
    except Exception:
        pass

    # Fallback
    from scipy.fftpack import idct
    return idct(idct(coeff_8x8, axis=2, norm="ortho"), axis=1, norm="ortho")


def _block_stats(x: np.ndarray) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def _reconstruct_hvn_det_from_coeff(
    coeff_blocks: np.ndarray,
    *,
    hb: int,
    wb: int,
    residual_shift: float,
    selector: str,
    dir_gate_thresh: float,
    lshape_t: int,
    gate_variant: str,
    grad_consistency_thresh: float,
    edge_strength_thresh: float,
    none_fallback_thresh: float,
    edge_reject_thresh: float,
    edge_consistency_thresh: float,
    predictor_variant: str,
    linear_clip: float,
    sobel_energy_min: float,
    sobel_ratio_th: float,
    sobel_margin_th: float,
    cov_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    coeff = np.asarray(coeff_blocks, dtype=np.float64)
    if coeff.ndim != 3 or coeff.shape[1:] != (8, 8):
        raise ValueError(f"coeff_blocks must be (N,8,8), got {coeff.shape}")
    n = int(coeff.shape[0])
    if hb * wb != n:
        raise ValueError(f"num coeff blocks {n} is not a full grid ({hb}x{wb})")

    plan = load_hvn_plan_from_env()
    hvn_axis_mixed = os.environ.get("FASTJPEG_HVN_AXIS_MIXED", "0").lower().strip() in ("1", "true", "yes", "on")
    hvn_force_dct_residual = os.environ.get("FASTJPEG_HVN_FORCE_DCT_RESIDUAL", "0").lower().strip() in ("1", "true", "yes", "on")
    hvn_dc_risk_gate = os.environ.get("FASTJPEG_HVN_DC_RISK_GATE", "0").lower().strip() in ("1", "true", "yes", "on")
    hvn_dc_risk_feat = os.environ.get("FASTJPEG_HVN_DC_RISK_FEAT", "lt").lower().strip()
    hvn_dc_risk_thresh = float(os.environ.get("FASTJPEG_HVN_DC_RISK_THRESH", "0.0"))
    hvn_dc_risk_benefit_feat = os.environ.get("FASTJPEG_HVN_DC_RISK_BENEFIT", "var").lower().strip()
    hvn_dc_risk_benefit_thresh = float(os.environ.get("FASTJPEG_HVN_DC_RISK_BENEFIT_THRESH", "0.0"))
    hvn_dc_risk_fallback = os.environ.get("FASTJPEG_HVN_DC_RISK_FALLBACK", "none").lower().strip()
    bright_a1_dc = os.environ.get("FASTJPEG_BRIGHT_A1_DC", "0").lower().strip() in ("1", "true", "yes", "on")
    bright_low = float(os.environ.get("FASTJPEG_BRIGHT_LOW", "64"))
    bright_high = float(os.environ.get("FASTJPEG_BRIGHT_HIGH", "192"))
    bright_proxy_fallback = os.environ.get("FASTJPEG_BRIGHT_PROXY_FALLBACK", "0").lower().strip() in ("1", "true", "yes", "on")
    bright_proxy_fallback_mode = os.environ.get("FASTJPEG_BRIGHT_PROXY_FALLBACK_MODE", "none").lower().strip()
    bright_proxy_flat_only = os.environ.get("FASTJPEG_BRIGHT_PROXY_FLAT_ONLY", "0").lower().strip() in ("1", "true", "yes", "on")
    bright_proxy_flat_std_max = float(os.environ.get("FASTJPEG_BRIGHT_PROXY_FLAT_STD_MAX", "2.0"))
    bright_proxy_ref_select = os.environ.get("FASTJPEG_BRIGHT_PROXY_REF_SELECT", "0").lower().strip() in ("1", "true", "yes", "on")
    print(
        "[HVN-TRANSFORM][DEC] "
        f"experiment={plan.strategy} order=axis=1(horizontal) then axis=0(vertical)"
    )

    recon = np.empty_like(coeff, dtype=np.float64)
    residual = np.empty_like(coeff, dtype=np.float64)
    mm = np.empty((hb, wb), dtype=np.uint8)

    stats = {
        "transform_experiment": str(plan.strategy),
        "separable_order": "axis=1(horizontal) then axis=0(vertical)",
        "h_block_count": 0,
        "v_block_count": 0,
        "none_block_count": 0,
        "kernel_used_block_count": 0,
        "kernel_step_count": 0,
        "total_step_count": 0,
    }
    if str(plan.strategy).upper() in ("S", "T"):
        stats["sobel_h_candidate_block_count"] = 0
        stats["sobel_v_candidate_block_count"] = 0
        stats["consensus_h_block_count"] = 0
        stats["consensus_v_block_count"] = 0
        stats["consensus_fail_block_count"] = 0
        stats["cov_degenerate_block_count"] = 0
        stats["adaptive_kernel_success_block_count"] = 0

    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None
            top_left = recon[i - wb - 1] if (row > 0 and col > 0) else None

            if str(plan.strategy).upper() in ("S", "T"):
                if str(plan.strategy).upper() == "T":
                    t_rule = os.environ.get("FASTJPEG_HVN_T_MODE_RULE", "strict3")
                    mode, sobel_stats = choose_sobel_triplet_threshold_mode_from_recon(
                        left,
                        top,
                        top_left,
                        sobel_energy_min=sobel_energy_min,
                        sobel_ratio_th=sobel_ratio_th,
                        sobel_margin_th=sobel_margin_th,
                        mode_rule=t_rule,
                    )
                else:
                    mode, sobel_stats = choose_sobel_consensus_mode_from_recon(
                        left,
                        top,
                        top_left,
                        sobel_energy_min=sobel_energy_min,
                        sobel_ratio_th=sobel_ratio_th,
                        sobel_margin_th=sobel_margin_th,
                    )
                stats["sobel_h_candidate_block_count"] += int(sobel_stats.get("sobel_h_candidate", 0))
                stats["sobel_v_candidate_block_count"] += int(sobel_stats.get("sobel_v_candidate", 0))
                stats["consensus_h_block_count"] += int(sobel_stats.get("consensus_h", 0))
                stats["consensus_v_block_count"] += int(sobel_stats.get("consensus_v", 0))
                stats["consensus_fail_block_count"] += int(sobel_stats.get("consensus_fail", 0))
            else:
                mode = choose_hvn_det_mode_from_recon(
                    left,
                    top,
                    selector=selector,
                    dir_gate_thresh=dir_gate_thresh,
                    lshape_t=lshape_t,
                    gate_variant=gate_variant,
                    grad_consistency_thresh=grad_consistency_thresh,
                    edge_strength_thresh=edge_strength_thresh,
                    none_fallback_thresh=none_fallback_thresh,
                    edge_reject_thresh=edge_reject_thresh,
                    edge_consistency_thresh=edge_consistency_thresh,
                )

            # Optional DC-risk two-stage gate for H/V: neighbors only.
            force_dct_block = False
            if hvn_dc_risk_gate and left is not None and top is not None and int(mode) in (1, 2):
                lm = float(np.mean(left))
                tm = float(np.mean(top))
                proxy = 0.5 * (lm + tm)
                refm = lm if int(mode) == 1 else tm
                risk_lt = abs(lm - tm)
                risk_refp = abs(refm - proxy)
                if hvn_dc_risk_feat in ("lt", "l_t"):
                    risk = risk_lt
                elif hvn_dc_risk_feat in ("refp", "ref_p"):
                    risk = risk_refp
                elif hvn_dc_risk_feat in ("sum", "lt+refp", "combo"):
                    risk = risk_lt + risk_refp
                else:
                    risk = risk_lt

                proxy_blk = 0.5 * (np.asarray(left, dtype=np.float64) + np.asarray(top, dtype=np.float64))
                if hvn_dc_risk_benefit_feat in ("var", "variance"):
                    benefit = float(np.var(proxy_blk))
                elif hvn_dc_risk_benefit_feat in ("grad", "grad_energy"):
                    ex = float(np.mean(np.abs(proxy_blk[:, 1:] - proxy_blk[:, :-1])))
                    ey = float(np.mean(np.abs(proxy_blk[1:, :] - proxy_blk[:-1, :])))
                    benefit = ex + ey
                elif hvn_dc_risk_benefit_feat in ("consistency", "direction_consistency"):
                    ex_l, ey_l = _energy_diff(np.asarray(left, dtype=np.float64))
                    ex_t, ey_t = _energy_diff(np.asarray(top, dtype=np.float64))
                    d_l = float(ex_l - ey_l)
                    d_t = float(ex_t - ey_t)
                    denom = max(abs(d_l) + abs(d_t), 1e-9)
                    benefit = 1.0 - abs(d_l - d_t) / denom
                elif hvn_dc_risk_benefit_feat in ("corr", "corr_lt"):
                    lflat = np.asarray(left, dtype=np.float64).reshape(-1)
                    tflat = np.asarray(top, dtype=np.float64).reshape(-1)
                    lstd = float(np.std(lflat))
                    tstd = float(np.std(tflat))
                    if lstd <= 1e-9 or tstd <= 1e-9:
                        benefit = 0.0
                    else:
                        cov = float(np.mean((lflat - float(np.mean(lflat))) * (tflat - float(np.mean(tflat)))))
                        benefit = max(0.0, min(1.0, cov / (lstd * tstd + 1e-9)))
                else:
                    benefit = float(np.var(proxy_blk))

                if risk > hvn_dc_risk_thresh and benefit < hvn_dc_risk_benefit_thresh:
                    if hvn_dc_risk_fallback in ("none", "fallback_none"):
                        mode = 3
                    elif hvn_dc_risk_fallback in ("dc", "fallback_dc"):
                        mode = 0 if (left is not None or top is not None) else 3
                    elif hvn_dc_risk_fallback in ("pred_dct", "dct"):
                        force_dct_block = True
                    else:
                        mode = 3

            # Bright-proxy conservative gating (neighbors only, deterministic).
            if left is not None and top is not None:
                def _apply_bright_proxy_fallback() -> None:
                    nonlocal mode, force_dct_block
                    if bright_proxy_fallback_mode in ("dc", "fallback_dc"):
                        mode = 0 if (left is not None or top is not None) else 3
                    elif bright_proxy_fallback_mode in ("pred_dct", "dct"):
                        force_dct_block = True
                    else:
                        mode = 3

                proxy = np.rint((np.asarray(left, dtype=np.float64) + np.asarray(top, dtype=np.float64)) * 0.5)
                proxy_mean = float(np.mean(proxy))
                proxy_std = float(np.std(proxy))
                if proxy_mean > bright_high:
                    if bright_proxy_flat_only and proxy_std > bright_proxy_flat_std_max:
                        _apply_bright_proxy_fallback()
                    if bright_proxy_fallback:
                        _apply_bright_proxy_fallback()
            mm[row, col] = np.uint8(mode)

            if str(plan.strategy).upper() in ("S", "T"):
                if not hvn_force_dct_residual:
                    stats["total_step_count"] += 2
                    if int(mode) in (1, 2):
                        stats["kernel_step_count"] += 2
            else:
                k_steps, t_steps = kernel_step_count(int(mode), plan)
                stats["kernel_step_count"] += int(k_steps)
                stats["total_step_count"] += int(t_steps)
                if int(k_steps) > 0:
                    stats["kernel_used_block_count"] += 1
            if int(mode) == 1:
                stats["h_block_count"] += 1
            elif int(mode) == 2:
                stats["v_block_count"] += 1
            else:
                stats["none_block_count"] += 1

            pred = build_hvn_det_predict_block(
                left,
                top,
                mode,
                dtype=np.float64,
                predictor_variant=predictor_variant,
                linear_clip=linear_clip,
            )
            # Bright-proxy ref selection (no side-info, deterministic).
            if left is not None and top is not None and int(mode) in (1, 2):
                proxy = np.rint((np.asarray(left, dtype=np.float64) + np.asarray(top, dtype=np.float64)) * 0.5)
                proxy_mean = float(np.mean(proxy))
                if proxy_mean > bright_high and bright_proxy_ref_select:
                    ref_base = left if int(mode) == 1 else top
                    candidates = [
                        ("left", left),
                        ("top", top),
                        ("proxy", proxy),
                    ]
                    cand_stats = []
                    for name, blk in candidates:
                        m = float(np.mean(blk))
                        s = float(np.std(blk))
                        cand_stats.append((name, blk, s, abs(m - proxy_mean)))
                    min_std = min(cs[2] for cs in cand_stats)
                    std_candidates = [cs for cs in cand_stats if abs(cs[2] - min_std) <= 1e-9]
                    min_mean_diff = min(cs[3] for cs in std_candidates)
                    mean_candidates = [cs for cs in std_candidates if abs(cs[3] - min_mean_diff) <= 1e-9]
                    if len(mean_candidates) > 1:
                        base_name = "left" if ref_base is left else "top"
                        prefer_order = [base_name, "proxy", "left", "top"]
                        mean_candidates.sort(key=lambda cs: prefer_order.index(cs[0]))
                    pred = np.asarray(mean_candidates[0][1], dtype=np.float64)
                # Bright-proxy DC compensation (no side-info, deterministic).
                elif bright_a1_dc:
                    proxy = np.rint((np.asarray(left, dtype=np.float64) + np.asarray(top, dtype=np.float64)) * 0.5)
                    proxy_mean = float(np.mean(proxy))
                    if proxy_mean > bright_high:
                        ref = left if int(mode) == 1 else top
                        ref_mean = float(np.mean(ref))
                        b_q = float(np.rint(proxy_mean - ref_mean))
                        pred = np.clip(np.asarray(ref, dtype=np.float64) + b_q, 0.0, 255.0)
            if str(plan.strategy).upper() in ("S", "T"):
                if hvn_force_dct_residual or force_dct_block:
                    residual_blk = _idct2_blocks(coeff[i:i + 1])[0] + float(residual_shift)
                else:
                    residual_left = residual[i - 1] if col > 0 else None
                    residual_top = residual[i - wb] if row > 0 else None
                    residual_top_left = residual[i - wb - 1] if (row > 0 and col > 0) else None
                    residual_blk, cov_fallback, kernel_success = inverse_residual_block_sobel_consensus(
                        coeff[i],
                        mode=int(mode),
                        left=left,
                        top=top,
                        top_left=top_left,
                        cov_eps=float(cov_eps),
                        residual_left=residual_left,
                        residual_top=residual_top,
                        residual_top_left=residual_top_left,
                        axis_mixed=hvn_axis_mixed,
                    )
                    if cov_fallback:
                        stats["cov_degenerate_block_count"] += 1
                    if kernel_success:
                        stats["kernel_used_block_count"] += 1
                        stats["adaptive_kernel_success_block_count"] += 1
                    residual_blk = residual_blk + float(residual_shift)
            else:
                if hvn_force_dct_residual or force_dct_block:
                    residual_blk = _idct2_blocks(coeff[i:i + 1])[0] + float(residual_shift)
                else:
                    residual_blk = inverse_residual_block(coeff[i], int(mode), plan) + float(residual_shift)

            # Align NONE-mode residual with JPEG_STD semantics (DCT on block-128).
            # When encoder applied 128 level shift for NONE (residual_shift==0 case),
            # we add 128 back here before reconstruction.
            if int(mode) == 3 and float(residual_shift) == 0.0:
                residual_blk = residual_blk + 128.0
            residual[i] = residual_blk
            recon[i] = residual_blk + pred

    if n > 0:
        stats["kernel_used_block_ratio"] = float(stats["kernel_used_block_count"] / n)
    else:
        stats["kernel_used_block_ratio"] = 0.0

    return recon, mm, residual, stats


def _inverse_custom_blocks(coeff_8x8: np.ndarray, T: np.ndarray, alpha: float) -> np.ndarray:
    """
    Inverse for custom separable transform used in your encoder:
      forward: C = alpha * T @ (X-128) @ T^T
      inverse: (X-128) = T^T @ (C/alpha) @ T
    returns centered (X-128)
    """
    coeff_8x8 = np.asarray(coeff_8x8, dtype=np.float64)
    if alpha == 0.0:
        alpha = 1.0
    coeff_8x8 = coeff_8x8 / alpha
    return _apply_inverse_T(coeff_8x8, T)


def _inverse_auto_y(
    y_coeff: np.ndarray,
    mode_map: np.ndarray,
    *,
    t_scc_path: str,
    t_sccall_path: str,
    alpha: float,
) -> np.ndarray:
    """
    Inverse-transform Y blocks per mode_map.

    mode_map values:
      0 = DCT
      1 = HORIZONTAL (placeholder => scc)
      2 = VERTICAL   (placeholder => sccall)
    """
    mm = np.asarray(mode_map, dtype=np.uint8)
    if mm.ndim != 2:
        raise ValueError(f"mode_map must be 2D, got shape {mm.shape}")

    y_coeff = np.asarray(y_coeff, dtype=np.float64)
    if y_coeff.ndim != 3 or y_coeff.shape[1:] != (8, 8):
        raise ValueError(f"y_coeff must be (N,8,8), got {y_coeff.shape}")
    if mm.size != y_coeff.shape[0]:
        raise ValueError(f"mode_map size {mm.size} does not match blocks {y_coeff.shape[0]}")

    flat = mm.reshape(-1)
    out = np.empty_like(y_coeff, dtype=np.float64)

    idx_dct = np.flatnonzero(flat == 0)
    idx_scc = np.flatnonzero(flat == 1)
    idx_sccall = np.flatnonzero(flat == 2)

    if idx_dct.size:
        out[idx_dct] = _idct2_blocks(y_coeff[idx_dct])

    if idx_scc.size:
        T = _load_T_dec(t_scc_path)
        out[idx_scc] = _inverse_custom_blocks(y_coeff[idx_scc], T, alpha)

    if idx_sccall.size:
        T = _load_T_dec(t_sccall_path)
        out[idx_sccall] = _inverse_custom_blocks(y_coeff[idx_sccall], T, alpha)

    return out


def _get_huff_tables_from_parse_result(parse_result):
    """
    parse_jpeg_bitstream returns:
      - legacy: (scan_bytes, quant_lum, quant_chrom)
      - legacy: (scan_bytes, quant_lum, quant_chrom, huff_tables)
      - current: (scan_bytes, quant_lum, quant_chrom, huff_tables, mode_map)
      - current: (scan_bytes, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map)
      - current: (scan_bytes, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map)

        Always returns 7 items:
            scan_bytes, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map
    """
    if not isinstance(parse_result, tuple):
        raise TypeError("parse_jpeg_bitstream must return a tuple")
    if len(parse_result) == 3:
        huffman_bitstream, quant_lum, quant_chrom = parse_result
        return huffman_bitstream, quant_lum, quant_chrom, None, None, None, None
    if len(parse_result) == 4:
        huffman_bitstream, quant_lum, quant_chrom, huff_tables = parse_result
        return huffman_bitstream, quant_lum, quant_chrom, huff_tables, None, None, None
    if len(parse_result) == 5:
        huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map = parse_result
        return huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, None, None
    if len(parse_result) == 6:
        huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map = parse_result
        return huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, None
    if len(parse_result) == 7:
        huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map = parse_result
        return huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map
    raise ValueError(f"Unexpected parse_jpeg_bitstream return length: {len(parse_result)}")


def decode(encoding_result: EncodingResult, last_encoding_stage: str) -> np.ndarray:
    """Decode JPEG-encoded data back to YCbCr image array."""
    img_width = encoding_result.img_width
    img_height = encoding_result.img_height
    logger.info(f"Decoder is running in '{last_encoding_stage}' mode")

    huffman_bitstream = None
    dpcm_y = dpcm_cb = dpcm_cr = None
    rle_y = rle_cb = rle_cr = None
    dc_y = dc_cb = dc_cr = None
    ac_y = ac_cb = ac_cr = None
    quant_y = quant_cb = quant_cr = None
    dct_y = dct_cb = dct_cr = None
    mcus_y = mcus_cb = mcus_cr = None

    huff_tables = None

    mcu_cols = (img_width + 7) // 8
    mcu_rows = (img_height + 7) // 8
    num_mcus = mcu_cols * mcu_rows

    SKIP_JPEG_PARSING = [STAGE_INTERLEAVER, STAGE_AC, STAGE_DC, STAGE_RLE, STAGE_DPCM,
                         STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_DEINTERLEAVE = [STAGE_AC, STAGE_DC, STAGE_RLE, STAGE_DPCM,
                         STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_HUFFMAN_AC_DECODE = [STAGE_DC, STAGE_RLE, STAGE_DPCM, STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_HUFFMAN_DC_DECODE = [STAGE_RLE, STAGE_DPCM, STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_RLE_DECODE = [STAGE_DPCM, STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_DPCM_DECODE = [STAGE_ZIGZAG, STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_DEZIGZAG = [STAGE_QUANT, STAGE_DCT, STAGE_MCUS]
    SKIP_DEQUANTIZATION = [STAGE_DCT, STAGE_MCUS]
    SKIP_INV_TRANSFORM = [STAGE_MCUS]

    encoded_dc_y = encoded_dc_cb = encoded_dc_cr = None
    encoded_ac_y = encoded_ac_cb = encoded_ac_cr = None

    # Reverse Step 11: Parse JPEG bitstream
    if last_encoding_stage not in SKIP_JPEG_PARSING:
        if encoding_result.jpeg_bitstream is None:
            raise ValueError("JPEG stage requires jpeg_bitstream in encoding_result")

        logger.info("Reverse Step 11: Parsing JPEG bitstream...")
        parse_result = parse_jpeg_bitstream(encoding_result.jpeg_bitstream)
        huffman_bitstream, quant_lum, quant_chrom, huff_tables, mode_map, predict_mode_map, predict_override_map = _get_huff_tables_from_parse_result(parse_result)
        encoding_result.quantization_table_lum = quant_lum
        encoding_result.quantization_table_chrom = quant_chrom
        encoding_result.mode_map = mode_map
        encoding_result.predict_mode_map = predict_mode_map
        encoding_result.predict_override_map = predict_override_map

        logger.info(f"[DEBUG] type(huffman_bitstream)={type(huffman_bitstream)} len={len(huffman_bitstream)}")

    # Reverse Step 10: Deinterleave
    if last_encoding_stage not in SKIP_DEINTERLEAVE:
        if huffman_bitstream is None:
            if encoding_result.huffman_bitstream is None:
                raise ValueError(f"{last_encoding_stage} stage requires huffman_bitstream in encoding_result")
            huffman_bitstream = encoding_result.huffman_bitstream

        logger.info("Reverse Step 10: Deinterleaving bitstream...")
        if huff_tables is not None:
            encoded_dc_y, encoded_dc_cb, encoded_dc_cr, encoded_ac_y, encoded_ac_cb, encoded_ac_cr = deinterleave(
                huffman_bitstream, num_mcus, huff_tables
            )
        else:
            encoded_dc_y, encoded_dc_cb, encoded_dc_cr, encoded_ac_y, encoded_ac_cb, encoded_ac_cr = deinterleave(
                huffman_bitstream, num_mcus
            )
    else:
        if encoding_result.encoded_dc_y is not None:
            encoded_dc_y = encoding_result.encoded_dc_y
            encoded_dc_cb = encoding_result.encoded_dc_cb
            encoded_dc_cr = encoding_result.encoded_dc_cr
        if encoding_result.encoded_ac_y is not None:
            encoded_ac_y = encoding_result.encoded_ac_y
            encoded_ac_cb = encoding_result.encoded_ac_cb
            encoded_ac_cr = encoding_result.encoded_ac_cr

    # Decide Huffman tables
    if huff_tables is None:
        huff_tables = {
            "DC_Y": fixed_ht.DC_Y,
            "AC_Y": fixed_ht.AC_Y,
            "DC_CbCr": fixed_ht.DC_CbCr,
            "AC_CbCr": fixed_ht.AC_CbCr,
        }

    # Reverse Step 9: Huffman decode AC
    if last_encoding_stage not in SKIP_HUFFMAN_AC_DECODE:
        if encoded_ac_y is None:
            raise ValueError("AC decoding requires encoded_ac_* data")
        logger.info("Reverse Step 9: Huffman decoding AC coefficients...")
        rle_y = huffman_decode_ac(encoded_ac_y, huff_tables["AC_Y"])
        rle_cb = huffman_decode_ac(encoded_ac_cb, huff_tables["AC_CbCr"])
        rle_cr = huffman_decode_ac(encoded_ac_cr, huff_tables["AC_CbCr"])
    else:
        if encoding_result.rle_y is not None:
            rle_y = encoding_result.rle_y
            rle_cb = encoding_result.rle_cb
            rle_cr = encoding_result.rle_cr

    # Reverse Step 8: Huffman decode DC
    if last_encoding_stage not in SKIP_HUFFMAN_DC_DECODE:
        if encoded_dc_y is None:
            raise ValueError("DC decoding requires encoded_dc_* data")
        logger.info("Reverse Step 8: Huffman decoding DC coefficients...")
        dpcm_y = huffman_decode_dc(encoded_dc_y, huff_tables["DC_Y"])
        dpcm_cb = huffman_decode_dc(encoded_dc_cb, huff_tables["DC_CbCr"])
        dpcm_cr = huffman_decode_dc(encoded_dc_cr, huff_tables["DC_CbCr"])
    else:
        if encoding_result.dpcm_y is not None:
            dpcm_y = encoding_result.dpcm_y
            dpcm_cb = encoding_result.dpcm_cb
            dpcm_cr = encoding_result.dpcm_cr

    # Reverse Step 7: RLE decode AC
    if last_encoding_stage not in SKIP_RLE_DECODE:
        if rle_y is None:
            raise ValueError("RLE decoding requires rle_* data")
        logger.info("Reverse Step 7: Decoding RLE for AC coefficients...")
        ac_y = rle_decode_mcus(rle_y)
        ac_cb = rle_decode_mcus(rle_cb)
        ac_cr = rle_decode_mcus(rle_cr)
    else:
        if encoding_result.ac_y is not None:
            ac_y = encoding_result.ac_y
            ac_cb = encoding_result.ac_cb
            ac_cr = encoding_result.ac_cr

    # Reverse Step 6: DPCM decode DC
    if last_encoding_stage not in SKIP_DPCM_DECODE:
        if dpcm_y is None:
            raise ValueError("DPCM decoding requires dpcm_* data")
        logger.info("Reverse Step 6: Decoding DPCM for DC coefficients...")
        dc_y = dpcm_decode(dpcm_y)
        dc_cb = dpcm_decode(dpcm_cb)
        dc_cr = dpcm_decode(dpcm_cr)
    else:
        if encoding_result.dc_y is not None:
            dc_y = encoding_result.dc_y
            dc_cb = encoding_result.dc_cb
            dc_cr = encoding_result.dc_cr

    # Reverse Step 5: dezigzag
    if last_encoding_stage not in SKIP_DEZIGZAG:
        if dc_y is None or ac_y is None:
            raise ValueError("Dezigzag requires dc_* and ac_* data")
        logger.info("Reverse Step 5: Reconstructing quantized blocks from DC and AC coefficients...")
        num_blocks = len(dc_y)

        zigzag_y = np.empty((num_blocks, 64), dtype=ac_y.dtype)
        zigzag_cb = np.empty((num_blocks, 64), dtype=ac_cb.dtype)
        zigzag_cr = np.empty((num_blocks, 64), dtype=ac_cr.dtype)

        zigzag_y[:, 0] = dc_y
        zigzag_y[:, 1:] = ac_y
        zigzag_cb[:, 0] = dc_cb
        zigzag_cb[:, 1:] = ac_cb
        zigzag_cr[:, 0] = dc_cr
        zigzag_cr[:, 1:] = ac_cr

        per_mode_scan = os.environ.get("FASTJPEG_SCAN_MODE", "dct").lower().strip() in ("per_mode", "per-mode", "permode", "1", "true", "yes")
        if per_mode_scan and encoding_result.mode_map is not None:
            from util.scan_order import DCT_ZIGZAG_ORDER, descan_blocks_per_mode

            def _load_scan(path: str | None):
                if not path:
                    return None
                try:
                    arr = np.load(path)
                except Exception:
                    return None
                return arr

            scan_h = _load_scan(os.environ.get("FASTJPEG_SCAN_H_PATH", "").strip())
            scan_v = _load_scan(os.environ.get("FASTJPEG_SCAN_V_PATH", "").strip())
            if scan_h is None:
                scan_h = DCT_ZIGZAG_ORDER
            if scan_v is None:
                scan_v = DCT_ZIGZAG_ORDER

            mm_flat = np.asarray(encoding_result.mode_map, dtype=np.uint8).reshape(-1)
            quant_y = descan_blocks_per_mode(
                zigzag_y,
                mm_flat,
                order_dct=DCT_ZIGZAG_ORDER,
                order_h=scan_h,
                order_v=scan_v,
            )
        else:
            quant_y = dezigzag(zigzag_y)
        quant_cb = dezigzag(zigzag_cb)
        quant_cr = dezigzag(zigzag_cr)

    else:
        if encoding_result.quant_y is not None:
            quant_y = encoding_result.quant_y
            quant_cb = encoding_result.quant_cb
            quant_cr = encoding_result.quant_cr

    # Reverse Step 3: dequantize
    if last_encoding_stage not in SKIP_DEQUANTIZATION:
        if quant_y is None:
            raise ValueError("Dequantization requires quant_* data")
        if encoding_result.quantization_table_lum is None or encoding_result.quantization_table_chrom is None:
            raise ValueError("Dequantization requires quantization tables in encoding_result")

        logger.info("Reverse Step 3: Applying dequantization...")
        dct_y, dct_cb, dct_cr = dequantize(
            quant_y, quant_cb, quant_cr,
            encoding_result.quantization_table_lum,
            encoding_result.quantization_table_chrom
        )

        # Optional: per-mode quantization tables for AUTO Y blocks.
        # If FASTJPEG_QY_H_PATH / FASTJPEG_QY_V_PATH provided, use those tables;
        # otherwise fall back to base QY. FASTJPEG_QSCALE_H/V further scales per-mode tables.
        if encoding_result.mode_map is not None:
            qscale_h = float(os.environ.get("FASTJPEG_QSCALE_H", "1.0"))
            qscale_v = float(os.environ.get("FASTJPEG_QSCALE_V", "1.0"))
            if qscale_h <= 0.0:
                qscale_h = 1.0
            if qscale_v <= 0.0:
                qscale_v = 1.0

            def _load_qy(path: str | None):
                if not path:
                    return None
                try:
                    arr = np.load(path)
                except Exception:
                    return None
                arr = np.asarray(arr)
                if arr.shape == (64,):
                    arr = arr.reshape(8, 8)
                if arr.shape != (8, 8):
                    raise ValueError(f"Q table must be 8x8 or 64, got {arr.shape}")
                return arr.astype(np.int32)

            qy_h = _load_qy(os.environ.get("FASTJPEG_QY_H_PATH", "").strip())
            qy_v = _load_qy(os.environ.get("FASTJPEG_QY_V_PATH", "").strip())
            if qy_h is None:
                qy_h = encoding_result.quantization_table_lum
            if qy_v is None:
                qy_v = encoding_result.quantization_table_lum
            qy_h = np.clip((qy_h.astype(np.float64) * qscale_h), 1, 255).astype(np.int32)
            qy_v = np.clip((qy_v.astype(np.float64) * qscale_v), 1, 255).astype(np.int32)

            mm_flat = np.asarray(encoding_result.mode_map, dtype=np.uint8).reshape(-1)
            if mm_flat.shape[0] == dct_y.shape[0]:
                idx_dct = (mm_flat == 0)
                idx_h = (mm_flat == 1)
                idx_v = (mm_flat == 2)
                if np.any(idx_dct):
                    dct_y[idx_dct] = quant_y[idx_dct] * encoding_result.quantization_table_lum
                if np.any(idx_h):
                    dct_y[idx_h] = quant_y[idx_h] * qy_h
                if np.any(idx_v):
                    dct_y[idx_v] = quant_y[idx_v] * qy_v
    else:
        if encoding_result.dct_y is not None:
            dct_y = encoding_result.dct_y
            dct_cb = encoding_result.dct_cb
            dct_cr = encoding_result.dct_cr

    # Reverse Step 2: Inverse transform (Plan A)
    if last_encoding_stage not in SKIP_INV_TRANSFORM:
        if dct_y is None:
            raise ValueError("Inverse transform requires dct_* data")

        mode = os.environ.get("FASTJPEG_TRANSFORM_MODE", "dct").lower().strip()
        user_t_path = os.environ.get("FASTJPEG_T_PATH", "").strip()
        t_path = user_t_path if user_t_path else ("T_sccall.npy" if mode == "sccall" else "T_scc.npy")
        alpha = float(os.environ.get("FASTJPEG_T_SCALE", "1.0"))
        if alpha == 0.0:
            alpha = 1.0

        logger.info(f"Reverse Step 2: Applying inverse transform (Plan A: Y={mode}, CbCr=dct, alpha={alpha})...")

        y_coeff = np.asarray(dct_y, dtype=np.float64)
        cb_coeff = np.asarray(dct_cb, dtype=np.float64)
        cr_coeff = np.asarray(dct_cr, dtype=np.float64)

        if encoding_result.mode_map is not None and mode == "auto":
            t_scc_path = os.environ.get("FASTJPEG_T_PATH_SCC", "T_scc.npy")
            t_sccall_path = os.environ.get("FASTJPEG_T_PATH_SCCALL", "T_sccall.npy")
            logger.info("Reverse Step 2: Using per-block mode_map for Y inverse transform...")
            y_spatial = _inverse_auto_y(
                y_coeff,
                encoding_result.mode_map,
                t_scc_path=t_scc_path,
                t_sccall_path=t_sccall_path,
                alpha=alpha,
            )
        else:
            if mode == "dct":
                y_spatial = _idct2_blocks(y_coeff)  # centered
            elif mode == "hadamard":
                T = _hadamard8()
                y_spatial = _inverse_custom_blocks(y_coeff, T, alpha)  # centered
            elif mode in ("pca", "scc", "sccall"):
                T = _load_T_dec(t_path)
                y_spatial = _inverse_custom_blocks(y_coeff, T, alpha)  # centered
            else:
                raise ValueError(f"Unknown transform mode in decoder: {mode}")

        cb_spatial = _idct2_blocks(cb_coeff)
        cr_spatial = _idct2_blocks(cr_coeff)

        pred_env_on = os.environ.get("FASTJPEG_PREDICT_MODE", "off").lower().strip() in ("on", "1", "true", "yes")
        pred_variant = os.environ.get("FASTJPEG_PRED_VARIANT", "dc_only").lower().strip()

        if (
            encoding_result.predict_mode_map is not None
            or encoding_result.predict_override_map is not None
            or (pred_env_on and pred_variant in ("dc_only", "hvdc", "hvdc_tau", "hvn_det"))
        ):
            # In predictive mode, Y stream carries pixel-domain residual coefficients.
            # IDCT returns residual pixels directly; reconstruct with causal predictor.
            residual_level_shift_on = os.environ.get("FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT", "1").lower().strip() in ("1", "true", "yes", "on")
            residual_shift = float(os.environ.get("FASTJPEG_PRED_RESIDUAL_SHIFT", "0.0")) if residual_level_shift_on else 0.0
            if pred_variant == "hvdc_tau":
                dc_coeff = y_coeff[:, 0, 0].astype(np.float64)
                y_coeff_ac = np.asarray(y_coeff, dtype=np.float64).copy()
                y_coeff_ac[:, 0, 0] = 0.0
                y_residual = _idct2_blocks(y_coeff_ac) + residual_shift
            else:
                dc_coeff = None
                y_residual = y_spatial + residual_shift
            if pred_variant == "hvdc_tau" and encoding_result.predict_override_map is not None:
                gate_thresh = float(os.environ.get("FASTJPEG_PRED_DC_GATE_THRESH", "2.0"))
                hv_gate_thresh = float(os.environ.get("FASTJPEG_PRED_HV_GATE_THRESH", str(gate_thresh)))
                pred_selector = os.environ.get("FASTJPEG_PRED_SELECTOR", os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff")).lower().strip()
                pred_lshape_t = int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3")))
                pred_fallback_mode = int(os.environ.get("FASTJPEG_PRED_FALLBACK_MODE", "3")) & 0x03
                mcus_y, mode_map_final, mode_map_base = reconstruct_pixels_from_residual_hvdc_tau_override(
                    y_residual,
                    hb=mcu_rows,
                    wb=mcu_cols,
                    override_mask=np.asarray(encoding_result.predict_override_map, dtype=np.uint8),
                    selector=pred_selector,
                    dir_gate_thresh=hv_gate_thresh,
                    dc_gate_thresh=gate_thresh,
                    lshape_t=pred_lshape_t,
                    dc_coeff=dc_coeff,
                    fallback_mode=pred_fallback_mode,
                )
                encoding_result.predict_mode_map = mode_map_final
                encoding_result.base_mode_map_dec = np.asarray(mode_map_base, dtype=np.uint8)
                encoding_result.final_mode_map_dec = np.asarray(mode_map_final, dtype=np.uint8)
                keep_ratio = float(np.mean(np.asarray(encoding_result.predict_override_map, dtype=np.uint8) != 0))
                encoding_result.keep_ratio = keep_ratio
                encoding_result.fallback_ratio = float(1.0 - keep_ratio)

                debug_on = os.environ.get("FASTJPEG_PRED_DEBUG_SYMMETRY", "0").lower().strip() in ("1", "true", "yes", "on")
                if debug_on and y_residual.shape[0] > 0:
                    n_blk = int(y_residual.shape[0])
                    dbg_idx = [0, max(0, n_blk // 2), n_blk - 1]
                    dbg_stats: dict[str, dict] = {}
                    for i in dbg_idx:
                        pred_blk = mcus_y[i] - y_residual[i]
                        dbg_stats[str(int(i))] = {
                            "mode": int(mode_map_final.reshape(-1)[i]),
                            "pred": _block_stats(pred_blk),
                            "residual": _block_stats(y_residual[i]),
                            "recon": _block_stats(mcus_y[i]),
                        }
                    encoding_result.predict_debug_stats_dec = dbg_stats
                    print(f"[PRED-DBG][DEC] sampled_blocks={dbg_idx}")
            elif encoding_result.predict_mode_map is not None:
                mcus_y = reconstruct_pixels_from_residual(y_residual, encoding_result.predict_mode_map)
            else:
                gate_thresh = float(os.environ.get("FASTJPEG_PRED_DC_GATE_THRESH", "2.0"))
                if pred_variant in ("hvdc", "hvdc_tau"):
                    hv_gate_thresh = float(os.environ.get("FASTJPEG_PRED_HV_GATE_THRESH", str(gate_thresh)))
                    pred_selector = os.environ.get("FASTJPEG_PRED_SELECTOR", os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff")).lower().strip()
                    pred_lshape_t = int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3")))
                    mcus_y, mm_base = reconstruct_pixels_from_residual_hvdc_gated(
                        y_residual,
                        hb=mcu_rows,
                        wb=mcu_cols,
                        selector=pred_selector,
                        dir_gate_thresh=hv_gate_thresh,
                        dc_gate_thresh=gate_thresh,
                        lshape_t=pred_lshape_t,
                    )
                    if pred_variant == "hvdc_tau":
                        encoding_result.base_mode_map_dec = np.asarray(mm_base, dtype=np.uint8)
                        encoding_result.final_mode_map_dec = np.asarray(mm_base, dtype=np.uint8)
                        encoding_result.predict_mode_map = np.asarray(mm_base, dtype=np.uint8)
                        encoding_result.keep_ratio = None
                        encoding_result.fallback_ratio = None
                elif pred_variant == "hvn_det":
                    hv_gate_thresh = float(os.environ.get("FASTJPEG_PRED_HV_GATE_THRESH", str(gate_thresh)))
                    pred_selector = os.environ.get("FASTJPEG_PRED_SELECTOR", os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff")).lower().strip()
                    pred_lshape_t = int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3")))
                    hvn_gate_variant = os.environ.get("FASTJPEG_HVN_GATE_VARIANT", "ratio").lower().strip()
                    hvn_grad_consistency_thresh = float(os.environ.get("FASTJPEG_HVN_GRAD_CONSIST_THRESH", "0.15"))
                    hvn_edge_strength_thresh = float(os.environ.get("FASTJPEG_HVN_EDGE_THRESH", "2.0"))
                    hvn_none_fallback_thresh = float(os.environ.get("FASTJPEG_HVN_NONE_FALLBACK_THRESH", "0.0"))
                    hvn_edge_reject_thresh = float(os.environ.get("FASTJPEG_HVN_EDGE_REJECT_THRESH", "0.0"))
                    hvn_edge_consistency_thresh = float(os.environ.get("FASTJPEG_HVN_EDGE_CONSIST_THRESH", "0.15"))
                    hvn_predictor_variant = os.environ.get("FASTJPEG_HVN_PREDICTOR_VARIANT", "copy").lower().strip()
                    hvn_linear_clip = float(os.environ.get("FASTJPEG_HVN_LINEAR_CLIP", "10.0"))
                    hvn_sobel_energy_min = float(os.environ.get("FASTJPEG_HVN_SOBEL_ENERGY_MIN", "2.0"))
                    hvn_sobel_ratio_th = float(os.environ.get("FASTJPEG_HVN_SOBEL_RATIO_TH", "1.2"))
                    hvn_sobel_margin_th = float(os.environ.get("FASTJPEG_HVN_SOBEL_MARGIN_TH", "0.08"))
                    hvn_cov_eps = float(os.environ.get("FASTJPEG_HVN_COV_EPS", "1e-3"))
                    mcus_y, mm_hvn, y_residual_hvn, hvn_tf_stats = _reconstruct_hvn_det_from_coeff(
                        y_coeff,
                        hb=mcu_rows,
                        wb=mcu_cols,
                        residual_shift=float(residual_shift),
                        selector=pred_selector,
                        dir_gate_thresh=hv_gate_thresh,
                        lshape_t=pred_lshape_t,
                        gate_variant=hvn_gate_variant,
                        grad_consistency_thresh=hvn_grad_consistency_thresh,
                        edge_strength_thresh=hvn_edge_strength_thresh,
                        none_fallback_thresh=hvn_none_fallback_thresh,
                        edge_reject_thresh=hvn_edge_reject_thresh,
                        edge_consistency_thresh=hvn_edge_consistency_thresh,
                        predictor_variant=hvn_predictor_variant,
                        linear_clip=hvn_linear_clip,
                        sobel_energy_min=hvn_sobel_energy_min,
                        sobel_ratio_th=hvn_sobel_ratio_th,
                        sobel_margin_th=hvn_sobel_margin_th,
                        cov_eps=hvn_cov_eps,
                    )
                    y_residual = y_residual_hvn
                    encoding_result.hvn_transform_stats_dec = hvn_tf_stats
                    encoding_result.base_mode_map_dec = np.asarray(mm_hvn, dtype=np.uint8)
                    encoding_result.final_mode_map_dec = np.asarray(mm_hvn, dtype=np.uint8)
                    encoding_result.predict_mode_map = np.asarray(mm_hvn, dtype=np.uint8)
                    encoding_result.keep_ratio = None
                    encoding_result.fallback_ratio = None

                    debug_on = os.environ.get("FASTJPEG_PRED_DEBUG_SYMMETRY", "0").lower().strip() in ("1", "true", "yes", "on")
                    if debug_on and y_residual.shape[0] > 0:
                        n_blk = int(y_residual.shape[0])
                        dbg_idx = [0, max(0, n_blk // 2), n_blk - 1]
                        dbg_stats: dict[str, dict] = {}
                        flat_mm = np.asarray(mm_hvn, dtype=np.uint8).reshape(-1)
                        for i in dbg_idx:
                            pred_blk = mcus_y[i] - y_residual[i]
                            dbg_stats[str(int(i))] = {
                                "mode": int(flat_mm[i]),
                                "pred": _block_stats(pred_blk),
                                "residual": _block_stats(y_residual[i]),
                                "recon": _block_stats(mcus_y[i]),
                            }
                        encoding_result.predict_debug_stats_dec = dbg_stats
                        print(f"[PRED-DBG][DEC] sampled_blocks={dbg_idx}")
                else:
                    mcus_y = reconstruct_pixels_from_residual_dc_only_gated(
                        y_residual,
                        hb=mcu_rows,
                        wb=mcu_cols,
                        gate_thresh=gate_thresh,
                    )

            if pred_variant == "hvdc_tau" and dc_coeff is not None:
                # Enforce baseline-style per-block mean from bypassed DC coefficient.
                target_mean = (dc_coeff / 8.0) + 128.0
                cur_mean = np.mean(mcus_y, axis=(1, 2))
                delta = (target_mean - cur_mean)[:, None, None]
                mcus_y = mcus_y + delta
        else:
            mcus_y = y_spatial + 128.0
        mcus_cb = cb_spatial + 128.0
        mcus_cr = cr_spatial + 128.0

        detect_errors(mcus_y, mcus_cb, mcus_cr)
    else:
        if encoding_result.mcus_y is not None:
            mcus_y = encoding_result.mcus_y
            mcus_cb = encoding_result.mcus_cb
            mcus_cr = encoding_result.mcus_cr

    # Reverse Step 1: reconstruct image
    if mcus_y is None:
        raise ValueError("MCU reconstruction requires mcus_* data")

    logger.info("Reverse Step 1: Reconstructing image from MCUs...")
    ycbcr_array = mcus_to_ycbcr_array(mcus_y, mcus_cb, mcus_cr, img_width, img_height)
    return ycbcr_array

"""
Author: Huy Hiep Nguyen
Copyright (c) 2026 Huy Hiep Nguyen
"""
import os
import numpy as np
from scipy.fftpack import dct, idct

from .scan_writer import build_scan_bytes_444
print("build_scan_bytes_444 from:", build_scan_bytes_444.__module__)
from util import print_3x3_mcus, EncodingResult, logger
from util.predict import (
    build_predict_mode_map_8x8,
    build_hvn_det_predict_block,
    compute_pixel_prediction_and_residual,
    _energy_diff,
    choose_hvn_det_mode_from_recon,
    choose_predict_mode_from_recon,
)
from util.hvn_transform import (
    load_hvn_plan_from_env,
    forward_residual_block,
    inverse_residual_block,
    kernel_step_count,
)
from util.hvn_sobel_consensus_klt import (
    choose_sobel_consensus_mode_from_recon,
    choose_sobel_triplet_threshold_mode_from_recon,
    forward_residual_block_sobel_consensus,
    inverse_residual_block_sobel_consensus,
)
from util.quantization_tables import quantization_table_lum, quantization_table_chrom
from util import huffman_tables
from util.encoding_stages import (
    STAGE_JPEG, STAGE_RLE, STAGE_DPCM, STAGE_ZIGZAG, STAGE_QUANT,
    STAGE_DCT, STAGE_MCUS
)
from .partitioning import partition
from .transform_modes import transform, transform_auto_y
from .quantization import quantize
from .zigzag import zigzag
from .dpcm import dpcm_encode
from .run_length_encoding import rle_encode_mcus
from .bitstream_builder import build_bitstream, build_app15_mode_map

from .huffman_stats import collect_stats, print_stats
from .huffman_adaptive import build_huffman_tables_per_image
from .huffman_canonical import canonicalize_huffman_tables


def _ensure_required_symbols(freq_ac: dict, freq_dc: dict):
    """Ensure baseline-required symbols exist in per-image statistics."""
    if 0 not in freq_dc:
        freq_dc[0] = 1
    if 0x00 not in freq_ac:
        freq_ac[0x00] = 1
    if 0xF0 not in freq_ac:
        freq_ac[0xF0] = 1


def _validate_huff_table(tbl: dict, name: str):
    """Sanity-check Huffman table before writing DHT / encoding scan."""
    if not tbl:
        raise ValueError(f"{name} is empty")

    codes = list(tbl.values())
    for b in codes:
        if not isinstance(b, str) or any(ch not in "01" for ch in b):
            raise ValueError(f"{name} contains non-binary code: {b}")
        if len(b) < 1 or len(b) > 16:
            raise ValueError(f"{name} has invalid code length {len(b)} (must be 1..16)")

    s = sorted(codes, key=len)
    for i in range(len(s)):
        for j in range(i + 1, len(s)):
            if len(s[j]) == len(s[i]):
                break
            if s[j].startswith(s[i]):
                raise ValueError(f"{name} is not prefix-free: {s[i]} is prefix of {s[j]}")


def _dct2_single(block_8x8: np.ndarray) -> np.ndarray:
    return dct(dct(block_8x8, axis=1, norm="ortho"), axis=0, norm="ortho")


def _idct2_single(coeff_8x8: np.ndarray) -> np.ndarray:
    return idct(idct(coeff_8x8, axis=1, norm="ortho"), axis=0, norm="ortho")


def _block_stats(x: np.ndarray) -> dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def _build_dc_only_gated_mode_map(
    blocks_y: np.ndarray,
    *,
    hb: int,
    wb: int,
    gate_thresh: float,
) -> np.ndarray:
    """
    Build mode map for 3A: DC-only predictor + gating.

    Modes:
      0 = DC prediction
      3 = no prediction
    """
    b = np.asarray(blocks_y, dtype=np.float64)
    n = int(b.shape[0])
    if hb * wb != n:
        raise ValueError(f"num blocks {n} is not a full grid")

    mm = np.full((hb, wb), 3, dtype=np.uint8)
    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            left = b[i - 1] if c > 0 else None
            top = b[i - wb] if r > 0 else None
            if left is None and top is None:
                mm[r, c] = 3
                continue
            if left is None or top is None:
                mm[r, c] = 0
                continue
            lm = float(np.mean(left))
            tm = float(np.mean(top))
            mm[r, c] = 0 if abs(lm - tm) <= gate_thresh else 3
    return mm


def _predictive_encode_quant_y_pixel_domain(
    blocks_y: np.ndarray,
    qy: np.ndarray,
    mode_map: np.ndarray | None,
    *,
    residual_shift: float,
    variant: str,
    selector: str,
    dir_gate_thresh: float,
    lshape_t: int,
    dc_gate_thresh: float | None = None,
    tau: float | None = None,
    tau_ref: str = "abs",
    hb: int | None = None,
    wb: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Encode Y with pixel-domain predictive residual and encoder-side local recon cache.

    Returns:
      dct_y, quant_y, recon_y, residual_y
    """
    b = np.asarray(blocks_y, dtype=np.float64)
    Q = np.asarray(qy, dtype=np.float64)
    n = b.shape[0]

    if mode_map is not None:
        mm = np.asarray(mode_map, dtype=np.uint8)
        hb, wb = mm.shape
        if hb * wb != n:
            raise ValueError(f"mode_map size {hb*wb} != num blocks {n}")
    else:
        if hb is None or wb is None:
            raise ValueError("hb/wb must be provided when mode_map is None")
        hb = int(hb)
        wb = int(wb)
        if hb * wb != n:
            raise ValueError(f"num blocks {n} is not a full grid")
        mm = np.full((hb, wb), 3, dtype=np.uint8)

    vv_global = str(variant).lower().strip()
    fallback_mode = int(os.environ.get("FASTJPEG_PRED_FALLBACK_MODE", "3")) & 0x03
    use_keep_fallback = os.environ.get("FASTJPEG_PRED_USE_KEEP_FALLBACK", "1").lower().strip() in ("1", "true", "yes", "on")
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
    ov_map = np.zeros((hb, wb), dtype=np.uint8) if (vv_global == "hvdc_tau" and use_keep_fallback) else None
    base_map = np.zeros((hb, wb), dtype=np.uint8) if vv_global in ("hvdc_tau", "hvn_det") else None
    debug_stats: dict[str, dict] = {}
    debug_on = os.environ.get("FASTJPEG_PRED_DEBUG_SYMMETRY", "0").lower().strip() in ("1", "true", "yes", "on")
    debug_idxs: set[int] = set()
    hvn_plan = None
    hvn_stats = {
        "transform_experiment": "A",
        "separable_order": "axis=1(horizontal) then axis=0(vertical)",
        "h_block_count": 0,
        "v_block_count": 0,
        "none_block_count": 0,
        "kernel_used_block_count": 0,
        "kernel_step_count": 0,
        "total_step_count": 0,
    }
    if vv_global == "hvn_det":
        hvn_plan = load_hvn_plan_from_env()
        hvn_stats["transform_experiment"] = str(hvn_plan.strategy)
        print(
            "[HVN-TRANSFORM] "
            f"experiment={hvn_plan.strategy} order={hvn_stats['separable_order']}"
        )
        if str(hvn_plan.strategy).upper() in ("S", "T"):
            hvn_stats["sobel_h_candidate_block_count"] = 0
            hvn_stats["sobel_v_candidate_block_count"] = 0
            hvn_stats["consensus_h_block_count"] = 0
            hvn_stats["consensus_v_block_count"] = 0
            hvn_stats["consensus_fail_block_count"] = 0
            hvn_stats["cov_degenerate_block_count"] = 0
            hvn_stats["adaptive_kernel_success_block_count"] = 0
    if debug_on and n > 0:
        debug_idxs = {0, max(0, n // 2), n - 1}
    target_means = None
    if vv_global == "hvdc_tau":
        q00 = float(Q[0, 0])
        dc_centered = (np.mean(b, axis=(1, 2)) - 128.0) * 8.0
        dc_q_pre = np.rint(dc_centered / max(q00, 1e-9))
        target_means = (dc_q_pre * q00 / 8.0) + 128.0

    dct_y = np.empty_like(b, dtype=np.float64)
    quant_y = np.empty_like(b, dtype=np.int16)
    recon_y = np.empty_like(b, dtype=np.float64)
    residual_y = np.empty_like(b, dtype=np.float64)
    residual_recon_y = np.empty_like(b, dtype=np.float64)

    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            mode = int(mm[r, c])

            left = recon_y[i - 1] if c > 0 else None
            top = recon_y[i - wb] if r > 0 else None
            top_left = recon_y[i - wb - 1] if (r > 0 and c > 0) else None

            if mode_map is None:
                vv = vv_global
                base_mode = mode
                force_dct_block = False
                if vv in ("hvdc", "hvdc_tau"):
                    base_mode = choose_predict_mode_from_recon(
                        left,
                        top,
                        selector=selector,
                        dir_gate_thresh=float(dir_gate_thresh),
                        dc_gate_thresh=float(dc_gate_thresh if dc_gate_thresh is not None else dir_gate_thresh),
                        lshape_t=int(lshape_t),
                    )
                    if base_map is not None:
                        base_map[r, c] = np.uint8(base_mode)
                    mode = int(base_mode)
                elif vv == "hvn_det":
                    if hvn_plan is not None and str(hvn_plan.strategy).upper() in ("S", "T"):
                        if str(hvn_plan.strategy).upper() == "T":
                            t_rule = os.environ.get("FASTJPEG_HVN_T_MODE_RULE", "strict3")
                            base_mode, sobel_stats = choose_sobel_triplet_threshold_mode_from_recon(
                                left,
                                top,
                                top_left,
                                sobel_energy_min=hvn_sobel_energy_min,
                                sobel_ratio_th=hvn_sobel_ratio_th,
                                sobel_margin_th=hvn_sobel_margin_th,
                                mode_rule=t_rule,
                            )
                        else:
                            base_mode, sobel_stats = choose_sobel_consensus_mode_from_recon(
                                left,
                                top,
                                top_left,
                                sobel_energy_min=hvn_sobel_energy_min,
                                sobel_ratio_th=hvn_sobel_ratio_th,
                                sobel_margin_th=hvn_sobel_margin_th,
                            )
                        hvn_stats["sobel_h_candidate_block_count"] += int(sobel_stats.get("sobel_h_candidate", 0))
                        hvn_stats["sobel_v_candidate_block_count"] += int(sobel_stats.get("sobel_v_candidate", 0))
                        hvn_stats["consensus_h_block_count"] += int(sobel_stats.get("consensus_h", 0))
                        hvn_stats["consensus_v_block_count"] += int(sobel_stats.get("consensus_v", 0))
                        hvn_stats["consensus_fail_block_count"] += int(sobel_stats.get("consensus_fail", 0))
                    else:
                        base_mode = choose_hvn_det_mode_from_recon(
                            left,
                            top,
                            selector=selector,
                            dir_gate_thresh=float(dir_gate_thresh),
                            lshape_t=int(lshape_t),
                            gate_variant=hvn_gate_variant,
                            grad_consistency_thresh=hvn_grad_consistency_thresh,
                            edge_strength_thresh=hvn_edge_strength_thresh,
                            none_fallback_thresh=hvn_none_fallback_thresh,
                            edge_reject_thresh=hvn_edge_reject_thresh,
                            edge_consistency_thresh=hvn_edge_consistency_thresh,
                        )
                    if base_map is not None:
                        base_map[r, c] = np.uint8(base_mode)
                    mode = int(base_mode)

                    # Optional DC-risk two-stage gate for H/V: neighbors only.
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

                        # Benefit proxy from neighbors only.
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
                else:
                    if left is None and top is None:
                        mode = 3
                    elif left is None or top is None:
                        mode = 0
                    else:
                        lm = float(np.mean(left))
                        tm = float(np.mean(top))
                        mode = 0 if abs(lm - tm) <= float(dc_gate_thresh if dc_gate_thresh is not None else 0.0) else 3

                # Optional block-level tau gating: only keep prediction when
                # residual energy is sufficiently lower than block reference energy.
                if vv == "hvdc_tau":
                    if use_keep_fallback:
                        if mode == 3:
                            pred_tmp = np.zeros((8, 8), dtype=np.float64)
                        elif mode == 1 and left is not None:
                            pred_tmp = left
                        elif mode == 2 and top is not None:
                            pred_tmp = top
                        else:
                            if left is not None and top is not None:
                                pred_tmp = 0.5 * (left + top)
                            elif left is not None:
                                pred_tmp = left
                            elif top is not None:
                                pred_tmp = top
                            else:
                                pred_tmp = np.zeros((8, 8), dtype=np.float64)

                        ep = float(np.mean(np.abs(b[i] - pred_tmp)))
                        if str(tau_ref).lower().strip() == "dc_ref":
                            dc_ref = float(np.mean(b[i]))
                            e0 = float(np.mean(np.abs(b[i] - dc_ref)))
                        else:
                            e0 = float(np.mean(np.abs(b[i])))

                        keep = True if e0 <= 1e-12 else (ep < float(tau if tau is not None else 1.0) * e0)
                        if int(base_mode) == int(fallback_mode):
                            # keep bit is semantically irrelevant when base==fallback;
                            # force keep=1 to improve keep-mask compressibility.
                            keep = True
                        if not keep:
                            # keep/fallback binary semantic with deterministic unique fallback mode.
                            mode = int(fallback_mode)
                        if ov_map is not None:
                            ov_map[r, c] = np.uint8(1 if keep else 0)
                mm[r, c] = np.uint8(mode)

            if vv_global == "hvn_det":
                pred = build_hvn_det_predict_block(
                    left,
                    top,
                    mode,
                    dtype=np.float64,
                    predictor_variant=hvn_predictor_variant,
                    linear_clip=hvn_linear_clip,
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
            elif mode == 3:
                pred = np.zeros((8, 8), dtype=np.float64)
            elif mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            else:
                if left is not None and top is not None:
                    pred = 0.5 * (left + top)
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)

            residual = b[i] - pred
            residual_y[i] = residual

            residual_left = residual_recon_y[i - 1] if c > 0 else None
            residual_top = residual_recon_y[i - wb] if r > 0 else None
            residual_top_left = residual_recon_y[i - wb - 1] if (r > 0 and c > 0) else None

            # Align NONE-mode residual with JPEG_STD semantics:
            # JPEG DCT uses (block - 128). When pred=0 (NONE), residual==block,
            # so we apply a 128 level shift by default (residual_shift==0 case).
            if int(mode) == 3 and float(residual_shift) == 0.0:
                residual_centered = residual - 128.0
            else:
                residual_centered = residual - float(residual_shift)
            if hvn_plan is not None:
                if str(hvn_plan.strategy).upper() in ("S", "T"):
                    if hvn_force_dct_residual or force_dct_block:
                        coeff = _dct2_single(residual_centered)
                    else:
                        coeff, cov_fallback, kernel_success = forward_residual_block_sobel_consensus(
                            residual_centered,
                            mode=int(mode),
                            left=left,
                            top=top,
                            top_left=top_left,
                            cov_eps=hvn_cov_eps,
                            residual_left=residual_left,
                            residual_top=residual_top,
                            residual_top_left=residual_top_left,
                            axis_mixed=hvn_axis_mixed,
                        )
                        hvn_stats["total_step_count"] += 2
                        if int(mode) in (1, 2):
                            hvn_stats["kernel_step_count"] += 2
                        if kernel_success:
                            hvn_stats["kernel_used_block_count"] += 1
                            hvn_stats["adaptive_kernel_success_block_count"] += 1
                        if cov_fallback:
                            hvn_stats["cov_degenerate_block_count"] += 1
                else:
                    if hvn_force_dct_residual or force_dct_block:
                        coeff = _dct2_single(residual_centered)
                    else:
                        coeff = forward_residual_block(residual_centered, int(mode), hvn_plan)
                    k_steps, t_steps = kernel_step_count(int(mode), hvn_plan)
                    hvn_stats["kernel_step_count"] += int(k_steps)
                    hvn_stats["total_step_count"] += int(t_steps)
                    if int(k_steps) > 0:
                        hvn_stats["kernel_used_block_count"] += 1
                if int(mode) == 1:
                    hvn_stats["h_block_count"] += 1
                elif int(mode) == 2:
                    hvn_stats["v_block_count"] += 1
                else:
                    hvn_stats["none_block_count"] += 1
            else:
                coeff = _dct2_single(residual_centered)
            dct_y[i] = coeff

            q = np.rint(coeff / Q).astype(np.int16)
            quant_y[i] = q

            if target_means is not None:
                # Match decoder-side causal cache for hvdc_tau:
                # reconstruct from AC-only residual then anchor block mean with bypassed DC.
                q_dec = q.astype(np.float64).copy()
                q_dec[0, 0] = 0.0
                recon_coeff = q_dec * Q
                if hvn_plan is not None:
                    residual_rec = inverse_residual_block(recon_coeff, int(mode), hvn_plan) + float(residual_shift)
                else:
                    residual_rec = _idct2_single(recon_coeff) + float(residual_shift)
                if int(mode) == 3 and float(residual_shift) == 0.0:
                    residual_rec = residual_rec + 128.0
                recon_y[i] = residual_rec + pred
                cur_mean = float(np.mean(recon_y[i]))
                recon_y[i] = recon_y[i] + (float(target_means[i]) - cur_mean)
            else:
                recon_coeff = q.astype(np.float64) * Q
                if hvn_plan is not None:
                    if str(hvn_plan.strategy).upper() in ("S", "T"):
                        if hvn_force_dct_residual or force_dct_block:
                            residual_rec = _idct2_single(recon_coeff) + float(residual_shift)
                        else:
                            residual_rec, _cov_fallback_rec, _kernel_ok_rec = inverse_residual_block_sobel_consensus(
                                recon_coeff,
                                mode=int(mode),
                                left=left,
                                top=top,
                                top_left=top_left,
                                cov_eps=hvn_cov_eps,
                                residual_left=residual_left,
                                residual_top=residual_top,
                                residual_top_left=residual_top_left,
                                axis_mixed=hvn_axis_mixed,
                            )
                            residual_rec = residual_rec + float(residual_shift)
                    else:
                        if hvn_force_dct_residual or force_dct_block:
                            residual_rec = _idct2_single(recon_coeff) + float(residual_shift)
                        else:
                            residual_rec = inverse_residual_block(recon_coeff, int(mode), hvn_plan) + float(residual_shift)
                else:
                    residual_rec = _idct2_single(recon_coeff) + float(residual_shift)
                if int(mode) == 3 and float(residual_shift) == 0.0:
                    residual_rec = residual_rec + 128.0
                recon_y[i] = residual_rec + pred
            residual_recon_y[i] = np.asarray(residual_rec, dtype=np.float64)

            if i in debug_idxs:
                residual_dbg = np.asarray(residual_rec, dtype=np.float64)
                pred_blk = np.asarray(recon_y[i], dtype=np.float64) - residual_dbg
                debug_stats[str(i)] = {
                    "mode": int(mode),
                    "pred": _block_stats(pred_blk),
                    "residual": _block_stats(residual_dbg),
                    "recon": _block_stats(recon_y[i]),
                }

    if debug_stats:
        print(f"[PRED-DBG][ENC] sampled_blocks={sorted(int(k) for k in debug_stats.keys())}")
    n_blk = int(hvn_stats["h_block_count"] + hvn_stats["v_block_count"] + hvn_stats["none_block_count"])
    if n_blk > 0:
        hvn_stats["kernel_used_block_ratio"] = float(hvn_stats["kernel_used_block_count"] / n_blk)
    else:
        hvn_stats["kernel_used_block_ratio"] = 0.0
    _predictive_encode_quant_y_pixel_domain._last_hvn_transform_stats = hvn_stats
    _predictive_encode_quant_y_pixel_domain._last_debug_stats = debug_stats
    return dct_y, quant_y, recon_y, residual_y, mm, ov_map, base_map


def encode(
    y_channel: np.ndarray,
    cb_channel: np.ndarray,
    cr_channel: np.ndarray,
    img_width: int,
    img_height: int,
    last_encoding_stage: str = STAGE_JPEG,
    verbose: bool = False
) -> EncodingResult:
    """Run JPEG encoding pipeline up to specified stage."""
    logger.info("Starting JPEG encoding pipeline")
    result = EncodingResult(img_width=img_width, img_height=img_height)

    # Step 1: Partition into MCUs
    logger.info("Partitioning channels into MCUs...")
    result.mcus_y = partition(y_channel)
    result.mcus_cb = partition(cb_channel)
    result.mcus_cr = partition(cr_channel)
    if verbose:
        print_3x3_mcus(result.mcus_y, result.mcus_cb, result.mcus_cr, "creating MCUs")

    if last_encoding_stage == STAGE_MCUS:
        return result

    # =========================
    # Step 2: Transform (Plan A)
    #   - Y uses user-selected mode
    #   - Cb/Cr forced to DCT
    # =========================
    logger.info("Applying Transform (Plan A: Y=custom, CbCr=DCT)...")

    y_mode = os.environ.get("FASTJPEG_TRANSFORM_MODE", "dct").lower().strip()
    t_path = os.environ.get("FASTJPEG_T_PATH", "T_scc.npy")

    mode_map_ratio_thresh = 2.0
    mode_map_flat_thresh = 2.0

    predict_mode = os.environ.get("FASTJPEG_PREDICT_MODE", "off").lower().strip()
    predict_enabled = (predict_mode in ("on", "1", "true", "yes")) and (y_mode == "dct")

    # Y: custom (or auto per-block)
    if y_mode == "auto":
        from util.mode_map import build_mode_map_8x8
        from .transform_modes import _load_T as _load_T_enc

        mode_map_flat_thresh = float(os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0"))
        mode_map_ratio_thresh = float(os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0"))
        mode_map_selector = os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff").lower().strip()
        lshape_t = int(os.environ.get("FASTJPEG_LSHAPE_T", "3"))

        mode_map = build_mode_map_8x8(
            y_channel=y_channel,
            flat_thresh=mode_map_flat_thresh,
            ratio_thresh=mode_map_ratio_thresh,
            selector=mode_map_selector,
            lshape_t=lshape_t,
        )

        t_scc_path = os.environ.get("FASTJPEG_T_PATH_SCC", "T_scc.npy")
        t_sccall_path = os.environ.get("FASTJPEG_T_PATH_SCCALL", "T_sccall.npy")
        T_scc = _load_T_enc(t_scc_path)
        T_sccall = _load_T_enc(t_sccall_path)

        result.mode_map = mode_map
        result.dct_y = transform_auto_y(result.mcus_y, mode_map, T_scc=T_scc, T_sccall=T_sccall)
    else:
        if predict_enabled:
            pred_flat_thresh = float(os.environ.get("FASTJPEG_PRED_FLAT_THRESH", os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0")))
            pred_ratio_thresh = float(os.environ.get("FASTJPEG_PRED_RATIO_THRESH", os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0")))
            pred_selector = os.environ.get("FASTJPEG_PRED_SELECTOR", os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff")).lower().strip()
            pred_lshape_t = int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3")))

            pred_variant = os.environ.get("FASTJPEG_PRED_VARIANT", "dc_only").lower().strip()
            if pred_variant in ("dc_only", "hvdc", "hvdc_tau", "hvn_det"):
                predict_mode_map = None
            else:
                predict_mode_map = build_predict_mode_map_8x8(
                    y_channel=y_channel,
                    flat_thresh=pred_flat_thresh,
                    ratio_thresh=pred_ratio_thresh,
                    selector=pred_selector,
                    lshape_t=pred_lshape_t,
                )

            result.predict_mode_map = predict_mode_map
            result.predict_override_map = None

            residual_level_shift_on = os.environ.get("FASTJPEG_PRED_RESIDUAL_LEVEL_SHIFT", "1").lower().strip() in ("1", "true", "yes", "on")
            residual_shift = float(os.environ.get("FASTJPEG_PRED_RESIDUAL_SHIFT", "0.0")) if residual_level_shift_on else 0.0

            if predict_mode_map is not None:
                _, residual_y_pred = compute_pixel_prediction_and_residual(result.mcus_y, predict_mode_map)
                result.dct_y = transform(residual_y_pred, mode=y_mode, T_path=t_path, center_shift=residual_shift)
                result._predictive_residual_y = residual_y_pred
            result._predictive_residual_shift = residual_shift
            result._predictive_variant = pred_variant
            result.predict_stage = "pixel-domain"
        else:
            result.dct_y = transform(result.mcus_y, mode=y_mode, T_path=t_path)
            result.predict_mode_map = None
            result.predict_override_map = None
            result.predict_stage = None

        # Optional: for pure DCT, still build direction mode_map for per-mode scan experiments.
        # This keeps transform as DCT while allowing scan_h/scan_v selection by block direction bucket.
        dct_dir_scan = os.environ.get("FASTJPEG_DCT_DIRECTIONAL_SCAN", "0").lower().strip() in ("1", "true", "yes")
        if y_mode == "dct" and dct_dir_scan:
            from util.mode_map import build_mode_map_8x8

            mode_map_flat_thresh = float(os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0"))
            mode_map_ratio_thresh = float(os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0"))
            mode_map_selector = os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff").lower().strip()
            lshape_t = int(os.environ.get("FASTJPEG_LSHAPE_T", "3"))

            result.mode_map = build_mode_map_8x8(
                y_channel=y_channel,
                flat_thresh=mode_map_flat_thresh,
                ratio_thresh=mode_map_ratio_thresh,
                selector=mode_map_selector,
                lshape_t=lshape_t,
            )

    # Cb/Cr: always DCT
    result.dct_cb = transform(result.mcus_cb, mode="dct", T_path=t_path)
    result.dct_cr = transform(result.mcus_cr, mode="dct", T_path=t_path)

    logger.info(f"Transform mode: Y={y_mode}, CbCr=dct, T_PATH={t_path}")

    if verbose:
        print_3x3_mcus(result.dct_y, result.dct_cb, result.dct_cr, "Transform")

    if last_encoding_stage == STAGE_DCT:
        return result

    # Step 3: Quantization
    logger.info("Applying quantization...")

    def _scale_quant_table(base: np.ndarray, quality: int) -> np.ndarray:
        """
        Scale a JPEG quantization table using the common IJG/libjpeg quality formula.
        quality: 1..100 (higher => better quality, larger bpp).
        """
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

    # Override test settings (QY=ones) unless explicitly requested.
    quality = int(os.environ.get("FASTJPEG_QUALITY", "75"))
    if os.environ.get("FASTJPEG_QY_ONES", "0") == "1":
        QY = np.ones((8, 8), dtype=np.int32)
    else:
        QY = _scale_quant_table(quantization_table_lum, quality)
    if predict_enabled:
        residual_qy_path = os.environ.get("FASTJPEG_RESIDUAL_QY_PATH", "").strip()
        if residual_qy_path:
            try:
                q_res = np.asarray(np.load(residual_qy_path))
                if q_res.shape == (64,):
                    q_res = q_res.reshape(8, 8)
                if q_res.shape != (8, 8):
                    raise ValueError(f"Residual QY table must be 8x8 or 64, got {q_res.shape}")
                QY = np.clip(np.rint(q_res.astype(np.float64)), 1, 255).astype(np.int32)
            except Exception as e:
                logger.warning(f"Failed loading FASTJPEG_RESIDUAL_QY_PATH ({residual_qy_path}): {e}")
        residual_qscale = float(os.environ.get("FASTJPEG_RESIDUAL_QSCALE", "1.0"))
        if residual_qscale <= 0.0:
            residual_qscale = 1.0
        QY = np.clip(np.rint(QY.astype(np.float64) * residual_qscale), 1, 255).astype(np.int32)
    QC = _scale_quant_table(quantization_table_chrom, quality)

    # Optional: per-mode quantization tables for AUTO Y blocks.
    # Behavior:
    #   - If FASTJPEG_QY_H_PATH / FASTJPEG_QY_V_PATH provided, use those 8x8 tables.
    #   - Else fall back to base QY.
    #   - FASTJPEG_QSCALE_H / FASTJPEG_QSCALE_V further scale the per-mode tables.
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

    if predict_enabled:
        pred_variant = str(getattr(result, "_predictive_variant", "dir3"))
        pred_gate = float(os.environ.get("FASTJPEG_PRED_DC_GATE_THRESH", "2.0"))
        pred_dir_gate = float(os.environ.get("FASTJPEG_PRED_HV_GATE_THRESH", str(pred_gate)))
        pred_selector = os.environ.get("FASTJPEG_PRED_SELECTOR", os.environ.get("FASTJPEG_AUTO_SELECTOR", "diff")).lower().strip()
        pred_lshape_t = int(os.environ.get("FASTJPEG_PRED_LSHAPE_T", os.environ.get("FASTJPEG_LSHAPE_T", "3")))
        mode_map_in = result.predict_mode_map if pred_variant not in ("dc_only", "hvdc", "hvdc_tau") else None
        pred_tau = float(os.environ.get("FASTJPEG_PRED_BLOCK_TAU", "1.0"))
        pred_tau_ref = os.environ.get("FASTJPEG_PRED_BLOCK_TAU_REF", "abs").lower().strip()

        dct_y_pred, quant_y_pred, recon_y_pred, residual_y_pred, mode_map_used, override_map_used, base_mode_map_used = _predictive_encode_quant_y_pixel_domain(
            result.mcus_y,
            np.asarray(QY, dtype=np.float64),
            mode_map_in,
            residual_shift=float(getattr(result, "_predictive_residual_shift", 0.0)),
            variant=pred_variant,
            selector=pred_selector,
            dir_gate_thresh=pred_dir_gate,
            lshape_t=pred_lshape_t,
            tau=pred_tau,
            tau_ref=pred_tau_ref,
            dc_gate_thresh=pred_gate,
            hb=int((img_height + 7) // 8),
            wb=int((img_width + 7) // 8),
        )
        result.dct_y = dct_y_pred
        result.quant_y = np.asarray(quant_y_pred, dtype=np.int16)
        if pred_variant == "hvdc_tau":
            # DC bypass: keep JPEG DC semantics close to baseline (centered Y DC),
            # while predictive path mainly targets AC residual coding.
            q00 = float(np.asarray(QY, dtype=np.float64)[0, 0])
            dc_coeff_centered = (np.mean(np.asarray(result.mcus_y, dtype=np.float64), axis=(1, 2)) - 128.0) * 8.0
            dc_q = np.rint(dc_coeff_centered / max(q00, 1e-9)).astype(np.int16)
            result.quant_y[:, 0, 0] = dc_q
            result.dct_y[:, 0, 0] = dc_q.astype(np.float64) * q00
        result._predictive_recon_y = recon_y_pred
        result._predictive_residual_y = residual_y_pred
        result.hvn_transform_stats_enc = getattr(_predictive_encode_quant_y_pixel_domain, "_last_hvn_transform_stats", None)
        result.predict_mode_map = np.asarray(mode_map_used, dtype=np.uint8)
        result.predict_override_map = None if override_map_used is None else np.asarray(override_map_used, dtype=np.uint8)
        result.base_mode_map_enc = None if base_mode_map_used is None else np.asarray(base_mode_map_used, dtype=np.uint8)
        result.final_mode_map_enc = np.asarray(mode_map_used, dtype=np.uint8)
        if result.predict_override_map is not None:
            keep_ratio = float(np.mean(np.asarray(result.predict_override_map, dtype=np.uint8) != 0))
            result.keep_ratio = keep_ratio
            result.fallback_ratio = float(1.0 - keep_ratio)
        else:
            result.keep_ratio = None
            result.fallback_ratio = None
        result.predict_debug_stats_enc = getattr(_predictive_encode_quant_y_pixel_domain, "_last_debug_stats", None)
    elif getattr(result, "mode_map", None) is not None:
        mm = np.asarray(result.mode_map, dtype=np.uint8).reshape(-1)
        if mm.shape[0] != result.dct_y.shape[0]:
            raise ValueError(f"mode_map size {mm.shape[0]} does not match num_mcus {result.dct_y.shape[0]}")

        qy_h = _load_qy(os.environ.get("FASTJPEG_QY_H_PATH", "").strip())
        qy_v = _load_qy(os.environ.get("FASTJPEG_QY_V_PATH", "").strip())
        if qy_h is None:
            qy_h = QY
        if qy_v is None:
            qy_v = QY
        qy_h = np.clip((qy_h.astype(np.float64) * qscale_h), 1, 255).astype(np.int32)
        qy_v = np.clip((qy_v.astype(np.float64) * qscale_v), 1, 255).astype(np.int32)

        quant_y = np.empty_like(result.dct_y, dtype=np.int16)
        idx_dct = (mm == 0)
        idx_h = (mm == 1)
        idx_v = (mm == 2)

        if np.any(idx_dct):
            quant_y[idx_dct] = quantize(result.dct_y[idx_dct], QY)
        if np.any(idx_h):
            quant_y[idx_h] = quantize(result.dct_y[idx_h], qy_h)
        if np.any(idx_v):
            quant_y[idx_v] = quantize(result.dct_y[idx_v], qy_v)

        result.quant_y = quant_y
        result.qscale_h = qscale_h
        result.qscale_v = qscale_v
    else:
        result.quant_y = quantize(result.dct_y, QY)

    result.quant_cb = quantize(result.dct_cb, QC)
    result.quant_cr = quantize(result.dct_cr, QC)

    # 关键：把实际使用的表写进 result，后续 build_bitstream 也要用它
    result.quantization_table_lum = QY
    result.quantization_table_chrom = QC

    if verbose:
        print_3x3_mcus(result.quant_y, result.quant_cb, result.quant_cr, "Quantization")

    if last_encoding_stage == STAGE_QUANT:
        return result

    # Step 4: Zigzag ordering
    logger.info("Applying zigzag ordering...")
    per_mode_scan = os.environ.get("FASTJPEG_SCAN_MODE", "dct").lower().strip() in ("per_mode", "per-mode", "permode", "1", "true", "yes")
    if per_mode_scan and getattr(result, "mode_map", None) is not None:
        from util.scan_order import DCT_ZIGZAG_ORDER, scan_blocks_per_mode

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

        mm_flat = np.asarray(result.mode_map, dtype=np.uint8).reshape(-1)
        zigzag_y = scan_blocks_per_mode(
            result.quant_y,
            mm_flat,
            order_dct=DCT_ZIGZAG_ORDER,
            order_h=scan_h,
            order_v=scan_v,
        )
    else:
        zigzag_y = zigzag(result.quant_y)
    zigzag_cb = zigzag(result.quant_cb)
    zigzag_cr = zigzag(result.quant_cr)

    # Step 5: Split DC and AC
    logger.info("Splitting DC and AC coefficients...")
    result.dc_y = zigzag_y[:, 0]
    result.dc_cb = zigzag_cb[:, 0]
    result.dc_cr = zigzag_cr[:, 0]
    result.ac_y = zigzag_y[:, 1:]
    result.ac_cb = zigzag_cb[:, 1:]
    result.ac_cr = zigzag_cr[:, 1:]

    if last_encoding_stage == STAGE_ZIGZAG:
        return result

    # Step 6: DPCM encoding for DC
    logger.info("Applying DPCM to DC coefficients...")
    result.dpcm_y = dpcm_encode(result.dc_y)
    result.dpcm_cb = dpcm_encode(result.dc_cb)
    result.dpcm_cr = dpcm_encode(result.dc_cr)

    if last_encoding_stage == STAGE_DPCM:
        return result

    # Step 7: RLE encoding for AC
    logger.info("Applying RLE to AC coefficients...")
    result.rle_y = rle_encode_mcus(result.ac_y)
    result.rle_cb = rle_encode_mcus(result.ac_cb)
    result.rle_cr = rle_encode_mcus(result.ac_cr)

    # Optional stats print
    if os.environ.get("FASTJPEG_PRINT_HUFF_STATS", "0") == "1":
        try:
            stats = collect_stats(
                dc_diffs_y=result.dpcm_y,
                dc_diffs_cb=result.dpcm_cb,
                dc_diffs_cr=result.dpcm_cr,
                rle_y=result.rle_y,
                rle_cb=result.rle_cb,
                rle_cr=result.rle_cr,
            )
            print_stats(stats, k=12, prefix=f"[HUF-STATS PlanA Y={y_mode}] ")
        except Exception as e:
            logger.warning(f"Huffman stats collection failed: {e}")

    if last_encoding_stage == STAGE_RLE:
        return result

    # Step 8-10: Huffman encode + interleave
    logger.info("Huffman encoding and interleaving...")

    use_adaptive = os.environ.get("FASTJPEG_ADAPTIVE_HUFFMAN", "0") == "1"

    fixed_tables = {
        "DC_Y": huffman_tables.DC_Y,
        "AC_Y": huffman_tables.AC_Y,
        "DC_CbCr": huffman_tables.DC_CbCr,
        "AC_CbCr": huffman_tables.AC_CbCr,
    }

    if use_adaptive:
        try:
            stats = collect_stats(
                dc_diffs_y=result.dpcm_y,
                dc_diffs_cb=result.dpcm_cb,
                dc_diffs_cr=result.dpcm_cr,
                rle_y=result.rle_y,
                rle_cb=result.rle_cb,
                rle_cr=result.rle_cr,
            )
            freq_dc_y = dict(stats.dc_y)
            freq_dc_c = dict(stats.dc_c)
            freq_ac_y = dict(stats.ac_y)
            freq_ac_c = dict(stats.ac_c)

            _ensure_required_symbols(freq_ac_y, freq_dc_y)
            _ensure_required_symbols(freq_ac_c, freq_dc_c)

            huff_tables_used = build_huffman_tables_per_image(
                freq_dc_y=freq_dc_y,
                freq_ac_y=freq_ac_y,
                freq_dc_c=freq_dc_c,
                freq_ac_c=freq_ac_c,
            )

            _validate_huff_table(huff_tables_used["DC_Y"], "DC_Y")
            _validate_huff_table(huff_tables_used["AC_Y"], "AC_Y")
            _validate_huff_table(huff_tables_used["DC_CbCr"], "DC_CbCr")
            _validate_huff_table(huff_tables_used["AC_CbCr"], "AC_CbCr")

            logger.info("Using ADAPTIVE Huffman tables (per-image).")
        except Exception as e:
            logger.warning(f"Adaptive Huffman failed ({e}); fallback to fixed tables.")
            huff_tables_used = fixed_tables
    else:
        huff_tables_used = fixed_tables
        logger.info("Using FIXED (baseline) Huffman tables.")

    # ==========================================================
    # IMPORTANT: canonicalize Huffman tables for JPEG compliance.
    # Standard decoders reconstruct codes canonically from (Li,HUFFVAL).
    # So scan encoding MUST use canonical codes as well.
    # ==========================================================
    huff_tables_used = canonicalize_huffman_tables(huff_tables_used)
    result.huff_tables_used = huff_tables_used

    result.huffman_scan_bytes = build_scan_bytes_444(
        result.dpcm_y, result.rle_y,
        result.dpcm_cb, result.rle_cb,
        result.dpcm_cr, result.rle_cr,
        huff_tables_used
    )

    # Step 11: Build bitstream
    pred_variant = os.environ.get("FASTJPEG_PRED_VARIANT", "dc_only").lower().strip()
    write_pred_map = os.environ.get("FASTJPEG_PRED_WRITE_MODEMAP", "0").lower().strip() in ("1", "true", "yes", "on")
    if pred_variant == "hvn_det":
        predict_mode_map_to_write = None
    else:
        predict_mode_map_to_write = result.predict_mode_map if (result.predict_mode_map is not None and (pred_variant != "dc_only" or write_pred_map)) else None
    predict_override_map_to_write = result.predict_override_map if (pred_variant == "hvdc_tau" and result.predict_override_map is not None) else None
    pred_mode_map_version_env = os.environ.get("FASTJPEG_PRED_MODEMAP_VERSION", "auto").strip().lower()
    pred_mode_map_version = 0 if pred_mode_map_version_env in ("", "auto") else int(pred_mode_map_version_env)
    pred_app15_bytes: bytes | None = None
    predict_override_map_payload = None
    if predict_override_map_to_write is not None:
        result.predict_sideinfo_kind = "keep_mask"
        # Encode keep-mask as 3/0 so v4 sparse(default=3) can efficiently represent
        # fallback blocks while preserving binary keep/fallback semantics.
        predict_override_map_payload = np.where(
            np.asarray(predict_override_map_to_write, dtype=np.uint8) != 0,
            3,
            0,
        ).astype(np.uint8)
    elif predict_mode_map_to_write is not None:
        result.predict_sideinfo_kind = "mode"
    else:
        result.predict_sideinfo_kind = None

    pred_side_map = predict_override_map_payload if predict_override_map_to_write is not None else predict_mode_map_to_write
    pred_side_magic = b"FJPO" if predict_override_map_to_write is not None else b"FJPD"

    if pred_side_map is not None and pred_mode_map_version == 0:
        ratio_t = float(os.environ.get("FASTJPEG_PRED_RATIO_THRESH", os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0")))
        flat_t = float(os.environ.get("FASTJPEG_PRED_FLAT_THRESH", os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0")))
        cand_v3 = build_app15_mode_map(
            np.asarray(pred_side_map, dtype=np.uint8),
            magic=pred_side_magic,
            version=3,
            block_size=8,
            ratio_thresh=ratio_t,
            flat_thresh=flat_t,
        )
        cand_v4 = build_app15_mode_map(
            np.asarray(pred_side_map, dtype=np.uint8),
            magic=pred_side_magic,
            version=4,
            block_size=8,
            ratio_thresh=ratio_t,
            flat_thresh=flat_t,
        )
        best_ver = 3
        best_bytes = cand_v3
        if len(cand_v4) < len(best_bytes):
            best_ver = 4
            best_bytes = cand_v4
        if predict_override_map_to_write is not None:
            cand_v5 = build_app15_mode_map(
                np.asarray(pred_side_map, dtype=np.uint8),
                magic=pred_side_magic,
                version=5,
                block_size=8,
                ratio_thresh=ratio_t,
                flat_thresh=flat_t,
            )
            if len(cand_v5) < len(best_bytes):
                best_ver = 5
                best_bytes = cand_v5
        pred_mode_map_version = int(best_ver)
        pred_app15_bytes = best_bytes
    elif pred_mode_map_version == 0:
        pred_mode_map_version = 3

    result.jpeg_bitstream = build_bitstream(
        result.quantization_table_lum,
        result.quantization_table_chrom,
        img_height,
        img_width,
        huff_tables_used,
        result.huffman_scan_bytes,
        mode_map=result.mode_map,
        predict_mode_map=(predict_mode_map_to_write if predict_override_map_to_write is None else None),
        predict_override_map=predict_override_map_payload,
        mode_map_version=int(os.environ.get("FASTJPEG_MODEMAP_VERSION", "2")),
        predict_mode_map_version=pred_mode_map_version,
        predict_override_map_version=pred_mode_map_version,
        mode_map_ratio_thresh=mode_map_ratio_thresh,
        mode_map_flat_thresh=mode_map_flat_thresh,
        predict_ratio_thresh=float(os.environ.get("FASTJPEG_PRED_RATIO_THRESH", os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0"))),
        predict_flat_thresh=float(os.environ.get("FASTJPEG_PRED_FLAT_THRESH", os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0"))),
    )

    if pred_side_map is not None:
        if pred_app15_bytes is None:
            pred_app15_bytes = build_app15_mode_map(
                np.asarray(pred_side_map, dtype=np.uint8),
                magic=pred_side_magic,
                version=int(pred_mode_map_version),
                block_size=8,
                ratio_thresh=float(os.environ.get("FASTJPEG_PRED_RATIO_THRESH", os.environ.get("FASTJPEG_AUTO_RATIO_THRESH", "2.0"))),
                flat_thresh=float(os.environ.get("FASTJPEG_PRED_FLAT_THRESH", os.environ.get("FASTJPEG_AUTO_FLAT_THRESH", "2.0"))),
            )
        result.pred_sideinfo_bits = int(len(pred_app15_bytes) * 8)
    else:
        result.pred_sideinfo_bits = 0

    logger.info("JPEG encoding completed successfully!")
    return result

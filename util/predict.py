"""
Block-prediction helpers for quantized Y blocks.

Predictor modes (uint8):
  0 = DC predictor   (avg of available left/top neighbors)
  1 = Horizontal     (left neighbor)
  2 = Vertical       (top neighbor)
    3 = No prediction  (all-zero predictor)
"""
import numpy as np

from .mode_map import build_mode_map_8x8


def _energy_diff(block: np.ndarray) -> tuple[float, float]:
    b = np.asarray(block, dtype=np.float64)
    ex = float(np.mean(np.abs(b[:, 1:] - b[:, :-1])))
    ey = float(np.mean(np.abs(b[1:, :] - b[:-1, :])))
    return ex, ey


def _energy_lshape(left: np.ndarray, top: np.ndarray, t: int) -> tuple[float, float]:
    tt = int(max(1, min(8, t)))
    lv = np.asarray(left, dtype=np.float64)[:, 8 - tt:]
    th = np.asarray(top, dtype=np.float64)[8 - tt:, :]
    ex_l, ey_l = _energy_diff(lv)
    ex_t, ey_t = _energy_diff(th)
    return ex_l + ex_t, ey_l + ey_t


def choose_predict_mode_from_recon(
    left: np.ndarray | None,
    top: np.ndarray | None,
    *,
    selector: str,
    dir_gate_thresh: float,
    dc_gate_thresh: float,
    lshape_t: int,
) -> int:
    """
    Deterministic predictor choice from already reconstructed neighbors.

    Modes:
      0 = DC, 1 = Horizontal(left), 2 = Vertical(top), 3 = no-pred.
    """
    if left is None and top is None:
        return 3
    if left is None:
        return 2
    if top is None:
        return 1

    sel = str(selector).lower().strip()
    if sel == "lshape":
        ex, ey = _energy_lshape(left, top, int(lshape_t))
    else:
        ex_l, ey_l = _energy_diff(left)
        ex_t, ey_t = _energy_diff(top)
        ex = ex_l + ex_t
        ey = ey_l + ey_t

    lo = min(ex, ey)
    hi = max(ex, ey)
    ratio = float(hi / max(lo, 1e-9))

    if ratio >= float(dir_gate_thresh):
        # ex>ey means stronger vertical structures -> prefer top predictor.
        return 2 if ex > ey else 1

    lm = float(np.mean(left))
    tm = float(np.mean(top))
    if abs(lm - tm) <= float(dc_gate_thresh):
        return 0
    return 3


def choose_hvdc_tau_fallback_mode_from_recon(
    left: np.ndarray | None,
    top: np.ndarray | None,
    *,
    dc_gate_thresh: float,
) -> int:
    """Deterministic hvdc_tau fallback mode from reconstructed neighbors."""
    if left is not None and top is not None:
        lm = float(np.mean(left))
        tm = float(np.mean(top))
        return 0 if abs(lm - tm) <= float(dc_gate_thresh) else 3
    if left is not None or top is not None:
        return 0
    return 3


def choose_hvn_det_mode_from_recon(
    left: np.ndarray | None,
    top: np.ndarray | None,
    *,
    selector: str,
    dir_gate_thresh: float,
    lshape_t: int,
    gate_variant: str = "ratio",
    grad_consistency_thresh: float = 0.15,
    edge_strength_thresh: float = 2.0,
    none_fallback_thresh: float = 0.0,
    edge_reject_thresh: float = 0.0,
    edge_consistency_thresh: float = 0.15,
) -> int:
    """Deterministic H/V/NONE mode decision from reconstructed neighbors only."""
    if left is None and top is None:
        return 3
    if left is None:
        return 2
    if top is None:
        return 1

    sel = str(selector).lower().strip()
    if sel == "lshape":
        ex, ey = _energy_lshape(left, top, int(lshape_t))
    else:
        ex_l, ey_l = _energy_diff(left)
        ex_t, ey_t = _energy_diff(top)
        ex = ex_l + ex_t
        ey = ey_l + ey_t

    lo = min(ex, ey)
    hi = max(ex, ey)
    ratio = float(hi / max(lo, 1e-9))
    gate = str(gate_variant).lower().strip()

    # Directional dominance in [0, 1].
    dominance = float((hi - lo) / max(hi + lo, 1e-9))

    # ratio: original behavior + optional stricter NONE fallback.
    if gate in ("", "ratio", "dir_ratio"):
        eff_dir_gate = float(dir_gate_thresh) * (1.0 + max(0.0, float(none_fallback_thresh)))
        if ratio >= eff_dir_gate:
            return 2 if ex > ey else 1
        return 3

    # grad_consistency: require both ratio confidence and neighbor gradient agreement.
    if gate in ("grad_consistency", "consistency"):
        ex_l, ey_l = _energy_diff(left)
        ex_t, ey_t = _energy_diff(top)
        d_l = float(ex_l - ey_l)
        d_t = float(ex_t - ey_t)
        denom = max(abs(d_l) + abs(d_t), 1e-9)
        consistency = 1.0 - abs(d_l - d_t) / denom
        if dominance < max(0.0, float(edge_reject_thresh)):
            return 3
        if ratio >= float(dir_gate_thresh) and consistency >= float(grad_consistency_thresh):
            return 2 if ex > ey else 1
        return 3

    # edge_sensitive: avoid directional mode in weak-texture blocks.
    if gate in ("edge_sensitive", "edge"):
        edge_strength = float(0.5 * (ex + ey))
        if edge_strength < float(edge_strength_thresh):
            return 3
        ex_l, ey_l = _energy_diff(left)
        ex_t, ey_t = _energy_diff(top)
        d_l = float(ex_l - ey_l)
        d_t = float(ex_t - ey_t)
        denom = max(abs(d_l) + abs(d_t), 1e-9)
        consistency = 1.0 - abs(d_l - d_t) / denom
        if consistency < max(0.0, float(edge_consistency_thresh)):
            return 3
        if ratio >= float(dir_gate_thresh):
            return 2 if ex > ey else 1
        return 3

    # Fallback to original ratio behavior on unknown key.
    if ratio >= float(dir_gate_thresh):
        return 2 if ex > ey else 1
    return 3


def build_hvn_det_predict_block(
    left: np.ndarray | None,
    top: np.ndarray | None,
    mode: int,
    *,
    dtype=np.float64,
    predictor_variant: str = "copy",
    linear_clip: float = 10.0,
) -> np.ndarray:
    """Build H/V/NONE predictor block with deterministic kernel variants."""
    pv = str(predictor_variant).lower().strip()

    if int(mode) == 1 and left is not None:
        l = np.asarray(left, dtype=dtype)
        if pv in ("", "copy"):
            col = l[:, 7:8]
        elif pv == "mean":
            col = np.mean(l[:, 6:8], axis=1, keepdims=True)
        elif pv == "linear":
            col = 2.0 * l[:, 7:8] - l[:, 6:7]
        elif pv in ("grad_clipped", "grad-clip"):
            g = np.clip(l[:, 7:8] - l[:, 6:7], -float(linear_clip), float(linear_clip))
            col = l[:, 7:8] + g
        else:
            col = l[:, 7:8]
        return np.repeat(col, 8, axis=1)

    if int(mode) == 2 and top is not None:
        t = np.asarray(top, dtype=dtype)
        if pv in ("", "copy"):
            row = t[7:8, :]
        elif pv == "mean":
            row = np.mean(t[6:8, :], axis=0, keepdims=True)
        elif pv == "linear":
            row = 2.0 * t[7:8, :] - t[6:7, :]
        elif pv in ("grad_clipped", "grad-clip"):
            g = np.clip(t[7:8, :] - t[6:7, :], -float(linear_clip), float(linear_clip))
            row = t[7:8, :] + g
        else:
            row = t[7:8, :]
        return np.repeat(row, 8, axis=0)

    return np.zeros((8, 8), dtype=dtype)


def build_predict_mode_map_8x8(
    y_channel: np.ndarray,
    *,
    flat_thresh: float,
    ratio_thresh: float,
    selector: str,
    lshape_t: int,
) -> np.ndarray:
    """
    Build per-8x8 predictor mode map for Y channel.

    This reuses the existing direction classifier and maps:
      0 (flat) -> DC predictor,
      1        -> horizontal predictor,
      2        -> vertical predictor.
    """
    mm = build_mode_map_8x8(
        y_channel=y_channel,
        flat_thresh=float(flat_thresh),
        ratio_thresh=float(ratio_thresh),
        selector=str(selector),
        lshape_t=int(lshape_t),
    )
    return np.asarray(mm, dtype=np.uint8)


def apply_predictive_residual_quant(
    quant_y: np.ndarray,
    predict_mode_map: np.ndarray,
) -> np.ndarray:
    """
    Convert quantized Y blocks to predictive residuals.

    Input:
      quant_y: (N,8,8) int-like
      predict_mode_map: (Hb,Wb) with Hb*Wb == N

    Returns:
      residual blocks (N,8,8), int16
    """
    q = np.asarray(quant_y, dtype=np.int32)
    mm = np.asarray(predict_mode_map, dtype=np.uint8)
    if q.ndim != 3 or q.shape[1:] != (8, 8):
        raise ValueError(f"quant_y must be (N,8,8), got {q.shape}")
    if mm.ndim != 2:
        raise ValueError(f"predict_mode_map must be 2D, got {mm.shape}")

    hb, wb = mm.shape
    if hb * wb != q.shape[0]:
        raise ValueError(f"predict_mode_map size {hb*wb} does not match blocks {q.shape[0]}")

    residual = np.empty_like(q, dtype=np.int32)
    recon = np.empty_like(q, dtype=np.int32)

    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            mode = int(mm[r, c])

            left = recon[i - 1] if c > 0 else None
            top = recon[i - wb] if r > 0 else None

            if mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            else:
                if left is not None and top is not None:
                    pred = (left + top) // 2
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.int32)

            residual[i] = q[i] - pred
            recon[i] = residual[i] + pred

    return residual.astype(np.int16)


def reconstruct_quant_from_residual(
    residual_quant_y: np.ndarray,
    predict_mode_map: np.ndarray,
) -> np.ndarray:
    """
    Inverse of apply_predictive_residual_quant.

    Input:
      residual_quant_y: (N,8,8)
      predict_mode_map: (Hb,Wb)

    Returns:
      reconstructed quantized blocks (N,8,8), int32
    """
    res = np.asarray(residual_quant_y, dtype=np.int32)
    mm = np.asarray(predict_mode_map, dtype=np.uint8)
    if res.ndim != 3 or res.shape[1:] != (8, 8):
        raise ValueError(f"residual_quant_y must be (N,8,8), got {res.shape}")
    if mm.ndim != 2:
        raise ValueError(f"predict_mode_map must be 2D, got {mm.shape}")

    hb, wb = mm.shape
    if hb * wb != res.shape[0]:
        raise ValueError(f"predict_mode_map size {hb*wb} does not match blocks {res.shape[0]}")

    recon = np.empty_like(res, dtype=np.int32)

    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            mode = int(mm[r, c])

            left = recon[i - 1] if c > 0 else None
            top = recon[i - wb] if r > 0 else None

            if mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            else:
                if left is not None and top is not None:
                    pred = (left + top) // 2
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.int32)

            recon[i] = res[i] + pred

    return recon


def compute_pixel_prediction_and_residual(
    blocks_y: np.ndarray,
    predict_mode_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pixel-domain predictor blocks and residual blocks.

    Input:
      blocks_y: (N,8,8) in pixel domain (typically 0..255)
      predict_mode_map: (Hb,Wb)

    Returns:
      pred_blocks: (N,8,8) predictor in pixel domain
      residual_blocks: (N,8,8) where residual = blocks_y - pred_blocks
    """
    b = np.asarray(blocks_y, dtype=np.float64)
    mm = np.asarray(predict_mode_map, dtype=np.uint8)
    if b.ndim != 3 or b.shape[1:] != (8, 8):
        raise ValueError(f"blocks_y must be (N,8,8), got {b.shape}")
    if mm.ndim != 2:
        raise ValueError(f"predict_mode_map must be 2D, got {mm.shape}")

    hb, wb = mm.shape
    if hb * wb != b.shape[0]:
        raise ValueError(f"predict_mode_map size {hb*wb} does not match blocks {b.shape[0]}")

    pred = np.zeros_like(b, dtype=np.float64)
    for r in range(hb):
        for c in range(wb):
            i = r * wb + c
            mode = int(mm[r, c])

            left = b[i - 1] if c > 0 else None
            top = b[i - wb] if r > 0 else None

            if mode == 3:
                p = np.zeros((8, 8), dtype=np.float64)
            elif mode == 1 and left is not None:
                p = left
            elif mode == 2 and top is not None:
                p = top
            else:
                if left is not None and top is not None:
                    p = 0.5 * (left + top)
                elif left is not None:
                    p = left
                elif top is not None:
                    p = top
                else:
                    p = np.zeros((8, 8), dtype=np.float64)

            pred[i] = p

    residual = b - pred
    return pred, residual


def reconstruct_pixels_from_residual(
    residual_blocks: np.ndarray,
    predict_mode_map: np.ndarray,
) -> np.ndarray:
    """
    Reconstruct pixel-domain blocks from residual blocks and predictor modes.

    Input:
      residual_blocks: (N,8,8)
      predict_mode_map: (Hb,Wb)

    Returns:
      reconstructed blocks: (N,8,8)
    """
    r = np.asarray(residual_blocks, dtype=np.float64)
    mm = np.asarray(predict_mode_map, dtype=np.uint8)
    if r.ndim != 3 or r.shape[1:] != (8, 8):
        raise ValueError(f"residual_blocks must be (N,8,8), got {r.shape}")
    if mm.ndim != 2:
        raise ValueError(f"predict_mode_map must be 2D, got {mm.shape}")

    hb, wb = mm.shape
    if hb * wb != r.shape[0]:
        raise ValueError(f"predict_mode_map size {hb*wb} does not match blocks {r.shape[0]}")

    recon = np.empty_like(r, dtype=np.float64)
    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            mode = int(mm[row, col])

            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None

            if mode == 3:
                p = np.zeros((8, 8), dtype=np.float64)
            elif mode == 1 and left is not None:
                p = left
            elif mode == 2 and top is not None:
                p = top
            else:
                if left is not None and top is not None:
                    p = 0.5 * (left + top)
                elif left is not None:
                    p = left
                elif top is not None:
                    p = top
                else:
                    p = np.zeros((8, 8), dtype=np.float64)

            recon[i] = r[i] + p

    return recon


def reconstruct_pixels_from_residual_dc_only_gated(
    residual_blocks: np.ndarray,
    *,
    hb: int,
    wb: int,
    gate_thresh: float,
) -> np.ndarray:
    """
    Reconstruct blocks using deterministic DC-only predictor with gating.

    Gating rule (when both neighbors exist):
      use DC prediction iff |mean(left)-mean(top)| <= gate_thresh
      otherwise use no prediction.
    """
    r = np.asarray(residual_blocks, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (8, 8):
        raise ValueError(f"residual_blocks must be (N,8,8), got {r.shape}")

    n = int(r.shape[0])
    recon = np.empty_like(r, dtype=np.float64)
    if hb * wb != n:
        raise ValueError(f"num blocks {n} is not a full grid")

    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None

            if left is None and top is None:
                pred = np.zeros((8, 8), dtype=np.float64)
            elif left is None:
                pred = top
            elif top is None:
                pred = left
            else:
                lm = float(np.mean(left))
                tm = float(np.mean(top))
                if abs(lm - tm) <= float(gate_thresh):
                    pred = 0.5 * (left + top)
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)

            recon[i] = r[i] + pred

    return recon


def reconstruct_pixels_from_residual_hvdc_gated(
    residual_blocks: np.ndarray,
    *,
    hb: int,
    wb: int,
    selector: str,
    dir_gate_thresh: float,
    dc_gate_thresh: float,
    lshape_t: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct blocks using deterministic hvdc/no-pred mode decisions.

    Returns:
      recon_blocks, mode_map(Hb,Wb)
    """
    r = np.asarray(residual_blocks, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (8, 8):
        raise ValueError(f"residual_blocks must be (N,8,8), got {r.shape}")

    n = int(r.shape[0])
    if hb * wb != n:
        raise ValueError(f"num blocks {n} is not a full grid")

    recon = np.empty_like(r, dtype=np.float64)
    mm = np.empty((hb, wb), dtype=np.uint8)

    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None

            mode = choose_predict_mode_from_recon(
                left,
                top,
                selector=selector,
                dir_gate_thresh=dir_gate_thresh,
                dc_gate_thresh=dc_gate_thresh,
                lshape_t=lshape_t,
            )
            mm[row, col] = np.uint8(mode)

            if mode == 1 and left is not None:
                pred = left
            elif mode == 2 and top is not None:
                pred = top
            elif mode == 0:
                if left is not None and top is not None:
                    pred = 0.5 * (left + top)
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)
            else:
                pred = np.zeros((8, 8), dtype=np.float64)

            recon[i] = r[i] + pred

    return recon, mm


def reconstruct_pixels_from_residual_hvdc_tau_override(
    residual_blocks: np.ndarray,
    *,
    hb: int,
    wb: int,
    override_mask: np.ndarray,
    selector: str,
    dir_gate_thresh: float,
    dc_gate_thresh: float,
    lshape_t: int,
    dc_coeff: np.ndarray | None = None,
    fallback_mode: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
        Reconstruct blocks for hvdc_tau using deterministic base mode + keep bit.

        keep bit semantics (override_mask):
            1 -> keep base_mode
            0 -> use fallback_mode (must be uniquely decodable)

    Returns:
      recon_blocks, final_mode_map(Hb,Wb), base_mode_map(Hb,Wb)
    """
    r = np.asarray(residual_blocks, dtype=np.float64)
    keep_mask = np.asarray(override_mask, dtype=np.uint8)
    if r.ndim != 3 or r.shape[1:] != (8, 8):
        raise ValueError(f"residual_blocks must be (N,8,8), got {r.shape}")
    if keep_mask.ndim != 2:
        raise ValueError(f"override_mask must be 2D, got {keep_mask.shape}")
    n = int(r.shape[0])
    if hb * wb != n:
        raise ValueError(f"num blocks {n} is not a full grid")
    if keep_mask.shape != (hb, wb):
        raise ValueError(f"override_mask shape {keep_mask.shape} does not match ({hb},{wb})")

    recon = np.empty_like(r, dtype=np.float64)
    mm_final = np.empty((hb, wb), dtype=np.uint8)
    mm_base = np.empty((hb, wb), dtype=np.uint8)
    dc_vals = None if dc_coeff is None else np.asarray(dc_coeff, dtype=np.float64).reshape(-1)
    if dc_vals is not None and dc_vals.size != n:
        raise ValueError(f"dc_coeff size {dc_vals.size} does not match blocks {n}")

    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None

            base_mode = choose_predict_mode_from_recon(
                left,
                top,
                selector=selector,
                dir_gate_thresh=dir_gate_thresh,
                dc_gate_thresh=dc_gate_thresh,
                lshape_t=lshape_t,
            )
            final_mode = base_mode if int(keep_mask[row, col]) != 0 else int(fallback_mode)

            mm_base[row, col] = np.uint8(base_mode)
            mm_final[row, col] = np.uint8(final_mode)

            if final_mode == 1 and left is not None:
                pred = left
            elif final_mode == 2 and top is not None:
                pred = top
            elif final_mode == 0:
                if left is not None and top is not None:
                    pred = 0.5 * (left + top)
                elif left is not None:
                    pred = left
                elif top is not None:
                    pred = top
                else:
                    pred = np.zeros((8, 8), dtype=np.float64)
            else:
                pred = np.zeros((8, 8), dtype=np.float64)

            recon[i] = r[i] + pred
            if dc_vals is not None:
                target_mean = (float(dc_vals[i]) / 8.0) + 128.0
                cur_mean = float(np.mean(recon[i]))
                recon[i] = recon[i] + (target_mean - cur_mean)

    return recon, mm_final, mm_base


def reconstruct_pixels_from_residual_hvn_det(
    residual_blocks: np.ndarray,
    *,
    hb: int,
    wb: int,
    selector: str,
    dir_gate_thresh: float,
    lshape_t: int,
    gate_variant: str = "ratio",
    grad_consistency_thresh: float = 0.15,
    edge_strength_thresh: float = 2.0,
    none_fallback_thresh: float = 0.0,
    edge_reject_thresh: float = 0.0,
    edge_consistency_thresh: float = 0.15,
    predictor_variant: str = "copy",
    linear_clip: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct blocks using deterministic hvn_det mode decisions."""
    r = np.asarray(residual_blocks, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (8, 8):
        raise ValueError(f"residual_blocks must be (N,8,8), got {r.shape}")

    n = int(r.shape[0])
    if hb * wb != n:
        raise ValueError(f"num blocks {n} is not a full grid")

    recon = np.empty_like(r, dtype=np.float64)
    mm = np.empty((hb, wb), dtype=np.uint8)

    for row in range(hb):
        for col in range(wb):
            i = row * wb + col
            left = recon[i - 1] if col > 0 else None
            top = recon[i - wb] if row > 0 else None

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
            mm[row, col] = np.uint8(mode)

            pred = build_hvn_det_predict_block(
                left,
                top,
                mode,
                dtype=np.float64,
                predictor_variant=predictor_variant,
                linear_clip=linear_clip,
            )
            recon[i] = r[i] + pred

    return recon, mm

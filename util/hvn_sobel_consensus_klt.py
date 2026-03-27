from __future__ import annotations

import os
import numpy as np
from scipy.fftpack import dct, idct


def _sobel_xy(block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = np.asarray(block, dtype=np.float64)
    p = np.pad(b, ((1, 1), (1, 1)), mode="reflect")
    tl = p[:-2, :-2]
    tc = p[:-2, 1:-1]
    tr = p[:-2, 2:]
    ml = p[1:-1, :-2]
    mr = p[1:-1, 2:]
    bl = p[2:, :-2]
    bc = p[2:, 1:-1]
    br = p[2:, 2:]
    gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
    gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
    return gx, gy


def sobel_mode_candidate(
    block: np.ndarray,
    *,
    sobel_energy_min: float,
    sobel_ratio_th: float,
    sobel_margin_th: float,
) -> int:
    """
    Return 1(H), 2(V), or 3(NONE) from a single block using Sobel evidence.

    Mapping is aligned with the existing predictor convention:
    - stronger Gy (vertical difference) -> horizontal predictor mode=1
    - stronger Gx (horizontal difference) -> vertical predictor mode=2
    """
    gx, gy = _sobel_xy(block)
    ex = float(np.mean(np.abs(gx)))
    ey = float(np.mean(np.abs(gy)))
    energy = float(0.5 * (ex + ey))
    if energy < float(sobel_energy_min):
        return 3

    lo = min(ex, ey)
    hi = max(ex, ey)
    ratio = float(hi / max(lo, 1e-9))
    margin = float((hi - lo) / max(hi + lo, 1e-9))
    if ratio < float(sobel_ratio_th) or margin < float(sobel_margin_th):
        return 3
    return 2 if ex > ey else 1


def sobel_mode_candidate_axis_threshold(
    block: np.ndarray,
    *,
    sobel_energy_min: float,
) -> int:
    """
    T-only single-block candidate rule using axis-threshold classification.

    Let th = sobel_energy_min, and ex/ey be mean absolute Sobel responses:
    - ex > th and ey < th -> V (2)
    - ey > th and ex < th -> H (1)
    - ex > th and ey > th -> NONE (3)   (complex texture)
    - ex < th and ey < th -> NONE (3)   (weak texture)

    Equality to threshold is treated as NONE to keep a strict separation.
    """
    gx, gy = _sobel_xy(block)
    ex = float(np.mean(np.abs(gx)))
    ey = float(np.mean(np.abs(gy)))
    th = float(sobel_energy_min)

    if ex > th and ey < th:
        return 2
    if ey > th and ex < th:
        return 1
    return 3


def _proxy_center_from_neighbors(
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    if left is not None:
        parts.append(np.asarray(left, dtype=np.float64))
    if top is not None:
        parts.append(np.asarray(top, dtype=np.float64))
    if top_left is not None:
        parts.append(np.asarray(top_left, dtype=np.float64))
    if not parts:
        return np.zeros((8, 8), dtype=np.float64)
    return np.mean(np.stack(parts, axis=0), axis=0)


def choose_sobel_consensus_mode_from_recon(
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    *,
    sobel_energy_min: float,
    sobel_ratio_th: float,
    sobel_margin_th: float,
) -> tuple[int, dict[str, int]]:
    """
    Deterministic mode selection from reconstructed neighbors only.

    Returns: (final_mode, stats)
      stats keys:
        - sobel_h_candidate, sobel_v_candidate
        - consensus_h, consensus_v, consensus_fail
    """
    if left is None and top is None and top_left is None:
        return 3, {
            "sobel_h_candidate": 0,
            "sobel_v_candidate": 0,
            "consensus_h": 0,
            "consensus_v": 0,
            "consensus_fail": 1,
        }

    center_proxy = _proxy_center_from_neighbors(left, top, top_left)
    center_cand = sobel_mode_candidate(
        center_proxy,
        sobel_energy_min=sobel_energy_min,
        sobel_ratio_th=sobel_ratio_th,
        sobel_margin_th=sobel_margin_th,
    )

    vote_modes: list[int] = []
    for blk in (left, top, top_left):
        if blk is None:
            continue
        vote_modes.append(
            sobel_mode_candidate(
                blk,
                sobel_energy_min=sobel_energy_min,
                sobel_ratio_th=sobel_ratio_th,
                sobel_margin_th=sobel_margin_th,
            )
        )

    h_votes = sum(1 for m in vote_modes if int(m) == 1)
    v_votes = sum(1 for m in vote_modes if int(m) == 2)
    if h_votes >= 2 and h_votes > v_votes:
        consensus_mode = 1
    elif v_votes >= 2 and v_votes > h_votes:
        consensus_mode = 2
    else:
        consensus_mode = 3

    if center_cand in (1, 2) and center_cand == consensus_mode:
        final_mode = int(center_cand)
    else:
        final_mode = 3

    stats = {
        "sobel_h_candidate": int(center_cand == 1),
        "sobel_v_candidate": int(center_cand == 2),
        "consensus_h": int(final_mode == 1),
        "consensus_v": int(final_mode == 2),
        "consensus_fail": int(final_mode == 3),
    }
    return final_mode, stats


def choose_sobel_triplet_threshold_mode_from_recon(
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    *,
    sobel_energy_min: float,
    sobel_ratio_th: float,
    sobel_margin_th: float,
    mode_rule: str = "strict3",
) -> tuple[int, dict[str, int]]:
    """
    Strict threshold-based triplet gate for experiment T.

    Rule:
    - Compute Sobel candidate mode for left/top/top_left individually.
    - Enable directional mode only when all three are present and all three
      candidates are identical (all H or all V).
    - Otherwise fallback to NONE.
    """
    rule = str(mode_rule or "strict3").lower().strip()
    if rule not in ("strict3", "loose2", "top_left_priority"):
        rule = "strict3"

    # For strict3 we need all three neighbors.
    if rule == "strict3" and (left is None or top is None or top_left is None):
        return 3, {
            "sobel_h_candidate": 0,
            "sobel_v_candidate": 0,
            "consensus_h": 0,
            "consensus_v": 0,
            "consensus_fail": 1,
        }

    l_mode = None
    t_mode = None
    tl_mode = None
    if left is not None:
        l_mode = sobel_mode_candidate_axis_threshold(left, sobel_energy_min=sobel_energy_min)
    if top is not None:
        t_mode = sobel_mode_candidate_axis_threshold(top, sobel_energy_min=sobel_energy_min)
    if top_left is not None:
        tl_mode = sobel_mode_candidate_axis_threshold(top_left, sobel_energy_min=sobel_energy_min)

    if rule == "strict3":
        if l_mode == t_mode == tl_mode and l_mode in (1, 2):
            final_mode = int(l_mode)
        else:
            final_mode = 3
    elif rule == "loose2":
        # Only use top and left; require agreement.
        if l_mode is None or t_mode is None:
            final_mode = 3
        elif l_mode == t_mode and l_mode in (1, 2):
            final_mode = int(l_mode)
        else:
            final_mode = 3
    else:  # top_left_priority (T3)
        # Top gives V unless left conflicts with H. Left gives H unless top conflicts with V.
        if t_mode == 2 and l_mode != 1:
            final_mode = 2
        elif l_mode == 1 and t_mode != 2:
            final_mode = 1
        else:
            final_mode = 3

    stats = {
        "sobel_h_candidate": int(final_mode == 1),
        "sobel_v_candidate": int(final_mode == 2),
        "consensus_h": int(final_mode == 1),
        "consensus_v": int(final_mode == 2),
        "consensus_fail": int(final_mode == 3),
    }
    return final_mode, stats


def _samples_from_neighbors_for_mode(
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    mode: int,
) -> np.ndarray | None:
    blks: list[np.ndarray] = []
    if left is not None:
        blks.append(np.asarray(left, dtype=np.float64))
    if top is not None:
        blks.append(np.asarray(top, dtype=np.float64))
    if top_left is not None:
        blks.append(np.asarray(top_left, dtype=np.float64))
    if not blks:
        return None

    rows: list[np.ndarray] = []
    if int(mode) == 1:
        for b in blks:
            rows.append(b)
    elif int(mode) == 2:
        for b in blks:
            rows.append(b.T)
    else:
        return None

    s = np.concatenate(rows, axis=0)
    if s.ndim != 2 or s.shape[1] != 8:
        return None
    return s


def _canonicalize_eigvec_signs(v: np.ndarray) -> np.ndarray:
    out = np.asarray(v, dtype=np.float64).copy()
    for i in range(out.shape[1]):
        col = out[:, i]
        j = int(np.argmax(np.abs(col)))
        if col[j] < 0:
            out[:, i] = -col
    return out


def build_consensus_klt_kernel(
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    *,
    mode: int,
    cov_eps: float,
    residual_left: np.ndarray | None = None,
    residual_top: np.ndarray | None = None,
    residual_top_left: np.ndarray | None = None,
) -> tuple[np.ndarray | None, bool]:
    # Prefer residual-domain neighbor samples when available (step 5/6).
    samples = _samples_from_neighbors_for_mode(
        residual_left,
        residual_top,
        residual_top_left,
        int(mode),
    )
    # Backward-compatible fallback for legacy callers.
    if samples is None:
        samples = _samples_from_neighbors_for_mode(left, top, top_left, int(mode))
    if samples is None or samples.shape[0] < 2:
        return None, False

    s = np.asarray(samples, dtype=np.float64)
    s = s - np.mean(s, axis=0, keepdims=True)
    cov = (s.T @ s) / max(float(s.shape[0]), 1.0)
    cov = cov + float(max(cov_eps, 1e-9)) * np.eye(8, dtype=np.float64)

    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        return None, False

    if not np.all(np.isfinite(eigvals)) or not np.all(np.isfinite(eigvecs)):
        return None, False

    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    eigvecs = _canonicalize_eigvec_signs(eigvecs)

    # Rows as basis vectors to match forward usage y = T @ x.
    t = eigvecs.T
    if not np.all(np.isfinite(t)):
        return None, False
    return t, True


def _apply_kernel_forward_2d(block: np.ndarray, t: np.ndarray, mode: int | None = None) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    order = os.environ.get("FASTJPEG_HVN_FULL2D_ORDER", "txxt").lower().strip()
    if order == "ttxt":
        # y = T^T X T
        return np.einsum("ji,jk,kl->il", t, b, t, optimize=True)
    if order == "hv_split" and int(mode or 0) == 1:
        # H mode experiment: y = T^T X T
        return np.einsum("ji,jk,kl->il", t, b, t, optimize=True)
    if order == "hv_split_rev" and int(mode or 0) == 2:
        # V mode experiment: y = T^T X T
        return np.einsum("ji,jk,kl->il", t, b, t, optimize=True)
    # Default and V branch in hv_split: y = T X T^T
    return np.einsum("ij,jk,lk->il", t, b, t, optimize=True)


def _apply_kernel_inverse_2d(block: np.ndarray, t: np.ndarray, mode: int | None = None) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    order = os.environ.get("FASTJPEG_HVN_FULL2D_ORDER", "txxt").lower().strip()
    if order == "ttxt":
        # Inverse of y = T^T X T is x = T Y T^T.
        return np.einsum("ij,jk,lk->il", t, b, t, optimize=True)
    if order == "hv_split" and int(mode or 0) == 1:
        # H mode in hv_split uses y = T^T X T.
        return np.einsum("ij,jk,lk->il", t, b, t, optimize=True)
    if order == "hv_split_rev" and int(mode or 0) == 2:
        # V mode in hv_split_rev uses y = T^T X T.
        return np.einsum("ij,jk,lk->il", t, b, t, optimize=True)
    # Inverse of y = T X T^T is x = T^T Y T.
    return np.einsum("ji,jk,kl->il", t, b, t, optimize=True)


def _apply_kernel_forward_axis_mixed(block: np.ndarray, t: np.ndarray, mode: int) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    m = int(mode)
    swapped = os.environ.get("FASTJPEG_HVN_AXIS_MIXED_SWAP", "0").lower().strip() in ("1", "true", "yes", "on")
    if swapped:
        if m == 1:
            # H mode swapped: vertical adaptive kernel, then horizontal DCT.
            tmp = np.einsum("ij,jc->ic", t, b, optimize=True)
            return dct(tmp, axis=1, norm="ortho")
        if m == 2:
            # V mode swapped: horizontal adaptive kernel, then vertical DCT.
            tmp = np.einsum("ij,rj->ri", t, b, optimize=True)
            return dct(tmp, axis=0, norm="ortho")
    if m == 1:
        # H mode: horizontal adaptive kernel, then vertical DCT.
        tmp = np.einsum("ij,rj->ri", t, b, optimize=True)
        return dct(tmp, axis=0, norm="ortho")
    if m == 2:
        # V mode: vertical adaptive kernel, then horizontal DCT.
        tmp = np.einsum("ij,jc->ic", t, b, optimize=True)
        return dct(tmp, axis=1, norm="ortho")
    return dct(dct(b, axis=1, norm="ortho"), axis=0, norm="ortho")


def _apply_kernel_inverse_axis_mixed(block: np.ndarray, t: np.ndarray, mode: int) -> np.ndarray:
    b = np.asarray(block, dtype=np.float64)
    m = int(mode)
    swapped = os.environ.get("FASTJPEG_HVN_AXIS_MIXED_SWAP", "0").lower().strip() in ("1", "true", "yes", "on")
    if swapped:
        if m == 1:
            # Inverse of (col-kernel -> row-DCT): row-IDCT then col-kernel inverse.
            tmp = idct(b, axis=1, norm="ortho")
            return np.einsum("ji,jc->ic", t, tmp, optimize=True)
        if m == 2:
            # Inverse of (row-kernel -> col-DCT): col-IDCT then row-kernel inverse.
            tmp = idct(b, axis=0, norm="ortho")
            return np.einsum("ji,rj->ri", t, tmp, optimize=True)
    if m == 1:
        # Inverse of (row-kernel -> col-DCT): col-IDCT then row-kernel inverse.
        tmp = idct(b, axis=0, norm="ortho")
        return np.einsum("ji,rj->ri", t, tmp, optimize=True)
    if m == 2:
        # Inverse of (col-kernel -> row-DCT): row-IDCT then col-kernel inverse.
        tmp = idct(b, axis=1, norm="ortho")
        return np.einsum("ji,jc->ic", t, tmp, optimize=True)
    return idct(idct(b, axis=1, norm="ortho"), axis=0, norm="ortho")


def forward_residual_block_sobel_consensus(
    residual_centered: np.ndarray,
    *,
    mode: int,
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    cov_eps: float,
    residual_left: np.ndarray | None = None,
    residual_top: np.ndarray | None = None,
    residual_top_left: np.ndarray | None = None,
    axis_mixed: bool = False,
) -> tuple[np.ndarray, bool, bool]:
    if int(mode) not in (1, 2):
        return dct(dct(np.asarray(residual_centered, dtype=np.float64), axis=1, norm="ortho"), axis=0, norm="ortho"), False, False

    t, ok = build_consensus_klt_kernel(
        left,
        top,
        top_left,
        mode=int(mode),
        cov_eps=float(cov_eps),
        residual_left=residual_left,
        residual_top=residual_top,
        residual_top_left=residual_top_left,
    )
    if not ok or t is None:
        coeff = dct(dct(np.asarray(residual_centered, dtype=np.float64), axis=1, norm="ortho"), axis=0, norm="ortho")
        return coeff, True, False
    if axis_mixed:
        coeff = _apply_kernel_forward_axis_mixed(np.asarray(residual_centered, dtype=np.float64), t, int(mode))
    else:
        coeff = _apply_kernel_forward_2d(np.asarray(residual_centered, dtype=np.float64), t, int(mode))
    return coeff, False, True


def inverse_residual_block_sobel_consensus(
    coeff: np.ndarray,
    *,
    mode: int,
    left: np.ndarray | None,
    top: np.ndarray | None,
    top_left: np.ndarray | None,
    cov_eps: float,
    residual_left: np.ndarray | None = None,
    residual_top: np.ndarray | None = None,
    residual_top_left: np.ndarray | None = None,
    axis_mixed: bool = False,
) -> tuple[np.ndarray, bool, bool]:
    if int(mode) not in (1, 2):
        return idct(idct(np.asarray(coeff, dtype=np.float64), axis=1, norm="ortho"), axis=0, norm="ortho"), False, False

    t, ok = build_consensus_klt_kernel(
        left,
        top,
        top_left,
        mode=int(mode),
        cov_eps=float(cov_eps),
        residual_left=residual_left,
        residual_top=residual_top,
        residual_top_left=residual_top_left,
    )
    if not ok or t is None:
        residual = idct(idct(np.asarray(coeff, dtype=np.float64), axis=1, norm="ortho"), axis=0, norm="ortho")
        return residual, True, False
    if axis_mixed:
        residual = _apply_kernel_inverse_axis_mixed(np.asarray(coeff, dtype=np.float64), t, int(mode))
    else:
        residual = _apply_kernel_inverse_2d(np.asarray(coeff, dtype=np.float64), t, int(mode))
    return residual, False, True

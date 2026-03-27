from __future__ import annotations

import numpy as np


# Classic JPEG zigzag order (gather indices into a 1D scan of length 64).
# Meaning: scan[k] = block_flat[DCT_ZIGZAG_ORDER[k]]
DCT_ZIGZAG_ORDER = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int16,
)


def validate_scan_order(order: np.ndarray, *, require_dc_first: bool = True) -> np.ndarray:
    o = np.asarray(order, dtype=np.int16).reshape(-1)
    if o.shape[0] != 64:
        raise ValueError(f"scan order must have length 64, got {o.shape}")
    if require_dc_first and int(o[0]) != 0:
        raise ValueError("scan order must start with 0 (DC coefficient) to keep DPCM semantics")
    if np.any(o < 0) or np.any(o > 63):
        raise ValueError("scan order entries must be in [0,63]")
    # permutation check
    s = np.sort(o)
    if not np.array_equal(s, np.arange(64, dtype=np.int16)):
        raise ValueError("scan order must be a permutation of 0..63")
    return o


def scan_blocks(blocks_8x8: np.ndarray, order: np.ndarray) -> np.ndarray:
    """
    blocks_8x8: (B,8,8)
    returns scan: (B,64) with scan[k] = flat[order[k]]
    """
    order = validate_scan_order(order)
    b = np.asarray(blocks_8x8)
    if b.ndim != 3 or b.shape[1:] != (8, 8):
        raise ValueError(f"blocks must have shape (B,8,8), got {b.shape}")
    flat = b.reshape(b.shape[0], 64)
    return flat[:, order]


def descan_blocks(scan_64: np.ndarray, order: np.ndarray, *, dtype=None) -> np.ndarray:
    """
    scan_64: (B,64) where scan[:,k] = flat[:, order[k]]
    returns blocks_8x8: (B,8,8) in natural (row-major) order
    """
    order = validate_scan_order(order)
    s = np.asarray(scan_64)
    if s.ndim != 2 or s.shape[1] != 64:
        raise ValueError(f"scan must have shape (B,64), got {s.shape}")
    out_dtype = s.dtype if dtype is None else dtype
    flat = np.empty((s.shape[0], 64), dtype=out_dtype)
    flat[:, order] = s
    return flat.reshape(s.shape[0], 8, 8)


def scan_blocks_per_mode(
    blocks_8x8: np.ndarray,
    mode_map_flat: np.ndarray,
    *,
    order_dct: np.ndarray,
    order_h: np.ndarray,
    order_v: np.ndarray,
) -> np.ndarray:
    """
    Apply different scan orders based on mode_map (0/1/2) for each block.
    """
    b = np.asarray(blocks_8x8)
    mm = np.asarray(mode_map_flat, dtype=np.uint8).reshape(-1)
    if b.shape[0] != mm.shape[0]:
        raise ValueError(f"mode_map length {mm.shape[0]} must match blocks {b.shape[0]}")

    order_dct = validate_scan_order(order_dct)
    order_h = validate_scan_order(order_h)
    order_v = validate_scan_order(order_v)

    flat = b.reshape(b.shape[0], 64)
    out = np.empty((b.shape[0], 64), dtype=flat.dtype)
    idx0 = (mm == 0)
    idx1 = (mm == 1)
    idx2 = (mm == 2)
    if np.any(idx0):
        out[idx0] = flat[idx0][:, order_dct]
    if np.any(idx1):
        out[idx1] = flat[idx1][:, order_h]
    if np.any(idx2):
        out[idx2] = flat[idx2][:, order_v]
    return out


def descan_blocks_per_mode(
    scan_64: np.ndarray,
    mode_map_flat: np.ndarray,
    *,
    order_dct: np.ndarray,
    order_h: np.ndarray,
    order_v: np.ndarray,
) -> np.ndarray:
    """
    Reverse per-mode scan orders to reconstruct (B,8,8) blocks.
    """
    s = np.asarray(scan_64)
    mm = np.asarray(mode_map_flat, dtype=np.uint8).reshape(-1)
    if s.shape[0] != mm.shape[0] or s.shape[1] != 64:
        raise ValueError(f"scan must be (B,64) and match mode_map, got scan={s.shape} mm={mm.shape}")

    order_dct = validate_scan_order(order_dct)
    order_h = validate_scan_order(order_h)
    order_v = validate_scan_order(order_v)

    flat = np.zeros((s.shape[0], 64), dtype=s.dtype)
    idx0 = np.where(mm == 0)[0]
    idx1 = np.where(mm == 1)[0]
    idx2 = np.where(mm == 2)[0]
    if idx0.size:
        flat[np.ix_(idx0, order_dct)] = s[idx0]
    if idx1.size:
        flat[np.ix_(idx1, order_h)] = s[idx1]
    if idx2.size:
        flat[np.ix_(idx2, order_v)] = s[idx2]
    return flat.reshape(s.shape[0], 8, 8)

from __future__ import annotations

import numpy as np


MODE_DCT = np.uint8(0)
MODE_HORIZONTAL = np.uint8(1)  # placeholder: use scc
MODE_VERTICAL = np.uint8(2)    # placeholder: use sccall


def build_mode_map_8x8(
    y_channel: np.ndarray,
    *,
    block_size: int = 8,
    flat_thresh: float = 2.0,
    ratio_thresh: float = 2.0,
    selector: str = "diff",
    lshape_t: int = 3,
) -> np.ndarray:
    """
    Build per-block transform mode map for the Y channel.

    Modes (uint8):
      0 = DCT
      1 = HORIZONTAL (placeholder => use scc)
      2 = VERTICAL   (placeholder => use sccall)

    selector="diff": Decision logic (difference gradients within each block):
      Ex = mean(abs(b[:,1:]-b[:,:-1]))
      Ey = mean(abs(b[1:,:]-b[:-1,:]))

      if Ex+Ey < flat_thresh => DCT
      elif Ey > Ex*ratio_thresh => HORIZONTAL
      elif Ex > Ey*ratio_thresh => VERTICAL
      else => DCT

    selector="lshape": Decision logic using an L-shape template (top+left neighborhood):
      - Compute Sobel-like gradients (Gx, Gy) on the full luma image
      - For each block, sum |Gx| and |Gy| over:
          top region : rows [y0-T, y0), cols [x0-T, x0+W)
          left region: rows [y0, y0+W), cols [x0-T, x0)
        where (y0,x0) is the block origin in pixels, W=8, T=lshape_t.
      - Use MEAN gradient energies (sum/area) for stable scaling:
          gx = total_abs_gx / area
          gy = total_abs_gy / area
      - Then apply the same (flat_thresh, ratio_thresh) rules on (gx,gy).

    Notes:
      - Uses edge padding to align with the encoder's 8x8 partitioning.
      - Returns shape (Hb, Wb) where Hb=ceil(H/8), Wb=ceil(W/8).
    """
    if block_size != 8:
        raise ValueError("Only block_size=8 is supported in this project.")

    y = np.asarray(y_channel, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"y_channel must be 2D, got shape {y.shape}")

    h, w = y.shape
    hb = (h + 7) // 8
    wb = (w + 7) // 8

    padded_h = hb * 8
    padded_w = wb * 8
    padded = np.pad(y, ((0, padded_h - h), (0, padded_w - w)), mode="edge")

    blocks = (
        padded.reshape(hb, 8, wb, 8)
        .swapaxes(1, 2)
    )  # (hb, wb, 8, 8)

    selector = str(selector).lower().strip()
    if selector == "diff":
        dx = np.abs(blocks[..., :, 1:] - blocks[..., :, :-1])  # (hb, wb, 8, 7)
        dy = np.abs(blocks[..., 1:, :] - blocks[..., :-1, :])  # (hb, wb, 7, 8)

        ex = dx.mean(axis=(-1, -2))
        ey = dy.mean(axis=(-1, -2))

        mode_map = np.full((hb, wb), MODE_DCT, dtype=np.uint8)

        flat = (ex + ey) < float(flat_thresh)
        mode_map[flat] = MODE_DCT

        # Only classify non-flat blocks
        nf = ~flat
        horiz = nf & (ey > (ex * float(ratio_thresh)))
        vert = nf & (ex > (ey * float(ratio_thresh)))

        mode_map[horiz] = MODE_HORIZONTAL
        mode_map[vert] = MODE_VERTICAL
        return mode_map

    if selector != "lshape":
        raise ValueError(f"Unknown selector={selector} (expected 'diff' or 'lshape').")

    T = int(lshape_t)
    if T < 1:
        raise ValueError("lshape_t must be >= 1")

    # Sobel-like gradients on the full padded image (same size).
    # Use reflect padding so we can compute gradients at borders without special casing.
    # This is only used for MODE DECISION; decoder uses stored mode_map (no drift risk).
    p = np.pad(padded, ((1, 1), (1, 1)), mode="reflect")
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
    ax = np.abs(gx)
    ay = np.abs(gy)

    # Integral images for fast rectangle sums
    def ii(a: np.ndarray) -> np.ndarray:
        out = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
        out[1:, 1:] = np.cumsum(np.cumsum(a, axis=0), axis=1)
        return out

    iix = ii(ax)
    iiy = ii(ay)

    def rect_sum(ii_: np.ndarray, y1, y2, x1, x2):
        return ii_[y2, x2] - ii_[y1, x2] - ii_[y2, x1] + ii_[y1, x1]

    y0 = (np.arange(hb, dtype=np.int32) * 8)[:, None]  # (hb,1)
    x0 = (np.arange(wb, dtype=np.int32) * 8)[None, :]  # (1,wb)

    # Top rectangle: [y0-T, y0) x [x0-T, x0+8)
    top_y1 = np.clip(y0 - T, 0, padded_h).astype(np.int32)
    top_y2 = np.clip(y0, 0, padded_h).astype(np.int32)
    top_x1 = np.clip(x0 - T, 0, padded_w).astype(np.int32)
    top_x2 = np.clip(x0 + 8, 0, padded_w).astype(np.int32)

    # Left rectangle: [y0, y0+8) x [x0-T, x0)
    left_y1 = np.clip(y0, 0, padded_h).astype(np.int32)
    left_y2 = np.clip(y0 + 8, 0, padded_h).astype(np.int32)
    left_x1 = np.clip(x0 - T, 0, padded_w).astype(np.int32)
    left_x2 = np.clip(x0, 0, padded_w).astype(np.int32)

    # Mimic "need enough neighborhood": if y0 < T, ignore top; if x0 < T, ignore left.
    has_top = (y0 >= T)
    has_left = (x0 >= T)

    area_top = (top_y2 - top_y1) * (top_x2 - top_x1)
    area_left = (left_y2 - left_y1) * (left_x2 - left_x1)
    area = (area_top * has_top) + (area_left * has_left)
    area = area.astype(np.float64)

    sum_gx = (rect_sum(iix, top_y1, top_y2, top_x1, top_x2) * has_top) + (
        rect_sum(iix, left_y1, left_y2, left_x1, left_x2) * has_left
    )
    sum_gy = (rect_sum(iiy, top_y1, top_y2, top_x1, top_x2) * has_top) + (
        rect_sum(iiy, left_y1, left_y2, left_x1, left_x2) * has_left
    )

    denom = np.maximum(area, 1.0)
    mx = sum_gx / denom
    my = sum_gy / denom

    mode_map = np.full((hb, wb), MODE_DCT, dtype=np.uint8)
    flat = (mx + my) < float(flat_thresh)
    nf = ~flat
    horiz = nf & (my > (mx * float(ratio_thresh)))
    vert = nf & (mx > (my * float(ratio_thresh)))
    mode_map[horiz] = MODE_HORIZONTAL
    mode_map[vert] = MODE_VERTICAL
    return mode_map

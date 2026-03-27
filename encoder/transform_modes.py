import os
import numpy as np

# 缓存已加载的 T，避免每个通道/每帧重复 np.load
_T_CACHE: dict[str, np.ndarray] = {}

def hadamard8() -> np.ndarray:
    H = np.array([[1, 1], [1, -1]], dtype=np.float64)
    for _ in range(2):  # 2->4->8
        H = np.block([[H, H],
                      [H, -H]])
    return H / np.sqrt(8.0)

def _ensure_blocks(mcu_list: np.ndarray):
    a = np.asarray(mcu_list)
    if a.ndim == 3 and a.shape[1:] == (8, 8):
        return a.astype(np.float64, copy=False), a.shape
    if a.ndim == 2 and a.shape[1] == 64:
        b = a.reshape(-1, 8, 8).astype(np.float64, copy=False)
        return b, a.shape
    raise ValueError(f"MCU_list shape must be (n,8,8) or (n,64), got {a.shape}")

def _restore_shape(out_blocks: np.ndarray, orig_shape):
    if len(orig_shape) == 3:
        return out_blocks
    return out_blocks.reshape(orig_shape[0], 64)

def _load_T(T_path: str) -> np.ndarray:
    T_path = os.path.normpath(T_path)
    if T_path in _T_CACHE:
        return _T_CACHE[T_path]
    if not os.path.exists(T_path):
        raise FileNotFoundError(f"T_path not found: {T_path}")
    T = np.load(T_path)
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (8, 8):
        raise ValueError(f"T must be shape (8,8), got {T.shape} from {T_path}")
    _T_CACHE[T_path] = T
    return T

def _apply_T(blocks: np.ndarray, T: np.ndarray, center_shift: float = 128.0) -> np.ndarray:
    """
    Forward 2D separable transform:
      C = T @ (X-128) @ T^T
    blocks: (N,8,8)
    """
    shifted = blocks - float(center_shift)
    # tmp[a,i,k] = sum_j T[i,j] * shifted[a,j,k]
    tmp = np.einsum("ij,ajk->aik", T, shifted, optimize=True)
    # out[a,i,l] = sum_k tmp[a,i,k] * T[l,k]   (i.e., tmp @ T^T)
    out = np.einsum("aik,lk->ail", tmp, T, optimize=True)

    alpha = float(os.environ.get("FASTJPEG_T_SCALE", "1.0"))
    return out * alpha

def transform(
    mcu_list: np.ndarray,
    mode: str = "dct",
    T_path: str = "T_scc.npy",
    T_custom=None,
    center_shift: float = 128.0,
) -> np.ndarray:
    blocks, orig_shape = _ensure_blocks(mcu_list)
    mode = (mode or "dct").lower().strip()

    if mode == "dct":
        from scipy.fftpack import dct
        shifted = blocks - float(center_shift)
        out = dct(dct(shifted, axis=2, norm="ortho"), axis=1, norm="ortho")
        return _restore_shape(out, orig_shape)

    if mode == "hadamard":
        T = hadamard8()
        out = _apply_T(blocks, T, center_shift=center_shift)
        return _restore_shape(out, orig_shape)

    # 你的 PCA 核 / SCC 核：本质都是 8x8 的 1D 变换矩阵
    if mode in ("pca", "scc", "sccall"):
        if T_custom is None:
            # 给 scc/sccall 一个更清晰的默认文件名
            if mode == "scc":
                T_path = os.environ.get("FASTJPEG_T_PATH", T_path) or "T_scc.npy"
            elif mode == "sccall":
                T_path = os.environ.get("FASTJPEG_T_PATH", T_path) or "T_sccall.npy"
            T_custom = _load_T(T_path)

        T = np.asarray(T_custom, dtype=np.float64)
        if T.shape != (8, 8):
            raise ValueError(f"T must be (8,8), got {T.shape}")
        out = _apply_T(blocks, T, center_shift=center_shift)
        return _restore_shape(out, orig_shape)

    raise ValueError(f"Unknown mode: {mode}. Choose from dct/hadamard/pca/scc/sccall")


def transform_auto_y(
    mcu_list: np.ndarray,
    mode_map: np.ndarray,
    *,
    T_scc: np.ndarray,
    T_sccall: np.ndarray,
) -> np.ndarray:
    """
    Apply per-block transform to Y blocks according to mode_map.

    mode_map values:
      0 = DCT
      1 = HORIZONTAL (placeholder => scc)
      2 = VERTICAL   (placeholder => sccall)
    """
    blocks, orig_shape = _ensure_blocks(mcu_list)
    mm = np.asarray(mode_map, dtype=np.uint8)
    if mm.ndim != 2:
        raise ValueError(f"mode_map must be 2D, got shape {mm.shape}")
    if mm.size != blocks.shape[0]:
        raise ValueError(f"mode_map size {mm.size} does not match blocks {blocks.shape[0]}")

    flat = mm.reshape(-1)
    out = np.empty_like(blocks, dtype=np.float64)

    idx_dct = np.flatnonzero(flat == 0)
    idx_scc = np.flatnonzero(flat == 1)
    idx_sccall = np.flatnonzero(flat == 2)

    if idx_dct.size:
        from scipy.fftpack import dct
        shifted = blocks[idx_dct] - 128.0
        out[idx_dct] = dct(dct(shifted, axis=2, norm="ortho"), axis=1, norm="ortho")

    if idx_scc.size:
        out[idx_scc] = _apply_T(blocks[idx_scc], np.asarray(T_scc, dtype=np.float64))

    if idx_sccall.size:
        out[idx_sccall] = _apply_T(blocks[idx_sccall], np.asarray(T_sccall, dtype=np.float64))

    return _restore_shape(out, orig_shape)

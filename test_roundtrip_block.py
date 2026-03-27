import os
import numpy as np
from encoder.transform_modes import transform

def apply_Tt_C_T(C: np.ndarray, T: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    tmp = np.einsum("ji,njk->nik", T, C, optimize=True)   # T^T @ C
    out = np.einsum("nik,kj->nij", tmp, T, optimize=True) # (T^T @ C) @ T
    return out

def main():
    mode = os.environ.get("FASTJPEG_TRANSFORM_MODE", "scc").lower().strip()
    t_path = os.environ.get("FASTJPEG_T_PATH", "T_scc.npy")
    alpha = float(os.environ.get("FASTJPEG_T_SCALE", "1.0"))
    if alpha == 0.0:
        alpha = 1.0

    # 真实像素块
    X = (np.random.rand(1, 8, 8) * 255.0).astype(np.float64)

    C = transform(X, mode=mode, T_path=t_path)
    C = np.asarray(C, dtype=np.float64).reshape(1, 8, 8)

    if mode not in ("scc", "sccall", "pca", "hadamard"):
        raise ValueError("This test focuses on custom kernels.")

    T = np.load(t_path).astype(np.float64) if mode != "hadamard" else None
    if mode == "hadamard":
        # 与 encoder 的 hadamard8() 归一化一致
        H = np.array([[1, 1], [1, -1]], dtype=np.float64)
        for _ in range(2):
            H = np.block([[H, H],
                          [H, -H]])
        T = H / np.sqrt(8.0)

    X_shifted = apply_Tt_C_T(C, T) / alpha   # (X-128)
    X2 = X_shifted + 128.0                  # 回到像素域

    err = np.max(np.abs(X2 - X))
    mse = np.mean((X2 - X) ** 2)
    print("mode=", mode, "t_path=", t_path, "alpha=", alpha)
    print("max_abs_err=", err)
    print("mse=", mse)

if __name__ == "__main__":
    main()
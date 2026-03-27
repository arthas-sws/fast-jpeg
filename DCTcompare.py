import numpy as np

def make_dct_matrix(N=8):
    C = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        alpha = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
        for n in range(N):
            C[k, n] = alpha * np.cos(np.pi * (2 * n + 1) * k / (2 * N))
    return C

def print_matrix_rows(name, A, precision=6):
    print(f"\n===== {name} =====")
    print("shape:", A.shape, "dtype:", A.dtype)
    print("min/max:", A.min(), A.max())
    for i in range(A.shape[0]):
        row_str = np.array2string(
            A[i],
            precision=precision,
            suppress_small=False,
            separator=", "
        )
        print(f"row {i}: {row_str}")

def check_orthogonality(name, A, tol=1e-6):
    print(f"\n===== Orthogonality Check: {name} =====")
    
    # 行正交性：A A^T
    G_row = A @ A.T
    # 列正交性：A^T A
    G_col = A.T @ A
    
    I = np.eye(A.shape[0], dtype=np.float64)

    err_row = np.max(np.abs(G_row - I))
    err_col = np.max(np.abs(G_col - I))

    print("max |A A^T - I| =", err_row)
    print("max |A^T A - I| =", err_col)

    # 每行范数
    row_norms = np.linalg.norm(A, axis=1)
    col_norms = np.linalg.norm(A, axis=0)
    print("row norms =", row_norms)
    print("col norms =", col_norms)

    is_orth_row = np.allclose(G_row, I, atol=tol)
    is_orth_col = np.allclose(G_col, I, atol=tol)

    if is_orth_row and is_orth_col:
        print(f"[PASS] {name} 是正交矩阵")
    else:
        print(f"[FAIL] {name} 不是严格正交矩阵")

    print("\nA A^T =")
    print(np.array2string(G_row, precision=6, suppress_small=True))
    print("\nA^T A =")
    print(np.array2string(G_col, precision=6, suppress_small=True))


# 你的两个核
ph = r"D:\jpeg\fast-jpeg\outputs\bench_20260304_215815\kernels_v4_lshape\k_tf4_tr2p6\T_h.npy"
pv = r"D:\jpeg\fast-jpeg\outputs\bench_20260304_215815\kernels_v4_lshape\k_tf4_tr2p6\T_v.npy"

T_h = np.load(ph)
T_v = np.load(pv)

# 标准 DCT 核
T_dct = make_dct_matrix(8)

# 分别打印
print_matrix_rows("T_h", T_h, precision=6)
print_matrix_rows("T_v", T_v, precision=6)
print_matrix_rows("DCT", T_dct, precision=6)

# 正交性验证
check_orthogonality("T_h", T_h, tol=1e-6)
check_orthogonality("T_v", T_v, tol=1e-6)
check_orthogonality("DCT", T_dct, tol=1e-6)
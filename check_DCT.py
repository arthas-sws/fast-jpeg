import numpy as np
import matplotlib.pyplot as plt

def make_dct_matrix(N=8):
    C = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        alpha = np.sqrt(1.0 / N) if k == 0 else np.sqrt(2.0 / N)
        for n in range(N):
            C[k, n] = alpha * np.cos(np.pi * (2 * n + 1) * k / (2 * N))
    return C

# 生成 8x8 DCT 核
T_dct = make_dct_matrix(8)

print("== DCT kernel ==")
print("shape:", T_dct.shape, "dtype:", T_dct.dtype)
print("min/max:", T_dct.min(), T_dct.max())
print(T_dct)

# 画图
plt.figure(figsize=(4, 4))
plt.imshow(T_dct, interpolation="nearest")
plt.colorbar()
plt.title("DCT kernel (8x8)")
plt.tight_layout()
plt.show()
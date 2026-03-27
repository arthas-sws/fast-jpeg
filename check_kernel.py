import numpy as np
import matplotlib.pyplot as plt

p = r"D:\jpeg\fast-jpeg\outputs\bench_20260304_215815\kernels_v4_lshape\k_tf4_tr2p6\T_h.npy"
T = np.load(p)

plt.figure(figsize=(4, 4))
plt.imshow(T, interpolation="nearest")
plt.colorbar()
plt.title("T_h")
plt.tight_layout()
plt.show()

p = r"D:\jpeg\fast-jpeg\outputs\bench_20260304_215815\kernels_v4_lshape\k_tf4_tr2p6\T_v.npy"
T = np.load(p)

plt.figure(figsize=(4, 4))
plt.imshow(T, interpolation="nearest")
plt.colorbar()
plt.title("T_v")
plt.tight_layout()
plt.show()
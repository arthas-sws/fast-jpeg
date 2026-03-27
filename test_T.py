import numpy as np

T = np.load("T_scc.npy").astype(np.float64)
I = np.eye(8)
err = np.linalg.norm(T.T @ T - I)
print("||T^T T - I|| =", err)
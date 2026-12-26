import numpy as np
import math

def woodbury_solve(sigma_diag, X, B):
    inv_sigma = 1.0 / sigma_diag.reshape(-1, 1)
    B_2d = B.reshape(-1, 1) if B.ndim == 1 else B

    inv_sigma_X = inv_sigma * X          
    inv_sigma_B = inv_sigma * B_2d   

    D = X.shape[1]
    M = np.eye(D) + X.T @ inv_sigma_X  
    res = inv_sigma_B - inv_sigma_X @ np.linalg.solve(M, X.T @ inv_sigma_B)

    return res.ravel() if B.ndim == 1 else res

def sherman_morrison(A_inv, u, v):
    mat2 = np.outer((A_inv @ u), (v.T @ A_inv))
    val = 1 + v.T @ A_inv @ u 
    if abs(val) < 1e-12:
        raise ValueError
    return A_inv - (mat2 / val)

def logdet_rank_one_update(logdet_A, A_inv, u, v):
    val2 = 1 + v.T @ A_inv @ u 
    if abs(val2) < 1e-12:
        return ValueError
    return logdet_A + math.log(val2)

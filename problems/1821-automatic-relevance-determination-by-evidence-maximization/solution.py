import numpy as np


def ard_fit(X, y, sigma2, n_iter, alpha_cap=1e8):
    # return (m, alpha, log_ev)
    A = np.eye(X.shape[1])
    m_arr = []
    log_ev_arr = []
    for i in range(n_iter):
        summation = np.linalg.inv(A + X.T @ X / (sigma2))
        N = X.shape[0]
        A_inv = np.diag(1.0 / np.diag(A))
        C = sigma2 * np.eye(N) + X @ A_inv @ X.T
        _, logdet = np.linalg.slogdet(C)
        quad = y @ np.linalg.solve(C, y)
        log_ev = -0.5 * (N * np.log(2 * np.pi) + logdet + quad)
        log_ev_arr.append(log_ev)
        
        m = summation @ X.T @ y / sigma2

        for j in range(len(A)):
            gamma_j = 1 - A[j][j] * summation[j][j]
            A[j][j] = gamma_j / (m[j] **2)
            if A[j][j] > alpha_cap:
                A[j][j] = alpha_cap
        
        m_arr.append(m)
    
    m_final = summation @ X.T @ y / sigma2
    alpha = []
    for i in range(len(A)):
        alpha.append(A[i][i])
    return np.array(m_final, dtype = float), np.array(alpha, dtype = float), log_ev_arr
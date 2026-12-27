import numpy as np

def forward_sub(L, b):
    #  Solution for y => Ly = b
    L = np.asarray(L, dtype = float)
    b = np.asarray(b, dtype = float)
    n = L.shape[0]
    y = np.zeros(n, dtype = float)
    for i in range(n):
        y[i] = (b[i] - np.dot(L[i, :i], y[:i])) / L[i,i]
    return y

def back_sub(U, y):
    # Solution for y => Ux = y
    U = np.asarray(U, dtype = float)
    y = np.asarray(y, dtype = float)
    n = U.shape[0]
    x = np.zeros(n, dtype = float)
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i+1: ], x[i+1:])) / U[i,i]
    return x

def chol_solve(A, b):
    L = np.linalg.cholesky(A)
    y = forward_sub(L, b)
    return back_sub(L.T, y)

def logdet_chol(A):
    L = np.linalg.cholesky(A)
    return float(2.0 * np.sum(np.log(np.diag(L))))

def mvn_sample(mu, Sigma, eps):
    L = np.linalg.cholesky(Sigma)
    return np.asarray(eps, dtype=float) @ L.T + np.asarray(mu, dtype=float)

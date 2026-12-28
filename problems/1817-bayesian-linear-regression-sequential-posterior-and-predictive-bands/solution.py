import numpy as np

def posterior(X, y, m0, S0, sigma2):
    SN = np.linalg.inv(np.linalg.inv(S0) + 1/sigma2 * X.T @ X)
    mN = SN @ (np.linalg.inv(S0) @ m0 + 1/sigma2 * X.T @ y)

    return (mN, SN)

def sequential_posterior(X, y, m0, S0, sigma2):
    # return (mN, SN, means)
    N, D = X.shape
    means = np.zeros((N, D))
    m, S = m0, S0

    for n in range(N):
        m, S = posterior(X[n:n+1], y[n:n+1], m, S, sigma2)
        means[n] = m

    return (m, S, means)

def predictive(X_test, mN, SN, sigma2):
    # return (mean, var)
    mean =  X_test @ mN 
    var = sigma2 + np.sum((X_test @ SN) * X_test, axis=1)    
    return (mean, var)

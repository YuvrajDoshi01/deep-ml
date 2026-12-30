import numpy as np

def lr_range_finder(X, y, w0, a, b, n_steps):
    """
    Sweep learning rate from 10**a to 10**b over n_steps full-batch GD updates
    on a linear regression model (no bias). Return the list of MSE losses after
    each update.
    """
    results = []
    w0 = w0.reshape((-1,1))
    y = y.reshape((-1,1))
    w = w0
    for k in range(n_steps):
        if n_steps == 1:
            lr_k = 10 ** a
        else :
            lr_k = 10 ** (a +(b-a) * k / (n_steps-1))
        
        grad = (2/X.shape[0]) * (X.T @ (X @ w - y))
        w = w - lr_k * grad
        mse = np.mean((X @ w - y) ** 2)
        results.append(mse)

    return results


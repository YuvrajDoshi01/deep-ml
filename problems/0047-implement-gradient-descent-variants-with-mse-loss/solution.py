import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    m = len(X)
    w = weights.astype(float).copy()

    for _ in range(n_epochs):
        if method == 'batch':
            error = X @ w - y
            grad = (2 / m) * (X.T @ error)
            w -= learning_rate * grad

        elif method == 'stochastic':
            for i in range(m):
                X_i = X[i:i+1]       # shape (1, n)
                y_i = y[i:i+1]       # shape (1,)
                error = X_i @ w - y_i
                grad = 2 * (X_i.T @ error)
                w -= learning_rate * grad

        elif method == 'mini_batch':
            for start in range(0, m, batch_size):
                X_b = X[start:start+batch_size]
                y_b = y[start:start+batch_size]
                k = len(X_b)         # handles a smaller last batch automatically
                error = X_b @ w - y_b
                grad = (2 / k) * (X_b.T @ error)
                w -= learning_rate * grad

    return w

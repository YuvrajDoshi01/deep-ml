import numpy as np

def numerical_gradient_check(f, x, analytical_grad, epsilon=1e-7):
    """
    Perform numerical gradient checking using centered finite differences.
    
    Args:
        f: A function that takes a numpy array and returns a scalar
        x: numpy array, the point at which to check gradient
        analytical_grad: numpy array, the analytically computed gradient
        epsilon: float, small value for finite difference approximation
    
    Returns:
        tuple: (numerical_grad, relative_error)
    """
    # Your code here
    diff = []
    x = np.asarray(x, dtype = float)

    for i in range(len(x)):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += epsilon
        x_minus[i] -= epsilon
        val1= f(x_plus)
        val2= f(x_minus)
        grad = (val1 - val2) / (2* epsilon)
        diff.append(grad)
    
    norm_diff = np.linalg.norm(diff - analytical_grad)
    norm_sum = np.linalg.norm(analytical_grad) + np.linalg.norm(diff)

    if norm_sum == 0:
        rel_error = 0.0
    else:
        rel_error = float(norm_diff / norm_sum)
    return diff, rel_error 
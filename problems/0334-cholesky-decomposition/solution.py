import numpy as np

def cholesky_decomposition(A):
    """
    Perform Cholesky decomposition on a symmetric positive-definite matrix.
    
    Args:
        A: A symmetric positive-definite matrix (2D list or numpy array)
    
    Returns:
        L: Lower triangular matrix such that A = L @ L.T as a 2D list,
           or -1 if decomposition is not possible
    """
    # Your code here
    if len(A) == 0 or len(A) != len(A[0]):
        return -1
    A = np.array(A)
    if not np.allclose(A, A.T):
        return -1

    try:
        L = np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        return -1

    return L
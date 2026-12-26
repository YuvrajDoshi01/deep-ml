import numpy as np
import math

def schur_component(M, k):
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]

    S = np.add(E, -1*np.dot(F, np.dot(np.linalg.inv(H), G)))

    return S

def partitioned_inverse(M, k):
    S = schur_component(M, k)
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]

    mat1 = np.linalg.inv(S)
    mat2 = -1*np.dot(np.linalg.inv(S), np.dot(F, np.linalg.inv(H)))
    mat3 = -1*np.dot(np.linalg.inv(H), np.dot(G, np.linalg.inv(S)))
    mat4 = np.add(np.linalg.inv(H), np.dot(np.linalg.inv(H), np.dot(G, np.dot(np.linalg.inv(S), np.dot(F, np.linalg.inv(H))))))

    M_inv = np.block([
        [mat1, mat2],
        [mat3, mat4]
    ])

    return M_inv

def block_slogdet(M, k):
    E = M[:k, :k]
    F = M[:k, k:]
    G = M[k:, :k]
    H = M[k:, k:]

    S = np.add(E, -1*np.dot(F, np.dot(np.linalg.inv(H), G)))

    return np.block([
        np.sign(np.linalg.det(S)) * np.sign(np.linalg.det(H)),
        math.log(abs(np.linalg.det(S)) * abs(np.linalg.det(H)))
    ])

def bordered_inverse(A_inv, b, c):
    b = np.asarray(b, dtype=float).reshape(-1, 1)  # force (n, 1) column vector
    s = float((c - b.T @ A_inv @ b).item())
    if abs(s) < 1e-12:
        raise ValueError("Singular matrix")
    u = A_inv @ b 

    mat1 = A_inv + (1/s) *  (u @ u.T)
    mat2 = (-1/s) * u
    mat3 = (-1/s) * u.T
    mat4 = np.array(1/s)

    return np.block([
        [mat1, mat2], 
        [mat3, mat4]
    ])

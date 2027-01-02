"""Cholesky in the lower half, in blocks (upper half untouched), and solves."""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
NB = 1500
def factor(K):
    n = len(K)
    for p in range(0, n, NB):
        q = min(n, p + NB)
        if p:
            for r in range(p, n, 4 * NB): t = min(n, r + 4 * NB); K[r:t, p:q] -= K[r:t, :p] @ K[p:q, :p].T if r > p else 0
        if p:                                                # first strip holds the diagonal block: keep its upper half
            t = min(n, p + 4 * NB); up = np.triu(K[p:q, p:q], 1).copy(); X = K[p:t, :p] @ K[p:q, :p].T; K[p:t, p:q] -= X; il = np.triu_indices(q - p, 1); D = K[p:q, p:q]; D[il] = up[il]
        else: up = np.triu(K[p:q, p:q], 1).copy()
        A = np.tril(K[p:q, p:q]); L = cholesky(A, lower=True, check_finite=False); K[p:q, p:q] = np.tril(L) + up
        for r in range(q, n, 4 * NB): t = min(n, r + 4 * NB); K[r:t, p:q] = solve_triangular(L, K[r:t, p:q].T, lower=True, check_finite=False).T
def solve(K, b):
    n = len(K); y = np.array(b, float); 
    for p in range(0, n, NB):
        q = min(n, p + NB); y[p:q] = solve_triangular(K[p:q, p:q], y[p:q] - (K[p:q, :p] @ y[:p] if p else 0), lower=True, check_finite=False)
    for p in range(((n - 1) // NB) * NB, -1, -NB):
        q = min(n, p + NB); y[p:q] = solve_triangular(K[p:q, p:q], y[p:q] - (K[q:, p:q].T @ y[q:] if q < n else 0), lower=True, trans='T', check_finite=False)
    return y
def upmul(K, d, v):
    """symmetric product with the upper half of K, diagonal d"""
    n = len(K); y = d * v
    for p in range(0, n, NB):
        q = min(n, p + NB); U = np.triu(K[p:q, p:q], 1); y[p:q] += U @ v[p:q] + U.T @ v[p:q]
        if q < n: y[p:q] += K[p:q, q:] @ v[q:]; y[q:] += K[p:q, q:].T @ v[p:q]
    return y
if __name__ == '__main__':
    NB = 70; r = np.random.default_rng(0); A = r.normal(size=(500, 700)); A = np.asfortranarray(A @ A.T); K = A.copy(order='F'); factor(K); b = r.normal(size=(500, 3)); x = solve(K, b); print(abs(A @ x - b).max(), abs(upmul(K, np.diag(A), b[:, 0]) - A @ b[:, 0]).max())

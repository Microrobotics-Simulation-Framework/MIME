"""Periodic square, no walls: plane potential in tensor splines, flow = rot A.
Smallest non-zero value of (additive helper x matrix) for several helpers."""
import sys, json, numpy as np
from numpy.polynomial.legendre import leggauss

def card(p, t, d=0):
    if d > 0:
        return card(p - 1, t, d - 1) - card(p - 1, t - 1, d - 1)
    if p == 0:
        return ((t >= 0) & (t < 1)).astype(float)
    return (t * card(p - 1, t) + (p + 1 - t) * card(p - 1, t - 1)) / p

def basis(p, N, r, x, d):
    """values at points x (in cells of size 1) of the d-th derivative of the N/r periodic splines of mesh r"""
    n = N // r
    out = np.zeros((len(x), n))
    for j in range(n):
        t = x / r - j
        for w in range(-(p + 2) // n - 2, (p + 2) // n + 3):
            out[:, j] += card(p, t + w * n, d) / r ** d
    return out

def build(p, N, m=1.0):
    g, wg = leggauss(8)
    x = (np.arange(N)[:, None] + (g + 1) / 2).ravel(); w = np.tile(wg / 2, N)
    B = [basis(p, N, 1, x, d) for d in range(3)]
    P = lambda a, b: (B[a] * w[:, None]).T @ B[b]
    h = 1.0 / N   # physical scaling: derivative d costs h^-d, measure h each direction
    def K(a, b, c, e):  # x: orders a,b ; y: orders c,e
        return np.kron(P(a, b), P(c, e)) * h ** (2 - a - b - c - e)
    Aaa = K(1, 1, 1, 1) + K(0, 0, 2, 2) + m * K(0, 0, 1, 1)
    Abb = K(2, 2, 0, 0) + K(1, 1, 1, 1) + m * K(1, 1, 0, 0)
    Aab = -K(1, 2, 1, 0) - K(0, 1, 2, 1) - m * K(0, 1, 1, 0)
    A = np.block([[Aaa, Aab], [Aab.T, Abb]])
    return A, x, w, B

def copies(p, N, k, rx, ry, x, w, B):
    """best L2 fit of grad s into the vector set, s = splines of degree k, mesh rx along x and ry along y"""
    M0 = (B[0] * w[:, None]).T @ B[0]
    def fit(r, d):
        S = basis(k, N, r, x, d)
        return np.linalg.solve(M0, (B[0] * w[:, None]).T @ S)
    return np.vstack([np.kron(fit(rx, 1), fit(ry, 0)), np.kron(fit(rx, 0), fit(ry, 1))])

def prolong(p, N):
    c = np.array([np.math.comb(p + 1, i) for i in range(p + 2)]) / 2.0 ** p if hasattr(np, "math") else None
    from math import comb
    c = np.array([comb(p + 1, i) for i in range(p + 2)]) / 2.0 ** p
    P1 = np.zeros((N, N // 2))
    for J in range(N // 2):
        for i in range(p + 2):
            P1[(2 * J + i) % N, J] += c[i]
    P2 = np.kron(P1, P1)
    Z = np.zeros_like(P2)
    return np.block([[P2, Z], [Z, P2]])

def sub(A, P, rc=1e-11):
    return P @ np.linalg.pinv(P.T @ A @ P, rcond=rc, hermitian=True) @ P.T

def patches(A, N, groups):
    Bm = np.zeros_like(A)
    for idx in groups:
        Bm[np.ix_(idx, idx)] += np.linalg.pinv(A[np.ix_(idx, idx)], rcond=1e-11, hermitian=True)
    return Bm

def run(p, N, arm):
    A, x, w, B = build(p, N)
    n2 = N * N
    ij = lambda i, j: (i % N) * N + (j % N)
    box = [[c * n2 + ij(i + a, j + b) for c in (0, 1) for a in range(3) for b in range(3)] for i in range(N) for j in range(N)]
    Bm = patches(A, N, box) + sub(A, prolong(p, N))
    k = p + 2
    if arm in ("H1", "H2", "H3", "H4"):
        Bm += sub(A, copies(p, N, k, 2, 2, x, w, B))
    if arm == "H1c":
        Bm += sub(A, copies(p, N, 2, 2, 2, x, w, B))
    if arm == "H2":
        Bm += sub(A, copies(p, N, k, 1, 1, x, w, B))
    if arm == "H3":
        rows = [[c * n2 + ij(i, j) for c in (0, 1) for i in range(N)] for j in range(N)]
        cols = [[c * n2 + ij(i, j) for c in (0, 1) for j in range(N)] for i in range(N)]
        Bm += patches(A, N, rows + cols)
    if arm == "H5":
        Bm += sub(A, copies(p, N, k, 2, 2, x, w, B))
        T = copies(p, N, k, 1, 1, x, w, B); S = T.T @ A @ T
        for i in range(N):
            for j in range(N):
                idx = [ij(i + a, j + b) for a in range(3) for b in range(3)]
                Bm += T[:, idx] @ np.linalg.pinv(S[np.ix_(idx, idx)], rcond=1e-11, hermitian=True) @ T[:, idx].T
    if arm == "H4":
        Bm += sub(A, copies(p, N, k, 1, 2, x, w, B)) + sub(A, copies(p, N, k, 2, 1, x, w, B))
    lam, V = np.linalg.eigh(A)
    keep = lam > 1e-10 * lam[-1]
    R = V[:, keep] * np.sqrt(lam[keep])
    mu, U = np.linalg.eigh(R.T @ Bm @ R)
    v = (V[:, keep] / np.sqrt(lam[keep])) @ U[:, 0]   # slowest vector, coefficients
    F = np.abs(np.fft.fft2(v[:n2].reshape(N, N))) ** 2 + np.abs(np.fft.fft2(v[n2:].reshape(N, N))) ** 2
    fr = np.minimum(np.arange(N), N - np.arange(N)) * 2 * np.pi / N
    hi = (fr[:, None] > np.pi / 2) | (fr[None, :] > np.pi / 2)
    pk = np.unravel_index(np.argmax(F), F.shape)
    # share of the slowest vector's coefficients inside the span of univariate-times-anything? report peak only
    return dict(p=p, N=N, arm=arm, null=int((~keep).sum()), mu0=float(mu[0]), mu1=float(mu[1]), mu4=float(mu[4]),
                n01=int((mu < 0.1).sum()), mumax=float(mu[-1]), hi=float(F[hi].sum() / F.sum()),
                peak=[int(min(pk[0], N - pk[0])), int(min(pk[1], N - pk[1]))])

if __name__ == "__main__":
    p, N = int(sys.argv[1]), int(sys.argv[2])
    for arm in sys.argv[3:]:
        print(json.dumps(run(p, N, arm)), flush=True)

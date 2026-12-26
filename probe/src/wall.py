"""Torus, flat walls at the zeros of W = sin(2 pi (s.x + off)/N); potential = W^2 x lattice splines; flow = rot.
Smallest non-zero value of (additive helper x matrix)."""
import sys, json, numpy as np, scipy.sparse as sp
from numpy.polynomial.legendre import leggauss
from lfa import basis, prolong, sub, patches

def run(p, N, s1, s2, off, arms, m=1.0, q=6):
    g, wg = leggauss(q)
    x = (np.arange(N)[:, None] + (g + 1) / 2).ravel(); w1 = np.tile(wg / 2, N)
    Bd = [sp.csr_matrix(basis(p, N, 1, x, d)) for d in range(3)]
    K = lambda d, e: sp.kron(Bd[d], Bd[e], format="csr")
    X, Y = np.meshgrid(x, x, indexing="ij"); X = X.ravel(); Y = Y.ravel()
    wq = np.kron(w1, w1)
    gg = 2 * np.pi / N; ps = gg * (s1 * X + s2 * Y + off)
    W = np.sin(ps); Wx = gg * s1 * np.cos(ps); Wy = gg * s2 * np.cos(ps)
    V = W * W; Vx = 2 * W * Wx; Vy = 2 * W * Wy
    c2 = 2 * gg * gg * np.cos(2 * ps)          # second derivatives of sin^2 = (1 - cos 2ps)/2
    Vxx = c2 * s1 * s1; Vxy = c2 * s1 * s2; Vyy = c2 * s2 * s2
    D = sp.diags
    Fx = D(Vx) @ K(0, 0) + D(V) @ K(1, 0); Fy = D(Vy) @ K(0, 0) + D(V) @ K(0, 1)
    Fxx = D(Vxx) @ K(0, 0) + 2 * D(Vx) @ K(1, 0) + D(V) @ K(2, 0)
    Fyy = D(Vyy) @ K(0, 0) + 2 * D(Vy) @ K(0, 1) + D(V) @ K(0, 2)
    Fxy = D(Vxy) @ K(0, 0) + D(Vx) @ K(0, 1) + D(Vy) @ K(1, 0) + D(V) @ K(1, 1)
    U = sp.hstack([-Fy, Fx]).tocsr(); Ux = sp.hstack([-Fxy, Fxx]).tocsr(); Uy = sp.hstack([-Fyy, Fxy]).tocsr()
    Wq = D(wq)
    A = (Ux.T @ Wq @ Ux + Uy.T @ Wq @ Uy + (m / N ** 2) * (U.T @ Wq @ U)).toarray()
    A = (A + A.T) / 2
    n2 = N * N
    ij = lambda i, j: (i % N) * N + (j % N)
    M1 = (Bd[0].T @ sp.diags(w1) @ Bd[0]).toarray(); Mi = np.linalg.inv(M1)
    K00 = K(0, 0)
    def copies(k, r):
        S = [sp.csr_matrix(basis(k, N, r, x, d)) for d in range(2)]
        S00 = sp.kron(S[0], S[0]); S10 = sp.kron(S[1], S[0]); S01 = sp.kron(S[0], S[1])
        tx = 3 * D(Wx) @ S00 + D(W) @ S10; ty = 3 * D(Wy) @ S00 + D(W) @ S01
        fit = lambda t: np.kron(Mi, Mi) @ (K00.T @ Wq @ t).toarray()
        return np.vstack([fit(tx), fit(ty)])
    box = [[c * n2 + ij(i + a, j + b) for c in (0, 1) for a in range(3) for b in range(3)] for i in range(N) for j in range(N)]
    B0 = patches(A, N, box) + sub(A, prolong(p, N))
    lam, Vv = np.linalg.eigh(A)
    keep = lam > 1e-11 * lam[-1]
    R = Vv[:, keep] * np.sqrt(lam[keep])
    # distance (cells) of each spline's centre to the nearest wall
    ci = (np.arange(N) + (p + 1) / 2)
    CX, CY = np.meshgrid(ci, ci, indexing="ij")
    dist = np.abs(np.arcsin(np.sin(gg * (s1 * CX + s2 * CY + off)))) / (gg * np.hypot(s1, s2))
    near = np.tile((dist < 1.5).ravel(), 2)
    k = p + 2
    for arm in arms:
        Bm = B0.copy()
        if arm == "W2":
            Bm += sub(A, copies(k, 1))
        if arm == "W5":
            Bm += sub(A, copies(k, 2))
            T = copies(k, 1); S = T.T @ A @ T
            for i in range(N):
                for j in range(N):
                    idx = [ij(i + a, j + b) for a in range(3) for b in range(3)]
                    Bm += T[:, idx] @ np.linalg.pinv(S[np.ix_(idx, idx)], rcond=1e-11, hermitian=True) @ T[:, idx].T
        if arm in ("W6", "W7"):
            Bm += sub(A, copies(k, 1))
            ng = max(4, int(round(N / np.hypot(s1, s2))))
            F4 = sp.csr_matrix(basis(p, N, 4, x, 0)); F4 = sp.kron(F4, F4, format="csr")
            tt = (ps / (2 * np.pi)) * ng
            cols = []
            for kk in range(ng):
                gk = basis(p, ng, 1, np.mod(tt, ng), 0)[:, kk]
                cols.append(sp.diags(gk) @ F4)
            Phi = sp.hstack(cols).tocsr()
            f = np.kron(Mi, Mi) @ (K00.T @ Wq @ Phi).toarray()
            nx, ny = s1 / np.hypot(s1, s2), s2 / np.hypot(s1, s2)
            if arm == "W7":
                nx, ny = -ny, nx
            Bm += sub(A, np.vstack([nx * f, ny * f]))
        mu, Uu = np.linalg.eigh(R.T @ Bm @ R)
        v = (Vv[:, keep] / np.sqrt(lam[keep])) @ Uu[:, 0]
        print(json.dumps(dict(p=p, N=N, s=[s1, s2], off=off, arm=arm, null=int((~keep).sum()),
              lam_gap=[float(lam[keep][0] / lam[-1]), float(abs(lam[~keep]).max() / lam[-1]) if (~keep).any() else 0.0],
              mu0=float(mu[0]), mu2=float(mu[2]), mu8=float(mu[8]), n01=int((mu < 0.1).sum()), mumax=float(mu[-1]),
              near=float((v[near] ** 2).sum() / (v ** 2).sum()), nearfrac=float(near.mean()))), flush=True)

if __name__ == "__main__":
    a = sys.argv
    run(int(a[1]), int(a[2]), int(a[3]), int(a[4]), float(a[5]), a[6:])

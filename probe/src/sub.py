"""The part of the local line-contact answer that the bodies' meshes cannot carry, put in series with the layer: gap += C f, f = forces at the points,
C = sum over the bodies of (1 - P) K (1 - P)', K = half-plane kernel, P = projection on the mesh's own face functions. Symmetric, positive, no number; falls to nothing as the mesh is refined."""
import numpy as np, scipy.sparse as sp
import lawg, two
def compliance(p):
    x, w = p.x, p.w; r = abs(x[:, None] - x[None]); np.fill_diagonal(r, 1.); K = -np.log(r); np.fill_diagonal(K, 1 - np.log(w / 2)); C = 0.
    for N, b in ((p.Nu, p.up), (p.Nl, p.lo)):
        k = np.flatnonzero(np.asarray(abs(N).sum(0)).ravel()); A = N[:, k].toarray(); Q = np.eye(len(x)) - A @ np.linalg.solve(A.T @ (w[:, None] * A) + 1e-14 * w.mean() * np.eye(len(k)), A.T * w); C = C + 2 * (1 - b.nu ** 2) / np.pi * p.eps * (Q @ K @ Q.T)
    return .5 * (C + C.T)
def rest(p, f, C, g0, steps=3, tol=1e-9, nmax=150):
    """same implicit steps as two.Pair.step, with the extra compliance"""
    y = np.zeros(p.nz + 6); F = np.zeros(p.nq); v = 0 * y; its = []; k = np.flatnonzero(np.asarray(abs(p.A).sum(0)).ravel()); A = p.A[:, k].toarray(); I, J = np.repeat(k, len(k)), np.tile(k, len(k)); n = p.nz + 6; e = np.eye(p.nq)
    for j in range(steps):
        d = 0 * y; my = p.M_ @ v; e0 = p.Ks_ @ y; base = p.h + g0 + p.A @ y
        for it in range(nmax):
            g = base + p.A @ d + C @ F; P = lawg.pressure(g / p.s); q = p.w * p.p0 * P; kk = q * (1 + P) / p.s; r1 = q - F; M = np.linalg.solve(e + kk[:, None] * C, np.c_[r1, np.diag(kk)]); D = M[:, 1:]; D = .5 * (D + D.T); m1 = M[:, 0]
            r = f + my - p.H0 @ d - e0 + p.A.T @ F; B = A.T @ D @ A; H = p.H0 + sp.csr_matrix((B.ravel(), (I, J)), (n, n)); z = p.linsolve(H.tocsr(), r + p.A.T @ m1); dF = m1 - D @ (p.A @ z); dg = p.A @ z + C @ dF; al = 1.; neg = dg < 0
            if neg.any(): al = min(1., .9 * float((-g[neg] / dg[neg]).min()))
            d = d + al * z; F = F + al * dF
            if al > .99 and np.abs(dg / g).max() < tol: break
        y = y + d; v = d; its.append(it + 1)
    g = p.h + g0 + p.A @ y + C @ F; P = p.p0 * lawg.pressure(g / p.s); Fs = p.w @ P; return dict(load=Fs, approach=-(y[p.nz + 4] + g0), width=2 * np.sqrt(p.w @ (P * p.x ** 2) / Fs), peak=P.max(), gmin=g.min() / p.s, its=its)

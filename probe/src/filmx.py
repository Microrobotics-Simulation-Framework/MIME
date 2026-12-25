"""row functions from a piece's own film equation, and a volume term in the energy (no ring, no pairs).

xt, yt on a piece: int G^2 grad(xt).grad(v) = K int grad(x).grad(v) with natural sides, K the mean of G^2, linear pieces on the piece's own
integration points.  Volume term: int mu kap (div u)^2 over the whole velocity, kap = 1 / ((G / h)^2 + |grad G|^2)^2."""
import numpy as np, scipy.sparse as sp
import scipy.sparse.linalg as spl, scipy.sparse.csgraph as csg
from scipy.spatial import Delaunay


def gap_and_slope(F):
    """G and its gradient from the potential, the shares and their gradients"""
    P, dP, s, ds = F; P = np.where(np.isinf(P), 0., P); q = (s * (1 - s)).sum(1); i = .5 * P * q
    di = .5 * dP * q[:, None] + .5 * P[:, None] * ((1 - 2 * s)[:, :, None] * ds).sum(1); return 1 / i, -di / (i * i)[:, None]


def kappa(F, h): G, dG = gap_and_slope(F); return ((G / h) ** 2 + (dG ** 2).sum(1)) ** -2.


def local_xy(o, pb, g, G):
    r = o.r[1]; nr = pb.nr; srt = np.argsort(r, kind='stable'); ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=nr))]; H = pb.H; T = []; Q = np.zeros((len(r), 2))
    for i in range(nr):
        k = srt[ptr[i]:ptr[i + 1]]
        if len(k) < 4: continue
        try: T.append(k[Delaunay((o.X[k] - o.X[k].mean(0)) / H[i]).simplices])
        except Exception: pass
    T = np.concatenate(T); ok = np.ones(len(T), bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):                                # triangles that reach through a wall are left out
        for t in (.25, .5, .75): ok[ok] &= g.mat(t * o.X[T[ok][:, a]] + (1 - t) * o.X[T[ok][:, b]]) == -1
    T = T[ok]; p = r[T[:, 0]]; T = T[np.argsort(p, kind='stable')]; tp = np.r_[0, np.cumsum(np.bincount(p, minlength=nr))]; bits = 0
    for i in range(nr):
        k = srt[ptr[i]:ptr[i + 1]]; n = len(k); w = o.W[k]; x = (o.X[k] - pb.a[i]) / H[i]; x = x - (w @ x) / w.sum(); t = T[tp[i]:tp[i + 1]]
        if n < 4 or not len(t): Q[k] = x; continue
        back = np.argsort(k); t = back[np.searchsorted(k[back], t)]; q = x[t]; e = np.stack([q[:, 2] - q[:, 1], q[:, 0] - q[:, 2], q[:, 1] - q[:, 0]], 1); ar = .5 * (e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]); z = abs(ar) > 1e-26; t, e, ar = t[z], e[z], ar[z]
        gr = np.stack([-e[:, :, 1], e[:, :, 0]], -1) / (2 * ar)[:, None, None]; ar = abs(ar); g2 = (G[k] / H[i]) ** 2; kb = w @ g2 / w.sum()
        Ke = (ar * g2[t].mean(1))[:, None, None] * np.einsum('tia,tja->tij', gr, gr); K = sp.csr_matrix((Ke.ravel(), (np.repeat(t, 3, 1).ravel(), np.tile(t, (1, 3)).ravel())), (n, n)); f = np.zeros((n, 2)); np.add.at(f, t.ravel(), (kb * ar[:, None, None] * gr).reshape(-1, 2))
        nc, lab = csg.connected_components(K, directed=False); free = np.ones(n, bool); free[np.unique(lab, return_index=True)[1]] = False; j = np.flatnonzero(free); u = np.zeros((n, 2))
        if len(j):
            Kf = K[j][:, j]; d = 1 / np.sqrt(Kf.diagonal()); S = sp.diags(d); Ks = (S @ Kf @ S + 1e-13 * sp.eye(len(j))).tocsc(); lu = spl.splu(Ks); b = d[:, None] * f[j]; z = lu.solve(b); z += lu.solve(b - Ks @ z); u[j] = d[:, None] * z
        cn = np.bincount(lab); bits += int((cn > .02 * n).sum() > 1)
        for c in range(nc): m = lab == c; u[m] -= w[m] @ u[m] / max(w[m].sum(), 1e-300)
        Q[k] = u
    return Q, bits


def film_rows(o, pb, Q):
    """rows xt, yt over the volume (the mean row is not made here) -> B, lift part, basis"""
    import space as SP
    r, n, nr = o.r[1], o.n, pb.nr; b = np.stack([np.ones(len(r)), Q[:, 0], Q[:, 1]]); srt = np.argsort(r, kind='stable'); gb = np.repeat(np.arange(len(o.gl)), np.diff(o.gp)); ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=nr))]
    I, J, Z = SP._rows2(o.gp, o.dp, o.bp, o.D, o.Gx, o.Gy, ptr, srt, gb[srt], np.ascontiguousarray((b * o.W)[:, srt]), n); dv = o.dT[:, 0, 0] + o.dT[:, 1, 1]; BU = np.zeros((nr, 3, dv.shape[1]))
    for k in range(3): np.add.at(BU[:, k], r, (o.W * b[k])[:, None] * dv)
    B = sp.csr_matrix((Z, (I, J)), (3 * nr, 2 * n)); B.eliminate_zeros(); return B, BU.reshape(3 * nr, -1), b

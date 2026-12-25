"""Control: weighted Q2 velocity, lift by shares, volume rows 1, x, y on each connected piece of each lattice box."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from numba import njit
from geom import Quad
from jets import potentials, rec, mul


@njit(cache=True)
def comps(E, own, n, tol):
    """connected polygons: edges E (x0 y0 x1 y1) with owner; joined where edges overlap on a positive length."""
    p = np.arange(n)
    def f(a):
        while p[a] != a: p[a] = p[p[a]]; a = p[a]
        return a
    m = len(E); o = np.argsort(np.minimum(E[:, 0], E[:, 2]))
    for a_ in range(m):
        a = o[a_]; ax1 = max(E[a, 0], E[a, 2]); dx = E[a, 2] - E[a, 0]; dy = E[a, 3] - E[a, 1]; L = np.hypot(dx, dy)
        if L < tol: continue
        for b_ in range(a_ + 1, m):
            b = o[b_]
            if min(E[b, 0], E[b, 2]) > ax1 + tol: break
            if own[a] == own[b] or f(own[a]) == f(own[b]): continue
            t0 = ((E[b, 0] - E[a, 0]) * dx + (E[b, 1] - E[a, 1]) * dy) / L; t1 = ((E[b, 2] - E[a, 0]) * dx + (E[b, 3] - E[a, 1]) * dy) / L
            if min(max(t0, t1), L) - max(min(t0, t1), 0.) < 1e-6 * L: continue
            if min(max(t0, t1), L) - max(min(t0, t1), 0.) < 10 * tol: continue
            if abs((E[b, 0] - E[a, 0]) * dy - (E[b, 1] - E[a, 1]) * dx) / L < tol and abs((E[b, 2] - E[a, 0]) * dy - (E[b, 3] - E[a, 1]) * dx) / L < tol: p[f(own[a])] = f(own[b])
    return np.array([f(i) for i in range(n)])


def q2(P, h, i, j):
    o = []
    for a, k in ((0, i), (1, j)):
        t = P[:, a] / h - k; o.append((np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / h))
    (a0, a1), (b0, b1) = o; f = lambda a, b: (a[:, None] * b[None]).reshape(9, -1); return np.stack([f(a0, b0), f(a1, b0), f(a0, b1)])


class Present:
    def __init__(s, sc, h): s.sc, s.h = sc, h; s.nb = max(q.body for q in sc.solids) + 1; s.nl = 3 * s.nb

    def columns(s, P, i, j):
        """velocity columns (comp, [value, dx, dy], column, n)"""
        ph = potentials(s.sc, P); tot = sum(ph); w = rec(tot, 6); n = len(P); C = np.zeros((2, 3, s.nl + 18, n))
        for q, f in zip(s.sc.solids, ph):
            if q.body < 0: continue
            a = mul(f, w, 3); c = s.sc.centres[q.body]; x = P[:, 0] - c[0]; y = P[:, 1] - c[1]; b = 3 * q.body
            C[0, :, b] += a; C[1, :, b + 1] += a
            C[0, :, b + 2] += -y * a; C[0, 2, b + 2] -= a[0]; C[1, :, b + 2] += x * a; C[1, 1, b + 2] += a[0]
        u = 1 + s.h * tot[:6]; u = tot[:6] * s.h; u[0] += 1; W = rec(u, 6)[:3]; N = mul(q2(P, s.h, i, j), W[:, None], 3)
        C[0, :, s.nl:s.nl + 9] = N; C[1, :, s.nl + 9:] = N
        return C

    def build(s, n=8, mass=False, load=None, **kw):
        q = Quad(s.sc, s.h, n, **kw); s.lo, s.hi = q.lo, q.hi; ny = 2 * (s.hi[1] - s.lo[1]) + 1; nn = (2 * (s.hi[0] - s.lo[0]) + 1) * ny
        I, J, V, Bi, Bj, Bv = [], [], [], [], [], []; W = []; s.N = s.nl + 2 * nn; nr = 0; s.npc = 0; s.b = np.zeros((s.nl + 2 * nn, 1)); s.e0 = 0.; s.ny = ny; s.nn = nn
        for (i, j) in q.cells():
            B, T = q.cell(i, j, raw=True); nB, nT = len(B), len(T)
            if nB + nT == 0: continue
            P, w = q.cell(i, j); nq = len(q.qa)
            if nT == 0: lab = np.zeros(nB, int)
            else:
                x, y, h = B.T; E = [np.c_[x, y, x + h, y], np.c_[x + h, y, x + h, y + h], np.c_[x, y + h, x + h, y + h], np.c_[x, y, x, y + h], T[:, [0, 1, 2, 3]], T[:, [2, 3, 4, 5]], T[:, [4, 5, 0, 1]]]
                own = np.concatenate([np.arange(nB)] * 4 + [nB + np.arange(nT)] * 3); lab = comps(np.vstack(E), own, nB + nT, 1e-9 * s.h); lab = np.unique(lab, return_inverse=True)[1]
            npc = lab.max() + 1; lab = np.repeat(lab, nq); s.npc += npc
            d = s.dofs(i, j); K = np.zeros((len(d),) * 2); M = np.zeros_like(K); R = np.zeros((3 * npc, len(d)))
            xc = (i + .5) * s.h, (j + .5) * s.h
            for a in range(0, len(w), 4000):
                p = P[a:a + 4000]; ww = w[a:a + 4000]; r = np.sqrt(ww); C = s.columns(p, i, j)
                D = np.concatenate([2 ** .5 * C[0, 1] * r, 2 ** .5 * C[1, 2] * r, (C[0, 2] + C[1, 1]) * r], 1); K += D @ D.T
                if mass:
                    D = np.concatenate([C[0, 0] * r, C[1, 0] * r], 1); M += D @ D.T
                    if load is not None: v = load(p); v = np.concatenate([v[0] * r, v[1] * r], -1)[None]; s.b[d] += D @ v.T; s.e0 += float((v @ v.T)[0, 0])
                dv = (C[0, 1] + C[1, 2]) * ww; t = np.stack([np.ones(len(p)), (p[:, 0] - xc[0]) / s.h, (p[:, 1] - xc[1]) / s.h]); l = lab[a:a + 4000]
                for m in range(npc):
                    k = l == m
                    if k.any(): R[3 * m:3 * m + 3] += t[:, k] @ dv[:, k].T
            I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(K.ravel()); W.append(M.ravel())
            Bi.append(np.repeat(nr + np.arange(3 * npc), len(d))); Bj.append(np.tile(d, 3 * npc)); Bv.append(R.ravel()); nr += 3 * npc
        I, J, V, Bi, Bj, Bv = map(np.concatenate, (I, J, V, Bi, Bj, Bv)); s.K = sp.csr_matrix((V, (I, J)), (s.N,) * 2); s.B = sp.csr_matrix((Bv, (Bi, Bj)), (nr, s.N)); s.nr = nr; s.M = sp.csr_matrix((np.concatenate(W), (I, J)), (s.N,) * 2) if mass else None
        return s

    def dofs(s, i, j):
        nd = np.array([(2 * (i - s.lo[0]) + a) * s.ny + 2 * (j - s.lo[1]) + b for a in range(3) for b in range(3)])
        return np.concatenate([np.arange(s.nl), s.nl + nd, s.nl + s.nn + nd])

    def march(s, A, b, U):
        """least energy with volume rows: A x = b, twists U given. Returns x."""
        f = np.arange(s.nl, s.N); d = A.diagonal()[f]; f = f[d > 1e-14 * np.median(d[d > 0])]; D = 1 / np.sqrt(A.diagonal()[f]); L = np.arange(s.nl)
        S = sp.diags(D) @ A[f][:, f] @ sp.diags(D); B = s.B[:, f] @ sp.diags(D); rn = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); ok = rn > 1e-13
        B = sp.diags(1 / rn[ok]) @ B[ok]; Bl = sp.diags(1 / rn[ok]) @ s.B[ok][:, L]; nr = B.shape[0]
        lu = sla.splu(sp.bmat([[S, B.T], [B, -1e-11 * sp.eye(nr)]], format='csc')); M0 = sp.bmat([[S, B.T], [B, None]], format='csr')
        r = np.concatenate([D * (b[f] - A[f][:, L] @ U), -Bl @ U]); z = lu.solve(r)
        for _ in range(4): z = z + lu.solve(r - M0 @ z)
        u = np.zeros(s.N); u[L] = U; u[f] = D * z[:len(f)]; lam = np.zeros(s.nr); lam[ok] = z[len(f):] / rn[ok]
        s.force = (A @ u - b + s.B.T @ lam)[L]; s.act = np.setdiff1d(f, []), int(ok.sum()); return u

    def resist(s, x=False):
        f = np.arange(s.nl, s.N); d = s.K.diagonal()[f]; f = f[d > 1e-14 * np.median(d[d > 0])]; D = 1 / np.sqrt(s.K.diagonal()[f]); L = np.arange(s.nl)
        A = sp.diags(D) @ s.K[f][:, f] @ sp.diags(D); B = s.B[:, f] @ sp.diags(D); rn = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); ok = rn > 1e-13; B = sp.diags(1 / rn[ok]) @ B[ok]; Bl = sp.diags(1 / rn[ok]) @ s.B[ok][:, L]
        nr = B.shape[0]; e = 1e-11; M = sp.bmat([[A, B.T], [B, -e * sp.eye(nr)]], format='csc'); lu = sla.splu(M)
        M0 = sp.bmat([[A, B.T], [B, None]], format='csr'); r = np.vstack([-(sp.diags(D) @ s.K[f][:, L]).toarray(), -Bl.toarray()]); z = lu.solve(r)
        for _ in range(4): z = z + lu.solve(r - M0 @ z)
        u = np.zeros((s.N, s.nl)); u[L, L] = 1; u[f] = D[:, None] * z[:len(f)]; s.lam = z[len(f):]; s.res = np.abs(r - M0 @ z).max() / np.abs(r).max()
        R = u.T @ (s.K @ u); return (R, u) if x else R

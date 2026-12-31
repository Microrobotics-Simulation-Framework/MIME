"""hct.py: split-triangle cubics with continuous slope (table and search taken from tri.py) and the room's cubic splines (from shapes.py, rule.py). What is told is chosen by the caller."""
import numpy as np
from scipy.spatial import cKDTree
EX = np.array([(i, j) for d in range(4) for i in range(d, -1, -1) for j in [d - i]])
def mono(x, y):
    """ten monomials and their slopes: (6, ..., 10)."""
    p = [np.ones_like(x), x, x * x, x**3]; q = [np.ones_like(y), y, y * y, y**3]; f = lambda a, b: np.stack([(np.prod(range(i - a + 1, i + 1)) * p[i - a] if i >= a else 0 * x) * (np.prod(range(j - b + 1, j + 1)) * q[j - b] if j >= b else 0 * x) for i, j in EX], -1)
    return np.stack([f(0, 0), f(1, 0), f(0, 1), f(2, 0), f(1, 1), f(0, 2)])
class Grid:
    def __init__(s, V, E, c, tv, te):
        """tv(corner places) and te(side middles, both ends): True where the amounts are told nought"""
        s.__dict__.update(s.table(V, E, tv, te)); s.c = np.array(c, float)
    @staticmethod
    def table(V, E, tv, te):
        nt = len(E); W = V[E]; cen = W.mean(1); h = np.sqrt(np.abs(np.linalg.det(W[:, 1:] - W[:, :1]))); Z = (W - cen[:, None]) / h[:, None, None]     # own coordinates
        ed = np.sort(np.stack([E[:, [0, 1]], E[:, [1, 2]], E[:, [2, 0]]], 1), 2); u, inv, cnt = np.unique(ed.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True); inv = inv.reshape(nt, 3); ne = len(u)
        nb = np.full((nt, 3), -1); o = np.argsort(inv.ravel(), kind='stable'); si = inv.ravel()[o]; t = np.nonzero(si[1:] == si[:-1])[0]; a, b = o[t], o[t + 1]; nb[a // 3, a % 3] = b // 3; nb[b // 3, b % 3] = a // 3
        tn = V[u[:, 1]] - V[u[:, 0]]; nr = np.stack([tn[:, 1], -tn[:, 0]], 1) / np.hypot(*tn.T)[:, None]
        # sub-triangle k has corners k, k+1 and the middle. 30 unknowns a triangle, 30 equations
        A = np.zeros((nt, 30, 30)); R = np.zeros((30, 12)); r = 0; ev = lambda X: mono(X[:, 0], X[:, 1])
        for k in range(3):
            for v in (k, (k + 1) % 3):
                M = ev(Z[:, v])
                for d in range(3): A[:, r, 10 * k:10 * k + 10] = M[d]; R[r, 3 * v + d] = 1; r += 1
            M = ev((Z[:, k] + Z[:, (k + 1) % 3]) / 2); n = nr[inv[:, k]]; A[:, r, 10 * k:10 * k + 10] = M[1] * n[:, :1] + M[2] * n[:, 1:]; R[r, 9 + k] = 1; r += 1
        M = ev(0 * Z[:, 0])
        for k in (1, 2):
            for d in range(3): A[:, r, :10] = M[d]; A[:, r, 10 * k:10 * k + 10] = -M[d]; r += 1
        for k in range(3):                                              # side from corner k to the middle, between pieces k and k-1
            M = ev(Z[:, k] / 2); t = Z[:, k]; g = M[1] * t[:, 1:] - M[2] * t[:, :1]; A[:, r, 10 * k:10 * k + 10] = g; j = (k - 1) % 3; A[:, r, 10 * j:10 * j + 10] = -g; r += 1
        C = np.linalg.solve(A, np.broadcast_to(R, (nt, 30, 12))).reshape(nt, 3, 10, 12)               # slopes here per own unit; one scale a row of the matrix is taken by the diagonal
        # numbers: 3 a corner, 1 a side; none on the body's skin (closed inner loop)
        nv = len(V); one = cnt == 1; S = np.ones(3 * nv + ne); S[:3 * nv].reshape(nv, 3)[tv(V)] = 0; S[3 * nv:][one & te(V[u[:, 0]], V[u[:, 1]])] = 0; num = np.where(S > 0, np.cumsum(S) - 1, -1).astype(int)
        I = np.concatenate([(3 * E[:, :, None] + np.arange(3)).reshape(nt, 9), 3 * nv + inv], 1)
        # shared slopes are per true length: turn own units into true ones
        f = np.r_[[1, 0, 0] * 3, 0, 0, 0]; C = C * np.where(f, 1., h[:, None, None, None] * np.ones(12)); return dict(V=V, E=E, cen=cen, h=h, Z=Z, C=C, I=num[I], n=int(S.sum()), nb=nb, tree=cKDTree(cen), nt=nt)
    def bary(s, X, t):
        W = s.V[s.E[t]]; a, b, d = W[:, 0], W[:, 1], W[:, 2]; cr = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]; J = cr(b - a, d - a); return np.stack([cr(b - X, d - X), cr(d - X, a - X), cr(a - X, b - X)], 1) / J[:, None]
    def find(s, X):
        """triangle of each point (own frame), -1 outside the grid."""
        out = np.full(len(X), -1); left = np.arange(len(X)); _, near = s.tree.query(X, 3)
        for k in range(3):
            t = near[left, k]; o = np.arange(len(left)); done = np.full(len(left), -1)
            for _ in range(60):
                if not len(o): break
                l = s.bary(X[left[o]], t[o]); m = l.argmin(1); ok = l[np.arange(len(o)), m] >= -1e-10; done[o[ok]] = t[o[ok]]; nx = s.nb[t[o], (m + 1) % 3]; go = ~ok & (nx >= 0); t[o[go]] = nx[go]; o = o[go]
            out[left] = done; left = left[done < 0]
            if not len(left): return out
        for c in range(0, len(left), 500):                              # behind the body: look at every triangle
            q = left[c:c + 500]; L = np.stack([s.bary(np.repeat(X[q], s.nt, 0), np.tile(np.arange(s.nt), len(q)))[:, i].reshape(len(q), s.nt) for i in range(3)]).min(0); m = L.argmax(1); out[q] = np.where(L[np.arange(len(q)), m] > -1e-8, m, -1)
        return out
    def funcs(s, X):
        Y = X - s.c; t = s.find(Y); ok = t >= 0; t = np.where(ok, t, 0); h = s.h[t]; l = s.bary(Y, t); k = (l.argmin(1) + 1) % 3; z = (Y - s.cen[t]) / h[:, None]        # smallest weight at corner m: the piece facing it is m+1
        M = mono(z[:, 0], z[:, 1]); C = s.C[t, k]; V = np.einsum('dna,nab->dnb', M, C) / np.stack([h**0, h, h, h * h, h * h, h * h])[:, :, None]
        I = np.where(ok[:, None], s.I[t], -1); return np.pad(I, ((0, 0), (0, 4)), constant_values=-1), np.pad(V, ((0, 0), (0, 0), (0, 4)))
def bis(k, lev):
    for _ in range(lev): k = np.sort(np.r_[k, (k[1:] + k[:-1]) / 2])
    return k
def bspl(t, x, p=3):
    """all p+1 B-splines alive at x on knots t, with two derivatives: first index, (n, 4) x 3."""
    n = len(x); j = np.clip(np.searchsorted(t, x, side='right') - 1, p, len(t) - p - 2)
    def basis(q):
        N = np.zeros((n, q + 1)); N[:, 0] = 1
        for d in range(1, q + 1):
            sv = np.zeros(n)
            for r in range(d):
                rt = t[j + r + 1]; lt = t[j + 1 - d + r]; w = N[:, r] / (rt - lt)
                N[:, r] = sv + (rt - x) * w; sv = (x - lt) * w
            N[:, d] = sv
        return N
    def der(N, q):          # derivative of degree q splines from those of degree q-1 (N has q columns)
        D = np.zeros((n, q + 1))
        for r in range(q + 1):
            i = j - q + r
            if r > 0: D[:, r] += q * N[:, r - 1] / (t[i + q] - t[i])
            if r < q: D[:, r] -= q * N[:, r] / (t[i + q + 1] - t[i + 1])
        return D
    N3 = basis(p); N2 = basis(p - 1); N1 = basis(p - 2)
    D1 = der(N2, p)
    S = der(N1, p - 1); D2 = np.zeros((n, p + 1))
    for r in range(p + 1):
        i = j - p + r
        if r > 0: D2[:, r] += p * S[:, r - 1] / (t[i + p] - t[i])
        if r < p: D2[:, r] -= p * S[:, r] / (t[i + p + 1] - t[i + 1])
    return j - p, N3, D1, D2

def tens(Na, Da, Nb, Db, ga, gb, Ha, Hb):
    """products Na(a) Nb(b) with a, b functions of place: (value, x, y, xx, xy, yy) x n x 16."""
    N0, N1, N2 = Na, Da[0], Da[1]; M0, M1, M2 = Nb, Db[0], Db[1]
    o = lambda A, B: (A[:, :, None] * B[:, None, :]).reshape(len(A), -1)
    v = o(N0, M0); va = o(N1, M0); vb = o(N0, M1); vaa = o(N2, M0); vab = o(N1, M1); vbb = o(N0, M2)
    e = lambda q: q[:, None]
    r = [v, va * e(ga[0]) + vb * e(gb[0]), va * e(ga[1]) + vb * e(gb[1])]
    for m, (p, q) in enumerate(((0, 0), (0, 1), (1, 1))):
        r.append(vaa * e(ga[p] * ga[q]) + vab * e(ga[p] * gb[q] + ga[q] * gb[p]) + vbb * e(gb[p] * gb[q]) + va * e(Ha[m]) + vb * e(Hb[m]))
    return np.stack(r)
def gauss(b, ng):
    x, w = np.polynomial.legendre.leggauss(ng); l = np.diff(b)
    return (b[:-1, None] + l[:, None] * (x + 1) / 2).ravel(), (l[:, None] * w / 2).ravel()


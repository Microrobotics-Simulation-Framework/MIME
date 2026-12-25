"""Square-root form of a least-energy problem: one triangle a lattice box, columns scaled, ridge added."""
import numpy as np, scipy.linalg as sl
from form import Form, VEC
from geom import Quad
from scenes import make
POSE = {'0': (0., (0., 0.)), '1': (.4, (.1, .2)), '2': (.9, (.37, .61)), '4': (.2, (.3, .7))}


def tri(D):
    return D if D.shape[0] <= D.shape[1] else np.linalg.qr(D, mode='r')


class Sq:
    def __init__(s, sc, h, k, n=8, norm=False, **kw):
        F = s.F = Form(sc, h, max(k, 1), plain=k == 0, norm=norm); q = Quad(sc, h, n, **kw); F.lo, F.hi = q.lo, q.hi; F.ny = F.hi[1] - F.lo[1] + 2; F.nx = F.hi[0] - F.lo[0] + 2
        F.N = F.nl + F.nx * F.ny * F.nf; s.nt = 3 * F.nb; s.cells = []; s.np = 0; d2 = np.zeros(F.N); gauge = 3 * F.nb + np.flatnonzero([b.body < 0 for b in sc.solids])[0]
        for (i, j) in q.cells():
            P, w = q.cell(i, j)
            if not len(w): continue
            s.np += len(w); R = None
            for a in range(0, len(w), VEC):
                r = np.sqrt(np.abs(w[a:a + VEC])); C = F.columns(P[a:a + VEC], i, j); D = np.concatenate([2 * C[4] * r, (2 * C[5] - 2 * C[3]) * r], 1).T
                R = tri(D if R is None else np.vstack([R, D]))
            if norm: R[:, gauge] = 0
            d = F.dofs(i, j); d2[d] += (R ** 2).sum(0); s.cells.append((i, j, d, R))
        s.finish(d2)

    def finish(s, d2):
        F = s.F; F.lo = getattr(F, 'lo', (0, 0)); s.d2 = d2; free = np.arange(s.nt, F.N); s.free = free[d2[free] > 0]; s.D = np.zeros(F.N); s.D[s.free] = 1 / np.sqrt(d2[s.free]); s.n = len(s.free)
        s.pos = -np.ones(F.N, int); s.pos[s.free] = np.arange(s.n)
        nd = (s.free - F.nl) // F.nf; s.node = np.where(s.free < F.nl, -1, nd); s.ix = nd // F.ny; s.iy = nd % F.ny
        s.loc = []                                     # (positions, scaled triangle, driven columns)
        for i, j, d, R in s.cells:
            p = s.pos[d]; m = p >= 0; T = np.zeros((len(R), s.nt)); t = d < s.nt; T[:, d[t]] = R[:, t]; s.loc.append((i - F.lo[0], j - F.lo[1], p[m], R[:, m] * s.D[d[m]], T))

    def dense(s):
        m = sum(len(l[3]) for l in s.loc); A = np.zeros((m, s.n)); B = np.zeros((m, s.nt)); a = 0
        for _, _, p, R, T in s.loc: A[a:a + len(R), p] = R; B[a:a + len(R)] = T; a += len(R)
        return A, B

    def prolong(s):
        """splines of spacing 2 h, same factors, in the scaled unknowns."""
        import scipy.sparse as sp
        F = s.F; lo2 = np.floor(F.lo / 2).astype(int); hi2 = np.ceil(F.hi / 2).astype(int); ny2 = hi2[1] - lo2[1] + 2; nx2 = hi2[0] - lo2[0] + 2; I, J, V = [], [], []; w = np.array([1, 3, 3, 1]) / 4
        for a in range(nx2):
            for b in range(ny2):
                for i in range(4):
                    for j in range(4):
                        p = 2 * (lo2[0] - 1 + a) - 1 + i - (F.lo[0] - 1); q = 2 * (lo2[1] - 1 + b) - 1 + j - (F.lo[1] - 1)
                        if 0 <= p < F.nx and 0 <= q < F.ny: I.append(p * F.ny + q); J.append(a * ny2 + b); V.append(w[i] * w[j])
        P = sp.block_diag([sp.eye(F.nl), sp.kron(sp.csr_matrix((V, (I, J)), (F.nx * F.ny, nx2 * ny2)), sp.eye(F.nf))], format='csr')[s.free]
        P = sp.diags(1 / s.D[s.free]) @ P; c = np.sqrt(np.asarray(P.multiply(P).sum(0)).ravel()); k = c > 0; s.kept2 = np.flatnonzero(k); s.ny2 = ny2; return (P[:, k] @ sp.diags(1 / c[k])).tocsr()


def scene(name, g, h, k, pose='0', **kw):
    ang, sh = POSE[pose]; sc, _ = make(name, g); return Sq(sc.placed(ang, sh), h, k, **kw)

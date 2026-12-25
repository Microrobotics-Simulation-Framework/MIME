"""The same gap functions on overlapping cells with a flat-topped smooth weight; own polynomials a cell."""
import numpy as np, scipy.sparse as sp
from form import Form, VEC
from jets import mul
from geom import Quad
from sq import Sq, tri, POSE
from scenes import make


def step(t, sgn, h):
    """smooth step (value, slope, half curvature) in x for t = 2 x / h + const."""
    S = 3 * t ** 2 - 2 * t ** 3; a = (6 * t - 6 * t * t) * 2 / h; b = (6 - 12 * t) * 2 / h ** 2
    return (S, a, b) if sgn > 0 else (1 - S, -a, -b)


def weights(X, h, i):
    """active cells of the quarter box i and their one-dimensional weights."""
    I, a = divmod(i, 4); o = np.ones_like(X)
    if a in (1, 2): return [(I, (o, 0 * o, 0 * o))]
    e = I + (a == 3); t = (X / h - e + .25) * 2; return [(e - 1, step(t, -1, h)), (e, step(t, 1, h))]


class Flat(Sq):
    def __init__(s, sc, h, deg=(2, 1, 1, 1), n=8, alpha=0., **kw):
        F = s.F = Form(sc, h, 2 if max(deg[2:]) >= 0 else 1, norm=True); q = Quad(sc, h / 4, n, **kw); s.h = h; s.lo = np.floor(q.lo / 4).astype(int) - 1; hi = np.ceil(q.hi / 4).astype(int); F.nx, F.ny = hi - s.lo + 1
        mon = lambda p: [(a, b) for a in range(p + 1) for b in range(p + 1 - a)]; ne = F.ne; d = [deg[0], deg[1], deg[1]] + [deg[2], deg[3], deg[3]] * (ne - 1); per = 3 * ne
        s.term = [(f, m) for f in range(F.nf) for m in mon(d[f % per])]; F.nf = len(s.term); F.N = F.nl + F.nx * F.ny * F.nf; s.nt = 3 * F.nb; s.cells = []; s.np = 0; d2 = np.zeros(F.N)
        for (i, j) in q.cells():
            P, w = q.cell(i, j)
            if not len(w): continue
            s.np += len(w); R = None
            for a in range(0, len(w), VEC):
                r = np.sqrt(np.abs(w[a:a + VEC])); C, d = s.columns(P[a:a + VEC], i, j); D = np.concatenate([2 * C[4] * r, (2 * C[5] - 2 * C[3]) * r] + ([np.sqrt(alpha) / h * C[2] * r, -np.sqrt(alpha) / h * C[1] * r] if alpha else []), 1).T
                R = tri(D if R is None else np.vstack([R, D]))
            R[:, 3 * F.nb + np.flatnonzero([b.body < 0 for b in sc.solids])[0]] = 0          # the wall's constant is the free constant of the potential
            d2[d] += (R ** 2).sum(0); s.cells.append((i, j, d, R))
        s.finish(d2)
        s.loc = [(l[0] // 4, l[1] // 4) + l[2:] for l in s.loc]

    def columns(s, P, i, j):
        F = s.F; h = s.h; L, f = F.local(P); n = len(P); out = [L]; ds = [np.arange(F.nl)]
        for I, u in weights(P[:, 0], h, i):
            for J, v in weights(P[:, 1], h, j):
                N = np.stack([u[0] * v[0], u[1] * v[0], u[0] * v[1], u[2] * v[0], u[1] * v[1], u[0] * v[2]]); z = np.zeros(n); o = np.ones(n)
                X = np.stack([P[:, 0] / h - I - .5, o / h, z, z, z, z]); Y = np.stack([P[:, 1] / h - J - .5, z, o / h, z, z, z]); pw = {(0, 0): N}
                def mono(a, b):
                    if (a, b) not in pw: pw[a, b] = mul(mono(a - 1, b), X, 6) if a else mul(mono(a, b - 1), Y, 6)
                    return pw[a, b]
                M = np.stack([mono(*m) for _, m in s.term], 1); out.append(mul(f[:, [q for q, _ in s.term]], M, 6)); ds.append(F.nl + ((I - s.lo[0]) * F.ny + J - s.lo[1]) * F.nf + np.arange(F.nf))
        return np.concatenate(out, 1), np.concatenate(ds)

    def prolong(s):
        """2 x 2 cells glued."""
        F = s.F; nd = np.arange(F.nx * F.ny); X = nd // F.ny; Y = nd % F.ny; x2 = (X + s.lo[0]) // 2; y2 = (Y + s.lo[1]) // 2; x2 -= x2.min(); y2 -= y2.min(); my = y2.max() + 1; J = x2 * my + y2
        ts = {t: i for i, t in enumerate(s.term)}; I = []; Q = []; V = []                 # shift of the local polynomials: fine = (x - xj)/h, coarse = (x - xJ)/(2h)
        from math import comb
        for j in nd:
            cx, cy = [((c + o) % 2 - .5) / 2 for c, o in ((X[j], s.lo[0]), (Y[j], s.lo[1]))]
            for (f, (a, b)), it in ts.items():
                for p in range(a + 1):
                    for q in range(b + 1):
                        I.append(j * F.nf + ts[f, (p, q)]); Q.append(J[j] * F.nf + it); V.append(comb(a, p) * comb(b, q) * .5 ** (p + q) * cx ** (a - p) * cy ** (b - q))
        P = sp.block_diag([sp.eye(F.nl), sp.csr_matrix((V, (I, Q)), (F.nx * F.ny * F.nf, (J.max() + 1) * F.nf))], format='csr')[s.free]; P = sp.diags(1 / s.D[s.free]) @ P
        c = np.sqrt(np.asarray(P.multiply(P).sum(0)).ravel()); k = c > 0; return (P[:, k] @ sp.diags(1 / c[k])).tocsr()


def scene(name, g, h, deg, pose='0', **kw):
    ang, sh = POSE[pose]; name, _, al = name.partition('@'); kw['alpha'] = float(al or 0); sc, _ = make(name, g); return Flat(sc.placed(ang, sh), h, tuple(-1 if c == 'x' else int(c) for c in deg), **kw)

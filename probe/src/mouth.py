"""The potential form with extra smaller cells round chosen corners, added to the unchanged coarse cells.
Level l has cells of h / 2^l on the same lattice. A corner with a gap g beside it gets the 2 x 2 cells of each level 1, 2, .. nearest to it, as long as the cell is wider than the gap beside it at the level before."""
import math, numpy as np
import zpot_kern as kn, zmk, zpot_space as pot
from zpot_space import OPT, Geo, Level, terms, tri, GL, step


def weights(X, h, i):
    I, a = divmod(i, 4); o = np.ones_like(X); z = 0 * o
    if a in (1, 2): return [(I, (o, z, z))]
    e = I + (a == 3); t = (X / h - e + .25) * 2; return [(e - 1, step(t, h, False)), (e, step(t, h, True))]


def plan(corn, off, h, last=1., top=40):
    """set of extra cells (level, i, j). corn (n, 3): place and gap beside it. Levels go on until the cell is no wider than last x gap"""
    S = set()
    for x, y, g in corn:
        l = 0; w = h
        while w > last * g * (1 + 1e-9) and l < top:
            l += 1; w = h / 2 ** l; a = round((x - off[0]) / w); b = round((y - off[1]) / w); S |= {(l, a + i, b + j) for i in (-1, 0) for j in (-1, 0)}
    return S


class Space:
    def __init__(s, sc, bit, S, h, off, rho_dt=0., old=None, extra=None, noise=0.):
        """extra: function (geometry) -> set of extra cells; noise: relative disturbance of the triangles (a planted rounding error)"""
        s.G = G = Geo(sc, bit, S, h); s.h = h; s.off = np.asarray(off, float); s.sel, s.tf, s.ta, s.tb = terms(OPT['set']); s.nt = len(s.tf); s.nz = G.nz; s.nm = 3 * len(G.cen); s.box = []; s.np = 0; s.work = 0.; vel = math.sqrt(rho_dt); s.small = extra(G) if extra else set(); s.leaf = {}; s.maxl = max([c[0] for c in s.small], default=0)
        s.over = {}                                # (level, quarter box) crossed by the support of a smaller cell: must be cut in four
        for l, i, j in s.small:
            a0, a1, b0, b1 = 4 * i - 1, 4 * i + 5, 4 * j - 1, 4 * j + 5          # quarter boxes of level l
            for k in range(l - 1, -1, -1):
                d = 2 ** (l - k)
                for a in range(a0 // d, (a1 - 1) // d + 1):
                    for b in range(b0 // d, (b1 - 1) // d + 1): s.over[k, a, b] = 1
        q = h / 4; lo = np.floor((G.lo - s.off) / q + 1e-9).astype(int); hi = np.ceil((G.hi - s.off) / q - 1e-9).astype(int); cid = {}; acc = {}
        if noise: s.rng = np.random.default_rng(3)
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                st = [(0, i, j)]
                while st:
                    b = st.pop()
                    if b in s.over: l, a, c = b; st += [(l + 1, 2 * a + u, 2 * c + v) for u in (0, 1) for v in (0, 1)]; continue
                    l, a_, b_ = b; w = q / 2 ** l; x0 = s.off + w * np.array([a_, b_])
                    X = kn.fill_box(x0[0], x0[1], w, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, OPT['beta'], OPT['cq'], OPT['small'], OPT['wmin'], 40, *GL, OPT['nq'], OPT['nqo'], OPT['nlow'], OPT['slope'], w)
                    if not len(X): continue
                    s.np += len(X); uo = old(X[:, :2]) if old is not None else None
                    for a in range(0, len(X), 1200):
                        P = X[a:a + 1200, :2]; r = np.sqrt(X[a:a + 1200, 2]); H, B, _, _ = G.shapes(P, s.sel); c, N = s.alive(P, b); cc, hh = s.centre(c)
                        A = zmk.columns(H, B, G.bod, G.cen, G.num, s.nz + s.nm, N, P, cc, hh, s.tf, s.ta, s.tb, vel, r)
                        if uo is not None:
                            m = np.zeros((len(A), 1)); n = len(P)
                            if vel: m[2 * n:, 0] = -vel * np.concatenate([uo[a:a + 1200, 0] * r, uo[a:a + 1200, 1] * r])
                            A = np.hstack([A, m])
                        e = acc.setdefault(tuple(c), [None, [], 0, i]); e[1].append(A); e[2] += len(A); e[3] = i
                        if e[2] > 4000: e[0] = tri(np.vstack(e[1] + ([] if e[0] is None else [e[0]]))); e[1] = []; e[2] = 0
                    s.work += len(X) * float(len(c) * s.nt + s.nz + s.nm) ** 2
            for e in acc.values():
                if e[1] and e[3] < i: e[0] = tri(np.vstack(e[1] + ([] if e[0] is None else [e[0]]))); e[1] = []; e[2] = 0
        for c, (R, L, _, _) in acc.items():
            T = tri(np.vstack(L + ([] if R is None else [R]))) if L else R
            if noise: T = T * (1 + noise * s.rng.standard_normal(T.shape))
            s.box.append((None, None, [cid.setdefault(z, len(cid)) for z in c], T))
        s.cell = list(cid); s.ix = cid

    def alive(s, P, b):
        """cells alive on box b = (level, i, j) of quarter boxes, and their weights"""
        l, i, j = b; p = P - s.off; c = []; N = []
        for k in range(l + 1):
            d = 2 ** (l - k); A = None
            if k: near = [(a, e) for a in range(i // d // 4 - 1, i // d // 4 + 2) for e in range(j // d // 4 - 1, j // d // 4 + 2) if (k, a, e) in s.small]
            if k and not near: continue
            A = weights(p[:, 0], s.h / 2 ** k, i // d); B = weights(p[:, 1], s.h / 2 ** k, j // d)
            for I, u in A:
                for J, v in B:
                    if k and (k, I, J) not in s.small: continue
                    c.append((k, I, J)); N.append(np.stack([u[0] * v[0], u[1] * v[0], u[0] * v[1], u[2] * v[0], u[1] * v[1], u[0] * v[2]]))
        return c, np.array(N)

    def centre(s, c):
        c = np.array(c, float); hh = s.h / 2 ** c[:, 0]; return s.off + hh[:, None] * (c[:, 1:] + .5), hh

    def level(s): return Level(s.cell, s.box, s.nt, s.nz)

    def groups(s, P):
        """points of each box: (box, indices)"""
        q = np.floor((P - s.off) / (s.h / 4)).astype(int); st = [((0, *k), np.flatnonzero((q == k).all(1))) for k in np.unique(q, axis=0)]; o = []
        while st:
            b, m = st.pop()
            if b not in s.over: o.append((b, m)); continue
            w = s.h / 4 / 2 ** (b[0] + 1); q = np.clip(np.floor((P[m] - s.off) / w).astype(int), [2 * b[1], 2 * b[2]], [2 * b[1] + 1, 2 * b[2] + 1]); st += [((b[0] + 1, *k), m[(q == k).all(1)]) for k in np.unique(q, axis=0)]
        return o


class Field:
    def __init__(s, sp, A, X, U): n = A.nc * A.nt; s.sp = sp; s.X = np.einsum('zij,zjk->zik', A.B, X[:n].reshape(A.nc, A.nt, -1)); s.Z = X[n:] / A.dz[:, None]; s.U = np.asarray(U, float)

    def __call__(s, P):
        sp = s.sp; G = sp.G; out = np.zeros((s.U.shape[1], 4, len(P)))
        for b, M in (sp.groups(P) if len(P) else []):
            for a in range(0, len(M), 1500):
                m = M[a:a + 1500]; p = P[m]; H, B, _, _ = G.shapes(p, sp.sel); c, N = sp.alive(p, b); cc, hh = sp.centre(c); C = np.array([s.X[sp.ix[z]] if z in sp.ix else np.zeros(s.X.shape[1:]) for z in c]); out[:, :, m] = zmk.field(H, B, G.bod, G.cen, G.num, N, p, cc, hh, sp.tf, sp.ta, sp.tb, C, s.Z, s.U)
        return out

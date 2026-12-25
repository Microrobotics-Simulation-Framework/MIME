"""Local check round the unchanged potential form: every cell with half a cell round it is solved once more on halved cells, the form's own flow held outside."""
import math, numpy as np, scipy.linalg as sl
import zpot, zpot_kern as kn
from zpot_space import Space, Level, tri
from zpot import Field


def recheck(f, X, plant=None):
    """f: solved field of one bit; X: points. Returns the change of velocity at X (columns, points, 2) by the patch of X's own cell, and counts. sp.args was kept by the caller."""
    sp = f.sp; sc, bit, S, h, off, rd, old = sp.args; g = Space(sc, bit, S, h / 2, off, rho_dt=rd, old=old, keep=True); G = g.G; nt = g.nt; nr = f.U.shape[1]; vel = math.sqrt(rd); cid = {}; acc = {}
    for H, B, N, cc, c, P, W, uo in g.memo:
        r = np.sqrt(W); m = len(c); A = kn.columns(H, B, G.bod, G.cen, G.num, g.nz + g.nm, N, P, cc, h / 2, g.tf, g.ta, g.tb, vel, r)[:, :m * nt]; v = f(P); F = [v[:, 2] * r, v[:, 3] * r]
        if vel: F += [vel * r * (v[:, 0] - uo[:, 0]), vel * r * (v[:, 1] - uo[:, 1])]
        e = acc.setdefault(tuple(c), [[], 0]); e[0].append(np.hstack([A, np.concatenate(F, 1).T])); e[1] += len(A)
        if e[1] > 3000: e[0] = [tri(np.vstack(e[0]))]; e[1] = 0
    g.memo = []; box = [(None, None, [cid.setdefault(z, len(cid)) for z in c], tri(np.vstack(L))) for c, (L, _) in acc.items()]; del acc
    L = Level(list(cid), box, nt, 0); res = L.resid(np.zeros((L.n, nr)), np.eye(nr)); w = Field.__new__(Field); w.sp = g; w.ix = cid; w.Z = np.zeros((g.nz, nr)); w.U = np.zeros((g.nm, nr)); w.X = np.zeros((L.nc, nt, nr))
    q = np.floor((X - g.off) / h).astype(int); o = np.zeros((nr, len(X), 2)); ops = 0.; big = 0; low = {}; inn = kn.where(X, G.seg, G.circ)
    for c in np.unique(q[inn], axis=0):
        z = [cid[k] for i in range(-1, 3) for j in range(-1, 3) for k in [(2 * c[0] + i, 2 * c[1] + j)] if k in cid]
        if not z: continue
        e = (np.array(z)[:, None] * nt + np.arange(nt)).ravel(); K = L.S[e][:, e].toarray(); C = sl.cho_factor(K + 1e-14 * np.eye(len(e)), lower=True, check_finite=False); d = sl.cho_solve(C, res[e]); d += sl.cho_solve(C, res[e] - K @ d); ops += len(e) ** 3 / 3; big = max(big, len(e))
        for a, k in enumerate(z): w.X[k] = L.B[k] @ d[a * nt:(a + 1) * nt]
        m = np.flatnonzero(inn & (q == c).all(1)); o[:, m] = np.moveaxis(w(X[m])[:, :2], 1, 2); w.X[z] = 0; low[tuple(c)] = (d * res[e]).sum(0)
    return o, dict(setup=g.work, patch=ops, big=big, stored=int(sum(R.size for *_, R in box)), points=g.np, cells=L.nc)


def smaller(sp, L, k, Y, f, X):
    """the form's own second answer (fewer functions a cell) minus its answer, at the points X: (columns, points, 2)"""
    n = L.nc * L.nt; Z = np.zeros((L.nc, sp.nt, Y.shape[1])); Z[:, k] = np.einsum('zij,zjk->zik', L.B, Y[:n].reshape(L.nc, L.nt, -1)); w = Field.__new__(Field); w.sp = sp; w.ix = f.ix; w.X = Z - f.X; w.Z = Y[n:] / L.dz[:, None] - f.Z; w.U = np.zeros_like(f.U)
    i = np.flatnonzero(kn.where(X, sp.G.seg, sp.G.circ)); o = np.zeros((Y.shape[1], len(X), 2)); o[:, i] = np.moveaxis(w(X[i])[:, :2], 1, 2); return o


class Watch:
    """stands in for the names Space and Field inside the form's module; the form's files and answers are untouched"""
    def __init__(s, todo, small=None): s.todo = todo; s.small = small
    def __enter__(s):
        def space(sc, bit, S, h, off, rho_dt=0., old=None, keep=False):
            a = Space(sc, bit, S, h, off, rho_dt=rho_dt, old=old, keep=keep); a.args = (sc, bit, S, h, off, rho_dt, old); a.fresh = True; return a
        class Seen(Field):
            def __init__(f, sp, A, X, U):
                Field.__init__(f, sp, A, X, U)
                if sp.fresh: sp.fresh = False; s.todo(f, A)
        def differ(sp, L, k, Y, f, U):
            if s.small: s.small(sp, L, k, Y, f, U)
            return keep(sp, L, k, Y, f, U)
        keep = zpot.differ; s.keep = zpot.Space, zpot.Field, keep; zpot.Space, zpot.Field, zpot.differ = space, Seen, differ; return s
    def __exit__(s, *a): zpot.Space, zpot.Field, zpot.differ = s.keep

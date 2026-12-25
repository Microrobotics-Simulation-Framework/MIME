"""The lower side with its force column tested where it ends, and the upper side with a weight that does not know a body's thickness.  Everything else is bnd.py, unchanged.
A column under body b is the curl of a lattice step H_b, used below the centre's height only.  Its rows balance exactly if H_b is constant along that height wherever there
is fluid.  fit() reads the step on the leaves that meet the height; a leaf where it varies must lie, over its whole width at that height, inside body b; if it does not, that leaf
and the leaves that touch it are split, and the step is read again.  No tolerance on positions, no size asked for: a leaf is split only where the balance would fail."""
import numpy as np, space as Sp, bnd
from bnd import *
from bnd import _cuts
from pot3 import pot3

class Fluid2(Fluid):
    """w_b = (1/2 int over the outline of b of |y - x|^-3 ds)^-1/2: the distance at a flat wall, slope one on every smooth wall, and about the distance beside a body of any thickness (the solid's own potential grows like the cube of the distance there)"""
    def jets(s, X):
        A = pot3(s.g.N, s.g.nown, X); w = [fun(a[:, 0]**-.5, -.5 * a[:, 0]**-1.5, .75 * a[:, 0]**-2.5, a) for a in np.moveaxis(A, 1, 0)]; n = len(w); P = []
        for b in range(n):
            p = None
            for k in range(n):
                if k != b: p = w[k] if p is None else mul(p, w[k])
            P.append(p)
        D = inv(sum(P)); q = [mul(p, D) for p in P]; wt = mul(mul(P[0], w[0]), D); return q, mul(mul(wt, wt), sum(inv(w[k] + w[l]) for k in range(n) for l in range(k)))
def upper(*a, **k):
    old = bnd.Fluid; bnd.Fluid = Fluid2
    try: return bnd.upper(*a, **k)
    finally: bnd.Fluid = old

def steps(tr, c0):
    """coefficients of the step of every body: 0 left of its centre (or on it), 1 right of it"""
    pos = np.zeros(tr.n)
    for k in range(tr.K + 1): d = tr.node[tr.off[k]:tr.off[k + 1]]; m = d >= 0; pos[d[m]] = tr.nxy[k][tr.nid[k][m], 0]
    return (pos[:, None] > c0[None, :, 0]).astype(float)
def outline(tr, g):
    q = []; st = [0]
    for i in range(len(g.kind)): r = slice(g.st[i], g.st[i + 1]); z = polygonal(g.P[r], g.own[r], tr, C['parts']); q.append(z); st.append(st[-1] + len(z))
    return np.concatenate(q), np.array(st)
def chord(P, b, c):
    """the solid's stretch at height c_y round the centre, from the straight outline of body b"""
    p = P[P[:, 1] == b]; u, v = p[:, 3], p[:, 5]; k = (u <= c[1]) != (v <= c[1]); p = p[k]; x = np.sort(p[:, 2] + (c[1] - p[:, 3]) / (p[:, 5] - p[:, 3]) * (p[:, 4] - p[:, 2])); n = np.searchsorted(x, c[0]); assert n % 2 == 1, 'the centre is not inside its body'; return x[n - 1], x[n]
def loose(tr, P, c0):
    """leaves where a column has an end in the fluid"""
    lf = np.flatnonzero(tr.leaf); H = tr.h / 2.**tr.lev[lf]; y0 = tr.ij[lf, 1] * H; y1 = y0 + H; x0 = tr.ij[lf, 0] * H; HB = steps(tr, c0); out = []; arm = Sp.ARM; Sp.ARM = 'B0'
    try:
        for b, c in enumerate(c0):
            l, r = chord(P, b, c); k = np.flatnonzero((y0 < c[1]) & (y1 >= c[1]) & ((x0 < l) | (x0 + H > r))); D, E = Sp.leafmaps(tr, lf[k])
            for i, d, e in zip(k, D, E):
                v = (e @ HB[d, b]).reshape(3, 3)                                                                # Bernstein numbers of the step on this leaf, x first
                if y1[i] == c[1]: v = v[:, 2]                                                                   # the height is the leaf's top edge: only the step along that edge counts
                if np.ptp(v) > 1e-13: out.append(lf[i])                                                         # rounding of the numbers 0 and 1, not a length
    finally: Sp.ARM = arm
    return np.unique(np.array(out, int))
def split(tr, bad):
    lf = np.flatnonzero(tr.leaf); H = tr.h / 2.**tr.lev[lf]; a = tr.ij[lf] * H[:, None]; m = np.zeros(len(lf), bool)
    for q in bad: h = tr.h / 2.**tr.lev[q]; z = tr.ij[q] * h; m |= (H >= h) & (a <= z + h).all(1) & (a + H[:, None] >= z).all(1)
    X = [tr.ij[tr.off[k]:tr.off[k + 1]] for k in range(tr.K + 1)] + [np.zeros((0, 2), int)]; s = lf[m]
    for k in range(tr.K + 1): c = tr.ij[s[tr.lev[s] == k]]; X[k + 1] = np.concatenate([X[k + 1]] + [2 * c + np.array(q) for q in ((0, 0), (0, 1), (1, 0), (1, 1))])
    return Sp.Tree([x for x in X if len(x)], tr.h)
def fit(tr, g, c0):
    for r in range(60):
        P, st = outline(tr, g); bad = loose(tr, P, c0)
        if not len(bad): return tr, P, st, r
        tr = split(tr, bad)
    raise ValueError('force column: no end inside the body found')

def lower(s, g, mu=1., opt=None, tree=None, ng=6, chk=False):
    nr = s.nr; c0 = np.array([s.body[b]['c'] for b in s.rigid]); kind = g.kind; tr, P, st, rounds = fit(tree or tree_of(s, opt), g, c0); own = P[:, 1].astype(int); E = P; bb = Sp.bbox(E); t1, w1 = np.polynomial.legendre.leggauss(ng); t1, w1 = .5 * (t1 + 1), .5 * w1; lf = np.flatnonzero(tr.leaf); H = tr.h / 2.**tr.lev[lf]; c = tr.ij[lf] * H[:, None]
    B = np.stack([c[:, 0], c[:, 0] + H, c[:, 1], c[:, 1] + H], 1); most = int(perbox(B, bb)); X, W, ib, ist, M, bad = Sp.boxpoints(B, E, bb, t1, w1); assert not bad.any(); mm = Sp.classify(P, st, kind, M); k = mm[ist] == -1; X, W, leaf = X[k], W[k], lf[ib[k]]
    N = len(X); z0 = np.zeros(N); arm = Sp.ARM; Sp.ARM = 'B0'; bx = tr.box; tr.box = None; o = Sp.Ops(tr, X, W, leaf, np.full(N, -1), (z0, np.zeros((N, 2)), None, None), np.zeros((N, 2, 1)), np.zeros((N, 2, 2, 1))); Sp.ARM = arm; nn = tr.n; n = 2 * nn + 2 * nr
    # force under body b: row = curl of a lattice step H_b(X) (coefficients 0 left of the body's centre, 1 right of it), used below the centre only.
    # above it, in the fluid, H_b is constant; every other step of the same lattice differs from it by a lattice function, so the choice changes nothing
    HB = steps(tr, c0); f = np.zeros((nr, N, 2))
    for i in range(len(o.gl)):
        a, b = o.gp[i], o.gp[i + 1]; D = o.D[o.dp[i]:o.dp[i + 1]]; h = HB[D]
        for e in np.flatnonzero(np.ptp(h, 0) > 0):
            low = X[a:b, 1] < c0[e, 1]                                               # a leaf with fluid on both sides of the centre's height has the solid between them (fit)
            if low.any(): v = h[:, e] - h[0, e]; f[e, a:b, 0] = low * (o.Gx[o.bp[i]:o.bp[i + 1]].reshape(-1, len(D)) @ v); f[e, a:b, 1] = low * (o.Gy[o.bp[i]:o.bp[i + 1]].reshape(-1, len(D)) @ v)
    EL = []; sw = np.sqrt(W / mu); r2 = np.sqrt(.5)
    def loc(i):
        a, b = o.gp[i], o.gp[i + 1]; D = o.D[o.dp[i]:o.dp[i + 1]]; m = len(D); w = sw[a:b, None]; x = o.Gx[o.bp[i]:o.bp[i + 1]].reshape(-1, m) * w; y = o.Gy[o.bp[i]:o.bp[i + 1]].reshape(-1, m) * w; Q = np.flatnonzero(f[:, a:b].any((1, 2))); Fx, Fy = f[Q, a:b, 0].T * w, f[Q, a:b, 1].T * w; O = 0 * x; Z = 0 * Fx
        return np.r_[D, D + nn, 2 * nn + 2 * Q, 2 * nn + 2 * Q + 1], np.vstack([np.hstack([y * r2, x * r2, Fy * r2, Fx * r2]), np.hstack([-x, O, -Fx, Z]), np.hstack([O, y, Z, Fy])])
    ne = len(o.gl)
    # power of the stress on rigid motions, by integrals over the bodies' polygons
    J = np.flatnonzero(own < nr); Pb = P[J]; bbb = Sp.bbox(Pb); cap = 1 << 16; tmp = np.empty((20, 2))
    while True:
        I, T = np.empty(cap, np.int64), np.empty(cap); m = _cuts(Pb, B, bbb, tmp, I, T, 0)
        if m >= 0: break
        cap *= 4
    I, T = I[:m], T[:m]
    I = np.concatenate([I, np.arange(len(Pb)), np.arange(len(Pb))]); T = np.concatenate([T, np.zeros(len(Pb)), np.ones(len(Pb))]); od = np.lexsort((T, I)); I, T = I[od], T[od]
    k = np.flatnonzero((I[1:] == I[:-1]) & (np.diff(T) > 1e-15)); j, ta, tb = I[k], T[k], T[k + 1]; g1, gw = np.polynomial.legendre.leggauss(6); tt = .5 * (ta + tb)[:, None] + .5 * (tb - ta)[:, None] * g1; A0, dl = Pb[j, 2:4], Pb[j, 4:6] - Pb[j, 2:4]; Xe = (A0[:, None] + tt[..., None] * dl[:, None]); wd = .5 * (tb - ta)[:, None] * gw
    mid = A0 + .5 * (ta + tb)[:, None] * dl; lm = tr.locate(mid); Xe = Xe.reshape(-1, 2); le = np.repeat(lm, 6); oj = np.repeat(own[J][j], 6); dx, dy = (wd * dl[:, :1]).ravel(), (wd * dl[:, 1:]).ravel(); od = np.argsort(le, kind='stable'); Xe, le, oj, dx, dy = Xe[od], le[od], oj[od], dx[od], dy[od]
    ne_ = len(Xe); z0 = np.zeros(ne_); Sp.ARM = 'B0'; oe = Sp.Ops(tr, Xe, np.ones(ne_), le, np.full(ne_, -1), (z0, np.zeros((ne_, 2)), None, None), np.zeros((ne_, 2, 1)), np.zeros((ne_, 2, 2, 1))); Sp.ARM = arm; tr.box = bx; BW = np.zeros((n, 3 * nr))
    F2 = np.zeros((ne_, 2)); gr = [np.zeros((ne_, nr)) for _ in (0, 1)]; Sp._apply(oe.gp, oe.dp, oe.bp, oe.D, oe.Gx, HB, gr[0]); Sp._apply(oe.gp, oe.dp, oe.bp, oe.D, oe.Gy, HB, gr[1]); dH = np.where(Xe[:, 1:] < c0[None, :, 1], gr[0] * dx[:, None] + gr[1] * dy[:, None], 0.); area = np.zeros(nr)
    for b in range(nr):
        m = oj == b; F2[:] = 0; F2[m, 0] = -dy[m]; F2[m, 1] = dx[m]; r = np.zeros((nn, 2)); Sp._applyT(oe.gp, oe.dp, oe.bp, oe.D, oe.V, F2, r); BW[:nn, 3 * b + 2] = r[:, 0]; BW[nn:2 * nn, 3 * b + 2] = r[:, 1]; rx, ry = Xe[:, 0] - c0[b, 0], Xe[:, 1] - c0[b, 1]; area[b] = .5 * np.sum((rx * dy - ry * dx)[m])
        for e in range(nr): fe = dH[:, e] * m; BW[2 * nn + 2 * e, 3 * b] = BW[2 * nn + 2 * e + 1, 3 * b + 1] = -fe.sum(); BW[2 * nn + 2 * e, 3 * b + 2] = (fe * ry).sum(); BW[2 * nn + 2 * e + 1, 3 * b + 2] = -(fe * rx).sum()
    dg = np.zeros(n)
    for i in range(ne): D, R = loc(i); EL.append((D, np.linalg.qr(R, 'r') if len(R) > len(D) else R)); np.add.at(dg, D, (R * R).sum(0))
    dead = dg <= 0; lost = float(abs(BW[dead]).max()) if dead.any() else 0.; BW[dead] = 0
    # the three stress potentials without stress (two constants and the pressure's) are held by three nodes: one corner value of each field, one more of the first
    py = np.zeros(nn)
    for k in range(tr.K + 1): d = tr.node[tr.off[k]:tr.off[k + 1]]; m = d >= 0; py[d[m]] = tr.nxy[k][tr.nid[k][m], 1]
    al = np.flatnonzero(~dead[:nn]); a0 = al[np.argmin(py[al])]; a1 = al[np.argmax(py[al])]; b0 = al[~dead[nn + al]][0]; Z, info = qsolve(EL, n, BW, cell_centres(tr, o.gl), [a0, a1, nn + b0], C['regq']); EL.clear(); CC = np.zeros((3 * nr,) * 2)
    for i in range(ne): D, R = loc(i); e = R @ Z[D]; CC += e.T @ e
    WW = Z.T @ BW; dc = 1 / np.sqrt(np.diag(CC)); T = dc[:, None] * np.linalg.lstsq(dc[:, None] * CC * dc, dc[:, None] * WW, rcond=1e-13)[0]            # the best mixture of the solved stresses; any T is valid
    RL = WW.T @ T + T.T @ WW - T.T @ CC @ T; RL[np.arange(2, 3 * nr, 3), np.arange(2, 3 * nr, 3)] += 2 * mu * area; return .5 * (RL + RL.T), dict(info, rounds=rounds, points=N, leaves=ne, lost=lost, area=area.tolist(), wet=float(W.sum()), parts=len(P), perbox=most, gap=float(np.abs(1 - np.diag(CC) / np.diag(WW)).max())), dict(ops=o, Z=Z)


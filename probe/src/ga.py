"""Plane geometry for a cut-lattice Stokes test: bodies, order-3 jets of surface integrals, curved quadrature patches."""
import numpy as np
import numba as nb
IJ = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
_K = {p: k for k, p in enumerate(IJ)}
_M = np.array([(a, b, _K[(IJ[a][0] + IJ[b][0], IJ[a][1] + IJ[b][1])]) for a in range(10) for b in range(10) if sum(IJ[a]) + sum(IJ[b]) <= 3])


@nb.njit(cache=False)
def _mul(a, b, M):
    n = a.shape[1]; c = np.zeros((10, n))
    for k in range(M.shape[0]):
        i, j, l = M[k]
        for q in range(n): c[l, q] += a[i, q] * b[j, q]
    return c


def mul(a, b): return _mul(a, b, _M)


def comp(a, c0, c1, c2, c3):
    """f(a) from the Taylor numbers of f at a[0]."""
    d = a.copy(); d[0] = 0; d2 = mul(d, d); r = c1 * d + c2 * d2 + c3 * mul(d2, d); r[0] = c0
    return r


def inv(a): v = 1 / a[0]; return comp(a, v, -v**2, v**3, -v**4)


def const(v, n): r = np.zeros((10, n)); r[0] = v; return r


def dx(a):
    r = np.zeros_like(a)
    for k, (i, j) in enumerate(IJ):
        if i: r[_K[(i - 1, j)]] += i * a[k]
    return r


def dy(a):
    r = np.zeros_like(a)
    for k, (i, j) in enumerate(IJ):
        if j: r[_K[(i, j - 1)]] += j * a[k]
    return r


def lin(v, gx, gy): r = np.zeros((10, len(v))); r[0] = v; r[1] = gx; r[2] = gy; return r


def _atan(a): x = a[0]; q = 1 / (1 + x * x); return comp(a, np.arctan(x), q, -x * q * q, (3 * x * x - 1) * q**3 / 3)


def segphi(a, b, x, y):
    """jet of (1/pi) int ds / r^2 over the segment a-b"""
    L2 = (b[0] - a[0])**2 + (b[1] - a[1])**2; L = np.sqrt(L2)
    Ax, Ay, Bx, By = a[0] - x, a[1] - y, b[0] - x, b[1] - y
    cr = Ax * By - Ay * Bx; g = np.where(cr < 0, -1., 1.)
    c = lin(cr * g, (Ay - By) * g, (Bx - Ax) * g)              # |A x B|, linear in the point
    C = lin(Ax * Bx + Ay * By, -(Ax + Bx), -(Ay + By)); C[3] = 1; C[5] = 1
    r = np.zeros_like(c); m = (C[0] > 0) & (c[0] < .3 * C[0])
    if m.any():
        Ci = inv(C[:, m]); t = mul(c[:, m], Ci); t = mul(t, t); t0 = t[0]; k = np.arange(0, 26)[:, None]
        co = (-1.)**k / (2 * k + 1); T = [np.zeros_like(t0) for _ in range(4)]
        for d in range(4):
            f = np.ones((26, 1))
            for e in range(d): f = f * (k - e) / (e + 1)
            T[d] = (co[d:] * f[d:] * t0[None]**(k[d:] - d)).sum(0)
        r[:, m] = mul(Ci, comp(t, *T))
    m = ~m
    if m.any():
        cc, CC = c[:, m], C[:, m]; th = np.zeros_like(cc); s = cc[0] >= np.abs(CC[0])
        if s.any(): th[:, s] = -_atan(mul(CC[:, s], inv(cc[:, s]))); th[0, s] += np.pi / 2
        s = ~s
        if s.any(): th[:, s] = _atan(mul(cc[:, s], inv(CC[:, s]))); th[0, s] += np.where(CC[0, s] < 0, np.pi, 0)
        r[:, m] = mul(th, inv(cc))
    return r * L / np.pi


class Disc:
    def __init__(s, c, R): s.c = np.array(c, float); s.R = float(R); s.V = np.zeros((0, 2))
    def phi(s, x, y):
        X, Y = x - s.c[0], y - s.c[1]; r = np.hypot(X, Y)
        q = lin((r - s.R) * (r + s.R), 2 * X, 2 * Y); q[3] = 1; q[5] = 1
        return 2 * s.R * inv(q)
    def xb(s): return [s.c[0] - s.R, s.c[0], s.c[0] + s.R]
    def cross(s, Y): d = s.R**2 - (Y - s.c[1])**2; return [s.c[0] - d**.5, s.c[0] + d**.5] if d > 0 else []
    def span(s, x):
        d = s.R**2 - (x - s.c[0])**2
        if d <= 0: return None
        d = d**.5; return s.c[1] - d, s.c[1] + d, (1, s.c[0], s.c[1], s.R, -1.), (1, s.c[0], s.c[1], s.R, 1.)
    def moved(s, d, a=0.): return Disc(s.c + d, s.R)


class Poly:
    """convex polygon, corners counter-clockwise, centre c for its turning"""
    def __init__(s, V, c=None): s.V = np.array(V, float); s.c = s.V.mean(0) if c is None else np.array(c, float); s.n = len(s.V)
    def phi(s, x, y): return sum(segphi(s.V[k], s.V[(k + 1) % s.n], x, y) for k in range(s.n))
    def xb(s): return list(s.V[:, 0])
    def cross(s, Y):
        o = []
        for k in range(s.n):
            a, b = s.V[k], s.V[(k + 1) % s.n]
            if (a[1] - Y) * (b[1] - Y) < 0: o.append(a[0] + (Y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]))
        return o
    def span(s, x):
        o = []
        for k in range(s.n):
            a, b = s.V[k], s.V[(k + 1) % s.n]
            if (a[0] - x) * (b[0] - x) < 0: m = (b[1] - a[1]) / (b[0] - a[0]); o.append((a[1] + m * (x - a[0]), (0, a[0], a[1], m, 0.)))
        if len(o) < 2: return None
        o.sort(key=lambda q: q[0]); return o[0][0], o[-1][0], o[0][1], o[-1][1]
    def moved(s, d, a=0.):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); return Poly((s.V - s.c) @ R.T + s.c + d, s.c + d)


def box(c, a, b, ang=0.):
    p = np.array([(-a, -b), (a, -b), (a, b), (-a, b)], float) / 2; R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return Poly(p @ R.T + c, c)


class Seg:
    """a side of the outer box: no inside"""
    def __init__(s, a, b): s.a, s.b = np.array(a, float), np.array(b, float); s.V = np.array([a, b], float); s.c = s.V.mean(0)
    def phi(s, x, y): return segphi(s.a, s.b, x, y)


class Scene:
    """names: list of (list of shapes, moving?) ; L = size of the outer box; the box's sides are shapes too"""
    def __init__(s, L, names, walls='four'):
        s.L = L; a, b = L; S = [Seg((0, 0), (a, 0)), Seg((a, 0), (a, b)), Seg((a, b), (0, b)), Seg((0, b), (0, 0))]
        s.mov = [n for n in names if n[1]]; isl = [n for n in names if not n[1] and len(n) > 2]; fix = [n for n in names if not n[1] and len(n) < 3]; s.ni = len(isl)
        if walls == 'one': s.names = s.mov + isl + [(S + [q for n in fix for q in n[0]], False)]
        else: s.names = s.mov + isl + [([q], False) for q in S] + fix
        s.solid = [q for n in names for q in n[0]]; s.V = np.concatenate([q.V for n in s.names for q in n[0] if len(q.V)])
        s.nm = len(s.mov)
    def phis(s, x, y): return [sum(q.phi(x, y) for q in n[0]) for n in s.names]
    def moved(s, D): 
        """D: a list of (dx, dy, da) for each moving name"""
        c = object.__new__(Scene); c.__dict__.update(s.__dict__); c.mov = [([q.moved(np.array(d[:2]), d[2]) for q in n[0]], True) for n, d in zip(s.mov, D)]
        c.names = c.mov + s.names[s.nm:]; fx = [q for n in s.names[s.nm:] for q in n[0] if not isinstance(q, Seg)]
        c.solid = [q for n in c.mov for q in n[0]] + fx; c.V = np.concatenate([q.V for n in c.names for q in n[0] if len(q.V)]); return c


def curve(P, x, dxt):
    """height and its t-slope on curves P (…,5) at x"""
    k, a, b, c, d = np.moveaxis(P, -1, 0)
    yl = b + c * (x - a); sl = c
    with np.errstate(all='ignore'):
        s = np.where(x < a, x - (a - c), (a + c) - x); s = np.maximum(s, 1e-300); q = np.sqrt(s * (2 * np.abs(c) - s)); yc = b + d * q; sc = -d * (x - a) / q
    return np.where(k > 0, yc, yl), np.where(k > 0, sc, sl) * dxt


class Patches:
    """x = map(t), y = lower + e (upper - lower); arrays over patches"""
    def pts(s, a, b, i=slice(None)):
        """a, b local in [-1, 1]; returns x, y, x_t, y_t, y_e (t, e in patch-local units of [-1, 1])"""
        t0, t1, e0, e1 = (q[i][:, None] for q in (s.t0, s.t1, s.e0, s.e1)); x0, x1, m = s.x0[i][:, None], s.x1[i][:, None], s.m[i][:, None]
        t = t0 + (t1 - t0) * (a + 1) / 2; e = e0 + (e1 - e0) * (b + 1) / 2; L = x1 - x0
        x = np.where(m == 0, x0 + L * t, np.where(m == 1, x0 + L * t * t, x1 - L * (1 - t)**2)); xt = np.where(m == 0, L, np.where(m == 1, 2 * L * t, 2 * L * (1 - t)))
        lo, ls = curve(s.lo[i][:, None, :], x, xt); hi, hs = curve(s.hi[i][:, None, :], x, xt)
        jt, je = (t1 - t0) / 2, (e1 - e0) / 2
        return x, lo + e * (hi - lo), xt * jt, (ls + e * (hs - ls)) * jt, (hi - lo) * je


def pieces(sc, X, Y):
    """cut every cell of the lattice lines X, Y by the bodies: pieces with a lower and an upper curve"""
    P = []; join = []; Lx, Ly = sc.L; ext = set()
    B = set([0., Lx]) | set(x for x in X if 0 < x < Lx)
    for q in sc.solid:
        B |= set(q.xb())
        if isinstance(q, Disc): ext |= {q.c[0] - q.R, q.c[0] + q.R}
        for y in list(Y) + [0, Ly]: B |= set(q.cross(y))
    B = np.array(sorted(b for b in B if 0 <= b <= Lx)); keep = [B[0]]
    pri = ext | set(X)
    for b in B[1:]:
        if b - keep[-1] > 1e-12: keep.append(b)
        elif b in pri: keep[-1] = b
    B2 = [keep[0]]
    for b in keep[1:]:
        if b in ext and B2[-1] in ext: B2.append((b + B2[-1]) / 2)
        B2.append(b)
    Yin = np.array([y for y in Y if 0 < y < Ly])
    for x0, x1 in zip(B2[:-1], B2[1:]):
        xm = (x0 + x1) / 2; i = np.searchsorted(X, xm) - 1; m = 1 if x0 in ext else 2 if x1 in ext else 0
        S = sorted([z for z in (q.span(xm) for q in sc.solid) if z is not None], key=lambda z: z[0])
        lo = (0., (0, 0., 0., 0., 0.)); G = []
        for z in S: G.append((lo[0], z[0], lo[1], z[2])); lo = (z[1], z[3])
        G.append((lo[0], Ly, lo[1], (0, 0., Ly, 0., 0.)))
        for a, b, ca, cb in G:
            if b - a < 1e-14: continue
            ys = Yin[(Yin > a) & (Yin < b)]; cs = [ca] + [(0, 0., y, 0., 0.) for y in ys] + [cb]; vs = [a] + list(ys) + [b]
            for k in range(len(cs) - 1):
                P.append((x0, x1, m, i, np.searchsorted(Y, (vs[k] + vs[k + 1]) / 2) - 1, cs[k], cs[k + 1]))
                if k: join.append((len(P) - 2, len(P) - 1))
    return P, join


def cover(sc, X, Y, tau=.6, vfl=.01, depth=16, hmin=1e-3):
    """patches fine enough for the film scale G and for the corners"""
    P, join = pieces(sc, X, Y); p = Patches(); n = len(P)
    p.x0, p.x1 = np.array([q[0] for q in P]), np.array([q[1] for q in P]); p.m = np.array([q[2] for q in P]); p.ci = np.array([q[3] for q in P]); p.cj = np.array([q[4] for q in P])
    p.lo, p.hi = np.array([q[5] for q in P], float), np.array([q[6] for q in P], float)
    p.t0, p.t1, p.e0, p.e1 = np.zeros(n), np.ones(n), np.zeros(n), np.ones(n); p.par = np.arange(n); p.join = join
    act = np.arange(n); g = np.array([-.995, -.7, -.35, 0, .35, .7, .995]); a, b = [q.ravel() for q in np.meshgrid(g, g, indexing='ij')]; V = sc.V
    for it in range(depth):
        if not len(act): break
        x, y, xt, yt, ye = p.pts(a, b, act); sh = x.shape; F = [0 * x for _ in sc.names]
        ph = [q[0].reshape(sh) for q in sc.phis(x.ravel(), y.ravel())]; S = sum(ph); iG = sum(q * (S - q) for q in ph) / 2 / S
        l = np.log(iG + .01).reshape(-1, 7, 7); vt = np.ptp(l, axis=1).max(1); ve = np.ptp(l, axis=2).max(1)
        lt = 2 * np.hypot(xt, yt).max(1); le = 2 * np.abs(ye).max(1); big = np.maximum(lt, le)
        dv = np.full(len(act), 1e9)
        for v in V: dv = np.minimum(dv, np.hypot(x - v[0], y - v[1]).min(1))
        floor = np.minimum(vfl / iG.max(1), hmin * 10); near = (dv < .7 * big) & (big > floor)
        st = ((vt > tau) & (lt > hmin * .1)) | (near & (lt >= .5 * le)); se = ((ve > tau) & (le > hmin * .1)) | (near & (le >= .5 * lt))
        new = []
        for f, u, v in ((st, 't0', 't1'), (se, 'e0', 'e1')):
            j = act[f]
            if it and len(new): j = np.concatenate([j] + [q[1][f[np.searchsorted(act, q[0])]] for q in new])
            elif len(new): j = np.concatenate([j] + [q[1][f[np.searchsorted(act, q[0])]] for q in new])
            if not len(j): continue
            N = len(p.t0); mid = (getattr(p, u)[j] + getattr(p, v)[j]) / 2
            for k in ('x0', 'x1', 'm', 'ci', 'cj', 'lo', 'hi', 't0', 't1', 'e0', 'e1', 'par'): q = getattr(p, k); setattr(p, k, np.concatenate([q, q[j]]))
            jn = np.arange(N, N + len(j)); getattr(p, v)[j] = mid; getattr(p, u)[jn] = mid
            if u == 't0': new.append((j, jn))
            else: new.append((None, jn)); ej = j
        ch = [act[st | se]] + [q[1] for q in new]; act = np.unique(np.concatenate(ch)) if len(ch) else act[:0]
    p.n = len(p.t0); return p


def overlap(L, R):
    """pairs of intervals (id, a, b) that overlap, with the overlap"""
    o = []
    for i, a, b in L:
        for j, c, d in R:
            lo, hi = max(a, c), min(b, d)
            if hi - lo > 1e-13 * max(1e-3, b - a): o.append((i, j, lo, hi))
    return o


def faces(p):
    """inner faces: vertical (x equal; range in y) and horizontal (same piece, e equal; range in t)"""
    from collections import defaultdict
    V = defaultdict(lambda: ([], [])); H = defaultdict(lambda: ([], [])); one = np.array([-1., 1.])
    xl = [p.pts(np.full(2, s), one) for s in (-1., 1.)]
    Lx = np.where(p.t0 == 0, p.x0, xl[0][0][:, 0]); Rx = np.where(p.t1 == 1, p.x1, xl[1][0][:, 0])
    for k in range(p.n):
        V[Lx[k]][1].append((k, xl[0][1][k, 0], xl[0][1][k, 1])); V[Rx[k]][0].append((k, xl[1][1][k, 0], xl[1][1][k, 1]))
        H[(p.par[k], p.e0[k])][1].append((k, p.t0[k], p.t1[k])); H[(p.par[k], p.e1[k])][0].append((k, p.t0[k], p.t1[k]))
    v = [q for a, b in V.values() if a and b for q in overlap(a, b)]; h = [q for a, b in H.values() if a and b for q in overlap(a, b)]
    return v, h


def label(n, pairs):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    if not len(pairs): return np.arange(n)
    a = np.array(pairs); return connected_components(sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n)), directed=False)[1]

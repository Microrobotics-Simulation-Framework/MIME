"""shapes.py: a disc and a square, each with: distance-like function (Taylor), own functions, normals for the sums."""
import os, numpy as np
from taylor import T, where
KN = np.array([0, .03, .09, .2, .32, .45])           # own cells away from a smooth surface, level 1
KC = np.array([0, .003, .01, .03, .09, .2, .32, .45, .66])  # and from a sharp body's sides
if os.environ.get('TIP'): KC = np.r_[0, .0003, .001, KC[1:]]      # two more cells towards a corner
KI = np.array([0, .003, .01, .03, .09, .2, .35, .6])
if os.environ.get('TIP'): KI = np.r_[0, .0003, .001, KI[1:]]
def upto(k, L):
    """the same cells, growing outward to a thicker layer (or as they are)."""
    if L <= k[-1] + 1e-9: return np.r_[k[k < L - 1e-9], L]
    k = np.array(k[:-1]); d = k[-1] - k[-2]; n = 1
    while sum(d * 1.45**i for i in range(1, n + 1)) < L - k[-1]: n += 1
    e = np.cumsum(d * 1.45**np.arange(1, n + 1)); return np.r_[k, k[-1] + e * (L - k[-1]) / e[-1]]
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

class Disc:
    def __init__(s, c, R, lev, nth, ang=0.0, L=.45):
        s.c = np.array(c, float); s.R = R; s.nth = nth << lev; s.ang = ang; s.L = L; s.lev = lev
        kr = bis(upto(KN, L), lev); s.kr = R + kr; s.tr = np.r_[[R] * 3, s.kr, [R + L] * 3]; s.nr = len(s.tr) - 4 - 2; s.n = s.nth * s.nr
        s.hmin = min(kr[1], 2 * np.pi * R / s.nth)
    def dist(s, x, y): return ((x - s.c[0]) * (x - s.c[0]) + (y - s.c[1]) * (y - s.c[1])).sqrt() - s.R
    def funcs(s, X):
        """own functions near the points X: index (-1: none), values."""
        d = X - s.c; r2 = (d**2).sum(1); r = np.sqrt(r2); th = np.mod(np.arctan2(d[:, 1], d[:, 0]) - s.ang, 2 * np.pi); h = 2 * np.pi / s.nth
        i0 = np.minimum((th / h).astype(int), s.nth - 1); w = th / h - i0
        N = np.stack([(1 - w)**3, 3 * w**3 - 6 * w**2 + 4, -3 * w**3 + 3 * w**2 + 3 * w + 1, w**3], 1) / 6
        N1 = np.stack([-3 * (1 - w)**2, 9 * w**2 - 12 * w, -9 * w**2 + 6 * w + 3, 3 * w**2], 1) / 6 / h
        N2 = np.stack([6 * (1 - w), 18 * w - 12, -18 * w + 6, 6 * w], 1) / 6 / h**2
        ins = (r < s.R + s.L); rr = np.clip(r, s.R, s.R + s.L); j0, M, M1, M2 = bspl(s.tr, rr)
        dx, dy = d.T
        gt = (-dy / r2, dx / r2); gr = (dx / r, dy / r)
        Ht = (2 * dx * dy / r2**2, (dy * dy - dx * dx) / r2**2, -2 * dx * dy / r2**2); Hr = (dy * dy / r**3, -dx * dy / r**3, dx * dx / r**3)
        V = tens(N, (N1, N2), M, (M1, M2), gt, gr, Ht, Hr)
        I = np.mod(i0[:, None] + np.arange(-1, 3), s.nth); J = j0[:, None] + np.arange(4) - 2
        K = (I[:, :, None] * s.nr + J[:, None, :]); K = np.where((J[:, None, :] >= 0) & ins[:, None, None], K, -1).reshape(len(X), 16)
        return K, V
    def rays(s, o, hmax, ng):
        """normals for the sums: foot points, directions, weight per length at distance d = w (1 + kap d). o: the partner disc or None."""
        h = 2 * np.pi / s.nth; b = np.arange(s.nth) * h + s.ang
        if o is not None:
            v = o.c - s.c; l = np.hypot(*v); t0 = np.arctan2(v[1], v[0]); g = l - s.R - o.R
            film = .5 * np.sqrt(g * s.R * o.R / (s.R + o.R)) / s.R
            b = np.r_[b, t0, near(t0, film, 1.6, 2.)]
            if np.sqrt(l * l - o.R**2) < s.R + s.L: be = np.arcsin(o.R / l); b = np.r_[b, near(t0 + be, 1e-5, .3, 4.), near(t0 - be, 1e-5, .3, 4.), t0 + be, t0 - be]
        b = np.sort(np.mod(b, 2 * np.pi)); b = np.r_[b, b[0] + 2 * np.pi]
        th, w = gauss(split(b, hmax / s.R), ng); n = np.stack([np.cos(th), np.sin(th)], 1)
        return s.c + s.R * n, n, w * s.R, np.full(len(w), 1 / s.R)
    def inside(s, X): return ((X - s.c)**2).sum(1) < s.R**2
    def knots(s): return s.kr - s.R

def near(z, d, far, q):
    """breaks on both sides of z at distances d, qd, q^2 d ... up to far."""
    m = d * q**np.arange(max(1, int(np.ceil(np.log(far / d) / np.log(q))))); return np.r_[z - m, z + m]
def split(b, hmax):
    out = [b[:1]]
    for a, c in zip(b[:-1], b[1:]):
        if c - a < 1e-13: continue
        m = int(np.ceil((c - a) / hmax - 1e-9)); out.append(a + (c - a) * np.arange(1, m + 1) / m)
    return np.concatenate(out)
def gauss(b, ng):
    x, w = np.polynomial.legendre.leggauss(ng); l = np.diff(b)
    return (b[:-1, None] + l[:, None] * (x + 1) / 2).ravel(), (l[:, None] * w / 2).ravel()

class Box:
    """2a by 2b, turned by ang. Own functions: a lattice of straight lines in its own frame, two equal lines on each side."""
    def __init__(s, c, a, b, lev, ang, L=.66, true=False):
        s.c = np.array(c, float); s.a = a; s.ang = ang; s.L = L; s.lev = lev; s.true = true
        s.b = b; o = bis(KC, lev); s.half = o; s.ax = []
        for h in (a, b):
            i = np.r_[KI[KI < .75 * h], h]                                                 # own cells along a side, fine at both corners
            i = bis(i, lev); k = np.r_[-h - o[::-1], -h + i, h - i[::-1][1:], h + o]; s.ax.append(np.r_[[k[0]] * 3, k, [k[-1]] * 3])   # -h and h twice: double lines
        inn = [(t[:-4] < h - 1e-12) & (t[4:] > -h + 1e-12) for t, h in zip(s.ax, (a, b))]                                 # overlaps the body's span
        ok = ~(inn[0][:, None] & inn[1][None, :]); s.num = np.full(ok.shape, -1); s.num[ok] = np.arange(ok.sum()); s.n = int(ok.sum())
        s.hmin = o[1]; s.R0 = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    def loc(s, X): return (X - s.c) @ s.R0.T
    def dist(s, x, y):
        c0, s0 = np.cos(s.ang), np.sin(s.ang); u = (x - s.c[0]) * c0 + (y - s.c[1]) * s0; v = (y - s.c[1]) * c0 - (x - s.c[0]) * s0; a, b = s.a, s.b
        if s.true:                          # the plain distance: curvature jumps on the normals at a corner
            p = where(u.c[0] >= 0, u, -u) - a; q = where(v.c[0] >= 0, v, -v) - b; P = p.c[0]; Q = q.c[0]
            sq = p * p + q * q; sq.c[0] = np.maximum(sq.c[0], 1e-300)
            return where((P > 0) & (Q > 0), sq.sqrt(), where(P > Q, p, q))
        tot = 0
        for p, q, e in ((v - b, u, a), (v + b, u, a), (u - a, v, b), (u + a, v, b)):
            s1 = -e - q; s2 = e - q; pp = p * p; r1 = (pp + s1 * s1).sqrt(); r2 = (pp + s2 * s2).sqrt()
            mid = (s1.c[0] < 0) & (s2.c[0] > 0)
            pd = T(np.where(mid, pp.c, 0)); pd.c[0] = np.where(mid, pp.c[0], 1.0)
            A = (s2 * r2.inv() - s1 * r1.inv()) * pd.inv()
            den = s2 * r1 + s1 * r2; den = T(np.where(mid, 0, den.c)); den.c[0] = np.where(mid, 1.0, den.c[0])
            B = (s2 * s2 - s1 * s1) * (r1 * r2 * den).inv()
            tot = tot + where(mid, A, B)
        return (tot * .5).pow(-.5)
    def funcs(s, X):
        U = s.loc(X); e = np.array([s.a, s.b]) + s.L; ins = (np.abs(U) < e).all(1); W = np.clip(U, -e, e)
        i0, N, N1, N2 = bspl(s.ax[0], W[:, 0]); j0, M, M1, M2 = bspl(s.ax[1], W[:, 1]); one = np.ones(len(X)); z = 0 * one
        V = tens(N, (N1, N2), M, (M1, M2), (s.R0[0, 0] * one, s.R0[0, 1] * one), (s.R0[1, 0] * one, s.R0[1, 1] * one), (z, z, z), (z, z, z))
        K = s.num[i0[:, None, None] + np.arange(4)[None, :, None], j0[:, None, None] + np.arange(4)[None, None, :]]
        return np.where(ins[:, None, None], K, -1).reshape(len(X), 16), V
    def rays(s, o, hmax, ng):
        """each side's normals, and a quarter fan at each corner."""
        F, N, W, C = [], [], [], []
        g = np.r_[0, (np.pi / 4) * 2.0**-np.arange(8 + s.lev, -1, -1)]; g = np.unique(np.r_[g, np.pi / 2 - g]); q2 = np.pi / 2
        for m in range(4):
            a, h, ax = (s.a, s.b, s.ax[1]) if m % 2 == 0 else (s.b, s.a, s.ax[0]); k = np.unique(np.round(ax[(ax > -h - 1e-12) & (ax < h + 1e-12)], 14))   # wall at a, side from -h to h
            q = m * q2; R = np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]]); b = k; e = g
            if o is not None:
                p = s.loc(o.c[None])[0] @ R                    # the disc's centre in this side's frame (normal = +x)
                f = .5 * np.sqrt(max(p[0] - a - o.R, 1e-4) * o.R)
                b = np.r_[b, p[1], near(p[1], f, .6, 2.)]
                for z in (p[1] - o.R, p[1] + o.R): b = np.r_[b, z, near(z, 1e-5, .3, 4.)]
                v = p - [a, h]; l = np.hypot(*v); t0 = np.arctan2(v[1], v[0]); be = np.arcsin(min(o.R / l, 1.)); e = np.r_[e, t0, near(t0, .5 * np.sqrt(max(l - o.R, 1e-4)), .8, 2.)]
                for z in (t0 - be, t0 + be): e = np.r_[e, z, near(z, 1e-5, .3, 4.)]
            b = np.sort(b[(b >= -h) & (b <= h)]); e = np.sort(e[(e >= 0) & (e <= q2)])
            t, w = gauss(split(b, hmax), ng); F.append(np.stack([a + 0 * t, t], 1) @ R.T); N.append(np.tile([1., 0], (len(t), 1)) @ R.T); W.append(w); C.append(0 * w)
            t, w = gauss(split(e, 4 * hmax), ng)
            F.append(np.tile([a, h], (len(t), 1)) @ R.T); N.append(np.stack([np.cos(t), np.sin(t)], 1) @ R.T); W.append(w); C.append(np.full(len(w), np.inf))
        F = np.concatenate(F); N = np.concatenate(N); return s.c + F @ s.R0, N @ s.R0, np.concatenate(W), np.concatenate(C)
    def inside(s, X): return (np.abs(s.loc(X)) < [s.a, s.b]).all(1)
    def knots(s): return s.half

class Star:
    """any outline of straight sides seen whole from its middle c. Own functions N(angle about c) x M(D), D the smooth distance: one grid for every outline."""
    def __init__(s, P, c, lev, L=.45, true=False):
        s.P = P; s.c = np.array(c, float); s.L = L; s.lev = lev; s.true = true; n = len(P); q = P - s.c; al = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); al = np.r_[al, al[0] + 2 * np.pi]; b = []
        for i in range(n):                                                    # along each side: distances from both corners as KI, seen as angles
            p, e = P[i], P[(i + 1) % n] - P[i]; l = np.hypot(*e); k = KI[KI < .75 * l / 2]; k = np.r_[k, l / 2]; k = np.r_[k, l - k[:-1][::-1]] / l
            z = p + k[:, None] * e - s.c; a = np.arctan2(z[:, 1], z[:, 0]); b.append(al[i] + np.mod(a - al[i] + 1e-9, 2 * np.pi)[:-1] - 1e-9)
        b = np.concatenate(b); s.b0 = b[0]; b = bis(np.r_[b, b[0] + 2 * np.pi], lev); s.nth = len(b) - 1; s.th = b
        s.angle = os.environ.get('ANGLE') == '1'; ln = np.array([np.hypot(*(q - p)) for p, q in s.segs()]); al = 2 * np.pi * np.r_[0, np.cumsum(ln)[:-1]] / ln.sum(); s.z = np.stack([np.cos(al), np.sin(al)], 1)
        if s.angle: s.ts = b
        else:                                                                 # own cells: angles of the foot at the same wall points
            w = []
            for i in range(n):
                l = ln[i]; k = KI[KI < .75 * l / 2]; k = np.r_[k, l / 2]; k = bis(np.r_[k, l - k[:-1][::-1]], lev)[:-1] / l; zz = s.z[i] + k[:, None] * (s.z[(i + 1) % n] - s.z[i]); w.append(np.mod(np.arctan2(zz[:, 1], zz[:, 0]) + 1e-12, 2 * np.pi) - 1e-12)
            w = np.concatenate(w); s.ts = np.r_[w, w[0] + 2 * np.pi]
        s.nts = len(s.ts) - 1; s.tt = np.r_[s.ts[-4:-1] - 2 * np.pi, s.ts, s.ts[1:4] + 2 * np.pi]
        kr = bis(KC[KC <= L + 1e-9] if L < .46 else upto(KC[KC < .46], L), lev); s.kr = kr; s.tr = np.r_[[0.] * 3, kr, [L] * 3]; s.nr = len(s.tr) - 6; s.n = s.nts * s.nr; s.hmin = kr[1]; s.rmin = s.rad(np.linspace(0, 6.3, 999)).min()
    def foot(s, x, y):
        """the smooth foot: the outline laid round a circle, averaged with the same 1/r^3 as the distance; its angle."""
        zx = zy = 0; n = len(s.P)
        for i, (p0, p1) in enumerate(s.segs()):
            I0, q, r1, r2, l = s.piece(p0, p1, x, y); I1 = (q * I0 + r1.inv() - r2.inv()) * (1 / l); a, b = s.z[i], s.z[(i + 1) % n]
            zx = zx + I0 * a[0] + I1 * (b[0] - a[0]); zy = zy + I0 * a[1] + I1 * (b[1] - a[1])
        t = np.arctan2(zy.c[0], zx.c[0]); c, d = T(zx.c * np.cos(t) + zy.c * np.sin(t)), T(zy.c * np.cos(t) - zx.c * np.sin(t)); o = 0 * t; return (d * c.inv()).f(t, o + 1, o, o - 2)
    def piece(s, p0, p1, x, y):
        e = p1 - p0; l = np.hypot(*e); e = e / l; q = (x - p0[0]) * e[0] + (y - p0[1]) * e[1]; p = (x - p0[0]) * e[1] - (y - p0[1]) * e[0]
        s1 = -q; s2 = l - q; pp = p * p; r1 = (pp + s1 * s1).sqrt(); r2 = (pp + s2 * s2).sqrt(); mid = (s1.c[0] < 0) & (s2.c[0] > 0)
        pd = T(np.where(mid, pp.c, 0)); pd.c[0] = np.where(mid, pp.c[0], 1.0); A = (s2 * r2.inv() - s1 * r1.inv()) * pd.inv()
        den = s2 * r1 + s1 * r2; den = T(np.where(mid, 0, den.c)); den.c[0] = np.where(mid, 1.0, den.c[0])
        return where(mid, A, (s2 * s2 - s1 * s1) * (r1 * r2 * den).inv()), q, r1, r2, l
    def segs(s): return [(s.P[i], s.P[(i + 1) % len(s.P)]) for i in range(len(s.P))]
    def dist(s, x, y):
        if s.true: return s.plain(x, y)
        tot = 0
        for p0, p1 in s.segs(): tot = tot + s.piece(p0, p1, x, y)[0]
        return (tot * .5).pow(-.5)
    def plain(s, x, y):
        best = None
        for p0, p1 in s.segs():
            e = p1 - p0; l = np.hypot(*e); e = e / l; q = (x - p0[0]) * e[0] + (y - p0[1]) * e[1]; p = (x - p0[0]) * e[1] - (y - p0[1]) * e[0]; v = q.c[0]
            f = lambda a, b: (lambda z: z.sqrt())((lambda z: (z.c.__setitem__(0, np.maximum(z.c[0], 1e-300)), z)[1])(a * a + b * b))
            d = where(v < 0, f(q, p), where(v > l, f(q - l, p), where(p.c[0] >= 0, p, -p))); best = d if best is None else where(d.c[0] < best.c[0], d, best)
        return best
    def funcs(s, X):
        x, y = T.xy(X); D = s.dist(x, y).d2()
        if s.angle:
            u, v = x - s.c[0], y - s.c[1]; t = np.arctan2(v.c[0], u.c[0]); c, d = u * np.cos(t) + v * np.sin(t), v * np.cos(t) - u * np.sin(t); o = 0 * t; A = (d * c.inv()).f(t, o + 1, o, o - 2).d2()
        else: A = s.foot(x, y).d2()
        th = s.ts[0] + np.mod(A[0] - s.ts[0], 2 * np.pi)
        i0, N, N1, N2 = bspl(s.tt, np.clip(th, s.ts[0], s.ts[-1] - 1e-15)); ins = D[0] < s.L; j0, M, M1, M2 = bspl(s.tr, np.clip(D[0], 0, s.L))
        V = tens(N, (N1, N2), M, (M1, M2), (A[1], A[2]), (D[1], D[2]), (A[3], A[4], A[5]), (D[3], D[4], D[5]))
        I = np.mod(i0[:, None] + np.arange(4), s.nts); J = j0[:, None] + np.arange(4) - 2; ok = (J >= 0) & ins[:, None]
        return np.where(ok[:, None, :], I[:, :, None] * s.nr + J[:, None, :], -1).reshape(len(X), 16), V
    def rays(s, o, hmax, ng):
        """straight lines from the middle, in the own cells' angles: no normals, no fans. Same formula as the disc's."""
        b = s.th[:-1]
        if o is not None:
            v = o.c - s.c; l = np.hypot(*v); t0 = np.arctan2(v[1], v[0]); rs = s.rad(np.array([t0]))[0]; g = max(l - rs - o.R, 1e-5); be = np.arcsin(o.R / l)
            b = np.r_[b, t0, near(t0, .5 * np.sqrt(g * .5) / rs, 1.6, 2.)]
            for z in (t0 - be, t0 + be): b = np.r_[b, z, near(z, 1e-5, .3, 4.)]
        b = np.sort(np.mod(b - s.b0, 2 * np.pi)) + s.b0; b = np.r_[b, b[0] + 2 * np.pi]
        th, w = gauss(split(b, hmax / s.rmin), ng); n = np.stack([np.cos(th), np.sin(th)], 1); r = s.rad(th); return s.c + r[:, None] * n, n, w * r, 1 / r
    def rad(s, th):
        """distance from the middle to the outline at angle th."""
        n = np.stack([np.cos(th), np.sin(th)], 1); r = np.full(len(th), np.inf)
        for p, q in s.segs():
            e = q - p; m = n[:, 0] * e[1] - n[:, 1] * e[0]; v = p - s.c; m = np.where(np.abs(m) < 1e-300, 1e-300, m); R = (v[0] * e[1] - v[1] * e[0]) / m; u = (v[0] * n[:, 1] - v[1] * n[:, 0]) / m
            r = np.where((u >= -1e-9) & (u <= 1 + 1e-9) & (R > 0), np.minimum(r, R), r)
        return r
    def inside(s, X):
        c = np.zeros(len(X), bool)
        for p, q in s.segs():
            m = (p[1] > X[:, 1]) != (q[1] > X[:, 1]); xx = p[0] + (X[:, 1] - p[1]) * (q[0] - p[0]) / (q[1] - p[1] if q[1] != p[1] else 1); c ^= m & (X[:, 0] < xx)
        return c
    def knots(s): return s.kr

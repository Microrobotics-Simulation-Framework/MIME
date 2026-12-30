"""shapes.py: a disc and a square, each with: distance-like function (Taylor), own functions, normals for the sums."""
import numpy as np
from taylor import T, where
KN = np.array([0, .03, .09, .2, .32, .45])           # own cells away from a smooth surface, level 1
KC = np.array([0, .003, .01, .03, .09, .2, .32, .45, .66])  # and from a sharp body's sides
KI = np.array([0, .003, .01, .03, .09, .2, .35, .6])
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
        kr = bis(KN, lev); s.kr = R + kr; s.tr = np.r_[[R] * 3, s.kr, [R + L] * 3]; s.nr = len(s.tr) - 4 - 2; s.n = s.nth * s.nr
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

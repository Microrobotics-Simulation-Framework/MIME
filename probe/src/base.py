"""cuts, points, face potentials and film shapes (copied from an earlier 2-D code; curl also returns the velocity)"""
import math, os
import numpy as np
from jet import T, var


def gl(n):
    x, w = np.polynomial.legendre.leggauss(n); return (x + 1) / 2, w / 2


def faces(polys, signs):
    F = []
    for q, (P, s) in enumerate(zip(polys, signs)):
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.hypot(*(b - a)); t = (b - a) / L; F.append((a, b, t, np.array([t[1], -t[0]]) * s, L, q))
    return F


def face_potential(f, X, Y):
    """1/2 int n.r / r^3 over one face, Taylor series"""
    (xa, ya), _, (tx, ty), (nx, ny), L, _ = f
    d = (X - xa) * nx + (Y - ya) * ny; t1 = (X * -1 + xa) * tx + (Y * -1 + ya) * ty; t2 = t1 + L
    i1 = (d * d + t1 * t1).pw(-.5); i2 = (d * d + t2 * t2).pw(-.5); m = t1.v * t2.v > 0; q = T(np.zeros_like(d.c), d.n)
    for on in (m, ~m):
        if not on.any(): continue
        c = lambda a: T(a.c[:, on], a.n)
        if on is m: v = c(d) * (c(t2) * c(t2) - c(t1) * c(t1)) * c(i1) * c(i2) * (c(t2) * c(i1).inv() + c(t1) * c(i2).inv()).inv()
        else: v = (c(t2) * c(i2) - c(t1) * c(i1)) * c(d).inv()
        q.c[:, on] = v.c
    return q * .5


WIN = [1.]


def panels(polys, signs, size, C, join=False):
    """faces cut into panels; matrix of c between them: 1 between closed curves that are not joined; on one curve (share that looks at each other) x a^2 / (a^2 + ell^2), a = way along the curve"""
    F = []; arc = []; tot = []
    for f in faces(polys, signs):
        a, b, t, n, L, q = f; k = max(1, math.ceil(L / size)) if size else 1; base = 0. if not F or F[-1][5] != q else arc[-1] + F[-1][4] / 2
        for i in range(k): F.append((a + (b - a) * (i / k), a + (b - a) * ((i + 1) / k), t, n, L / k, q)); arc.append(base + (i + .5) * L / k)
    N = len(F); P0 = np.array([f[0] for f in F]); P1 = np.array([f[1] for f in F]); nn = np.array([f[3] for f in F]); q = np.array([f[5] for f in F]); arc = np.array(arc); per = np.array([sum(f[4] for f in F if f[5] == c) for c in range(len(polys))])[q]
    h0 = np.einsum('ijk,ik->ij', P0[None] - P0[:, None], nn); h1 = np.einsum('ijk,ik->ij', P1[None] - P0[:, None], nn); lo = np.minimum(h0, h1); hi = np.maximum(h0, h1)
    fr = np.where(hi < 1e-12, 0., np.where(lo > -1e-12, 1., hi / np.maximum(hi - lo, 1e-300))); d = abs(arc[:, None] - arc[None]); d = np.minimum(d, per - d); same = q[:, None] == q[None]; two = (q[:, None] > 0) & (q[None] > 0) & ~same & join; d = np.where(two, 2., d); same = same | two
    return F, np.triu(np.where(same, fr * fr.T * d * d / (d * d + C * C), 1.), 1)


def _part(p, q):
    """share of a segment with end heights p, q that lies above 0"""
    if p < 1e-13 and q < 1e-13: return 0.
    if p > -1e-13 and q > -1e-13: return 1.
    return max(p, q) / abs(p - q)


MAXW = float(os.environ.get('MAXW', .5))


def points(A, nq, beta=0., g=1.):
    """tensor Gauss points of every piece: nq a side, fewer in pieces narrower than the gap g: nq + beta log2(width / g), at least 2"""
    xa, xb, la, lb, ha, hb = A.T; w = np.maximum(xb - xa, np.maximum(ha - la, hb - lb)); n = np.clip(np.round(nq + beta * np.log2(w / g)), 2, nq).astype(int); o = [[], [], [], []]
    for k in np.unique(n):
        m = np.flatnonzero(n == k); gx, gw = gl(k)
        for i in range(k):
            x = xa[m] + gx[i] * (xb - xa)[m]; l = la[m] + gx[i] * (lb - la)[m]; u = ha[m] + gx[i] * (hb - ha)[m]
            for j in range(k): o[0].append(x); o[1].append(l + gx[j] * (u - l)); o[2].append(gw[i] * gw[j] * (xb - xa)[m] * (u - l)); o[3].append(m)
    return [np.concatenate(q) for q in o]


BETA = float(os.environ.get('BETA', 0))


def curl(p):
    u = p.dy(); v = p.dx() * -1; r2 = 2 ** .5; return np.stack([r2 * u.dx().v, r2 * v.dy().v, u.dy().v + v.dx().v, u.v, v.v], -1)


def shapes(kind, S, mv, F, C, X, Y):
    """energy vectors of the lifts and curve numbers; value, slopes and second slopes of the shapes"""
    fp = [face_potential(f, X, Y) for f in F]; nb = len(S) + 1; Pb = [None] * nb
    for f, p in zip(F, fp): Pb[f[5]] = p if Pb[f[5]] is None else Pb[f[5]] + p
    Ph = Pb[0]
    for p in Pb[1:]: Ph = Ph + p
    W = Ph.inv(); s = [p * W for p in Pb]; H = [a * a * (3 - 2 * a) for a in s]; Hi = H[0]
    for a in H[1:]: Hi = Hi + a
    Hi = Hi.inv(); lift = []; num = []
    for b in range(nb - 1):
        B = (H[b + 1] * Hi).cut(2); num.append(curl(B))
        if b in mv:
            c = S[b].mean(0); xr, yr = X.cut(2) - c[0], Y.cut(2) - c[1]; lift += [curl(B * p) for p in (yr, xr * -1, (xr * xr + yr * yr) * -.5)]
    if kind == 'R':
        q = None
        for a in s: b_ = a * (1 - a); q = b_ if q is None else q + b_
        G = (q * Ph * .5).inv(); gx, gy = G.dx(), G.dy(); q = (gx * gx + gy * gy).cut(2); Tt = q * (q + 1).inv(); G = G.cut(2); one = G * 0 + 1; L = []
        for b in range(1, nb):
            f = Pb[b]; fx, fy = f.dx(), f.dy(); z = (fx * fx + fy * fy).pw(-.5); sc = s[b].cut(2); bub = sc * sc * (1 - sc) * (1 - sc)
            for t in (bub, bub * (2 * sc - 1), bub * Tt): L += [t, t * G * (fx * z * -1).cut(2), t * G * (fy * z * -1).cut(2)]
        return lift, num, L
    if kind in 'SNPQ':                                         # half of the double sum: sum_e Phi_e (C Phi)_e
        B = np.stack([p.c for p in fp]); D = np.tensordot(C, B, (1, 0))
        for i in range(len(fp)):
            if C[i].any(): t = fp[i] * T(D[i], fp[i].n); M = t if i == 0 else M + t
    elif kind in 'FfGgHh':
        M = None
        for i, j in zip(*np.nonzero(C)): t = fp[i] * fp[j] * C[i, j]; M = t if M is None else M + t
    elif kind == 'M':
        m = {}
        for f, p in zip(F, fp):
            a, b = f[3]
            for k, v in (('x', a), ('y', b), ('xx', a * a), ('yy', b * b), ('xy', 2 ** .5 * a * b)): m[k] = p * v if k not in m else m[k] + p * v
        M = (m['xx'] * m['xx'] + m['yy'] * m['yy'] + m['xy'] * m['xy'] - m['x'] * m['x'] - m['y'] * m['y']) * .25
    else:
        px, py = Ph.dx(), Ph.dy(); w2 = Ph.cut(px.n); w2 = w2 * w2; M = (w2 * w2 - px * px - py * py) * (w2 * .25 * 1).inv() * .0625
    K = M * W.cut(M.n); kx, ky = K.dx().cut(2), K.dy().cut(2); Wx, Wy = W.dx().cut(2), W.dy().cut(2); K = K.cut(2); W = W.cut(2); wk = W * K; b = wk * wk; g = W * wk; k2 = K * K; D = (k2 * k2 + kx * kx + ky * ky).inv(); Tt = (kx * kx + ky * ky) * D; e = b * K * k2 * D * -1 * K.inv() if False else W * W * K * k2 * D * -1; w = W * W; k = b * K
    if kind == 'Q': o = k2 * WIN[0] ** 2; o = o * o; o = o * (o + 1).inv(); b = b * o; g = g * o; k = k * o; e = e * o
    return lift, num, [b, b * Wx, b * Wy, b * Tt, g, g * Wx, g * Wy, e * kx, e * ky, w, b * Tt * Wx, b * Tt * Wy, g * Tt * Wx, g * Tt * Wy, k, k * Wx, k * Wy, g * Tt, w * Wx, w * Wy] + [q * v for q in (b, g) for v in (Wx * Wx, Wx * Wy, Wy * Wy)]



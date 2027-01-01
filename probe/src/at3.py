"""Slow flow (or one step from rest) round balls and eggs, with or without a wall z = 0. u = curl A,
A = sum_b [w_b (S_b + grad phi_b) + g_b T_b] + (1 - sum w_b) T_0. T_b, phi_b: split cubics on straight tetrahedra; T_0: cubic splines.
Sums: rays from each body's middle, cut at every plane of every small tetrahedron they cross. Answer: table of forces by told motions."""
import numpy as np, sys, time, json, argparse
from scipy.linalg import cho_factor, cho_solve
from scipy.interpolate import BSpline, PPoly
from wf import WF, SUB
import chol
I3 = np.eye(3); LC = np.zeros((3, 3, 3))
for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): LC[i, j, k] = 1; LC[i, k, j] = -1

class J:                                            # value, slope, second slope
    def __init__(s, v, g, h): s.v, s.g, s.h = v, g, h
    def __add__(a, b): return J(a.v + b.v, a.g + b.g, a.h + b.h) if isinstance(b, J) else J(a.v + b, a.g, a.h)
    __radd__ = __add__
    def __neg__(a): return J(-a.v, -a.g, -a.h)
    def __sub__(a, b): return a + (-b)
    def __rsub__(a, b): return (-a) + b
    def __mul__(a, b):
        if not isinstance(b, J): return J(a.v * b, a.g * b, a.h * b)
        c = a.g[:, :, None] * b.g[:, None, :]
        return J(a.v * b.v, a.v[:, None] * b.g + b.v[:, None] * a.g, a.v[:, None, None] * b.h + b.v[:, None, None] * a.h + c + c.transpose(0, 2, 1))
    __rmul__ = __mul__
    def f(a, v, d, e): return J(v, d[:, None] * a.g, d[:, None, None] * a.h + e[:, None, None] * a.g[:, :, None] * a.g[:, None, :])
    def inv(a): return a.f(1 / a.v, -1 / a.v ** 2, 2 / a.v ** 3)
    def __truediv__(a, b): return a * b.inv()
def h3(t): return t.f(3 * t.v ** 2 - 2 * t.v ** 3, 6 * t.v - 6 * t.v ** 2, 6 - 12 * t.v)
def h5(t): v = t.v; return t.f(v ** 3 * (10 - 15 * v + 6 * v * v), 30 * v * v * (1 - v) ** 2, 60 * v * (1 - v) * (1 - 2 * v))

def rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])

def octa(n):
    V = {}; F = []; P = []
    def vid(p):
        k = tuple(p)
        if k not in V: V[k] = len(P); P.append(np.array(p, float))
        return V[k]
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                q = lambda i, j: (sx * i, sy * j, sz * (n - i - j))
                for i in range(n):
                    for j in range(n - i):
                        F.append([vid(q(i, j)), vid(q(i + 1, j)), vid(q(i, j + 1))])
                        if i + j < n - 1: F.append([vid(q(i + 1, j)), vid(q(i + 1, j + 1)), vid(q(i, j + 1))])
    P = np.array(P) / n
    a = np.sign(P) * np.sin(np.abs(P) * np.pi / 2)          # more even facets
    return a / np.linalg.norm(a, axis=1)[:, None], np.array(F)

class Body:
    def __init__(s, c, ax=(1, 1, 1), Q=I3, n=3, layers=(.25,), b=(.15, .6), turn=0, bad=0., Df=None):
        s.c = np.array(c, float); s.a = np.array(ax, float); s.Q = np.array(Q, float); s.b = b; s.ball = len(set(ax)) == 1
        V, F = octa(n); V = V @ rot(np.random.default_rng(turn)).T; nv = len(V)
        y = V * s.a if s.ball else V / np.linalg.norm(V / s.a, axis=1)[:, None]
        nr = y / s.a ** 2; nr /= np.linalg.norm(nr, axis=1)[:, None]
        out = b[1]
        for _ in range(60):                                  # rim far enough out
            Z = y + out * nr; mid = np.concatenate([Z[F].mean(1)] + [.5 * (Z[F[:, i]] + Z[F[:, (i + 1) % 3]]) for i in range(3)])
            m = s.dist(s.c + mid @ s.Q.T).v.min()
            if m > b[1] + .005: break
            out += .02
        lev = [0.] + list(layers) + [out]; s.lev = lev
        P = np.concatenate([y + d * nr for d in lev]); T = []
        for f in np.sort(F, 1):
            for l in range(len(lev) - 1):
                a, bb, cc = f + l * nv; A, B, C = f + (l + 1) * nv; T += [[a, bb, cc, C], [a, bb, B, C], [a, A, B, C]]
        s.skin = y; s.F = F
        s.w = WF(s.c + P @ s.Q.T, np.array(T), bad); s.nT = s.w.ndof
    def foot(s, x):
        p = (x - s.c) @ s.Q; a2 = s.a ** 2; lam = np.maximum((np.linalg.norm(p / s.a, axis=1) - 1) * s.a.min() ** 2, -.5 * a2.min())
        for _ in range(60):
            q = p / (a2 + lam[:, None]); f = (a2 * q * q).sum(1) - 1; d = -2 * (a2 * q * q / (a2 + lam[:, None])).sum(1); st = f / d; lam = lam - st
            if abs(st).max() < 1e-15: break
        return p, a2 * p / (a2 + lam[:, None])
    def dist(s, x):
        if s.ball:
            r = x - s.c; R = np.linalg.norm(r, axis=1); n = r / R[:, None]
            return J(R - s.a[0], n, (I3 - n[:, :, None] * n[:, None, :]) / R[:, None, None])
        p, y = s.foot(x); m = y / s.a ** 2; L = np.linalg.norm(m, axis=1); n = m / L[:, None]; D = ((p - y) * n).sum(1)
        Pn = I3 - n[:, :, None] * n[:, None, :]; W = np.einsum('nab,b,nbc->nac', Pn, 1 / s.a ** 2, Pn) / L[:, None, None]
        H = np.linalg.solve(I3 + D[:, None, None] * W, W); H = .5 * (H + H.transpose(0, 2, 1))
        return J(D, n @ s.Q.T, np.einsum('ac,ncd,bd->nab', s.Q, H, s.Q))
    def ray(s, d):                                           # middle to skin
        return 1 / np.linalg.norm((d @ s.Q) / s.a, axis=-1)

def told(x, c):
    """potentials of told motions about c: 3 pushes, 3 turns, then motions that are not rigid. A [n,k,3], dA [n,k,3,3](a_i,j), hA"""
    r = x - c; n = len(x); K = 9; A = np.zeros((n, K, 3)); G = np.zeros((n, K, 3, 3)); H = np.zeros((n, K, 3, 3, 3))
    for m in range(3):
        U = I3[m]; A[:, m] = np.cross(U, r) / 2; G[:, m] = np.einsum('iaj,a->ij', LC, U) / 2      # (U x r)_i = e_iaj U_a r_j
        A[:, 3 + m, m] = -(r * r).sum(1) / 2; G[:, 3 + m, m] = -r; H[:, 3 + m, m] = -I3
    X, Y, Z = r.T
    A[:, 6, 1] = -Z ** 2 / 2; G[:, 6, 1, 2] = -Z; H[:, 6, 1, 2, 2] = -1                       # u = (z, 0, 0)
    A[:, 7, 1] = -Z ** 3 / 3; G[:, 7, 1, 2] = -Z ** 2; H[:, 7, 1, 2, 2] = -2 * Z               # u = (z^2, 0, 0)
    A[:, 8, 2] = Y * X * X; G[:, 8, 2, 0] = 2 * X * Y; G[:, 8, 2, 1] = X * X                   # u = (x^2, -2xy, 0)
    H[:, 8, 2, 0, 0] = 2 * Y; H[:, 8, 2, 0, 1] = H[:, 8, 2, 1, 0] = 2 * X
    return A, G, H
def told_speed(x, c):
    A, G, H = told(x, c); return np.einsum('ijk,nmkj->nmi', LC, G)

def knots(lo, hi, L0, L1, h, gr):
    n = max(1, round((hi - lo) / h)); k = list(np.linspace(lo, hi, n + 1)); d = (hi - lo) / n
    def go(x, end, sg):
        out = []; s = d
        while abs(end - x) > 1e-9:
            s *= gr; x2 = x + sg * s
            if sg * (end - x2) < .6 * s: x2 = end
            out.append(x2); x = x2
        return out
    return np.array(go(lo, L0, -1)[::-1] + k + go(hi, L1, 1))

class Room:
    def __init__(s, K):
        s.K = K; s.pc = []; s.n = []
        for k in K:
            t = np.concatenate([[k[0]] * 3, k, [k[-1]] * 3]); N = len(t) - 4; C = np.zeros((len(k) - 1, 4, 4))
            for i in range(N):
                e = np.zeros(N); e[i] = 1; pp = PPoly.from_spline(BSpline(t, e, 3)); c = pp.c[:, 3:-3]
                for m in range(len(k) - 1):
                    if 0 <= i - m < 4: C[m, i - m] = c[:, m]
            s.pc.append(C); s.n.append(N)
        s.ndof = s.n[0] * s.n[1] * s.n[2]
        ok = np.zeros(s.n, bool); ok[2:-2, 2:-2, 2:-2] = True; s.free = ok.ravel()
    def cell(s, x): return np.stack([np.clip(np.searchsorted(k, x[:, a], 'right') - 1, 0, len(k) - 2) for a, k in enumerate(s.K)], 1)
    def eval(s, x, c):
        D = []
        for a in range(3):
            y = (x[:, a] - s.K[a][c[:, a]])[:, None]; C = s.pc[a][c[:, a]]
            D.append((((C[..., 0] * y + C[..., 1]) * y + C[..., 2]) * y + C[..., 3], (3 * C[..., 0] * y + 2 * C[..., 1]) * y + C[..., 2], 6 * C[..., 0] * y + 2 * C[..., 1]))
        n = len(x); pr = lambda i, j, k: np.einsum('na,nb,nc->nabc', D[0][i], D[1][j], D[2][k]).reshape(n, 64)
        N = pr(0, 0, 0); G = np.stack([pr(1, 0, 0), pr(0, 1, 0), pr(0, 0, 1)], 2); H = np.zeros((n, 64, 3, 3))
        for a in range(3):
            for b in range(a + 1):
                e = [0, 0, 0]; e[a] += 1; e[b] += 1; H[:, :, a, b] = H[:, :, b, a] = pr(*e)
        q = np.arange(4); id = ((c[:, 0, None, None, None] + q[:, None, None]) * s.n[1] + c[:, 1, None, None, None] + q[:, None]) * s.n[2] + c[:, 2, None, None, None] + q
        return N, G, H, id.reshape(n, 64)

def rows(H, G, a):
    """second slopes H [n,m,3,3] and slopes G of a scalar standing in place k: rows (6 or 9) x 3 places [n,9,m,3]"""
    n, m = H.shape[:2]; R = np.zeros((9 if a else 6, n, m, 3)); r2 = 2 ** .5
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3          # du_i = + H_j., du_j = - H_i.     (e_ijk = +1)
        d = {(i, l): H[:, :, j, l] for l in range(3)}; d.update({(j, l): -H[:, :, i, l] for l in range(3)})
        for q, (p, l) in enumerate(((0, 0), (1, 1), (2, 2))):
            if (p, l) in d: R[q, :, :, k] = r2 * d[p, l]
        for q, (p, l) in enumerate(((1, 2), (0, 2), (0, 1))):
            R[3 + q, :, :, k] = d.get((p, l), 0) + d.get((l, p), 0)
        if a: R[6 + i, :, :, k] = a ** .5 * G[:, :, j]; R[6 + j, :, :, k] = -a ** .5 * G[:, :, i]
    return R
def rowsv(dU, U, a):
    """same rows from speeds: dU [n,m,3,3] (u_i,l)"""
    R = [2 ** .5 * dU[:, :, i, i] for i in range(3)] + [dU[:, :, i, j] + dU[:, :, j, i] for i, j in ((1, 2), (0, 2), (0, 1))]
    if a: R += [a ** .5 * U[:, :, i] for i in range(3)]
    return np.stack(R)

class Scene:
    def __init__(s, bodies, wall=True, H=.5, L=20., gr=1.6, eps=1e-8, a=0., fault='', phi='yes', T='yes', core=1.3, zc=None, shift=(0, 0, 0), rb=None, zw=()):
        s.B = bodies; s.wall = wall; s.eps = eps; s.a = a; s.fault = fault; s.phi = phi; s.T = T
        C = np.array([b.c for b in bodies]); R = max(b.a.max() for b in bodies); lo = np.round((C.min(0) - R) / H) * H - .3 * H; hi = lo + np.ceil((C.max(0) - C.min(0) + 2 * R + .3) / H) * H
        lo = lo + shift; hi = hi + shift
        if zc is not None: lo[2], hi[2] = zc
        if rb is not None: lo[:2] = rb[0]; hi[:2] = rb[1]; hi[2] = max(hi[2], 0)
        s.lohi = (lo.tolist(), hi.tolist())
        K = [knots(lo[i], hi[i], C[0, i] * 0 - L, C[0, i] * 0 + L, H, gr) for i in range(2)]
        if wall: hz = np.ceil((hi[2]) / H) * H; K.append(knots(0., hz, 0., L, H, gr)); K[2] = np.array([0.] + list(zw) + [q for q in K[2] if q > (1.25 * max(zw) if len(zw) else 0)]) if len(zw) else K[2]
        else: K.append(knots(lo[2], hi[2], -L, L, H, gr))
        s.R = Room(K); s.L = L
        s.off = []; o = 0
        for b in bodies: s.off.append(o); o += 4 * b.nT
        s.or_ = o; s.N = o + 3 * s.R.ndof; s.ns = 9 * len(bodies)
    # ---- sums
    def points(s, nth=4, nph=48, nr=4, axis=None, far=1.45, fine=1):
        out = []; gx, gw = np.polynomial.legendre.leggauss(nr); g0, w0 = np.polynomial.legendre.leggauss(nth)
        for ib, b in enumerate(s.B):
            others = [c for c in s.B if c is not b]
            if others: e = others[0].c - b.c; gap = np.linalg.norm(e) - b.ray(e / np.linalg.norm(e)) - others[0].ray(e / np.linalg.norm(e))
            else: e = np.array([0, 0, -1.]) if axis is None else np.array(axis, float); gap = s.gap if s.wall else 1.
            e /= np.linalg.norm(e); s1 = np.cross(e, [.3, .9, .2]); s1 /= np.linalg.norm(s1); s2 = np.cross(e, s1)
            dl = (2 * max(gap, 1e-5)) ** .5; br = [0]; x = .6 * dl / fine
            while x < .45: br.append(x); x *= 1 + .8 / fine
            br += list(np.linspace(.5, np.pi, 1 + int(9 * fine)))
            br = np.array(br); th = np.concatenate([.5 * (p + q) + .5 * (q - p) * g0 for p, q in zip(br[:-1], br[1:])]); wt = np.concatenate([.5 * (q - p) * w0 for p, q in zip(br[:-1], br[1:])]) * np.sin(th)
            for it, (t, w) in enumerate(zip(th, wt)):
                npn = max(12, int(nph * min(1, .35 + 1.2 * np.sin(t)))) if t > .5 else nph
                for ip in range(npn):
                    f = 2 * np.pi * (ip + .5 * (it % 2) + .13) / npn; d = np.cos(t) * e + np.sin(t) * (np.cos(f) * s1 + np.sin(f) * s2)
                    out.append(s.ray(b, others, d, gx, gw, w * 2 * np.pi / npn, far))
        X = np.concatenate([o[0] for o in out]); W = np.concatenate([o[1] for o in out]); TT = np.concatenate([o[2] for o in out])
        return X, W, TT
    def points_f(s, hm=.25, k1=.6, k2=.5, nr=4, axis=None, far=1.45, deg=4):
        """rays laid out facet by facet: each skin facet in three, then in four until small enough"""
        gx, gw = np.polynomial.legendre.leggauss(nr); out = []
        if deg == 4:
            a, b_, wa, wb = .445948490915965, .091576213509771, .223381589678011, .109951743655322
            tr = np.array([[a, a, 1 - 2 * a], [a, 1 - 2 * a, a], [1 - 2 * a, a, a], [b_, b_, 1 - 2 * b_], [b_, 1 - 2 * b_, b_], [1 - 2 * b_, b_, b_]]); tw = np.array([wa] * 3 + [wb] * 3)
        else: tr = np.array([[1, 1, 4], [1, 4, 1], [4, 1, 1]]) / 6; tw = np.ones(3) / 3
        for ib, b in enumerate(s.B):
            others = [c for c in s.B if c is not b]
            if others: e = others[0].c - b.c; gap = np.linalg.norm(e) - b.ray(e / np.linalg.norm(e)) - others[0].ray(e / np.linalg.norm(e))
            else: e = np.array([0, 0, -1.]) if axis is None else np.array(axis, float); gap = s.gap if s.wall else 1.
            e = e / np.linalg.norm(e); dl = (2 * max(gap, 1e-5)) ** .5; Y = b.skin @ b.Q.T; Y = Y / np.linalg.norm(Y, axis=1)[:, None]; st = []
            for f in b.F: v = Y[f]; m = v.sum(0) / 3; st += [np.array([v[i], v[(i + 1) % 3], m]) for i in range(3)]
            while st:
                v = st.pop(); m = v.sum(0); m /= np.linalg.norm(m); u = v / np.linalg.norm(v, axis=1)[:, None]; h = max(np.linalg.norm(u[i] - u[(i + 1) % 3]) for i in range(3)); th = np.arccos(np.clip(m @ e, -1, 1)); th = max(th - .4 * h, 0)
                if h > min(hm, max(k1 * dl, k2 * th)):
                    q = [.5 * (v[i] + v[(i + 1) % 3]) for i in range(3)]; st += [np.array([v[0], q[0], q[2]]), np.array([q[0], v[1], q[1]]), np.array([q[2], q[1], v[2]]), np.array(q)]; continue
                n = np.cross(v[1] - v[0], v[2] - v[0]) / 2
                for t, w in zip(tr, tw): x = t @ v; r = np.linalg.norm(x); out.append(s.ray(b, others, x / r, gx, gw, w * abs(n @ x) / r ** 3, far))
        s.rays = len(out)
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]), np.concatenate([o[2] for o in out])
    def ray(s, b, others, d, gx, gw, w, far):
        s0 = float(b.ray(d)); end = 1e9
        for i in range(3):
            if d[i] > 1e-14: end = min(end, (s.L - b.c[i]) / d[i])
            if d[i] < -1e-14: end = min(end, ((0. if s.wall and i == 2 else -s.L) - b.c[i]) / d[i])
        for c in others:
            e = c.c - b.c; l = np.linalg.norm(e); e = e / l; ra, rb = b.ray(e), c.ray(e); m = ra + (l - ra - rb) / 2
            if d @ e > 1e-14: end = min(end, m / (d @ e))
        br = [s0, end]; seg = []
        for c in s.B:
            Ai = c.w.Ai.reshape(-1, 4, 4); A = Ai[:, :, :3] @ b.c + Ai[:, :, 3]; Bq = Ai[:, :, :3] @ d; fl = np.abs(Bq) < 1e-11; bad = (fl & (A < -1e-11)).any(1); Bq = np.where(fl, 0., Bq)
            with np.errstate(divide='ignore', invalid='ignore'): r = np.where(fl, 0., -A / Bq)
            lo = np.where(Bq > 0, r, -np.inf).max(1); hi = np.where(bad, -np.inf, np.where(Bq < 0, r, np.inf).min(1))
            k = np.nonzero((np.minimum(hi, end) > np.maximum(lo, s0) + 1e-12))[0]; seg.append((k, lo[k], hi[k])); br += list(lo[k]) + list(hi[k])
            for lev in c.b:                                  # fade's ends: by search along the ray
                y = np.linspace(s0, min(end, s0 + 4), 60); D = c.dist(b.c + y[:, None] * d).v - lev
                for q in np.nonzero(D[:-1] * D[1:] < 0)[0]:
                    p, z = y[q], y[q + 1]; fp = D[q]
                    for _ in range(45):
                        m = .5 * (p + z); fm = c.dist(b.c + m * d[None]).v[0] - lev
                        if fm * fp > 0: p = m
                        else: z = m
                    br.append(.5 * (p + z))
        x = s0 + .3
        while x < end: br.append(x); x *= far
        if end - s0 < 1.: br += list(s0 + (end - s0) * np.array([1 / 3, 2 / 3]))
        br = np.unique(np.clip(br, s0, end)); br = br[np.concatenate([[True], np.diff(br) > 1e-11])]; p, q = br[:-1], br[1:]
        y = (.5 * (p + q)[:, None] + .5 * (q - p)[:, None] * gx).ravel(); ww = (.5 * (q - p)[:, None] * gw).ravel() * y * y * w; mid = .5 * (p + q)
        tt = -np.ones((len(mid), len(s.B)), int)
        for i, (k, lo, hi) in enumerate(seg):
            if len(k):
                M = np.maximum(lo - mid[:, None], mid[:, None] - hi); a = M.min(1) < 1e-7; tt[a, i] = k[M.argmin(1)[a]]
        return b.c + y[:, None] * d, ww, np.repeat(tt, len(gx), 0)
    # ---- weights
    def weights(s, x):
        n = len(x); D = [b.dist(x) for b in s.B]; one = J(np.ones(n), np.zeros((n, 3)), np.zeros((n, 3, 3))); fs = []
        for b, d in zip(s.B, D):
            t = (d + (-b.b[0])) * (1 / (b.b[1] - b.b[0])); t = J(np.clip(t.v, 0, 1), t.g * ((t.v > 0) & (t.v < 1))[:, None], t.h * ((t.v > 0) & (t.v < 1))[:, None, None]); fs.append(1 - h5(t))
        z = J(x[:, 2], np.tile(I3[2], (n, 1)), np.zeros((n, 3, 3))); w = []; g = []
        for i, b in enumerate(s.B):
            P = D[i] * D[i] if s.fault != 'D' else D[i]
            oth = [(D[j], fs[j]) for j in range(len(s.B)) if j != i] + ([(z, one)] if s.wall else [])
            wi = fs[i]; q = one; S = None
            for dj, fj in oth:
                H = D[i] + dj; t = D[i] / H; wi = wi * (1 - fj * h3(t)); q = q * (1 + 2 * t); S = H.inv() if S is None else S + H.inv()
            if S is None: S = (D[i] + 1.).inv()
            gi = wi * P * S
            if s.fault != 'q': gi = gi / q
            if s.fault == 'film': gi = fs[i] * D[i] * D[i] * wi
            w.append(wi); g.append(gi)
        w0 = one
        for wi in w: w0 = w0 - wi
        return w, g, w0
    def B_of(s, x, tt, a=None):
        """list of (columns [n,m], rows [r,n,m]) and told rows [r,n,ns]"""
        a = s.a if a is None else a; w, g, w0 = s.weights(x); n = len(x); L = []; S = np.zeros((9 if a else 6, n, s.ns))
        mul = lambda al, N, G, H: (al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None],
              al.v[:, None, None, None] * H + (al.g[:, None, :, None] * G[:, :, None, :]) + (al.g[:, None, None, :] * G[:, :, :, None]) + al.h[:, None] * N[:, :, None, None])
        for i, b in enumerate(s.B):
            A, G, H = told(x, b.c)
            for k in range(3):
                g1, h1 = mul(w[i], A[:, :, k], G[:, :, k], H[:, :, k]); S[:, :, 9 * i:9 * i + 9] += rows(h1, g1, a)[..., k]
            act = tt[:, i] >= 0
            if not act.any(): continue
            m = np.nonzero(act)[0]; t, u = tt[m, i] // 12, tt[m, i] % 12; N, G, H = b.w.eval(t, u, x[m]); sub = lambda q: J(q.v[m], q.g[m], q.h[m]); id = b.w.dof[t]
            if s.T == 'yes':
                g1, h1 = mul(sub(g[i]), N, G, H); R = rows(h1, g1, a)
                for k in range(3): L.append((m, s.off[i] + k * b.nT + id, R[..., k]))
            if s.phi == 'yes':
                wi = sub(w[i]); dU = np.einsum('ijk,njl,nmk->nmil', LC, wi.h, G, optimize=True) + np.einsum('ijk,nj,nmkl->nmil', LC, wi.g, H, optimize=True)
                U = np.einsum('ijk,nj,nmk->nmi', LC, wi.g, G, optimize=True); L.append((m, s.off[i] + 3 * b.nT + id, rowsv(dU, U, a)))
        m = np.nonzero((np.abs(w0.v) + np.abs(w0.g).sum(1)) > 0)[0]
        if len(m):
            N, G, H, id = s.R.eval(x[m], s.R.cell(x[m])); al = J(w0.v[m], w0.g[m], w0.h[m]); g1, h1 = mul(al, N, G, H); R = rows(h1, g1, a)
            for k in range(3): L.append((m, s.or_ + k * s.R.ndof + id, R[..., k]))
        return L, S
    def assemble(s, X, W, TT, chunk=2500, verbose=False):
        t0 = time.time(); ok = np.ones(s.N, bool)
        for k in range(3): ok[s.or_ + k * s.R.ndof:s.or_ + (k + 1) * s.R.ndof] = s.R.free
        # used columns only
        c = s.R.cell(X); blk = (c[:, 0] // 2) * 400 + (c[:, 1] // 2) * 20 + c[:, 2] // 2; key = np.lexsort([np.maximum(TT[:, 0], 0), TT[:, -1], blk]); X, W, TT, blk = X[key], W[key], TT[key], blk[key]
        cuts = np.concatenate([[0], np.nonzero(np.diff(blk))[0] + 1, [len(X)]]); parts = []
        for p, q in zip(cuts[:-1], cuts[1:]):
            k = max(1, int(np.ceil((q - p) / chunk))); e = np.linspace(p, q, k + 1).astype(int); parts += list(zip(e[:-1], e[1:]))
        new = -np.ones(s.N, int); K = None
        # count free ones
        used = np.zeros(s.N, bool)
        for i, b in enumerate(s.B): t = np.unique(TT[TT[:, i] >= 0, i] // 12); d = np.unique(b.w.dof[t]); [used.__setitem__(s.off[i] + k * b.nT + d, True) for k in range(4) if (k < 3 and s.T == 'yes') or (k == 3 and s.phi == 'yes')]
        cc = np.unique(s.R.cell(X), axis=0)
        for a in range(4):
            for bb in range(4):
                for cq in range(4):
                    id = ((cc[:, 0] + a) * s.R.n[1] + cc[:, 1] + bb) * s.R.n[2] + cc[:, 2] + cq
                    for k in range(3): used[s.or_ + k * s.R.ndof + id] = True
        ok &= used; s.cols = np.nonzero(ok)[0]; new[s.cols] = np.arange(len(s.cols)); n = len(s.cols); K = np.zeros((n, n), order='F'); Ks = np.zeros((n, s.ns)); Kss = np.zeros((s.ns, s.ns))
        for p, q in parts:
            L, S = s.B_of(X[p:q], TT[p:q]); r = np.sqrt(W[p:q]); S = S * r[None, :, None]; nr = S.shape[0]
            cols = np.unique(np.concatenate([np.unique(id) for _, id, _ in L])); cols = cols[ok[cols]]; loc = -np.ones(s.N, int); loc[cols] = np.arange(len(cols)); B = np.zeros((nr, q - p, len(cols) + 1))
            for m, id, R in L: B[:, m[:, None], loc[id]] = R * r[None, m, None]      # -1 : dummy last
            B = B[:, :, :-1].reshape(-1, len(cols)); S = S.reshape(-1, s.ns); j = new[cols]
            K[np.ix_(j, j)] += B.T @ B; Ks[j] += B.T @ S; Kss += S.T @ S
        s.K, s.Ks, s.Kss = K, Ks, Kss; s.npt = len(X)
        if verbose: print('sums', len(X), 'points', len(parts), 'parts', n, 'unknowns %.0f s' % (time.time() - t0), flush=True)
    def solve(s, cond=False, eps=None):
        """in place: the factor goes into the lower half of K, the scaled matrix stays in the upper half"""
        eps = s.eps if eps is None else eps; K = s.K; n = len(K)
        if not hasattr(s, 'd'):
            d = np.diag(K).copy(); keep = d > 1e-22 * d.max(); d[~keep] = 1; r = keep / np.sqrt(d); s.d = d; s.r = r; s.keep = keep
            for j in range(n): K[:, j] *= r * r[j]
        else:
            for p in range(0, n, 1000): q = min(n, p + 1000); K[p:, p:q] = np.concatenate([np.triu(K[p:q, p:q]) + np.triu(K[p:q, p:q], 1).T, K[p:q, q:].T])
        i = np.arange(n); one = np.where(s.keep, 1 + eps, 1.); K[i, i] = one
        chol.factor(K)
        low = K[i, i].copy(); cs = lambda b: chol.solve(K, b); b = s.Ks * s.r[:, None]; y = cs(b)
        assert np.isfinite(y).all(); s.x = -(y * s.r[:, None]); Rw = s.Kss - b.T @ y; R = Rw - eps * y.T @ y; s.weak = np.diag(eps * y.T @ y) / np.diag(Rw)
        s.cond = 0
        if cond:
            v = np.random.default_rng(0).normal(size=n); v2 = v.copy()
            for _ in range(40): v = cs(v); l = np.linalg.norm(v); v /= l
            for _ in range(40): v2 = chol.upmul(K, one, v2); m = np.linalg.norm(v2); v2 /= m
            s.cond = m * l; s.low = v
        s.dropped = int((~s.keep).sum()); K[i, i] = np.where(s.keep, 1, 1.); return R

def one(p):
    """a scene from a dictionary, answer a dictionary"""
    t0 = time.time(); n = p.get('n', 3); lay = p.get('lay', [.25]); g = p['gap']; tn = p.get('turn', 0); b = tuple(p.get('b', (.15, .6))); ox = np.array(p.get('at', (0, 0, 0)), float); kw = dict(n=n, layers=lay, b=b, bad=p.get('bad', 0.))
    axis = None
    if p['scene'] == 'ball': B = [Body(ox + [0, 0, 1 + g], turn=tn, **kw)]; wall = True
    elif p['scene'] == 'two': B = [Body(ox + [0, 0, -1 - g / 2], turn=tn, **kw), Body(ox + [p.get('off', 0.), 0, 1 + g / 2], turn=tn + 1, **kw)]; wall = False
    elif p['scene'] == 'egg':
        ax = np.array(p['ax']); q = np.array(p['q'], float); q /= np.linalg.norm(q); a, bb, c, d = q
        Q = np.array([[1-2*(c*c+d*d), 2*(bb*c-a*d), 2*(bb*d+a*c)], [2*(bb*c+a*d), 1-2*(bb*bb+d*d), 2*(c*d-a*bb)], [2*(bb*d-a*c), 2*(c*d+a*bb), 1-2*(bb*bb+c*c)]])
        e = Q.T @ [0, 0, -1.]; low = ax ** 2 * e / np.linalg.norm(ax * e); hgt = np.linalg.norm(ax * e); B = [Body(ox + [0, 0, hgt + g], ax=tuple(ax), Q=Q, turn=tn, **kw)]; wall = True; axis = Q @ low
    S = Scene(B, wall, H=p.get('H', .5), L=p.get('L', 20.), gr=p.get('gr', 1.6), eps=p.get('eps', 1e-8), a=p.get('a', 0.), fault=p.get('fault', ''), phi=p.get('phi', 'yes'), T=p.get('T', 'yes'), zc=p.get('zc'), rb=p.get('rb'), zw=p.get('zw', ())); S.gap = g
    if 'hm' in p: X, W, TT = S.points_f(p['hm'], p.get('k1', .6), p.get('k2', .5), p.get('nr', 4), axis=axis, deg=p.get('deg', 4), far=p.get('far', 1.45))
    else: X, W, TT = S.points(p.get('nth', 3), p.get('nph', 36), p.get('nr', 4), axis=axis, fine=p.get('fine', 1))
    print('rays done %.0f s' % (time.time() - t0), len(X), flush=True); vol = W.sum()
    S.assemble(X, W, TT, verbose=True); out = dict(p); R = S.solve(cond=p.get('cond', True)); out.update(R=R.tolist(), unk=len(S.cols), own=int((S.cols < S.or_).sum()), cond=S.cond, npt=S.npt, weak=S.weak.tolist(), vol=vol - ((2 * S.L) ** 3 / (2 if wall else 1)) + sum(4 / 3 * np.pi * b.a.prod() for b in B), dropped=S.dropped)
    for e in p.get('more_eps', []): out['R_eps%g' % e] = S.solve(eps=e).tolist()
    out['sec'] = time.time() - t0; return out

if __name__ == '__main__':
    p = json.loads(sys.argv[1]); np.set_printoptions(linewidth=170, precision=6); res = []
    offs = p.pop('offs', None); many = p.pop('places', None)                             # list of places, one answer each
    for q in ([dict(p, at=a) for a in many] if many else [dict(p, off=a) for a in offs] if offs else [p]):
        o = one(q); R = np.array(o['R']); res.append(o)
        print('volume off %.2g' % o['vol'], 'unknowns', o['unk'], 'own', o['own'], 'cond %.2g' % o['cond'], 'dropped', o['dropped'], 'weak %.1e' % max(o['weak']), '%.0f s' % o['sec']); print(np.diag(R)[:9] / (6 * np.pi), flush=True)
        if len(sys.argv) > 2: json.dump(res if many or offs else o, open(sys.argv[2], 'w'))

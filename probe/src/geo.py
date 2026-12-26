"""Scenes in a room of 8: boxes (any turn) and balls; wall potentials as truncated power series (order 3, normalised); integration points."""
import itertools
import numpy as np, numba as nb
from jets import PR, mul as mulp, comp as compp, MON

EX = MON; jit = nb.njit(cache=False, fastmath=True)
PAIRS = {n: PR[PR[:, 2] < n] for n in (10, 20)}


@jit
def _mul(a, b, c, P):
    for q in range(len(P)):
        i, j, k = P[q]
        for t in range(a.shape[1]): c[k, t] += a[i, t] * b[j, t]


def mul(a, b, n=20):
    sh = np.broadcast_shapes(a.shape[1:], b.shape[1:]); r = np.zeros((n, int(np.prod(sh)))); f = lambda q: np.ascontiguousarray(np.broadcast_to(q[:n], (n,) + sh)).reshape(n, -1); _mul(f(a), f(b), r, PAIRS[n]); return r.reshape((n,) + sh)


def comp(a, d, n=20):
    e = a[:n].copy(); e[0] = 0; r = d[1] * e; r[0] = r[0] + d[0]; p = e
    for q in d[2:]: p = mul(p, e, n); r = r + q * p
    return r


def rec(a, n=20): i = 1 / a[0]; return comp(a, [i, -i * i, i ** 3, -i ** 4][:4 if n == 20 else 3], n)
def lin(X, d, p, sg=1., n=20): r = np.zeros((n, len(X))); r[0] = sg * (X[:, d] - p); r[1 + d] = sg; return r


def grad(a):
    out = []
    for d in range(3):
        g = np.zeros((10,) + a.shape[1:])
        for k in range(10): e = list(EX[k]); e[d] += 1; g[k] = e[d] * a[EX.index(tuple(e))]
        out.append(g)
    return out


@jit
def boxpot(X, h, R, PR, out):
    """(1 / 2 pi) x surface integral of 1 / distance^3 over the box |x| < h; X in the box's own frame (columns of R), series in room directions."""
    x, y, z, r, c, q, t, u, e, tot, w1, w2, w3, iz = [np.empty(20) for _ in range(14)]; g = np.zeros(4)
    for p in range(len(X)):
        tot[:] = 0
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for sd in (-1., 1.):
                z[:] = 0; z[0] = X[p, d] - sd * h[d]; z[1:4] = R[:, d]
                if abs(z[0]) < 1e-13: z[0] = 1e-13
                n = 0.; i = 1 / z[0]; compp(z, i, -i * i, i ** 3, -i ** 4, iz, w1, w2, w3, PR)
                for su in (-1., 1.):
                    for sv in (-1., 1.):
                        x[:] = 0; x[0] = su * (X[p, a] - su * h[a]); x[1:4] = su * R[:, a]; y[:] = 0; y[0] = sv * (X[p, b] - sv * h[b]); y[1:4] = sv * R[:, b]
                        mulp(x, x, r, PR); mulp(y, y, t, PR); r[:] += t; mulp(z, z, t, PR); r[:] += t; i = 1 / r[0]; s = i ** .5; compp(r, s, -.5 * s * i, .375 * s * i * i, -.3125 * s * i ** 3, u, w1, w2, w3, PR); mulp(x, y, t, PR); mulp(t, u, c, PR)
                        if abs(c[0]) >= abs(z[0]):
                            i = 1 / c[0]; compp(c, i, -i * i, i ** 3, -i ** 4, e, w1, w2, w3, PR); mulp(z, e, q, PR); v = q[0]; g[:] = 0
                            if abs(v) < .1:
                                for k in range(14):
                                    cc = (-1.) ** k / (2 * k + 1); m = 2 * k; g[0] += cc * v ** m
                                    if m > 0: g[1] += cc * m * v ** (m - 1); g[2] += cc * m * (m - 1) / 2 * v ** (m - 2)
                                    if m > 2: g[3] += cc * m * (m - 1) * (m - 2) / 6 * v ** (m - 3)
                            else: w = 1 / (1 + v * v); g[0] = np.arctan(v) / v; g[1] = (w - g[0]) / v; g[2] = (-v * w * w - g[1]) / v; g[3] = ((3 * v * v - 1) / 3 * w ** 3 - g[2]) / v
                            compp(q, g[0], g[1], g[2], g[3], t, w1, w2, w3, PR); mulp(t, e, u, PR); tot[:] -= u; n += np.sign(c[0]) * np.sign(z[0])
                        else: mulp(c, iz, q, PR); v = q[0]; w = 1 / (1 + v * v); compp(q, np.arctan(v), w, -v * w * w, (3 * v * v - 1) / 3 * w ** 3, t, w1, w2, w3, PR); mulp(t, iz, u, PR); tot[:] += u
                tot[:] += n * np.pi / 2 * iz
        out[:, p] = tot / (2 * np.pi)


DEG = np.array([sum(e) for e in EX]); P11 = PR[(DEG[PR[:, 0]] > 0) & (DEG[PR[:, 1]] > 0)]; P12 = P11[DEG[P11[:, 1]] > 1]; BL = 64
vec = nb.njit(cache=False, fastmath=True, inline='never')


@vec
def vmul(a, b, c, P, m):
    c[:, :m] = 0
    for q in range(len(P)):
        x, y, z = a[P[q, 0]], b[P[q, 1]], c[P[q, 2]]
        for t in range(m): z[t] += x[t] * y[t]


@vec
def vcomp(a, f, c, w1, w2, w3, P11, P12, m):
    """c = f(a), f: value and normalised derivatives, points in the inner loop"""
    w1[0, :m] = 0
    for k in range(1, 20):
        for t in range(m): w1[k, t] = a[k, t]
    vmul(w1, w1, w2, P11, m); vmul(w1, w2, w3, P12, m)
    for k in range(20):
        for t in range(m): c[k, t] = f[1, t] * w1[k, t] + f[2, t] * w2[k, t] + f[3, t] * w3[k, t]
    for t in range(m): c[0, t] += f[0, t]


@vec
def vpow(v, f, m):
    for t in range(m): i = 1 / v[t]; f[0, t] = i; f[1, t] = -i * i; f[2, t] = i * i * i; f[3, t] = -i * i * i * i


@vec
def boxpot2(X, h, R, PR, P11, P12, B, out):
    """boxpot with 64 points at a time"""
    W = np.zeros((14, 20, B)); x, y, z, r, c, q, u, e, w1, w2, w3, iz, tt, tot = [W[i] for i in range(14)]; f = np.zeros((4, B)); sq = np.zeros((2, 2, 2, 20, B)); n = np.zeros(B); far = np.zeros(B, np.bool_)
    for p0 in range(0, len(X), B):
        m = min(B, len(X) - p0); tot[:] = 0
        for a in range(2):                                        # 1 / distance to the eight corners, once
            for b in range(2):
                for d in range(2):
                    r[:] = 0
                    for t in range(m):
                        for l, s in ((0, a), (1, b), (2, d)):
                            v = X[p0 + t, l] - (2 * s - 1) * h[l]; r[0, t] += v * v
                            for k in range(3): r[1 + k, t] += 2 * v * R[k, l]
                    r[4] = 1; r[7] = 1; r[9] = 1
                    for t in range(m): i = 1 / r[0, t]; s_ = np.sqrt(i); f[0, t] = s_; f[1, t] = -.5 * s_ * i; f[2, t] = .375 * s_ * i * i; f[3, t] = -.3125 * s_ * i * i * i
                    vcomp(r, f, sq[a, b, d], w1, w2, w3, P11, P12, m)
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for sd in range(2):
                z[:] = 0
                for t in range(m):
                    z[0, t] = X[p0 + t, d] - (2 * sd - 1) * h[d]
                    if abs(z[0, t]) < 1e-13: z[0, t] = 1e-13
                    for k in range(3): z[1 + k, t] = R[k, d]
                vpow(z[0], f, m); vcomp(z, f, iz, w1, w2, w3, P11, P12, m); n[:] = 0
                for su in range(2):
                    for sv in range(2):
                        s, g = 2 * su - 1, 2 * sv - 1; x[:] = 0; I = (sd, su, sv) if d == 0 else (sv, sd, su) if d == 1 else (su, sv, sd)
                        for t in range(m):                        # x y, a quadratic
                            v = s * (X[p0 + t, a] - s * h[a]); w = g * (X[p0 + t, b] - g * h[b]); x[0, t] = v * w
                            for k in range(3): x[1 + k, t] = s * R[k, a] * w + v * g * R[k, b]
                            j = 4
                            for k in range(3):
                                for l in range(k, 3): x[j, t] = s * g * (R[k, a] * R[l, b] + (R[l, a] * R[k, b] if l != k else 0.)); j += 1
                        vmul(x, sq[I[0], I[1], I[2]], c, PR, m)
                        for t in range(m):
                            far[t] = abs(c[0, t]) >= abs(z[0, t]); n[t] += np.sign(c[0, t]) * np.sign(z[0, t]) if far[t] else 0.
                        for k in range(20):                       # y = the larger one, e = the smaller
                            for t in range(m): y[k, t] = c[k, t] if far[t] else z[k, t]; e[k, t] = z[k, t] if far[t] else c[k, t]
                        vpow(y[0], f, m); vcomp(y, f, u, w1, w2, w3, P11, P12, m); vmul(e, u, q, PR, m)
                        for t in range(m):                        # far: atan(q) / q over c; near: atan(q) over z
                            v = q[0, t]; w = 1 / (1 + v * v)
                            if not far[t]: f[0, t] = np.arctan(v); f[1, t] = w; f[2, t] = -v * w * w; f[3, t] = (3 * v * v - 1) / 3 * w ** 3
                            elif abs(v) < .1:
                                v2 = v * v; g0 = g1 = g2 = g3 = 0.; pw = 1.
                                for k in range(10):
                                    cc = (1. if k % 2 == 0 else -1.) / (2 * k + 1); mm = 2 * k; g0 += cc * pw
                                    if k > 0: g1 += cc * mm * pw; g2 += cc * mm * (mm - 1) / 2 * pw
                                    if k > 1: g3 += cc * mm * (mm - 1) * (mm - 2) / 6 * pw
                                    pw *= v2
                                if abs(v) > 1e-9: f[0, t] = g0; f[1, t] = g1 / v; f[2, t] = g2 / v2; f[3, t] = g3 / (v2 * v)
                                else: f[0, t] = 1.; f[1, t] = -2 * v / 3; f[2, t] = -1 / 3; f[3, t] = 4 * v / 5
                            else: a0 = np.arctan(v) / v; a1 = (w - a0) / v; a2 = (-v * w * w - a1) / v; f[0, t] = a0; f[1, t] = a1; f[2, t] = a2; f[3, t] = ((3 * v * v - 1) / 3 * w ** 3 - a2) / v
                        vcomp(q, f, tt, w1, w2, w3, P11, P12, m); vmul(tt, u, e, PR, m)
                        for k in range(20):
                            for t in range(m): tot[k, t] += -e[k, t] if far[t] else e[k, t]
                for k in range(20):
                    for t in range(m): tot[k, t] += n[t] * np.pi / 2 * iz[k, t]
        for k in range(20):
            for t in range(m): out[k, p0 + t] = tot[k, t] / (2 * np.pi)


class Box:
    def __init__(s, c, half, R=np.eye(3)): s.c, s.half, s.R = np.array(c, float), np.array(half, float), np.array(R, float); s.level = np.allclose(R, np.eye(3)); s.a, s.b = s.c - s.half, s.c + s.half
    def pot(s, X): o = np.empty((20, len(X))); Y = np.ascontiguousarray((X - s.c) @ s.R); boxpot(Y, s.half, s.R, PR, o) if SLOW else boxpot2(Y, s.half, s.R, PR, P11, P12, BL, o); return o
    def dist(s, X): return np.linalg.norm(np.maximum(abs((X - s.c) @ s.R) - s.half, 0), axis=1)
    def near(s, lo, hi):                                    # least distance of boxes (level body), else a lower value by the box's own ball
        if s.level: return np.linalg.norm(np.maximum(np.maximum(lo - s.b, s.a - hi), 0), axis=1)
        return np.maximum(s.dist((lo + hi) / 2) - np.linalg.norm(hi - lo, axis=1) / 2, 0)


class Ball:
    def __init__(s, c, r=1.): s.c, s.r = np.array(c, float), r
    def pot(s, X): r2 = sum(mul(q, q) for q in [lin(X, d, s.c[d]) for d in range(3)]); r2[0] -= s.r ** 2; return 2 * s.r * rec(r2) * 1.   # near the ball 1 / distance
    def dist(s, X): return np.maximum(np.linalg.norm(X - s.c, axis=1) - s.r, 0)
    def near(s, lo, hi): return np.maximum(np.linalg.norm(np.maximum(np.maximum(lo - s.c, s.c - hi), 0), axis=1) - s.r, 0)


SLOW = False
GL = {}
def leg(n):
    if n not in GL: x, w = np.polynomial.legendre.leggauss(n); GL[n] = (x + 1) / 2, w / 2
    return GL[n]


class Scene:
    """groups(h, org): list of (cells alive, box numbers); points(numbers, n) gives the points."""
    def __init__(s, bodies, gap, size=8.): s.bodies, s.gap, s.size, s.strip = bodies, gap, size, False; s.kind = 'ball' if isinstance(bodies[0], Ball) else 'level' if all(b.level for b in bodies) else 'turned'

    def wall(s, X): return sum(rec(lin(X, d, 0.)) + rec(lin(X, d, s.size, -1.)) for d in range(3))

    def cut(s, h, org, beta, eps, cap=.35, capn=.1):
        if s.kind == 'turned': return s.cut_hex(h, org, beta, eps, cap, capn)
        lo, hi, Q = [], [], []; r = [np.arange(int(np.floor((0 - org[d]) / h * 2)) - 2, int(np.ceil((s.size - org[d]) / h * 2)) + 2) for d in range(3)]
        cutp = [sorted({0., s.size} | ({float(p) for b in s.bodies for p in (b.a[d], b.b[d])} if s.kind == 'level' else set())) for d in range(3)]; iv = []
        for d in range(3):
            o = []
            for q in r[d]:
                a, b = org[d] + h * (q / 2 + .25), org[d] + h * (q / 2 + .75); br = sorted({a, b} | {p for p in cutp[d] if a < p < b}); o += [(q, x, y) for x, y in zip(br, br[1:]) if x >= 0 and y <= s.size and y - x > 1e-13]
            iv.append(o)
        q, lo, hi = [np.stack([g.ravel() for g in np.meshgrid(*[[t[k] for t in iv[d]] for d in range(3)], indexing='ij')], 1) for k in range(3)]
        if s.kind == 'ball': s.q, s.lo, s.hi = q, lo, hi; s.e = None; return
        m = (lo + hi) / 2; k = np.ones(len(m), bool)
        for b in s.bodies: k &= ~((m > b.a) & (m < b.b)).all(1)
        q, lo, hi = q[k], lo[k], hi[k]; out = []; e0 = eps * min(s.gap, .5)
        while len(q):
            L = hi - lo; want = np.full(L.shape, np.inf)
            for b in s.bodies:
                g = lambda d, p: np.maximum(np.maximum(lo[:, d] - p, p - hi[:, d]), 0)
                for u in range(3):
                    v, w = (u + 1) % 3, (u + 2) % 3; al = np.maximum(np.maximum(lo[:, u] - b.b[u], b.a[u] - hi[:, u]), 0)
                    for i in (b.a, b.b):
                        for j in (b.a, b.b):
                            d2 = g(v, i[v]) ** 2 + g(w, j[w]) ** 2; t = np.maximum(np.sqrt(d2 + al ** 2), e0); want[:, v] = np.minimum(want[:, v], t); want[:, w] = np.minimum(want[:, w], t)
                            for p in (b.a[u], b.b[u]): want[:, u] = np.minimum(want[:, u], np.maximum(np.sqrt(g(u, p) ** 2 + d2), e0))
            r = L / (beta * want); d = np.argmax(r, 1); go = r[np.arange(len(q)), d] > 1; out.append((q[~go], lo[~go], hi[~go])); q, lo, hi, d = q[go], lo[go], hi[go], d[go]; i = np.arange(len(q)); mid = (lo + hi)[i, d] / 2; h1, l2 = hi.copy(), lo.copy(); h1[i, d] = mid; l2[i, d] = mid; q, lo, hi = np.concatenate([q, q]), np.concatenate([lo, l2]), np.concatenate([h1, hi])
        s.q, s.lo, s.hi = [np.concatenate(v) for v in zip(*out)]; s.e = e0

    def groups(s, h, org, *rule):
        s.cut(h, org, *rule); G = {}
        if s.kind == 'turned':
            y0, y1 = (s.P.min(1) - org) / h, (s.P.max(1) - org) / h; a, b = np.floor(y0 - 1.25 + 1e-7).astype(int) + 1, np.ceil(y1 + .25 - 1e-7).astype(int)
            for i in range(len(a)): G.setdefault(tuple(itertools.product(*[range(a[i, d], b[i, d]) for d in range(3)])), []).append(i)
        else:
            for i, k in enumerate(map(tuple, s.q.astype(int).tolist())): G.setdefault(k, []).append(i)
            G = {tuple(itertools.product(*[(v // 2,) if v % 2 == 0 else (v // 2, v // 2 + 1) for v in k])): i for k, i in G.items()}
        return G

    def points(s, ids, n, thin=0):
        """thin: directions of small boxes get fewer points (n less one for each halving below the largest wanted size, at least 3)"""
        if s.kind == 'ball': X = [s.ballrule(np.stack([s.lo[i], s.hi[i]], 1), n) for i in ids]; return np.concatenate([x for x, _ in X]), np.concatenate([w for _, w in X])
        if s.kind == 'turned': return s.po_points(ids, n)
        X, W = [], []; L = s.hi[ids] - s.lo[ids]; N = np.full(L.shape, n)
        if thin: N = np.maximum(thin, n - np.maximum(0, np.floor(np.log2(np.minimum(s.gap, .5) / np.maximum(L, 1e-9)) + 1e-9)).astype(int))
        for k in np.unique(N, axis=0):
            m = np.flatnonzero((N == k).all(1)); g = [leg(int(v)) for v in k]; t = np.stack(np.meshgrid(*[v[0] for v in g], indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', *[v[1] for v in g]).ravel(); i = np.array(ids)[m]; X.append((s.lo[i][:, None] + (s.hi - s.lo)[i][:, None] * t).reshape(-1, 3)); W.append((np.prod(L[m], 1)[:, None] * w).ravel())
        return np.concatenate(X), np.concatenate(W)

    # tilted plate: 26 bent blocks round it (pf.py)
    def cut_hex(s, h, org, beta, eps, cap, capn):
        import pf
        b = s.bodies[0]; po = pf.Pose.__new__(pf.Pose); po.R, po.c, po.gap, po.flat = b.R, b.c, s.gap, False; x = np.empty((4, 4, 4, 3))
        for i in itertools.product(range(4), repeat=3): p = b.c + b.R @ (b.half * [(-1, -1, 1, 1)[k] for k in i]); x[i] = [0. if i[d] == 0 else s.size if i[d] == 3 else p[d] for d in range(3)]
        po.hex = np.array([[x[tuple(np.add(q, o))] for o in itertools.product((0, 1), repeat=3)] for q in itertools.product(range(3), repeat=3) if q != (1, 1, 1)]); assert np.allclose(b.half, pf.HALF)
        hx, lo, hi = pf.cut(po, [pf.Lattice(h, org)], beta, eps, cap, False, capn); dz = (org[2] / h + 1.25) % 1 * h      # the lowest layer of cells reaches dz above the floor: boxes there at most twice as thick
        while s.strip:
            P = np.einsum('nck,nkd->ncd', pf.shape(lo[:, None] + (hi - lo)[:, None] * pf.CUBE), po.hex[hx]); go = (P[:, :, 2].min(1) < dz) & (np.ptp(P[:, :, 2], axis=1) > 2 * dz + 1e-9) & (P[:, :, 2].min(1) < 1)
            if not go.any(): break
            l2 = lo[go].copy(); h1 = hi[go].copy(); m = (l2[:, 2] + h1[:, 2]) / 2; l2[:, 2] = m; h1[:, 2] = m; hx, lo, hi = np.concatenate([hx[~go], hx[go], hx[go]]), np.concatenate([lo[~go], lo[go], l2]), np.concatenate([hi[~go], h1, hi[go]])
        s.pr = pf.Room.__new__(pf.Room); s.pr.pose, s.pr.hx, s.pr.lo, s.pr.hi = po, hx, lo, hi; s.P = np.einsum('nck,nkd->ncd', pf.shape(lo[:, None] + (hi - lo)[:, None] * pf.CUBE), po.hex[hx]); s.q = hx

    def po_points(s, ids, n): return s.pr.points(np.array(ids), n)

    def ballrule(s, c0, n):
        """wet part of one box outside the ball: columns along the axis nearest the normal (from the plate page's scenes)"""
        b = s.bodies[0]; C, r0 = b.c, b.r; P, W = [], []; x, w = leg(n + 1); st = [(c0, 0)]
        while st:
            c, dep = st.pop(); L = c[:, 1] - c[:, 0]; near = np.maximum(np.maximum(c[:, 0] - C, C - c[:, 1]), 0); dn = np.linalg.norm(near) - r0; far = np.linalg.norm(np.maximum(abs(c[:, 0] - C), abs(c[:, 1] - C)))
            if far <= r0: continue
            if dn >= 0 and L.max() <= .6 * max(dn, .5): g = np.stack(np.meshgrid(*[c[d, 0] + L[d] * x for d in range(3)], indexing='ij'), -1).reshape(-1, 3); P.append(g); W.append(np.prod(L) * np.einsum('i,j,k->ijk', w, w, w).ravel()); continue
            if dn < 0:
                m = c.mean(1) - C; d = int(np.argmax(abs(m))); u, v = [k for k in range(3) if k != d]; sg = np.sign(m[d]); U = np.stack(np.meshgrid(c[u, 0] + L[u] * x, c[v, 0] + L[v] * x, indexing='ij'), -1).reshape(-1, 2); ww = np.outer(w, w).ravel() * L[u] * L[v]
                cu = [np.hypot(max(c[u, 0] - C[u], C[u] - c[u, 1], 0), max(c[v, 0] - C[v], C[v] - c[v, 1], 0)), np.hypot(max(abs(c[u] - C[u])), max(abs(c[v] - C[v])))]; hs = [np.sqrt(max(r0 ** 2 - r * r, 0)) for r in cu]; lo_, hi_ = sorted(sg * (c[d] - C[d])); clean = cu[1] < .9 * r0 and lo_ <= hs[1] and hs[0] <= hi_ and lo_ > -.2
                if (clean and max(L[u], L[v]) <= .3) or dep > 11:
                    r2 = r0 ** 2 - (U[:, 0] - C[u]) ** 2 - (U[:, 1] - C[v]) ** 2; t = np.clip(np.sqrt(np.maximum(r2, 0)) * (r2 > 0), max(lo_, 0) if r2.max() > 0 else lo_, hi_); t = np.where(r2 > 0, np.maximum(t, lo_), lo_); H = hi_ - t; p = np.zeros((len(U), len(x), 3)); p[:, :, u] = U[:, :1]; p[:, :, v] = U[:, 1:]; p[:, :, d] = C[d] + sg * (t[:, None] + H[:, None] * x); q = ww[:, None] * H[:, None] * w; k = q.ravel() > 0; P.append(p.reshape(-1, 3)[k]); W.append(q.ravel()[k]); continue
            d = int(np.argmax(L)); mid = c[d].mean(); p, q = c.copy(), c.copy(); p[d, 1] = mid; q[d, 0] = mid; st += [(p, dep + 1), (q, dep + 1)]
        return (np.concatenate(P), np.concatenate(W)) if P else (np.zeros((0, 3)), np.zeros(0))


def plate(gap, tilt=(0, 0, 0), at=(4., 4.), half=(1., 1., .25)):
    import pf
    R = pf.turn(*tilt); half = np.array(half, float); k = np.array(list(itertools.product((-1, 1), repeat=3))) * half @ R.T; return Scene([Box([at[0], at[1], gap - k[:, 2].min()], half, R)], gap)
def cube(gap, at=(4., 4.), a=.5): return plate(gap, at=at, half=(a, a, a))
def ball(gap, at=(4., 4.)): return Scene([Ball([at[0], at[1], 1 + gap])], gap)
def two(gap, gap2, at=(4., 4.), off=(0., 0.)): h = np.array([1., 1., .25]); z = gap + .25; return Scene([Box([at[0], at[1], z], h), Box([at[0] + off[0], at[1] + off[1], z + .5 + gap2], h)], min(gap, gap2))

"""Cut cells of a closed body made of quadratic triangles, on a unit lattice.

A lattice plane cuts a quadratic triangle r(u,v) in a curve that is a conic in
the (u,v) plane.  All numbers of a cut cell are sums of 1-D integrals along
conic arcs between break points (rational quadratic form built from the two
end points) plus straight lattice segments.
"""
import math
import numpy as np
from scipy.optimize import brentq

VI5 = np.linalg.inv(np.vander(np.array([0.0, 0.25, 0.5, 0.75, 1.0]), 5, increasing=True))


# ---------------------------------------------------------------- meshes
def _ico(level):
    t = (1.0 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(level):
        cache = {}
        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = v[i] + v[j]
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]
        nf = []
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), f


def wavy_r(d):
    return 2.5 * (1 + 0.15 * (d[0] ** 3 - 3 * d[0] * d[1] ** 2) + 0.1 * d[1] * d[2])


def capsule_r(d, R=1.4, L=1.5):
    s = math.hypot(d[0], d[1]); c = abs(d[2])
    if s > 0.0 and R * c <= L * s:
        return R / s
    b = L * c
    return b + math.sqrt(b * b - (L * L - R * R))


def make_body(shape, level, flat=False):
    """returns verts (nv,3), tris list, edges dict (i,j)->id, mids (ne,3), true volume, dist fn"""
    if shape == 'torus':
        R, r = 2.6, 1.1
        n1, n2 = 12 * 2 ** level, 6 * 2 ** level
        def pt(i, j):
            th = math.pi * i / n1; ph = math.pi * j / n2      # half-index grid
            return np.array([(R + r * math.cos(ph)) * math.cos(th), (R + r * math.cos(ph)) * math.sin(th), r * math.sin(ph)])
        vid = {}
        verts = []
        def V(i, j):
            k = (i % (2 * n1), j % (2 * n2))
            if k not in vid:
                vid[k] = len(verts); verts.append(pt(*k))
            return vid[k]
        tris = []; midp = {}
        def addtri(a, b, c):
            ids = [V(*a), V(*b), V(*c)]
            tris.append(tuple(ids))
            for (p, q), (ip, iq) in (((a, b), (ids[0], ids[1])), ((b, c), (ids[1], ids[2])), ((a, c), (ids[0], ids[2]))):
                midp[(min(ip, iq), max(ip, iq))] = pt((p[0] + q[0]) // 2, (p[1] + q[1]) // 2)
        for i in range(n1):
            for j in range(n2):
                a, b, c, d = (2 * i, 2 * j), (2 * i + 2, 2 * j), (2 * i + 2, 2 * j + 2), (2 * i, 2 * j + 2)
                addtri(a, b, c); addtri(a, c, d)
        verts = np.array(verts)
        vol = 2 * math.pi ** 2 * R * r * r
        dist = lambda p: math.hypot(math.hypot(p[0], p[1]) - R, p[2]) - r
    else:
        sv, tris = _ico(level)
        if shape == 'ball':
            mp = lambda d: 2.5 * d
            vol = 4 / 3 * math.pi * 2.5 ** 3
            dist = lambda p: np.linalg.norm(p) - 2.5
        elif shape == 'ell':
            ax = np.array([3.1, 2.2, 1.6])
            mp = lambda d: ax * d
            vol = 4 / 3 * math.pi * ax.prod()
            def dist(p):
                F = ((p / ax) ** 2).sum() - 1; G = np.linalg.norm(2 * p / ax ** 2)
                return F / G
        elif shape == 'cap':
            mp = lambda d: capsule_r(d) * d
            vol = math.pi * 1.4 ** 2 * 3.0 + 4 / 3 * math.pi * 1.4 ** 3
            def dist(p):
                z = min(max(p[2], -1.5), 1.5)
                return math.sqrt(p[0] ** 2 + p[1] ** 2 + (p[2] - z) ** 2) - 1.4
        elif shape == 'wavy':
            mp = lambda d: wavy_r(d) * d
            x, w = np.polynomial.legendre.leggauss(160)
            ph = (np.arange(320) + 0.5) * 2 * math.pi / 320
            vol = 0.0
            for xi, wi in zip(x, w):
                s = math.sqrt(1 - xi * xi)
                for p in ph:
                    vol += wi * wavy_r((s * math.cos(p), s * math.sin(p), xi)) ** 3 / 3 * (2 * math.pi / 320)
            def dist(p):
                n = np.linalg.norm(p)
                return n - wavy_r(p / n)
        verts = np.array([mp(d) for d in sv])
        midp = {}
        for t in tris:
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                k = (min(a, b), max(a, b))
                if k not in midp:
                    m = sv[a] + sv[b]
                    midp[k] = mp(m / np.linalg.norm(m))
    edges = {k: i for i, k in enumerate(sorted(midp))}
    mids = np.array([midp[k] for k in sorted(midp)])
    if flat:
        for k, i in edges.items():
            mids[i] = 0.5 * (verts[k[0]] + verts[k[1]])
    body = dict(verts=verts, tris=tris, edges=edges, mids=mids, vol=vol, dist=dist)
    if body_volume(body, verts, mids) < 0:
        body['tris'] = [(a, c, b) for a, b, c in tris]
    return body


def patch_coefs(P0, P1, P2, S01, S12, S02):
    C01 = 2 * S01 - 0.5 * (P0 + P1); C12 = 2 * S12 - 0.5 * (P1 + P2); C02 = 2 * S02 - 0.5 * (P0 + P2)
    return np.array([P0, -2 * P0 + 2 * C01, -2 * P0 + 2 * C02, P0 + P1 - 2 * C01,
                     2 * P0 - 2 * C01 - 2 * C02 + 2 * C12, P0 + P2 - 2 * C02])   # 1,u,v,uu,uv,vv


def tri_coefs(body, verts, mids, t):
    a, b, c = t
    E = body['edges']
    return patch_coefs(verts[a], verts[b], verts[c], mids[E[(min(a, b), max(a, b))]],
                       mids[E[(min(b, c), max(b, c))]], mids[E[(min(a, c), max(a, c))]])


def rev(co, u, v):
    return co[0] + co[1] * u + co[2] * v + co[3] * u * u + co[4] * u * v + co[5] * v * v


_g5 = np.polynomial.legendre.leggauss(5)
def body_volume(body, verts, mids):
    x = 0.5 * (_g5[0] + 1); w = 0.5 * _g5[1]
    tot = 0.0
    for t in body['tris']:
        co = tri_coefs(body, verts, mids, t)
        for a, wa in zip(x, w):
            for b, wb in zip(x, w):
                u = a; v = b * (1 - a)
                ru = co[1] + 2 * co[3] * u + co[4] * v; rv = co[2] + co[4] * u + 2 * co[5] * v
                tot += wa * wb * (1 - a) * np.dot(rev(co, u, v), np.cross(ru, rv)) / 3
    return tot


def body_dist(body):
    worst = 0.0
    for t in body['tris']:
        co = tri_coefs(body, body['verts'], body['mids'], t)
        for u, v in ((.25, .25), (.5, .25), (.25, .5), (1 / 3, 1 / 3), (.1, .1), (.8, .1), (.1, .8), (.25, 0), (.75, 0), (0, .25), (0, .75), (.25, .75), (.75, .25)):
            worst = max(worst, abs(body['dist'](rev(co, u, v))))
    return worst


# ---------------------------------------------------------------- conics
def arc_param(A, B, H, g1, g2):
    """rational quadratic form of the conic arc from A to B. returns (W, w, S) or None"""
    e0 = B[0] - A[0]; e1 = B[1] - A[1]
    M0 = 0.5 * (A[0] + B[0]); M1 = 0.5 * (A[1] + B[1])
    He0 = H[0] * e0 + H[1] * e1; He1 = H[1] * e0 + H[2] * e1
    q = e0 * He0 + e1 * He1
    d0 = -He1; d1 = He0
    a = 0.5 * (d0 * (H[0] * d0 + H[1] * d1) + d1 * (H[1] * d0 + H[2] * d1))
    b = (g1 + H[0] * M0 + H[1] * M1) * d0 + (g2 + H[1] * M0 + H[2] * M1) * d1
    if q == 0.0 or b == 0.0:
        return (M0, M1), 1.0, (M0, M1)
    rho2 = 1.0 + a * q / (2 * b * b)
    if not rho2 > 0.0:
        return None
    rho = math.sqrt(rho2); w = 1.0 / rho
    lam = 0.25 * q / (b * (1 + rho))
    S = (M0 + lam * d0, M1 + lam * d1)
    W = (w * M0 + lam * (1 + w) * d0, w * M1 + lam * (1 + w) * d1)
    return W, w, S


def inside(p):
    return p[0] >= 0.0 and p[1] >= 0.0 and p[0] + p[1] <= 1.0


PQ = ((2.0, 1.0), (1.0, 2.0))     # two directions, neither along a triangle edge


def edge_roots(g0, gc, g1):
    """roots in [0,1] of the quadratic with Bezier values g0, gc, g1. The count follows from the end signs
    (zero counts as below) and the sign at the extremum. returns [(s, rising)] in order"""
    C0 = g0; A2 = g0 - 2 * gc + g1; B1 = 2 * (gc - g0)
    p0 = g0 > 0; p1 = g1 > 0
    disc = B1 * B1 - 4 * A2 * C0
    sq = math.sqrt(disc) if disc > 0 else 0.0
    sB = math.copysign(1.0, B1)
    qq = -0.5 * (B1 + sB * sq)
    ra = qq / A2 if A2 != 0.0 else None        # slope -sB sq
    rb = C0 / qq if qq != 0.0 else None        # slope +sB sq
    falling, rising = (ra, rb) if sB > 0 else (rb, ra)
    def cl(r, other, lo, hi):
        if r is None or r != r: r = other
        if r is None or r != r: r = 0.5 * (lo + hi)
        return min(max(r, lo), hi)
    if p0 != p1:
        return [(cl(rising, falling, 0.0, 1.0), True)] if p1 else [(cl(falling, rising, 0.0, 1.0), False)]
    if A2 == 0.0:
        return []
    sm = -B1 / (2 * A2)
    if not (0.0 < sm < 1.0):
        return []
    if ((C0 + 0.5 * B1 * sm) > 0) == p0:
        return []
    if p0:
        return [(cl(falling, None, 0.0, sm), False), (cl(rising, None, sm, 1.0), True)]
    return [(cl(rising, None, 0.0, sm), True), (cl(falling, None, sm, 1.0), False)]


def conic_arcs(g, pts, stat):
    """g: 6 coefficients with the level subtracted. pts: break points (u, v, label, perimeter, seq);
    label +1: the curve enters the triangle there, -1: leaves, 0: inner break point.
    returns arcs (A,B,W,w,S) along the direction (g_v,-g_u), inside the triangle"""
    g0, g1, g2, g3, g4, g5 = g
    H = (2 * g3, g4, 2 * g5)
    (p0, p1), (q0, q1) = PQ
    def gpq(p):
        gu = g1 + H[0] * p[0] + H[1] * p[1]; gv = g2 + H[1] * p[0] + H[2] * p[1]
        return gu * p0 + gv * p1, gu * q0 + gv * q1
    sect = {}
    for p in pts:
        ga, gb = gpq(p)
        sect.setdefault((ga >= 0, gb >= 0), []).append(p)
    for which, (d0_, d1_) in enumerate(PQ):
        n0 = H[0] * d0_ + H[1] * d1_; n1 = H[1] * d0_ + H[2] * d1_; off = g1 * d0_ + g2 * d1_
        nn = n0 * n0 + n1 * n1
        if nn == 0.0:
            continue
        pp = (-off * n0 / nn, -off * n1 / nn); d = (-n1, n0)
        A2 = g3 * d[0] * d[0] + g4 * d[0] * d[1] + g5 * d[1] * d[1]
        B1 = (g1 + H[0] * pp[0] + H[1] * pp[1]) * d[0] + (g2 + H[1] * pp[0] + H[2] * pp[1]) * d[1]
        C0 = g0 + g1 * pp[0] + g2 * pp[1] + g3 * pp[0] ** 2 + g4 * pp[0] * pp[1] + g5 * pp[1] ** 2
        disc = B1 * B1 - 4 * A2 * C0
        if disc < 0:
            continue
        qq = -0.5 * (B1 + math.copysign(math.sqrt(disc), B1))
        rs = []
        if A2 != 0.0: rs.append(qq / A2)
        if qq != 0.0: rs.append(C0 / qq)
        for s in rs:
            p = (pp[0] + s * d[0], pp[1] + s * d[1], 0, 0.0, 0)
            if not (abs(p[0]) < 1e6 and abs(p[1]) < 1e6):
                continue
            ga, gb = gpq(p)
            if which == 0:
                sect.setdefault((True, gb >= 0), []).append(p); sect.setdefault((False, gb >= 0), []).append(p)
            else:
                sect.setdefault((ga >= 0, True), []).append(p); sect.setdefault((ga >= 0, False), []).append(p)
    out = []
    det = p0 * q1 - q0 * p1
    for (sa, sb), L in sect.items():
        if len(L) < 2:
            continue
        s1 = 1.0 if sb else -1.0; s2 = -1.0 if sa else 1.0
        tau = lambda p: (s1 * (q1 * p[0] - q0 * p[1]) + s2 * (-p1 * p[0] + p0 * p[1])) / det
        L = sorted(L, key=lambda p: (tau(p), p[3], p[4]))
        for i in range(len(L) - 1):      # two roots at one place: the short way round the rim comes first
            A, B = L[i], L[i + 1]
            if A[2] != 0 and B[2] != 0 and tau(A) == tau(B) and B[3] - A[3] > 1.5:
                L[i], L[i + 1] = B, A
        state = None
        for p in L:
            if p[2] != 0:
                state = (p[2] < 0)
                break
        for A, B in zip(L[:-1], L[1:]):
            if A[2] != 0:
                state = (A[2] > 0)
            if tau(A) == tau(B):
                continue
            if state is None:
                _emit(A[:2], B[:2], H, g1, g2, out, stat, 0, True)
            elif state:
                _emit(A[:2], B[:2], H, g1, g2, out, stat, 0, False)
    return out


def _emit(A, B, H, g1, g2, out, stat, depth, test):
    pr = arc_param(A, B, H, g1, g2)
    if pr is None:
        stat['bad'] += 1
        return
    W, w, S = pr
    if test and not inside(S):
        return
    if (w > 1.25 or w < 0.8) and depth < 60 and S != A and S != B:
        _emit(A, S, H, g1, g2, out, stat, depth + 1, False)
        _emit(S, B, H, g1, g2, out, stat, depth + 1, False)
        return
    out.append((A, B, W, w, S))


def arc_pt(arc, t):
    A, B, W, w, S = arc
    s = 1 - t
    D = s * s + 2 * s * t * w + t * t
    return (s * s * A[0] + 2 * s * t * W[0] + t * t * B[0]) / D, (s * s * A[1] + 2 * s * t * W[1] + t * t * B[1]) / D


def arc_roots(arc, h, FA=None, FB=None):
    """roots in [0,1] of h(u,v)=0 along the arc, h = 6 coefficients. FA, FB: end values owned by a patch edge.
    returns [(t, rising)]"""
    def F(t):
        if t == 0.0 and FA is not None: return FA
        if t == 1.0 and FB is not None: return FB
        u, v = arc_pt(arc, t)
        return h[0] + h[1] * u + h[2] * v + h[3] * u * u + h[4] * u * v + h[5] * v * v
    def Fp(t):
        u, v = arc_pt(arc, t)
        return h[0] + h[1] * u + h[2] * v + h[3] * u * u + h[4] * u * v + h[5] * v * v
    w = arc[3]
    fv = []
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        s = 1 - t
        fv.append(Fp(t) * (s * s + 2 * s * t * w + t * t) ** 2)
    c = VI5 @ np.array(fv)
    dc = np.array([4 * c[4], 3 * c[3], 2 * c[2], c[1]])
    sp = [0.0, 1.0]
    if np.any(dc != 0) and np.all(np.isfinite(dc)):
        for r in np.roots(dc):
            if 0.0 < r.real < 1.0:
                sp.append(float(r.real))
    sp.sort()
    out = []
    fa = F(sp[0])
    for a, b in zip(sp[:-1], sp[1:]):
        fb = F(b)
        if (fa > 0) != (fb > 0) and b > a:
            if fa == 0.0: t = a
            elif fb == 0.0: t = b
            else: t = brentq(F, a, b, xtol=1e-300, rtol=8.9e-16, maxiter=200)
            out.append((t, fb > 0))
        fa = fb
    return out


# ---------------------------------------------------------------- the cut
def pmul(a, b):
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1))
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if a[i, j] != 0.0:
                out[i:i + b.shape[0], j:j + b.shape[1]] += a[i, j] * b
    return out


def cut(body, Rm, tr, n=12, plant=None, want_cost=False):
    """returns dict: W[cell] (4,3) wall numbers int f n_m dS, F[(a,level,jb,kc)] (3,) arc parts of faces,
    lines[(c,p,q)] list of (zeta, sign), stat"""
    verts = body['verts'] @ Rm.T + tr
    mids = body['mids'] @ Rm.T + tr
    E = body['edges']
    gx, gw = np.polynomial.legendre.leggauss(n)
    gx = 0.5 * (gx + 1); gw = 0.5 * gw
    g4x, g4w = np.polynomial.legendre.leggauss(4)
    g4x = 0.5 * (g4x + 1); g4w = 0.5 * g4w
    stat = dict(bad=0, arcs=0, nodes=0, segs=0, cross=0)
    # edge cuts, made once, in the edge's own direction (lower vertex number first)
    ecut = {}
    for (i, j), e in E.items():
        Pi = verts[i]; Pj = verts[j]; Cm = 2 * mids[e] - 0.5 * (Pi + Pj)
        for a in range(3):
            lo = min(Pi[a], Pj[a], Cm[a]); hi = max(Pi[a], Pj[a], Cm[a])
            d = {}
            for c in range(math.ceil(lo), math.floor(hi) + 1):
                rr = edge_roots(Pi[a] - c, Cm[a] - c, Pj[a] - c)
                pts3 = [(1 - s_) ** 2 * Pi + 2 * s_ * (1 - s_) * Cm + s_ * s_ * Pj for s_, _ in rr]
                d[c] = (Pi[a] - c > 0, rr, pts3)
            if d:
                ecut[(e, a)] = d
    Wd = {}; Fd = {}; lines = {}
    nplant = 0
    for it, t in enumerate(body['tris']):
        co = tri_coefs(body, verts, mids, t)
        # control points for the range
        P0 = co[0]; P1 = rev(co, 1.0, 0.0); P2 = rev(co, 0.0, 1.0)
        C01 = P0 + 0.5 * co[1]; C02 = P0 + 0.5 * co[2]; C12 = 0.5 * co[4] + C01 + C02 - P0
        ctl = np.array([P0, P1, P2, C01, C02, C12])
        lo = ctl.min(0); hi = ctl.max(0)
        levels = [list(range(math.ceil(lo[a]), math.floor(hi[a]) + 1)) for a in range(3)]
        brk = [dict((c, []) for c in levels[a]) for a in range(3)]
        canon = {}
        hyp = []
        loc = ((t[0], t[1]), (t[1], t[2]), (t[0], t[2]))
        seq = 0
        for k, (va, vb) in enumerate(loc):
            e = E[(min(va, vb), max(va, vb))]
            for a in range(3):
                for c, (sg0, rr, pts3) in ecut.get((e, a), {}).items():
                    for (s, rising), x3 in zip(rr, pts3):
                        if va > vb: s = 1.0 - s; rising = not rising
                        if plant is not None and it == plant[0] and k == plant[1] and a == plant[2] and nplant == 0:
                            s = s + plant[3]; nplant = 1
                        if k == 0: uv = (s, 0.0); per = s
                        elif k == 1: uv = (1.0 - s, s); per = 1.0 + s
                        else: uv = (0.0, s); per = 3.0 - s; rising = not rising
                        seq += 1
                        if c in brk[a]:
                            brk[a][c].append((uv[0], uv[1], -1 if rising else 1, per, seq))
                            canon[uv] = x3
                        if k == 1: hyp.append(s)
        ehyp = E[(min(t[1], t[2]), max(t[1], t[2]))]
        hyp_rev = t[1] > t[2]
        if not any(levels):
            # still the patch may hold wall of one cell: hypotenuse integral only
            pass
        # cross points: conic of axis a with levels of axis b > a
        for a in range(2):
            for c in levels[a]:
                g = co[:, a].copy(); g[0] -= c
                arcs = conic_arcs(g, brk[a][c], stat)
                for b in range(a + 1, 3):
                    cc = 3 - a - b
                    eps = 1.0 if (b - a) % 3 == 1 else -1.0
                    for c2 in levels[b]:
                        h = co[:, b].copy(); h[0] -= c2
                        for arc in arcs:
                            ea = canon.get(arc[0]); eb = canon.get(arc[1])
                            for tt, rising in arc_roots(arc, h, None if ea is None else ea[b] - c2, None if eb is None else eb[b] - c2):
                                p = arc_pt(arc, tt)
                                seq += 1
                                brk[a][c].append((p[0], p[1], 0, 0.0, seq)); brk[b][c2].append((p[0], p[1], 0, 0.0, seq))
                                zeta = float(rev(co[:, cc], p[0], p[1]))
                                sgn = eps * (1.0 if rising else -1.0)
                                lev = {a: c, b: c2}
                                lines.setdefault((cc, lev[(cc + 1) % 3], lev[(cc + 2) % 3]), []).append((zeta, sgn))
                                stat['cross'] += 1
        # final arcs
        U = []; Vv = []; dU = []; dV = []; meta = []
        for a in range(3):
            b = (a + 1) % 3; cc = (a + 2) % 3
            for c in levels[a]:
                g = co[:, a].copy(); g[0] -= c
                for arc in conic_arcs(g, brk[a][c], stat):
                    A, B, W, w, S = arc
                    s = 1 - gx
                    D = s * s + 2 * s * gx * w + gx * gx
                    Dp = -2 * s + 2 * (s - gx) * w + 2 * gx
                    for comp, lu, ld in ((0, U, dU), (1, Vv, dV)):
                        N = s * s * A[comp] + 2 * s * gx * W[comp] + gx * gx * B[comp]
                        Np = -2 * s * A[comp] + 2 * (s - gx) * W[comp] + 2 * gx * B[comp]
                        lu.append(N / D); ld.append(gw * (Np * D - N * Dp) / (D * D))
                    rS = rev(co, S[0], S[1])
                    meta.append((a, c, math.ceil(rS[b]) - 1, math.ceil(rS[cc]) - 1))
        na = len(meta)
        stat['arcs'] += na; stat['nodes'] += na * n
        # polynomials P_{f,m} = f N_m, Q = int_0^u P
        cu = [np.array([[co[1, m], co[4, m]], [2 * co[3, m], 0.0]]) for m in range(3)]   # r_u [i,j] u^i v^j
        cv_ = [np.array([[co[2, m], 2 * co[5, m]], [co[4, m], 0.0]]) for m in range(3)]
        Nn = [pmul(cu[(m + 1) % 3], cv_[(m + 2) % 3]) - pmul(cu[(m + 2) % 3], cv_[(m + 1) % 3]) for m in range(3)]
        fs = [np.array([[1.0]])] + [np.array([[co[0, m], co[2, m], co[5, m]], [co[1, m], co[4, m], 0.0], [co[3, m], 0.0, 0.0]]) for m in range(3)]
        Q = []
        for f in fs:
            row = []
            for m in range(3):
                Pm = pmul(f, Nn[m])
                Qm = np.zeros((Pm.shape[0] + 1, Pm.shape[1]))
                for i in range(Pm.shape[0]):
                    Qm[i + 1] = Pm[i] / (i + 1)
                row.append(Qm)
            Q.append(row)
        pv = np.polynomial.polynomial.polyval2d
        if na:
            U = np.array(U); Vv = np.array(Vv); dU = np.array(dU); dV = np.array(dV)
            r = [co[0, m] + co[1, m] * U + co[2, m] * Vv + co[3, m] * U * U + co[4, m] * U * Vv + co[5, m] * Vv * Vv for m in range(3)]
            dr = [(co[1, m] + 2 * co[3, m] * U + co[4, m] * Vv) * dU + (co[2, m] + co[4, m] * U + 2 * co[5, m] * Vv) * dV for m in range(3)]
            QI = np.array([[(pv(U, Vv, Q[f][m]) * dV).sum(1) for m in range(3)] for f in range(4)])   # (4,3,na)
            for ia, (a, c, jb, kc) in enumerate(meta):
                b = (a + 1) % 3; cc = (a + 2) % 3
                rb = r[b][ia]; rc = r[cc][ia]; drc = dr[cc][ia]
                key = (a, c, jb, kc)
                Fd[key] = Fd.get(key, 0.0) + np.array([(rb * drc).sum(), (0.5 * rb * rb * drc).sum(), (rb * rc * drc).sum()])
                cell = [0, 0, 0]; cell[b] = jb; cell[cc] = kc
                cell[a] = c; k1 = tuple(cell)
                cell[a] = c - 1; k0 = tuple(cell)
                Wd[k1] = Wd.get(k1, 0.0) + QI[:, :, ia]
                Wd[k0] = Wd.get(k0, 0.0) - QI[:, :, ia]
        # hypotenuse segments: u = 1-s, v = s
        hs = [0.0] + sorted(hyp) + [1.0]
        for s0, s1 in zip(hs[:-1], hs[1:]):
            if s1 <= s0: continue
            sm = 0.5 * (s0 + s1)
            xm = rev(co, 1 - sm, sm)
            smc = 1.0 - sm if hyp_rev else sm
            cell = []
            for a in range(3):
                idx = math.ceil(xm[a]) - 1
                d = ecut.get((ehyp, a), {})
                def above(c):
                    if c in d:
                        return d[c][0] ^ (sum(1 for s_, _ in d[c][1] if s_ < smc) % 2 == 1)
                    return xm[a] > c
                if above(idx + 1): idx += 1
                elif not above(idx): idx -= 1
                cell.append(idx)
            cell = tuple(cell)
            sn = s0 + (s1 - s0) * g4x; wn = (s1 - s0) * g4w
            I = np.array([[(pv(1 - sn, sn, Q[f][m]) * wn).sum() for m in range(3)] for f in range(4)])
            Wd[cell] = Wd.get(cell, 0.0) + I
            stat['segs'] += 1
    return dict(W=Wd, F=Fd, lines=lines, stat=stat)


def _L(lst, k):
    L0 = 0.0; L1 = 0.0
    for z, s in lst:
        if z < k + 1:
            zz = max(z, k)
            L0 += s * (k + 1 - zz)
            L1 += s * 0.5 * ((k + 1) ** 2 - zz * zz)
    return L0, L1


def face(res, a, lev, jb, kc):
    """[area, int r_b, int r_c] of body part of the cell face in plane r_a = lev"""
    cc = (a + 2) % 3
    out = np.array(res['F'].get((a, lev, jb, kc), np.zeros(3)), float).copy()
    for jj, sg in ((jb + 1, 1.0), (jb, -1.0)):
        lst = res['lines'].get((cc, lev, jj))
        if lst:
            L0, L1 = _L(lst, kc)
            out += sg * np.array([jj * L0, 0.5 * jj * jj * L0, jj * L1])
    return out


def cell_sums(res, cell):
    """closure matrix R (4,3): R[0,m] ~ 0, R[1+p,m] ~ V delta_pm ; scale = sum of face areas + wall"""
    R = np.array(res['W'].get(cell, np.zeros((4, 3))), float).copy()
    scale = np.linalg.norm(R[0])
    for a in range(3):
        b = (a + 1) % 3; cc = (a + 2) % 3
        for lev, sg in ((cell[a] + 1, 1.0), (cell[a], -1.0)):
            f = face(res, a, lev, cell[b], cell[cc])
            R[0, a] += sg * f[0]; R[1 + a, a] += sg * lev * f[0]
            R[1 + b, a] += sg * f[1]; R[1 + cc, a] += sg * f[2]
            scale += abs(f[0])
    return R, scale


def all_cells(res):
    ks = set(res['W'])
    lo = [min(k[i] for k in ks) for i in range(3)]; hi = [max(k[i] for k in ks) for i in range(3)]
    return [(i, j, k) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for k in range(lo[2], hi[2] + 1)]


def rot(axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def rand_pose(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    Rm = np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])
    return Rm, rng.uniform(0, 1, 3) + 0.0

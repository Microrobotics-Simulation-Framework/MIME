import numpy as np, numba as nb, scipy.sparse as sp
from geo import jit, phi, ends, wind, sdist
SH = 1 << 26
DEEP = -1
QI = 0
ARM = 'K'

def code(c):
    return (c[:, 0] + (SH >> 1)) * SH + c[:, 1] + (SH >> 1)

@jit
def find(u, lo, hi, v):
    e = hi
    while lo < hi:
        m = lo + hi >> 1
        if u[m] < v:
            lo = m + 1
        else:
            hi = m
    return lo if lo < e and u[lo] == v else -1

class Tree:

    def __init__(t, cells, h):
        t.h = h
        cells = [c[np.argsort(code(c))] for c in cells if len(c)]
        t.K = len(cells) - 1
        t.off = np.cumsum([0] + [len(c) for c in cells])
        t.ij = np.concatenate(cells)
        t.lev = np.repeat(np.arange(len(cells)), [len(c) for c in cells])
        t.code = np.concatenate([code(c) for c in cells])
        n = len(t.ij)
        t.par = np.full(n, -1)
        t.leaf = np.ones(n, bool)
        t.node = np.full((n, 9), -1)
        t.nn = 0
        t.full = np.zeros((n, 9), bool)
        t.nid = []
        t.nxy = []
        ab = np.array([(a, b) for a in range(3) for b in range(3)])
        for k, c in enumerate(cells):
            o = t.off[k]
            if k:
                q = t.off[k - 1] + np.searchsorted(t.code[t.off[k - 1]:t.off[k]], code(c >> 1))
                t.par[o:o + len(c)] = q
                t.leaf[q] = False
            z = (2 * c[:, None] + ab[None]).reshape(-1, 2)
            u, inv, cnt = np.unique(code(z), return_inverse=True, return_counts=True)
            x, y = (u // SH - (SH >> 1), u % SH - (SH >> 1))
            full = (cnt == np.where(x % 2 == 0, 2, 1) * np.where(y % 2 == 0, 2, 1)) | (k == 0)
            on = full & ~((k > 0) & (x % 2 == 0) & (y % 2 == 0))
            num = np.where(on, t.nn + np.cumsum(on) - 1, -1)
            t.nn += int(on.sum())
            t.node[o:o + len(c)] = num[inv].reshape(-1, 9)
            t.full[o:o + len(c)] = full[inv].reshape(-1, 9)
            t.nid.append(inv.reshape(-1, 9))
            t.nxy.append(np.stack([x, y], 1) * (h / 2 ** (k + 1)))
        t.key = t.code[t.leaf].tobytes()
        t.ridge = np.full((n, 9), -1)
        t.sdn = np.zeros((n, 9))
        t.nr = 0
        t.n = t.nn

    def locate(t, X):
        return _locate(t.code, t.off, t.h, X)

    def add_ridge(t, sd):
        for k in range(t.K + 1):
            s = slice(t.off[k], t.off[k + 1])
            Q = sd(t.nxy[k])[t.nid[k]]
            t.sdn[s] = Q
            cut = ~((Q >= 0).all(1) | (Q <= 0).all(1))
            m = np.zeros(len(t.nxy[k]), bool)
            m[t.nid[k][cut & t.leaf[s]]] = True
            full = np.zeros(len(m), bool)
            full[t.nid[k][t.full[s]]] = True
            m &= full
            num = np.where(m, t.nr + np.cumsum(m) - 1, -1)
            t.nr += int(m.sum())
            t.ridge[s] = np.where(cut[:, None], num[t.nid[k]], -1)
        t.ridge[t.ridge >= 0] += t.nn
        t.n = t.nn + t.nr

@jit
def _locate(cd, off, h, X):
    o = np.full(len(X), -1)
    for i in range(len(X)):
        H = h
        for k in range(len(off) - 1):
            c = (int(np.floor(X[i, 0] / H)) + (SH >> 1)) * SH + int(np.floor(X[i, 1] / H)) + (SH >> 1)
            q = find(cd, off[k], off[k + 1], c)
            if q < 0:
                break
            o[i] = q
            H /= 2
    return o

def union(a, b):
    if a.key == b.key:
        return a
    C = []
    for k in range(max(a.K, b.K) + 1):
        z = [t.ij[t.off[k]:t.off[k + 1]] for t in (a, b) if k <= t.K]
        C.append(np.unique(np.concatenate(z), axis=0))
    return Tree(C, a.h)

@jit
def spans(p, x0, x1, y0, y1, out):
    if p[0] == 0:
        lo, hi = (0.0, 1.0)
        for k in range(2):
            a = p[2 + k]
            d = p[4 + k] - a
            u, v = (x0, x1) if k == 0 else (y0, y1)
            if abs(d) < 1e-15:
                if a < u - 1e-13 or a > v + 1e-13:
                    return 0
            else:
                s, t = ((u - a) / d, (v - a) / d)
                if s > t:
                    s, t = (t, s)
                lo = max(lo, s)
                hi = min(hi, t)
        if hi - lo > 1e-14:
            out[0, 0] = lo
            out[0, 1] = hi
            return 1
        return 0
    r, a0, a1 = (p[4], p[5], p[6])
    c = np.empty(18)
    n = 2
    c[0] = a0
    c[1] = a1
    for u in (x0, x1):
        z = (u - p[2]) / r
        if abs(z) < 1:
            t = np.arccos(z)
            for q in (t, -t):
                q = a0 + (q - a0) % (2 * np.pi)
                if q < a1:
                    c[n] = q
                    n += 1
    for u in (y0, y1):
        z = (u - p[3]) / r
        if abs(z) < 1:
            t = np.arcsin(z)
            for q in (t, np.pi - t):
                q = a0 + (q - a0) % (2 * np.pi)
                if q < a1:
                    c[n] = q
                    n += 1
    c = np.sort(c[:n])
    m = 0
    for i in range(n - 1):
        if c[i + 1] - c[i] < 1e-14:
            continue
        q = 0.5 * (c[i] + c[i + 1])
        x, y = (p[2] + r * np.cos(q), p[3] + r * np.sin(q))
        if x0 <= x <= x1 and y0 <= y <= y1:
            out[m, 0] = c[i]
            out[m, 1] = c[i + 1]
            m += 1
    return m

@jit
def bbox(P):
    o = np.empty((len(P), 4))
    for i in range(len(P)):
        p = P[i]
        x0, y0, x1, y1 = ends(p)
        a, b, c, d = (min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1))
        if p[0] == 1:
            for q in range(-16, 17):
                t = q * np.pi / 2
                if p[5] < t < p[6]:
                    x, y = (p[2] + p[4] * np.cos(t), p[3] + p[4] * np.sin(t))
                    a = min(a, x)
                    b = max(b, x)
                    c = min(c, y)
                    d = max(d, y)
        o[i] = (a, b, c, d)
    return o

@jit
def boxpoints(B, E, bb, t1, w1, Q):
    ng = len(t1)
    cap = max(1024, len(B) * ng * ng * 2)
    X = np.empty((cap, 2))
    W = np.empty(cap)
    Ib = np.empty(cap, np.int64)
    Is = np.empty(cap, np.int64)
    n = 0
    ms = 1024
    M = np.empty((ms, 2))
    ns = 0
    bad = np.zeros(len(B), nb.boolean)
    e = 1e-12
    tmp = np.empty((20, 2))
    S = np.empty((4096, 3))
    br = np.empty(9000)
    for ib in range(len(B)):
        x0, x1, y0, y1 = B[ib]
        m = 0
        for j in range(len(E)):
            if bb[j, 0] <= x1 + e and bb[j, 1] >= x0 - e and (bb[j, 2] <= y1 + e) and (bb[j, 3] >= y0 - e):
                for q in range(spans(E[j], x0, x1, y0, y1, tmp)):
                    S[m, 0] = j
                    S[m, 1] = tmp[q, 0]
                    S[m, 2] = tmp[q, 1]
                    m += 1
        q0 = q1 = 1.0
        l0 = l1 = 0.0
        for i in range(m):
            p = E[int(S[i, 0])]
            s, t = (S[i, 1], S[i, 2])
            if p[0] == 1:
                a, b = (np.sin(s), np.sin(t))
                q0 = min(q0, 0.0 if a * b <= 0 else min(abs(a), abs(b)))
                l1 += p[4] * abs(b - a)
                a, b = (np.cos(s), np.cos(t))
                q1 = min(q1, 0.0 if a * b <= 0 else min(abs(a), abs(b)))
                l0 += p[4] * abs(b - a)
            else:
                l0 += abs(p[4] - p[2]) * (t - s)
                l1 += abs(p[5] - p[3]) * (t - s)
        if max(q0, q1) < 0.45:
            bad[ib] = True
            continue
        k = (0 if l0 >= l1 else 1) if min(q0, q1) >= 0.45 else 0 if q0 > q1 else 1
        xa, xb, ya, yb = (x0, x1, y0, y1) if k == 0 else (y0, y1, x0, x1)
        br[0] = xa
        br[1] = xb
        nbk = 2
        R = np.empty((m, 3))
        for i in range(m):
            p = E[int(S[i, 0])]
            s, t = (S[i, 1], S[i, 2])
            if p[0] == 0:
                u, v = (p[2 + k] + (p[4 + k] - p[2 + k]) * s, p[2 + k] + (p[4 + k] - p[2 + k]) * t)
            else:
                u, v = (p[2] + p[4] * np.cos(s), p[2] + p[4] * np.cos(t)) if k == 0 else (p[3] + p[4] * np.sin(s), p[3] + p[4] * np.sin(t))
            if u > v:
                u, v = (v, u)
            R[i] = (u, v, 0.5 * (s + t))
            br[nbk] = min(xb, max(xa, u))
            br[nbk + 1] = min(xb, max(xa, v))
            nbk += 2
        for i in range(len(Q)):
            if x0 < Q[i, 0] < x1 and y0 < Q[i, 1] < y1:
                br[nbk] = Q[i, k]
                nbk += 1
        b_ = np.sort(br[:nbk])
        prev = b_[0]
        for z in range(1, nbk):
            if b_[z] - prev < 2e-13:
                continue
            u, v = (prev, b_[z])
            prev = v
            mid = 0.5 * (u + v)
            Y = np.empty((m + 2, ng + 1))
            Y[0] = ya
            Y[1] = yb
            ny = 2
            for i in range(m):
                if not R[i, 0] < mid < R[i, 1]:
                    continue
                p = E[int(S[i, 0])]
                for g in range(ng + 1):
                    x = u + (v - u) * t1[g] if g < ng else mid
                    if p[0] == 0:
                        y = p[3 - k] + (p[5 - k] - p[3 - k]) * (x - p[2 + k]) / (p[4 + k] - p[2 + k])
                    else:
                        c = np.sin(R[i, 2]) if k == 0 else np.cos(R[i, 2])
                        y = p[3 - k] + np.sqrt(max(p[4] ** 2 - (x - p[2 + k]) ** 2, 0.0)) * (1.0 if c > 0 else -1.0)
                    Y[ny, g] = min(yb, max(ya, y))
                ny += 1
            o = np.argsort(Y[:ny, ng])
            for a in range(ny - 1):
                lo, hi = (Y[o[a]], Y[o[a + 1]])
                if hi[ng] - lo[ng] < 1e-13:
                    continue
                if n + ng * ng > len(W):
                    X2 = np.empty((2 * len(W), 2))
                    X2[:n] = X[:n]
                    W2 = np.empty(2 * len(W))
                    W2[:n] = W[:n]
                    I2 = np.empty(2 * len(W), np.int64)
                    I2[:n] = Ib[:n]
                    I3 = np.empty(2 * len(W), np.int64)
                    I3[:n] = Is[:n]
                    X, W, Ib, Is = (X2, W2, I2, I3)
                if ns >= len(M):
                    M2 = np.empty((2 * len(M), 2))
                    M2[:ns] = M[:ns]
                    M = M2
                for g in range(ng):
                    H = max(hi[g] - lo[g], 0.0)
                    x = u + (v - u) * t1[g]
                    for f in range(ng):
                        y = lo[g] + H * t1[f]
                        if k == 0:
                            X[n, 0] = x
                            X[n, 1] = y
                        else:
                            X[n, 0] = y
                            X[n, 1] = x
                        W[n] = (v - u) * w1[g] * H * w1[f]
                        Ib[n] = ib
                        Is[n] = ns
                        n += 1
                y = 0.5 * (lo[ng] + hi[ng])
                if k == 0:
                    M[ns, 0] = mid
                    M[ns, 1] = y
                else:
                    M[ns, 0] = y
                    M[ns, 1] = mid
                ns += 1
    return (X[:n], W[:n], Ib[:n], Is[:n], M[:ns], bad)

@jit
def classify(P, st, kind, X):
    o = np.full(len(X), -1)
    for i in range(len(X)):
        for c in range(len(st) - 1):
            w = abs(wind(P, st[c], st[c + 1], X[i, 0], X[i, 1])) > 0.5
            if kind[c] == -2:
                if not w:
                    o[i] = -2
                    break
            elif w:
                o[i] = kind[c]
                break
    return o

class Geom:

    def __init__(g, curves, owners, nown):
        g.P = np.concatenate([c for c, _ in curves])
        g.kind = np.array([k for _, k in curves])
        g.st = np.cumsum([0] + [len(c) for c, _ in curves])
        g.own = np.concatenate(owners)
        g.nown = nown
        m = g.own >= 0
        g.N = g.P[m].copy()
        g.N[:, 1] = g.own[m]
        g.bb = bbox(g.P)

    def mat(g, X):
        return classify(g.P, g.st, g.kind, X)

    def fields(g, X, mat):
        N = len(X)
        Ph, dPh, sh, dsh = (np.zeros(N), np.zeros((N, 2)), np.zeros((N, g.nown)), np.zeros((N, g.nown, 2)))
        r = np.zeros(N, bool)
        for b in range(g.nown):
            m = mat == g.bodyof[b]
            r |= m
            sh[m, b] = 1.0
            Ph[m] = np.inf
        f = np.flatnonzero(~r)
        if len(g.N) and len(f):
            A = phi(g.N, g.nown, X[f])
            P, dP = (A[:, :, 0].sum(1), A[:, :, 1:].sum(1))
            Ph[f] = P
            dPh[f] = dP
            s = A[:, :, 0] / P[:, None]
            sh[f] = s
            dsh[f] = (A[:, :, 1:] - s[:, :, None] * dP[:, None]) / P[:, None, None]
        return (Ph, dPh, sh, dsh)
RULE = None
XB = 0

def meets(A, B):
    o = []

    def on(p, x):
        if p[0] == 0:
            q = p[4:6] - p[2:4]
            s = (x - p[2:4]) @ q / (q @ q)
            return -1e-09 < s < 1 + 1e-09
        th = np.arctan2(x[1] - p[3], x[0] - p[2])
        return abs((th - 0.5 * (p[5] + p[6]) + np.pi) % (2 * np.pi) - np.pi) <= 0.5 * abs(p[6] - p[5]) + 1e-09

    def line(p, q):
        d = p[4:6] - p[2:4]
        if q[0] == 0:
            e = q[4:6] - q[2:4]
            D = d[0] * e[1] - d[1] * e[0]
            w = q[2:4] - p[2:4]
            return [] if abs(D) < 1e-13 * np.hypot(*d) * np.hypot(*e) else [p[2:4] + d * (w[0] * e[1] - w[1] * e[0]) / D]
        w = p[2:4] - q[2:4]
        a, b, c = (d @ d, w @ d, w @ w - q[4] ** 2)
        D = b * b - a * c
        return [] if D <= 0 else [p[2:4] + d * (-b + s * np.sqrt(D)) / a for s in (-1, 1)]
    for p in A:
        for q in B:
            if p[0] == 0:
                z = line(p, q)
            elif q[0] == 0:
                z = line(q, p)
            else:
                w = q[2:4] - p[2:4]
                D = np.hypot(*w)
                if D < 1e-14:
                    continue
                a = (D * D + p[4] ** 2 - q[4] ** 2) / (2 * D)
                c = p[4] ** 2 - a * a
                if c <= 0:
                    continue
                u = w / D
                z = [p[2:4] + a * u + s * np.sqrt(c) * np.array([-u[1], u[0]]) for s in (-1, 1)]
            o += [x for x in z if on(p, x) and on(q, x)]
    return np.array(o).reshape(-1, 2)
PIECE = 0

@jit
def quarter(P):
    o = np.empty((len(P) * 6, 8))
    n = 0
    for i in range(len(P)):
        p = P[i]
        if p[0] == 0:
            o[n] = p
            n += 1
            continue
        a = p[5]
        for q in range(-16, 17):
            t = q * np.pi / 2
            if a < t < p[6]:
                o[n] = p
                o[n, 5] = a
                o[n, 6] = t
                n += 1
                a = t
        o[n] = p
        o[n, 5] = a
        n += 1
    return o[:n]

@jit
def _yat(p, x):
    if p[0] == 0:
        return p[3] + (p[5] - p[3]) * (x - p[2]) / (p[4] - p[2])
    return p[3] + np.sqrt(max(p[4] ** 2 - (x - p[2]) ** 2, 0.0)) * (1.0 if np.sin(0.5 * (p[5] + p[6])) > 0 else -1.0)

@jit
def piecepoints(B, E, t1, w1, Q):
    ng = len(t1)
    cap = max(1024, len(B) * ng * ng * 2)
    X = np.empty((cap, 2))
    W = np.empty(cap)
    Ib = np.empty(cap, np.int64)
    Is = np.empty(cap, np.int64)
    n = 0
    M = np.empty((1024, 2))
    ns = 0
    NE = len(E)
    xr = np.empty((NE, 4))
    up = np.zeros(NE, nb.boolean)
    for j in range(NE):
        a, b, c, d = ends(E[j])
        xr[j] = (min(a, c), max(a, c), min(b, d), max(b, d))
        up[j] = xr[j, 1] - xr[j, 0] < 1e-13
    act = np.empty(NE, np.int64)
    ev = np.empty(4 * NE + len(Q) + 8)
    bar = np.empty(NE + 1)
    pc = np.empty((4 * (NE + 2) * 4, 2), np.int64)
    pu = np.empty((len(pc), 2))
    ps = np.empty(len(pc), np.int64)
    pf = np.empty(len(pc), np.int64)
    ys = np.empty(NE + 2)
    idn = np.empty(NE + 2, np.int64)
    for ib in range(len(B)):
        x0, x1, y0, y1 = B[ib]
        m = 0
        ne = 2
        ev[0] = x0
        ev[1] = x1
        nbar = 0
        for j in range(NE):
            if xr[j, 0] > x1 or xr[j, 1] < x0:
                continue
            for u in (xr[j, 0], xr[j, 1]):
                if x0 < u < x1:
                    ev[ne] = u
                    ne += 1
            if up[j]:
                bar[nbar] = xr[j, 0]
                nbar += 1
                continue
            act[m] = j
            m += 1
            p = E[j]
            for yf in (y0, y1):
                if not xr[j, 2] < yf < xr[j, 3]:
                    continue
                if p[0] == 0:
                    u = p[2] + (p[4] - p[2]) * (yf - p[3]) / (p[5] - p[3])
                else:
                    u = p[2] + np.sqrt(max(p[4] ** 2 - (yf - p[3]) ** 2, 0.0)) * (1.0 if np.cos(0.5 * (p[5] + p[6])) > 0 else -1.0)
                u = min(xr[j, 1], max(xr[j, 0], u))
                if x0 < u < x1:
                    ev[ne] = u
                    ne += 1
        for i in range(len(Q)):
            if x0 < Q[i, 0] < x1:
                ev[ne] = Q[i, 0]
                ne += 1
        b_ = np.sort(ev[:ne])
        prev = b_[0]
        np_ = 0
        k = 0
        for z in range(1, ne):
            if b_[z] - prev < 1e-12:
                continue
            u, v = (prev, b_[z])
            prev = v
            mid = 0.5 * (u + v)
            k += 1
            ny = 0
            for i in range(m):
                j = act[i]
                if xr[j, 0] < mid < xr[j, 1]:
                    y = _yat(E[j], mid)
                    ys[ny] = y
                    idn[ny] = j
                    ny += 1
            o = np.argsort(ys[:ny])
            wall = False
            for i in range(nbar):
                wall |= abs(bar[i] - u) < 1e-12
            for a in range(ny + 1):
                lo = -1 if a == 0 else idn[o[a - 1]]
                hi = -2 if a == ny else idn[o[a]]
                hit = -1
                if lo >= 0 and ys[o[a - 1]] >= y1 or (hi >= 0 and ys[o[a]] <= y0):
                    continue
                fl = (1 if lo >= 0 and ys[o[a - 1]] > y0 else 0) + (2 if hi >= 0 and ys[o[a]] < y1 else 0)
                if not wall:
                    for r in range(np_):
                        if ps[r] == k - 1 and pc[r, 0] == lo and (pc[r, 1] == hi) and (pf[r] == fl):
                            hit = r
                if hit < 0:
                    if np_ >= len(pc):
                        raise ValueError('pieces')
                    hit = np_
                    np_ += 1
                    pc[hit, 0] = lo
                    pc[hit, 1] = hi
                    pf[hit] = fl
                    pu[hit, 0] = u
                pu[hit, 1] = v
                ps[hit] = k
        for r in range(np_):
            lo, hi = pc[r]
            u, v = pu[r]
            lo = lo if pf[r] & 1 else -1
            hi = hi if pf[r] & 2 else -2
            la = lo >= 0 and E[lo, 0] == 1
            ha = hi >= 0 and E[hi, 0] == 1
            mode = 2 if la and ha else 1 if la or ha else 0
            if mode == 1:
                p = E[lo if la else hi]
                s = 1.0 if np.sin(0.5 * (p[5] + p[6])) > 0 else -1.0
                ta = np.arccos(min(1.0, max(-1.0, (u - p[2]) / p[4])))
                tb = np.arccos(min(1.0, max(-1.0, (v - p[2]) / p[4])))
            if n + ng * ng > len(W):
                X2 = np.empty((2 * len(W), 2))
                X2[:n] = X[:n]
                W2 = np.empty(2 * len(W))
                W2[:n] = W[:n]
                I2 = np.empty(2 * len(W), np.int64)
                I2[:n] = Ib[:n]
                I3 = np.empty(2 * len(W), np.int64)
                I3[:n] = Is[:n]
                X, W, Ib, Is = (X2, W2, I2, I3)
            if ns >= len(M):
                M2 = np.empty((2 * len(M), 2))
                M2[:ns] = M[:ns]
                M = M2
            x = 0.5 * (u + v)
            yl = y0 if lo < 0 else _yat(E[lo], x)
            yh = y1 if hi < 0 else _yat(E[hi], x)
            M[ns, 0] = x
            M[ns, 1] = 0.5 * (yl + yh)
            for g in range(ng):
                if mode == 1:
                    th = ta + (tb - ta) * t1[g]
                    x = p[2] + p[4] * np.cos(th)
                    wx = abs(tb - ta) * p[4] * np.sin(th) * w1[g]
                    ya = p[3] + s * p[4] * np.sin(th)
                elif mode == 2:
                    x = 0.5 * (u + v) - 0.5 * (v - u) * np.cos(np.pi * t1[g])
                    wx = 0.5 * (v - u) * np.pi * np.sin(np.pi * t1[g]) * w1[g]
                    ya = 0.0
                else:
                    x = u + (v - u) * t1[g]
                    wx = (v - u) * w1[g]
                    ya = 0.0
                yl = y0 if lo < 0 else ya if mode == 1 and la else _yat(E[lo], x)
                yh = y1 if hi < 0 else ya if mode == 1 and ha else _yat(E[hi], x)
                yl = min(y1, max(y0, yl))
                yh = min(y1, max(y0, yh))
                H = max(yh - yl, 0.0)
                for f in range(ng):
                    X[n, 0] = x
                    X[n, 1] = yl + H * t1[f]
                    W[n] = wx * H * w1[f]
                    Ib[n] = ib
                    Is[n] = ns
                    n += 1
            ns += 1
    return (X[:n], W[:n], Ib[:n], Is[:n], M[:ns])

@jit
def _pose(p, u, tau, c0, D, dth, o):
    k, m = (np.cos(dth * tau), np.sin(dth * tau))
    cx, cy = (c0[0] + D[0] * tau, c0[1] + D[1] * tau)
    if p[0] == 0:
        x, y = (p[2] + (p[4] - p[2]) * u, p[3] + (p[5] - p[3]) * u)
        nx, ny = (p[5] - p[3], p[2] - p[4])
    else:
        a, b = (np.cos(u), np.sin(u))
        x, y = (p[2] + p[4] * a, p[3] + p[4] * b)
        nx, ny = (p[7] * p[4] * a, p[7] * p[4] * b)
    x -= c0[0]
    y -= c0[1]
    rx, ry = (k * x - m * y, m * x + k * y)
    o[0] = cx + rx
    o[1] = cy + ry
    o[2] = D[0] - dth * ry
    o[3] = D[1] + dth * rx
    o[4] = k * nx - m * ny
    o[5] = m * nx + k * ny

@jit
def _taus(p, u, c0, D, dth, H, T, o):
    n = 2
    T[0] = 0.0
    T[1] = 1.0
    for ax in (0, 1):
        _pose(p, u, 0.0, c0, D, dth, o)
        x0, v0 = (o[ax], o[2 + ax])
        _pose(p, u, 1.0, c0, D, dth, o)
        x1, v1 = (o[ax], o[2 + ax])
        e = 1.0
        if v0 * v1 < 0:
            a, b = (0.0, 1.0)
            for _ in range(60):
                e = 0.5 * (a + b)
                _pose(p, u, e, c0, D, dth, o)
                if o[2 + ax] * v0 > 0:
                    a = e
                else:
                    b = e
        for z in range(2 if e < 1.0 else 1):
            a, b = (0.0, e) if z == 0 else (e, 1.0)
            _pose(p, u, a, c0, D, dth, o)
            xa = o[ax]
            _pose(p, u, b, c0, D, dth, o)
            xb = o[ax]
            for i in range(int(np.floor(min(xa, xb) / H)) + 1, int(np.ceil(max(xa, xb) / H))):
                y = i * H
                lo, hi, t = (a, b, a + (b - a) * (y - xa) / (xb - xa))
                for _ in range(60):
                    _pose(p, u, t, c0, D, dth, o)
                    f = o[ax] - y
                    if f == 0:
                        break
                    if (f > 0) == (xb > xa):
                        hi = t
                    else:
                        lo = t
                    s = t - f / o[2 + ax] if o[2 + ax] != 0 else 0.5 * (lo + hi)
                    s = s if lo < s < hi else 0.5 * (lo + hi)
                    if abs(s - t) < 1e-16:
                        break
                    t = s
                T[n] = t
                n += 1
    T[:n].sort()
    return n

@jit
def _breaks(p, c0, D, dth, H, B):
    a, b = (0.0, 1.0) if p[0] == 0 else (p[5], p[6])
    n = 2
    B[0] = a
    B[1] = b
    k, m = (np.cos(dth), np.sin(dth))
    x0 = y0 = np.inf
    x1 = y1 = -np.inf
    for e in (0, 1):
        if e == 0:
            q0, q1, q2, q3, sh = (p[2], p[3], p[4], p[5], 0.0)
        else:
            q0, q1 = (p[2] - c0[0], p[3] - c0[1])
            q0, q1 = (c0[0] + D[0] + k * q0 - m * q1, c0[1] + D[1] + m * q0 + k * q1)
            q2, q3, sh = (p[4], p[5], dth)
            if p[0] == 0:
                q2, q3 = (p[4] - c0[0], p[5] - c0[1])
                q2, q3 = (c0[0] + D[0] + k * q2 - m * q3, c0[1] + D[1] + m * q2 + k * q3)
        if p[0] == 0:
            for ax in (0, 1):
                u, v = (q0, q2) if ax == 0 else (q1, q3)
                for i in range(int(np.floor(min(u, v) / H)) + 1, int(np.ceil(max(u, v) / H))):
                    B[n] = (i * H - u) / (v - u)
                    n += 1
            x0, x1, y0, y1 = (min(x0, q0, q2), max(x1, q0, q2), min(y0, q1, q3), max(y1, q1, q3))
        else:
            r = p[4]
            x0, x1, y0, y1 = (min(x0, q0 - r), max(x1, q0 + r), min(y0, q1 - r), max(y1, q1 + r))
            for ax in (0, 1):
                c = q0 if ax == 0 else q1
                for i in range(int(np.ceil((c - r) / H)), int(np.floor((c + r) / H)) + 1):
                    t = np.arccos(min(1.0, max(-1.0, (i * H - c) / r)))
                    for s in (t, -t):
                        z = s + (0.0 if ax == 0 else np.pi / 2) - sh
                        for w in range(-3, 4):
                            if a < z + 2 * np.pi * w < b:
                                B[n] = z + 2 * np.pi * w
                                n += 1
            for w in range(-16, 17):
                if a < w * np.pi / 2 - sh < b:
                    B[n] = w * np.pi / 2 - sh
                    n += 1
    L2 = (p[4] - p[2]) ** 2 + (p[5] - p[3]) ** 2
    f3 = np.empty(3)

    def back(t, vx, vy, md):
        if md == 1:
            vy = c0[1] + D[1] * t + D[0] / dth
        if md == 2:
            vx = c0[0] + D[0] * t - D[1] / dth
        k, m = (np.cos(dth * t), np.sin(dth * t))
        x, y = (vx - c0[0] - D[0] * t, vy - c0[1] - D[1] * t)
        return (c0[0] + k * x + m * y, c0[1] - m * x + k * y)

    def fun(t, vx, vy, md):
        x, y = back(t, vx, vy, md)
        return (x - p[2]) * (p[5] - p[3]) - (y - p[3]) * (p[4] - p[2]) if p[0] == 0 else 0.5 * ((x - p[2]) ** 2 + (y - p[3]) ** 2 - p[4] ** 2)
    e = 1e-09
    far = np.hypot(D[0], D[1]) + abs(dth) * 40.0
    ia, ib, ja, jb = (int(np.ceil((x0 - e) / H)), int(np.floor((x1 + e) / H)), int(np.ceil((y0 - e) / H)), int(np.floor((y1 + e) / H)))
    for md in range(3 if dth != 0 else 1):
        for i in range(ia if md < 2 else 0, ib + 1 if md < 2 else 1):
            for j in range(ja if md != 1 else 0, jb + 1 if md != 1 else 1):
                vx, vy = (i * H, j * H)
                f3[0], f3[1], f3[2] = (fun(0.0, vx, vy, md), fun(0.5, vx, vy, md), fun(1.0, vx, vy, md))
                if abs(f3[0]) > (p[4] * 2 * far + far * far if p[0] == 1 else far * np.sqrt(L2)):
                    continue
                C = f3[0]
                A = 2 * (f3[0] + f3[2] - 2 * f3[1])
                Bq = f3[2] - f3[0] - A
                d = Bq * Bq - 4 * A * C
                if d < 0:
                    continue
                q = -0.5 * (Bq + (np.sqrt(d) if Bq >= 0 else -np.sqrt(d)))
                for z in (0, 1):
                    den = q if z == 0 else A
                    num = C if z == 0 else q
                    if den == 0:
                        continue
                    t = num / den
                    if not -0.01 < t < 1.01:
                        continue
                    for _ in range(4):
                        g = (fun(t + 0.0001, vx, vy, md) - fun(t - 0.0001, vx, vy, md)) / 0.0002
                        if g != 0:
                            t -= fun(t, vx, vy, md) / g
                    if not 0 < t < 1:
                        continue
                    x, y = back(t, vx, vy, md)
                    if p[0] == 0:
                        u = ((x - p[2]) * (p[4] - p[2]) + (y - p[3]) * (p[5] - p[3])) / L2
                    else:
                        am = 0.5 * (a + b)
                        u = am + (np.arctan2(y - p[3], x - p[2]) - am + np.pi) % (2 * np.pi) - np.pi
                    if a < u < b:
                        B[n] = u
                        n += 1
    B[:n].sort()
    return n

@jit
def _swept(P, c0, D, dth, H, t1, w1):
    X = np.empty((4096, 2))
    W = np.empty(4096)
    n = 0
    ng = len(t1)
    B = np.empty(4000)
    T = np.empty(200)
    o = np.empty(6)
    for j in range(len(P)):
        p = P[j]
        nb_ = _breaks(p, c0, D, dth, H, B)
        for z in range(nb_ - 1):
            u0, u1 = (B[z], B[z + 1])
            if not u1 > u0:
                continue
            for g in range(ng):
                u = u0 + (u1 - u0) * t1[g]
                nt = _taus(p, u, c0, D, dth, H, T, o)
                for k in range(nt - 1):
                    a, b = (T[k], T[k + 1])
                    if not b > a:
                        continue
                    if n + ng > len(W):
                        X2 = np.empty((2 * len(W), 2))
                        X2[:n] = X[:n]
                        W2 = np.empty(2 * len(W))
                        W2[:n] = W[:n]
                        X, W = (X2, W2)
                    for f in range(ng):
                        _pose(p, u, a + (b - a) * t1[f], c0, D, dth, o)
                        X[n, 0] = o[0]
                        X[n, 1] = o[1]
                        W[n] = -(o[2] * o[4] + o[3] * o[5]) * (u1 - u0) * w1[g] * (b - a) * w1[f]
                        n += 1
    return (X[:n], W[:n])

def swept(curves, c0, c1, dth, H, n):
    t, w = np.polynomial.legendre.leggauss(n)
    return _swept(np.concatenate(curves), np.asarray(c0, float), np.asarray(c1, float) - np.asarray(c0, float), float(dth), float(H), 0.5 * (t + 1), 0.5 * w)
CNT = dict(ev=0, keep=0)

def facedist(E, X):
    d = np.full(len(X), np.inf)
    for p in E:
        if p[0] == 0:
            q = p[4:6] - p[2:4]
            w = X - p[2:4]
            s = np.clip(w @ q / max(q @ q, 1e-300), 0, 1)
            z = np.hypot(*(w - s[:, None] * q).T)
        else:
            w = X - p[2:4]
            r = np.hypot(*w.T)
            th = np.arctan2(w[:, 1], w[:, 0])
            m = 0.5 * (p[5] + p[6])
            on = abs((th - m + np.pi) % (2 * np.pi) - np.pi) <= 0.5 * abs(p[6] - p[5])
            e = np.array([[np.cos(t), np.sin(t)] for t in p[5:7]]) * p[4]
            z = np.where(on, abs(r - p[4]), np.minimum(*(np.hypot(*(w - v).T) for v in e)))
        d = np.minimum(d, z)
    return d

def quadrature(tree, g, tol, ng=6, extra=(), inside=False, maxlev=14):
    t1, w1 = np.polynomial.legendre.leggauss(ng)
    t1, w1 = (0.5 * (t1 + 1), 0.5 * w1)
    E = np.concatenate([g.P] + [e.P for e in extra])
    bb = np.concatenate([g.bb] + [e.bb for e in extra])
    lf = np.flatnonzero(tree.leaf)
    H = tree.h / 2.0 ** tree.lev[lf]
    c = tree.ij[lf] * H[:, None]
    B = np.stack([c[:, 0], c[:, 0] + H, c[:, 1], c[:, 1] + H], 1)
    cell = np.arange(len(lf))
    keep = []
    if PIECE:
        extra = () if PIECE == 2 else extra
        Eo = [np.array([p for p in e.P if not any((abs(p - q).max() < 1e-13 for q in g.P))]).reshape(-1, 8) for e in extra]
        Qp = np.concatenate([meets(g.P, e) for e in Eo] + [np.empty((0, 2))])
        X, W, ib, st, M = piecepoints(B, quarter(np.concatenate([g.P] + Eo)), t1, w1, Qp)
        mm = g.mat(M)
        m = mm[st]
        k = (m != -2 if inside else (m != -2) & ~np.isin(m, g.bodyof[g.bodyof >= 0])) & (W > 0)
        X, W, ib, m = (X[k], W[k], ib[k], m[k])
        F = g.fields(X, m)
        CNT['ev'] += len(X)
        CNT['keep'] += len(X)
        return (X, W, lf[ib], m, F)
    QX = np.concatenate([meets(g.P, e.P) for e in extra] + [np.empty((0, 2))]) if XB else np.empty((0, 2))

    def ev(B, cell):
        X, W, ib, st, M, bad = boxpoints(B, E, bb, t1, w1, QX)
        mm = g.mat(M)
        m = mm[st]
        k = m != -2 if inside else (m != -2) & ~np.isin(m, g.bodyof[g.bodyof >= 0])
        X, W, ib, m = (X[k], W[k], ib[k], m[k])
        F = g.fields(X, m)
        Hq = H[cell[ib]]
        CNT['ev'] += len(X)
        Hq = np.full(len(Hq), tree.h / 2.0 ** (tree.K if DEEP < 0 else DEEP)) if QI else Hq
        a = np.where(np.isinf(F[0]), 0.0, 1 / (1 + Hq * np.where(np.isinf(F[0]), 0, F[0])))
        q = np.concatenate([np.ones((len(X), 1)), ((Hq * a * a) ** 2 * (F[1] ** 2).sum(1) + (a / Hq) ** 2)[:, None], (F[3] ** 2).sum(2)], 1)
        S = np.stack([np.bincount(ib, W * q[:, j], len(B)) for j in range(q.shape[1])], 1)
        return (X, W, ib, m, F, S, bad)
    if RULE is not None:

        def cut(B, c):
            xm, ym = (0.5 * (B[:, 0] + B[:, 1]), 0.5 * (B[:, 2] + B[:, 3]))
            return (np.concatenate([np.stack(z, 1) for z in ((B[:, 0], xm, B[:, 2], ym), (xm, B[:, 1], B[:, 2], ym), (B[:, 0], xm, ym, B[:, 3]), (xm, B[:, 1], ym, B[:, 3]))]), np.tile(c, 4))
        for _ in range(int(RULE[0])):
            near = np.ones(len(B), bool) if np.isinf(RULE[1]) else facedist(E, 0.5 * (B[:, ::2] + B[:, 1::2])) - 0.5 * np.hypot(B[:, 1] - B[:, 0], B[:, 3] - B[:, 2]) < RULE[1] * tree.h
            near &= B[:, 1] - B[:, 0] > H[cell] * 2.0 ** (-(_ + 0.5))
            B1, c1 = cut(B[near], cell[near])
            B, cell = (np.concatenate([B[~near], B1]), np.concatenate([cell[~near], c1]))
        for lev in range(maxlev):
            X, W, ib, m, F, S, bad = ev(B, cell)
            k = ~bad[ib] if lev < maxlev - 1 else np.ones(len(ib), bool)
            keep.append((X[k], W[k], cell[ib[k]], m[k], *[f[k] for f in F]))
            if not bad.any():
                break
            B, cell = cut(B[bad], cell[bad])
        Z = [np.concatenate([k[j] for k in keep]) for j in range(8)]
        o = np.argsort(Z[2], kind='stable')
        Z = [z[o] for z in Z]
        Z[2] = lf[Z[2]]
        CNT['keep'] += len(Z[1])
        return (Z[0], Z[1], Z[2], Z[3], tuple(Z[4:]))
    X, W, ib, m, F, S, bad = ev(B, cell)
    nc = len(lf)
    done = np.zeros((nc, S.shape[1]))
    for lev in range(maxlev):
        act = (S[:, 0] > 0) | bad
        if not act.any():
            break
        a = np.flatnonzero(act)
        xm, ym = (0.5 * (B[a, 0] + B[a, 1]), 0.5 * (B[a, 2] + B[a, 3]))
        ch = np.concatenate([np.stack(z, 1) for z in ((B[a, 0], xm, B[a, 2], ym), (xm, B[a, 1], B[a, 2], ym), (B[a, 0], xm, ym, B[a, 3]), (xm, B[a, 1], ym, B[a, 3]))])
        par = np.tile(np.arange(len(a)), 4)
        cc = cell[a][par]
        X2, W2, i2, m2, F2, T, b2 = ev(ch, cc)
        Tp = np.stack([np.bincount(par, T[:, j], len(a)) for j in range(T.shape[1])], 1)
        tot = done + np.stack([np.bincount(cell[a], Tp[:, j], nc) for j in range(T.shape[1])], 1)
        ok = ~bad[a] & ~(np.bincount(par, b2, len(a)) > 0) & (abs(Tp - S[a]) <= tol * tot[cell[a]] + 1e-300).all(1)
        good = np.zeros(len(B), bool)
        good[a[ok]] = True
        k = good[ib]
        keep.append((X[k], W[k], cell[ib[k]], m[k], *[f[k] for f in F]))
        for j in range(T.shape[1]):
            done[:, j] += np.bincount(cell[a[ok]], S[a[ok], j], nc)
        r = ~ok[par]
        q = np.flatnonzero(r)
        new = -np.ones(len(ch), int)
        new[q] = np.arange(len(q))
        k = r[i2]
        X, W, ib, m, F = (X2[k], W2[k], new[i2[k]], m2[k], tuple((f[k] for f in F2)))
        B, cell, S, bad = (ch[q], cc[q], T[q], b2[q])
    else:
        keep.append((X, W, cell[ib], m, *F))
    Z = [np.concatenate([k[j] for k in keep]) for j in range(8)]
    o = np.argsort(Z[2], kind='stable')
    Z = [z[o] for z in Z]
    Z[2] = lf[Z[2]]
    CNT['keep'] += len(Z[1])
    return (Z[0], Z[1], Z[2], Z[3], tuple(Z[4:]))

@jit
def _sizes(gl, par, node, ridge):
    m = np.zeros(len(gl), np.int64)
    for g in range(len(gl)):
        c = gl[g]
        while c >= 0:
            m[g] += (node[c] >= 0).sum() + (ridge[c] >= 0).sum()
            c = par[c]
    return m

@jit
def _basis(X, gp, gl, h, lev, ij, par, node, ridge, sdn, Ph, dPh, dp, bp, wl):
    D = np.empty(dp[-1], np.int64)
    V = np.empty(bp[-1])
    Gx = np.empty(bp[-1])
    Gy = np.empty(bp[-1])
    for g in range(len(gl)):
        m = dp[g + 1] - dp[g]
        c = gl[g]
        o = dp[g]
        q = 0
        while c >= 0:
            H = h / 2.0 ** lev[c]
            nN = (node[c] >= 0).sum()
            nR = (ridge[c] >= 0).sum()
            z = 0
            if nN + nR == 0:
                c = par[c]
                continue
            for j in range(9):
                if node[c, j] >= 0:
                    D[o + q + z] = node[c, j]
                    z += 1
            for j in range(9):
                if ridge[c, j] >= 0:
                    D[o + q + z] = ridge[c, j]
                    z += 1
            for i in range(gp[g], gp[g + 1]):
                b = bp[g] + (i - gp[g]) * m + q
                P = Ph[i]
                if P == np.inf:
                    for z in range(nN + nR):
                        V[b + z] = 0.0
                        Gx[b + z] = 0.0
                        Gy[b + z] = 0.0
                    continue
                wH = wl[lev[c]]
                w = 1 / (1 + wH * P)
                wx, wy = (-wH * w * w * dPh[i, 0], -wH * w * w * dPh[i, 1])
                s, t = (X[i, 0] / H - ij[c, 0], X[i, 1] / H - ij[c, 1])
                A = ((1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1))
                B = ((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1))
                dA = ((4 * s - 3) / H, (4 - 8 * s) / H, (4 * s - 1) / H)
                dB = ((4 * t - 3) / H, (4 - 8 * t) / H, (4 * t - 1) / H)
                z = 0
                for j in range(9):
                    if node[c, j] >= 0:
                        u, v = (j // 3, j % 3)
                        f = A[u] * B[v]
                        V[b + z] = w * f
                        Gx[b + z] = w * dA[u] * B[v] + wx * f
                        Gy[b + z] = w * A[u] * dB[v] + wy * f
                        z += 1
                if nR:
                    I = Ix = Iy = J = Jx = Jy = 0.0
                    for j in range(9):
                        u, v = (j // 3, j % 3)
                        Q = sdn[c, j]
                        aQ = abs(Q)
                        f, fx, fy = (A[u] * B[v], dA[u] * B[v], A[u] * dB[v])
                        I += f * Q
                        Ix += fx * Q
                        Iy += fy * Q
                        J += f * aQ
                        Jx += fx * aQ
                        Jy += fy * aQ
                    sg = 1.0 if I >= 0 else -1.0
                    k, kx, ky = (J - sg * I, Jx - sg * Ix, Jy - sg * Iy)
                    r, rx, ry = (w * k, wx * k + w * kx, wy * k + w * ky)
                    for j in range(9):
                        if ridge[c, j] >= 0:
                            u, v = (j // 3, j % 3)
                            f = A[u] * B[v]
                            V[b + z] = r * f
                            Gx[b + z] = r * dA[u] * B[v] + rx * f
                            Gy[b + z] = r * A[u] * dB[v] + ry * f
                            z += 1
            q += nN + nR
            c = par[c]
    return (D, V, Gx, Gy)

@jit
def _apply(gp, dp, bp, D, A, a, out):
    for g in range(len(gp) - 1):
        m = dp[g + 1] - dp[g]
        for i in range(gp[g], gp[g + 1]):
            b = bp[g] + (i - gp[g]) * m
            for j in range(m):
                d = D[dp[g] + j]
                for c in range(a.shape[1]):
                    out[i, c] += A[b + j] * a[d, c]

@jit
def _applyT(gp, dp, bp, D, A, f, out):
    for g in range(len(gp) - 1):
        m = dp[g + 1] - dp[g]
        for i in range(gp[g], gp[g + 1]):
            b = bp[g] + (i - gp[g]) * m
            for j in range(m):
                d = D[dp[g] + j]
                for c in range(f.shape[1]):
                    out[d, c] += A[b + j] * f[i, c]

@jit
def _stiff(gp, dp, bp, D, V, Gx, Gy, cm, C, n):
    tot = 0
    for g in range(len(gp) - 1):
        m = 2 * (dp[g + 1] - dp[g])
        tot += m * (m + 1) // 2
    R = np.empty(tot, np.int32)
    S = np.empty(tot, np.int32)
    Z = np.empty(tot)
    q = 0
    for g in range(len(gp) - 1):
        m = dp[g + 1] - dp[g]
        N = gp[g + 1] - gp[g]
        s = slice(bp[g], bp[g + 1])
        v, x, y = (V[s].reshape(N, m), Gx[s].reshape(N, m), Gy[s].reshape(N, m))
        G = np.empty((3 * N, 2 * m))
        G2 = np.empty((3 * N, 2 * m))
        G = np.zeros((6 * N, 2 * m))
        G2 = np.zeros((6 * N, 2 * m))
        for i in range(N):
            c = C[gp[g] + i]
            mm = cm[gp[g] + i]
            for j in range(m):
                a = (x[i, j], y[i, j])
                for r in range(4):
                    G2[6 * i + r, j] = c[r, 0] * a[0] + c[r, 1] * a[1]
                    G2[6 * i + r, j + m] = c[r, 2] * a[0] + c[r, 3] * a[1]
                G[6 * i, j] = a[0]
                G[6 * i + 1, j] = a[1]
                G[6 * i + 2, j + m] = a[0]
                G[6 * i + 3, j + m] = a[1]
                G[6 * i + 4, j] = v[i, j]
                G[6 * i + 5, j + m] = v[i, j]
                G2[6 * i + 4, j] = mm * v[i, j]
                G2[6 * i + 5, j + m] = mm * v[i, j]
        L = G.T @ G2
        for a in range(2 * m):
            da = D[dp[g] + a] if a < m else D[dp[g] + a - m] + n
            for b in range(a + 1):
                db = D[dp[g] + b] if b < m else D[dp[g] + b - m] + n
                R[q] = max(da, db)
                S[q] = min(da, db)
                Z[q] = L[a, b]
                q += 1
    return (R, S, Z)
SUBD = np.array([[1, 0, 0], [0.5, 0.5, 0], [0.25, 0.5, 0.25], [0, 0.5, 0.5], [0, 0, 1.0]])

def nodal(t):
    P = []
    for k in range(t.K + 1):
        s = slice(t.off[k], t.off[k + 1])
        nid = t.nid[k]
        N = len(t.nxy[k])
        num = np.full(N, -1)
        num[nid] = t.node[s]
        q = np.flatnonzero(num >= 0)
        U = sp.csr_matrix((np.ones(len(q)), (q, num[q])), (N, t.nn))
        if k:
            c = np.full(N, -1)
            a = np.zeros(N, int)
            j = np.tile(np.arange(9), len(nid))
            c[nid.ravel()] = np.repeat(np.arange(len(nid)), 9)
            a[nid.ravel()] = j
            q = np.flatnonzero(num < 0)
            c, a = (c[q], a[q])
            ij = t.ij[s][c]
            lg = lambda x: np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1)
            A, B = (lg((2 * (ij[:, 0] % 2) + a // 3) / 4.0), lg((2 * (ij[:, 1] % 2) + a % 3) / 4.0))
            if ARM[0] == 'B':
                fn = np.zeros(N, bool)
                fn[nid.ravel()] = t.full[s].ravel()
                keep = (fn[q] & (a // 3 % 2 == 0) & (a % 3 % 2 == 0))[:, None]
                A = np.where(keep, A, SUBD[2 * (ij[:, 0] % 2) + a // 3])
                B = np.where(keep, B, SUBD[2 * (ij[:, 1] % 2) + a % 3])
            L = (A[:, :, None] * B[:, None]).reshape(-1, 9)
            pn = t.nid[k - 1][t.par[s][c] - t.off[k - 1]]
            M = sp.csr_matrix((L.ravel(), (np.repeat(q, 9), pn.ravel())), (N, len(t.nxy[k - 1])))
            M.eliminate_zeros()
            U = U + M @ P[-1]
        U = U.tocsr()
        U.eliminate_zeros()
        P.append(U)
    return P

def leafmaps(t, gl):
    P = nodal(t)
    D, E = ([], [])
    for c in gl:
        k = t.lev[c]
        R = P[k][t.nid[k][c - t.off[k]]]
        u, inv = np.unique(R.indices, return_inverse=True)
        e = np.zeros((9, len(u)))
        e[np.repeat(np.arange(9), np.diff(R.indptr)), inv] = R.data
        D.append(u)
        E.append(e)
    return (D, E)

def basis_leaf(o, F, wl):
    t = o.t
    D, E = leafmaps(t, o.gl)
    no = np.full_like(t.node, -1)
    mr = _sizes(o.gl, t.par, no, t.ridge)
    dr = np.r_[0, np.cumsum(mr)]
    N = np.diff(o.gp)
    br = np.r_[0, np.cumsum(mr * N)]
    R = _basis(o.X, o.gp, o.gl, t.h, t.lev, t.ij, t.par, no, t.ridge, t.sdn, F[0], F[1], dr, br, wl)
    H = t.h / 2.0 ** t.lev[o.gl]
    g = np.repeat(np.arange(len(o.gl)), N)
    x = o.X / H[g][:, None] - t.ij[o.gl][g]
    lg = (lambda x: (np.stack([(1 - x) * (1 - x), 2 * x * (1 - x), x * x], 1), np.stack([-2 * (1 - x), 2 - 4 * x, 2 * x], 1) / H[g][:, None])) if ARM[0] == 'B' else lambda x: (np.stack([(1 - x) * (1 - 2 * x), 4 * x * (1 - x), x * (2 * x - 1)], 1), np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], 1) / H[g][:, None])
    (A, dA), (B, dB) = (lg(x[:, 0]), lg(x[:, 1]))
    pr = lambda a, b: (a[:, :, None] * b[:, None]).reshape(-1, 9)
    f, fx, fy = (pr(A, B), pr(dA, B), pr(A, dB))
    inf = np.isinf(F[0])
    l = wl[0]
    w = np.where(inf, 0.0, 1 / (1 + l * np.where(inf, 0, F[0])))
    dw = -l * (w * w)[:, None] * np.where(inf[:, None], 0, F[1])
    V, X, Y = (w[:, None] * f, w[:, None] * fx + dw[:, :1] * f, w[:, None] * fy + dw[:, 1:] * f)
    m = np.array([len(d) for d in D], int) + mr
    o.dp = np.r_[0, np.cumsum(m)]
    o.bp = np.r_[0, np.cumsum(m * N)]
    Q = [[], [], []]
    DD = []
    for i in range(len(o.gl)):
        s = slice(o.gp[i], o.gp[i + 1])
        DD += [D[i], R[0][dr[i]:dr[i + 1]]]
        for q, z, r in zip(Q, (V, X, Y), R[1:]):
            q.append(np.hstack([z[s] @ E[i], r[br[i]:br[i + 1]].reshape(N[i], mr[i])]).ravel())
    c = lambda z, d=float: np.concatenate(z).astype(d) if z else np.zeros(0, d)
    return (c(DD, np.int64), *map(c, Q))

class Ops:

    def __init__(o, tree, X, W, leaf, mat, F, T, dT):
        o.t, o.X, o.W, o.mat = (tree, X, W, mat)
        o.F = F
        o.T, o.dT = (T, dT)
        o.nU = T.shape[2]
        o.n = tree.n
        ch = np.flatnonzero(np.diff(leaf)) + 1
        o.gp = np.r_[0, ch, len(leaf)] if len(leaf) else np.array([0])
        o.gl = leaf[o.gp[:-1]]
        m = _sizes(o.gl, tree.par, tree.node, tree.ridge)
        o.dp = np.r_[0, np.cumsum(m)]
        o.bp = np.r_[0, np.cumsum(m * np.diff(o.gp))]
        wl = tree.h / 2.0 ** np.arange(tree.K + 1) if ARM == 'K' else np.full(tree.K + 1, tree.h / (1 if ARM[1] == '0' else 2.0 ** (tree.K if DEEP < 0 else DEEP)))
        if ARM[0] in 'NB':
            o.D, o.V, o.Gx, o.Gy = basis_leaf(o, F, wl)
            return
        o.D, o.V, o.Gx, o.Gy = _basis(X, o.gp, o.gl, tree.h, tree.lev, tree.ij, tree.par, tree.node, tree.ridge, tree.sdn, F[0], F[1], o.dp, o.bp, wl)

    def split(o, a):
        return (np.stack([a[:o.n], a[o.n:2 * o.n]], 1), a[2 * o.n:])

    def val(o, a):
        s, U = o.split(a)
        r = o.T @ U
        _apply(o.gp, o.dp, o.bp, o.D, o.V, s, r)
        return r

    def grad(o, a):
        s, U = o.split(a)
        r = o.dT @ U
        x, y = (r[:, :, 0].copy(), r[:, :, 1].copy())
        _apply(o.gp, o.dp, o.bp, o.D, o.Gx, s, x)
        _apply(o.gp, o.dp, o.bp, o.D, o.Gy, s, y)
        return np.stack([x, y], 2)

    def tval(o, f):
        f = f * o.W[:, None]
        r = np.zeros((o.n, 2))
        _applyT(o.gp, o.dp, o.bp, o.D, o.V, f, r)
        return np.r_[r[:, 0], r[:, 1], np.einsum('qik,qi->k', o.T, f)]

    def tgrad(o, f):
        f = f * o.W[:, None, None]
        r = np.zeros((o.n, 2))
        _applyT(o.gp, o.dp, o.bp, o.D, o.Gx, np.ascontiguousarray(f[:, :, 0]), r)
        _applyT(o.gp, o.dp, o.bp, o.D, o.Gy, np.ascontiguousarray(f[:, :, 1]), r)
        return np.r_[r[:, 0], r[:, 1], np.einsum('qijk,qij->k', o.dT, f)]

    def matrix(o, cm, C):
        n = o.n
        I, J, Z = _stiff(o.gp, o.dp, o.bp, o.D, o.V, o.Gx, o.Gy, cm * o.W, C * o.W[:, None, None], n)
        A = sp.csr_matrix((Z, (I, J)), (2 * n, 2 * n))
        A = A + sp.tril(A, -1).T
        dT = o.dT.reshape(len(o.X), 4, o.nU)
        S = np.einsum('qrs,qsk->qrk', C, dT)
        R = np.zeros((2 * n, o.nU))
        for k in range(o.nU):
            R[:, k] = o.tgrad(S[:, :, k].reshape(-1, 2, 2))[:2 * n] + o.tval(cm[:, None] * o.T[:, :, k])[:2 * n]
        TT = np.einsum('q,qrk,qrl->kl', o.W, dT, S) + np.einsum('q,qik,qil->kl', o.W * cm, o.T, o.T)
        return sp.bmat([[A, sp.csr_matrix(R)], [sp.csr_matrix(R.T), sp.csr_matrix(TT)]], format='csr')

    def volrows(o, lab):
        N = len(o.X)
        g = np.repeat(np.arange(len(o.gl)), np.diff(o.gp))
        q = np.flatnonzero(lab >= 0)
        key = g[q] * (lab.max() + 2) + lab[q]
        u, inv = np.unique(key, return_inverse=True)
        nr = len(u)
        w = o.W[q]
        A = np.bincount(inv, w, nr)
        H = (o.t.h / 2.0 ** o.t.lev[o.gl])[g[q]]
        c = np.stack([np.bincount(inv, w * o.X[q, k], nr) / A for k in (0, 1)], 1)
        z = (o.X[q] - c[inv]) / H[:, None]
        r = np.stack([np.ones(len(q)), z[:, 0], z[:, 1]])
        o.r = (q, inv, r, nr)
        o.rmat = u % (lab.max() + 2)
        m = np.stack([np.bincount(inv, w * r[k] ** 2, nr) for k in range(3)], 1).ravel()
        I, J, Z = ([], [], [])
        s = np.argsort(inv, kind='stable')
        I, J, Z = _rows2(o.gp, o.dp, o.bp, o.D, o.Gx, o.Gy, np.r_[0, np.cumsum(np.bincount(inv, minlength=nr))], q[s], g[q][s], (r * w)[:, s], o.n)
        B = sp.csr_matrix((Z, (I, J)), (3 * nr, 2 * o.n))
        dv = o.dT[q, 0, 0] + o.dT[q, 1, 1]
        BU = np.stack([np.bincount(inv, w * r[k] * dv[:, l], nr) for l in range(o.nU) for k in range(3)], 1).reshape(nr, o.nU, 3).transpose(0, 2, 1).reshape(-1, o.nU) if o.nU else np.zeros((3 * nr, 0))
        return (sp.hstack([B, sp.csr_matrix(BU)], format='csr'), m)

    def facerows(o, lab):
        B, m = o.volrows(lab)
        q, inv, r, nr = o.r
        f, nx, ny = o.fa
        ng = np.diff(o.gp)
        g = np.repeat(np.arange(len(o.gl)), ng)
        cell = np.empty(nr, np.int64)
        cell[inv] = o.gl[g[q]]
        H = o.t.h / 2.0 ** o.t.lev[cell]
        A = np.bincount(inv, o.W[q], nr)
        c = np.stack([np.bincount(inv, o.W[q] * o.X[q, k], nr) / A for k in (0, 1)], 1)
        ro = np.full(len(o.t.ij), -1)
        ro[cell] = np.arange(nr)
        fb = np.repeat(np.arange(len(f.gl)), np.diff(f.gp))
        fr = ro[f.gl[fb]]
        ok = fr >= 0
        z = np.where(ok[:, None], (f.X - c[fr]) / H[fr][:, None], 0)
        R = np.stack([np.ones(len(z)), z[:, 0], z[:, 1]]) * f.W * ok
        vb = ro[o.gl]
        vr = vb[g]
        w = np.where(vr >= 0, -o.W / H[vr], 0.0)
        O = 0 * w
        S = [_rows3(f.gp, f.dp, f.bp, f.D, f.V, ro[f.gl], R * nx, R * ny, o.n), _rows3(o.gp, o.dp, o.bp, o.D, o.V, vb, np.stack([O, w, O]), np.stack([O, O, w]), o.n)]
        I, J, Z = [np.concatenate(x) for x in zip(*S)]
        B1 = sp.csr_matrix((Z, (I, J)), (3 * nr, 2 * o.n))
        BU = np.zeros((nr, 3, o.nU))
        fl = f.T[:, 0] * nx[:, None] + f.T[:, 1] * ny[:, None]
        for l in range(o.nU):
            for k in range(3):
                BU[:, k, l] = np.bincount(fr[ok], (R[k] * fl[:, l])[ok], nr) + (np.bincount(vr[vr >= 0], (w * o.T[:, k - 1, l])[vr >= 0], nr) if k else 0)
        o.bvol = B
        return (sp.hstack([B1, sp.csr_matrix(BU.reshape(-1, o.nU))], format='csr'), m)

    def rows(o, lab):
        return o.facerows(lab) if getattr(o, 'fa', None) is not None else o.volrows(lab)

    def rtest(o, f):
        q, inv, r, nr = o.r
        return np.stack([np.bincount(inv, o.W[q] * r[k] * f[q], nr) for k in range(3)], 1).ravel()

    def rcomp(o, c):
        q, inv, r, nr = o.r
        w = o.W[q] * c[q]
        I, J, Z = ([], [], [])
        for a in range(3):
            for b in range(3):
                I.append(3 * np.arange(nr) + a)
                J.append(3 * np.arange(nr) + b)
                Z.append(np.bincount(inv, w * r[a] * r[b], nr))
        return sp.csr_matrix((np.concatenate(Z), (np.concatenate(I), np.concatenate(J))), (3 * nr, 3 * nr))

    def rfield(o, p):
        q, inv, r, nr = o.r
        f = np.zeros(len(o.X))
        P = p.reshape(-1, 3)
        f[q] = (P[inv].T * r).sum(0)
        return f

@jit
def _rows3(gp, dp, bp, D, V, row, Rx, Ry, n):
    tot = 0
    for g in range(len(gp) - 1):
        tot += 6 * (dp[g + 1] - dp[g])
    I = np.empty(tot, np.int64)
    J = np.empty(tot, np.int64)
    Z = np.empty(tot)
    q = 0
    for g in range(len(gp) - 1):
        if row[g] < 0:
            continue
        m = dp[g + 1] - dp[g]
        L = np.zeros((3, 2 * m))
        for z in range(gp[g], gp[g + 1]):
            b = bp[g] + (z - gp[g]) * m
            for k in range(3):
                for j in range(m):
                    L[k, j] += Rx[k, z] * V[b + j]
                    L[k, j + m] += Ry[k, z] * V[b + j]
        for k in range(3):
            for j in range(2 * m):
                I[q] = 3 * row[g] + k
                J[q] = D[dp[g] + j] if j < m else D[dp[g] + j - m] + n
                Z[q] = L[k, j]
                q += 1
    return (I[:q], J[:q], Z[:q])

@jit
def _sides(ij, H, E, t1, w1):
    ng = len(t1)
    cap = len(ij) * 4 * ng * 4
    X = np.empty((cap, 2))
    W = np.empty(cap)
    N = np.empty((cap, 2))
    C = np.empty(cap, np.int64)
    S = np.empty(cap, np.int64)
    M = np.empty((cap, 2))
    n = ns = 0
    br = np.empty(4 * len(E) + 4)
    NE = len(E)
    xr = np.empty((NE, 2, 2))
    for j in range(NE):
        a, b, c, d = ends(E[j])
        xr[j, 0, 0] = min(a, c)
        xr[j, 0, 1] = max(a, c)
        xr[j, 1, 0] = min(b, d)
        xr[j, 1, 1] = max(b, d)
    for i in range(len(ij)):
        for k in range(2):
            for e in range(2):
                f = (ij[i, k] + e) * H
                q = 1 - k
                a = ij[i, q] * H
                b = (ij[i, q] + 1) * H
                br[0] = a
                br[1] = b
                m = 2
                for j in range(NE):
                    p = E[j]
                    for u in (xr[j, q, 0], xr[j, q, 1]):
                        if a < u < b:
                            br[m] = u
                            m += 1
                    if not xr[j, k, 0] < f < xr[j, k, 1]:
                        continue
                    if p[0] == 0:
                        u = p[2 + q] + (p[4 + q] - p[2 + q]) * (f - p[2 + k]) / (p[4 + k] - p[2 + k])
                    else:
                        mm = 0.5 * (p[5] + p[6])
                        sg = np.cos(mm) if q == 0 else np.sin(mm)
                        u = p[2 + q] + np.sqrt(max(p[4] ** 2 - (f - p[2 + k]) ** 2, 0.0)) * (1.0 if sg > 0 else -1.0)
                    if a < u < b:
                        br[m] = u
                        m += 1
                s = np.sort(br[:m])
                prev = s[0]
                for z in range(1, m):
                    if s[z] - prev < 1e-12:
                        continue
                    u, v = (prev, s[z])
                    prev = v
                    if n + ng > len(W):
                        raise ValueError('sides')
                    M[ns, k] = f
                    M[ns, q] = 0.5 * (u + v)
                    for g in range(ng):
                        X[n, k] = f
                        X[n, q] = u + (v - u) * t1[g]
                        W[n] = (v - u) * w1[g]
                        N[n, k] = 2.0 * e - 1
                        N[n, q] = 0.0
                        C[n] = i
                        S[n] = ns
                        n += 1
                    ns += 1
    return (X[:n], W[:n], N[:n], C[:n], S[:n], M[:ns])

def sides(tree, g, n):
    t, w = np.polynomial.legendre.leggauss(n)
    lf = np.flatnonzero(tree.leaf)
    X, W, N, C, S, M = _sides(tree.ij[lf], tree.h, quarter(g.P), 0.5 * (t + 1), 0.5 * w)
    m = g.mat(M)[S]
    k = m != -2
    X, W, N, C, m = (X[k], W[k], N[k], C[k], m[k])
    return (X, W, N, lf[C], m, g.fields(X, m))
FACE = 0

@jit
def _rows2(gp, dp, bp, D, Gx, Gy, rp, pt, pg, Rw, n):
    tot = 0
    for r in range(len(rp) - 1):
        g = pg[rp[r]]
        tot += 6 * (dp[g + 1] - dp[g])
    I = np.empty(tot, np.int64)
    J = np.empty(tot, np.int64)
    Z = np.empty(tot)
    q = 0
    for r in range(len(rp) - 1):
        g = pg[rp[r]]
        m = dp[g + 1] - dp[g]
        L = np.zeros((3, 2 * m))
        for z in range(rp[r], rp[r + 1]):
            b = bp[g] + (pt[z] - gp[g]) * m
            for k in range(3):
                for j in range(m):
                    L[k, j] += Rw[k, z] * Gx[b + j]
                    L[k, j + m] += Rw[k, z] * Gy[b + j]
        for k in range(3):
            for j in range(2 * m):
                I[q] = 3 * r + k
                J[q] = D[dp[g] + j] if j < m else D[dp[g] + j - m] + n
                Z[q] = L[k, j]
                q += 1
    return (I, J, Z)

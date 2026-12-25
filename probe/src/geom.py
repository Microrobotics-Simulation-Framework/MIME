"""Rod with a radial fin (straight) or a one-start helical fin (finite, capped) in a round tube: exact cuts, labels, weight, lift.
All lengths in tube radii. The axis is parallel to z. numpy only."""
import math
import numpy as np

PI2 = 2 * math.pi
GUARD = 1e-15


def gauss01(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1), 0.5 * w


G4, W4 = gauss01(4)
G6, W6 = gauss01(6)
G8, W8 = gauss01(8)


class Du:
    """value and gradient, vectorised."""
    __slots__ = ('v', 'g')

    def __init__(s, v, g):
        s.v, s.g = v, g

    def __add__(s, o):
        return Du(s.v + o.v, s.g + o.g) if isinstance(o, Du) else Du(s.v + o, s.g)
    __radd__ = __add__

    def __neg__(s):
        return Du(-s.v, -s.g)

    def __sub__(s, o):
        return s + (-o)

    def __rsub__(s, o):
        return (-s) + o

    def __mul__(s, o):
        return Du(s.v * o.v, s.v[:, None] * o.g + o.v[:, None] * s.g) if isinstance(o, Du) else Du(s.v * o, s.g * o)
    __rmul__ = __mul__

    def inv(s):
        v = np.maximum(s.v, GUARD)
        return Du(1 / v, -s.g / (v * v)[:, None])

    def f(s, v, d):
        return Du(v, d[:, None] * s.g)

    def pos(s):
        m = s.v > 0
        return Du(np.where(m, s.v, 0), np.where(m[:, None], s.g, 0))


def hyp(a, b):
    v = np.sqrt(a.v**2 + b.v**2)
    vv = np.maximum(v, 1e-300)
    return Du(v, (a.v / vv)[:, None] * a.g + (b.v / vv)[:, None] * b.g)


def dabs(a):
    s = np.where(a.v >= 0, 1.0, -1.0)
    return Du(a.v * s, a.g * s[:, None])


class Geo:
    """kind 'ext': rod r<rc with straight fins at angles `fins`, half angle dl, to r=rf; period H in z (H a lattice multiple).
    kind 'hel': rod r<rc, z in [zb-ex, zb+N P+ex], fin |z - zb - P th/2pi| < tz/2 over N turns, tube closed by planes at cap0, cap1.
    rf=None: no fin. Axis at (ax, ay)."""

    def __init__(s, kind, rc, rf, ax=0.0, ay=0.0, fins=(0.0,), dl=0.05, P=1.0, tz=0.1, N=1, zb=0.0, ex=0.2, cap0=0.0, cap1=1.0):
        s.kind, s.rc, s.rf, s.ax, s.ay, s.fins, s.dl = kind, rc, rf, ax, ay, tuple(fins), dl
        s.P, s.tz, s.N, s.zb, s.cap0, s.cap1 = P, tz, N, zb, cap0, cap1
        s.z0, s.z1 = zb - ex, zb + N * P + ex
        s.C0 = np.array([ax, ay, 0.5 * (s.z0 + s.z1) if kind == 'hel' else 0.0])
        s.ls = rf or rc                                           # length that makes a spin a speed
        s.motions = [0, 1, 2, 3, 4, 5] if kind == 'hel' else [0, 1, 2, 5]
        s.nm = len(s.motions)
        s.vr = ((G6, W6), (G4, W4))                                  # volume rule: outer line, the other two
        s.circ = [rc, 1.0] + ([rf] if rf else [])

    # ---- point functions ----
    def polar(s, X):
        x, y = X[:, 0] - s.ax, X[:, 1] - s.ay
        return np.hypot(x, y), np.mod(np.arctan2(y, x), PI2)

    def fluid(s, X):
        r, th = s.polar(X)
        z = X[:, 2]
        ok = r < 1
        if s.kind == 'ext':
            ok &= r > s.rc
            if s.rf:
                for a in s.fins:
                    ok &= ~((r < s.rf) & (np.abs(np.mod(th - a + math.pi, PI2) - math.pi) < s.dl))
            return ok
        ok &= (z > s.cap0) & (z < s.cap1) & ~((r < s.rc) & (z > s.z0) & (z < s.z1))
        if s.rf:
            for n in range(s.N):
                ok &= ~((r < s.rf) & (r > s.rc) & (np.abs(z - s.zb - s.P * (th / PI2 + n)) < s.tz / 2))
        return ok

    def label(s, X):
        """region number of a fluid point: 0 beside the rim, 1 / 2 under / over the rod, else channel and side."""
        r, th = s.polar(X)
        if not s.rf:
            return np.zeros(len(X), int)
        side = (th > math.pi).astype(int)
        if s.kind == 'ext':
            return np.where(r > s.rf, 0, 10 + side)
        z = X[:, 2]
        m = np.zeros(len(X), int)
        for n in range(s.N):
            m += s.zb + s.P * (th / PI2 + n) < z
        return np.where(z < s.z0, 1, np.where(z > s.z1, 2, np.where(r > s.rf, 0, 10 + 2 * m + side)))

    def V(s, X):
        out = np.zeros((len(X), 3, 6))
        r = (X - s.C0) / s.ls
        for t in range(3):
            out[:, t, t] = 1
        out[:, 1, 3], out[:, 2, 3] = -r[:, 2], r[:, 1]
        out[:, 2, 4], out[:, 0, 4] = -r[:, 0], r[:, 2]
        out[:, 0, 5], out[:, 1, 5] = -r[:, 1], r[:, 0]
        return out[:, :, s.motions]

    def gradV(s):
        g = np.zeros((3, 3, 6))
        a = 1 / s.ls
        g[2, 1, 3], g[1, 2, 3] = -a, a
        g[0, 2, 4], g[2, 0, 4] = -a, a
        g[1, 0, 5], g[0, 1, 5] = -a, a
        return g[:, :, s.motions]

    def phis(s, X):
        """1/distance-like sums of the body's parts and of the tube: Du, Du."""
        n = len(X)
        E = lambda d: np.tile(np.eye(3)[d], (n, 1))
        x, y, z = Du(X[:, 0] - s.ax, E(0)), Du(X[:, 1] - s.ay, E(1)), Du(X[:, 2], E(2))
        r2 = x * x + y * y
        rv = np.maximum(np.sqrt(r2.v), 1e-300)
        r = Du(rv, r2.g / (2 * rv)[:, None])
        th = Du(np.mod(np.arctan2(y.v, x.v), PI2), (x.v / rv**2)[:, None] * y.g - (y.v / rv**2)[:, None] * x.g)
        wall = ((1.0 - r2) * 0.5).inv()
        zero = Du(np.zeros(n), np.zeros((n, 3)))
        over = (r - s.rf).pos() if s.rf else zero

        def lat(al):
            m = al.v < math.pi / 2
            sn, cs = np.sin(np.where(m, al.v, 0)), np.cos(np.where(m, al.v, 0))
            q = r * al.f(sn, cs)
            return Du(np.where(m, np.where(al.v > 0, q.v, 0), r.v), np.where(m[:, None], q.g, r.g))

        def fade(al, top):
            c, sn = np.cos(al.v * math.pi / 2 / top), np.sin(al.v * math.pi / 2 / top)
            return al.f(c * c, -math.pi / top * c * sn)
        if s.kind == 'ext':
            body = (r - s.rc).inv()
            if s.rf:
                fs = sorted(s.fins)
                for i, a in enumerate(fs):
                    # the channel after fin i: from a+dl to the next fin's face
                    wide = (fs[(i + 1) % len(fs)] - a) % PI2 or PI2
                    al = th - a
                    al = Du(np.mod(al.v, PI2), al.g)
                    top = wide - 2 * s.dl
                    inch = (al.v >= s.dl) & (al.v <= wide - s.dl)
                    u1, u2 = al - s.dl, (wide - s.dl) - al
                    t1 = fade(u1, top) * hyp(lat(u1), over).inv()
                    t2 = fade(u2, top) * hyp(lat(u2), over).inv()
                    tt = t1 + t2
                    rim = (np.mod(al.v + s.dl, PI2) < 2 * s.dl)
                    ov = over.inv()
                    body = body + Du(np.where(inch, tt.v, 0), np.where(inch[:, None], tt.g, 0))
                    body = body + Du(np.where(rim, ov.v, 0), np.where(rim[:, None], ov.g, 0))
            return body, wall
        wall = wall + (z - s.cap0).inv() + (s.cap1 - z).inv()
        zm, hl = 0.5 * (s.z0 + s.z1), 0.5 * (s.z1 - s.z0)
        body = hyp((r - s.rc).pos(), (dabs(z - zm) - hl).pos()).inv()
        if s.rf:
            q = np.minimum(r.v / s.rc, 1)
            sm = r.f(q * q * (3 - 2 * q), 6 * q * (1 - q) / s.rc)
            fin = zero
            for n_ in range(s.N):
                dz = (dabs(z - s.zb - (th * (s.P / PI2) + s.P * n_)) - s.tz / 2).pos()
                fin = fin + hyp(dz, over).inv()
            for al, c in ((PI2 - th, s.zb), (th, s.zb + s.N * s.P)):
                dz = (dabs(z - c) - s.tz / 2).pos()
                fin = fin + fade(al, PI2) * hyp(lat(al), hyp(dz, over)).inv()
            body = body + sm * fin
        return body, wall

    def fields(s, X, h):
        """w, grad w, body share q, grad q; h the weight's length."""
        if len(X) == 0:
            return np.zeros(0), np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
        b, t = s.phis(X)
        P, gP = b.v + t.v, b.g + t.g
        # in 1/Phi, so points on a wall stay finite
        i = 1 / P
        gi = -gP * (i * i)[:, None]
        w = i / (i + h)
        gw = (h / (i + h)**2)[:, None] * gi
        q = b.v * i
        gq = ((t.v * i)[:, None] * b.g - q[:, None] * t.g) * i[:, None]
        return w, gw, q, gq

    # ---- cuts ----
    def rays(s, zs):
        """angles at which a cut of the (x, y) plane changes, for a slab with ends zs."""
        if not s.rf:
            return []
        if s.kind == 'ext':
            return [0.0, math.pi] + [a + e for a in s.fins for e in (-s.dl, s.dl)]
        out = [0.0, math.pi]                                          # where the labels change side
        for z in zs:
            for n in range(s.N):
                for e in (-1, 1):
                    a = PI2 * ((z - s.zb + e * s.tz / 2) / s.P - n)
                    if 0 < a < PI2:
                        out.append(a)
        return out

    def quad2(s, lo, h, rays, outer=(G6, W6), inner=(G4, W4)):
        """points of the square inside the tube, cut by the circles and the rays."""
        c = np.array([s.ax, s.ay])
        L = np.asarray(lo[:2]) - c
        m = L + 0.5 * h
        i = 0 if abs(m[0]) >= abs(m[1]) else 1
        o = 1 - i
        i0, i1, o0, o1 = L[i], L[i] + h, L[o], L[o] + h
        rn = math.hypot(max(L[0], -L[0] - h, 0), max(L[1], -L[1] - h, 0))
        rx = math.hypot(max(abs(L[0]), abs(L[0] + h)), max(abs(L[1]), abs(L[1] + h)))
        if rn >= 1:
            return np.zeros((0, 2)), np.zeros(0)
        circ = [r for r in s.circ if rn < r < rx]
        dirs = []
        for a in rays:
            d = (math.cos(a), math.sin(a))
            dirs.append((d[i], d[o]))
        br = [o0, o1]
        for r in circ:
            br += [-r, r]
            for q in (i0, i1):
                if r * r > q * q:
                    t = math.sqrt(r * r - q * q)
                    br += [-t, t]
        if dirs:
            br.append(0.0)
            for di, do in dirs:
                br += [r * do for r in s.circ]
                for q in (i0, i1):
                    if abs(di) > 1e-14 and q / di > 0:
                        br.append(q * do / di)
        br = np.array(sorted(v for v in br if o0 <= v <= o1))
        br = br[np.concatenate([[True], np.diff(br) > 1e-13])]
        ln = np.diff(br)
        g, w = outer
        if circ:
            y = (br[:-1, None] + ln[:, None] * (g * g * (3 - 2 * g))).ravel()
            wy = (ln[:, None] * (w * 6 * g * (1 - g))).ravel()
        else:
            y, wy = (br[:-1, None] + ln[:, None] * g).ravel(), (ln[:, None] * w).ravel()
        cols = [np.full(len(y), i0), np.full(len(y), i1)]
        for r in circ:
            t = np.sqrt(np.maximum(r * r - y * y, 0))
            cols += [t, -t]
        for di, do in dirs:
            if abs(do) > 1e-14:
                cols.append(np.where(y / do > 0, y * di / do, i0))
        g, w = inner
        return s.lines(y, wy, cols, i0, i1, g, w, lambda yy, xx: xx * xx + yy * yy < 1, i, c)

    @staticmethod
    def lines(y, wy, cols, i0, i1, g, w, ok, i, c):
        T = np.sort(np.clip(np.stack(cols, 1), i0, i1), 1)
        ln = np.diff(T, axis=1)
        mid = 0.5 * (T[:, 1:] + T[:, :-1])
        a, b = np.nonzero((ln > 1e-14) & ok(y[:, None], mid))
        P = np.empty((len(a) * len(g), 2))
        P[:, i] = (T[a, b][:, None] + ln[a, b][:, None] * g).ravel() + c[i]
        P[:, 1 - i] = np.repeat(y[a], len(g)) + c[1 - i]
        return P, (ln[a, b][:, None] * w * wy[a][:, None]).ravel()

    def zcut(s, P2, W2, z0, z1, rule):
        """fluid intervals of the vertical lines over the points P2."""
        g, w = rule
        n = len(P2)
        cols = [np.full(n, z0), np.full(n, z1)]
        if s.kind == 'hel':
            cols += [np.full(n, v) for v in (s.cap0, s.cap1, s.z0, s.z1)]
            if s.rf:
                th = np.mod(np.arctan2(P2[:, 1] - s.ay, P2[:, 0] - s.ax), PI2)
                for k in range(s.N):
                    for e in (-1, 1):
                        cols.append(s.zb + s.P * (th / PI2 + k) + e * s.tz / 2)
        T = np.sort(np.clip(np.stack(cols, 1), z0, z1), 1)
        ln = np.diff(T, axis=1)
        a, b = np.nonzero(ln > 1e-14)
        X = np.column_stack([P2[a], T[a, b] + 0.5 * ln[a, b]])
        k = s.fluid(X)
        a, b = a[k], b[k]
        X = np.empty((len(a) * len(g), 3))
        X[:, :2] = np.repeat(P2[a], len(g), 0)
        X[:, 2] = (T[a, b][:, None] + ln[a, b][:, None] * g).ravel()
        return X, (ln[a, b][:, None] * w * W2[a][:, None]).ravel()

    def body_near(s, x0, h):
        """does the box meet the body's bounding cylinder"""
        L = x0[:2] - [s.ax, s.ay]
        rn = math.hypot(max(L[0], -L[0] - h, 0), max(L[1], -L[1] - h, 0))
        if s.kind == 'hel' and rn < 1 and (x0[2] < s.z0 < x0[2] + h or x0[2] < s.z1 < x0[2] + h):
            return True
        if rn >= (s.rf or s.rc):
            return False
        return s.kind == 'ext' or (x0[2] < s.z1 and x0[2] + h > s.z0)

    def wall_near(s, x0, h):
        L = x0[:2] - [s.ax, s.ay]
        rx = math.hypot(max(abs(L[0]), abs(L[0] + h)), max(abs(L[1]), abs(L[1] + h)))
        return rx > 1 or (s.kind == 'hel' and (x0[2] < s.cap0 or x0[2] + h > s.cap1))

    def vol_quad(s, x0, h):
        if not s.body_near(x0, h) and not s.wall_near(x0, h):
            g, w = s.vr[1]
            Q = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
            return x0 + h * Q, (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel() * h**3
        P, W = s.quad2(x0, h, s.rays((x0[2], x0[2] + h)), *s.vr)
        return s.zcut(P, W, x0[2], x0[2] + h, s.vr[1])

    def face_quad(s, x0, h, d):
        """wet part of the square with low corner x0, side h, normal d."""
        if d == 2:
            P, W = s.quad2(x0, h, s.rays((x0[2],)), (G8, W8), (G8, W8))
            X = np.column_stack([P, np.full(len(P), x0[2])])
            k = s.fluid(X)
            return X[k], W[k]
        c = (s.ax, s.ay)
        a, o = x0[d] - c[d], 1 - d
        o0, o1 = x0[o] - c[o], x0[o] - c[o] + h
        br = [o0, o1, 0.0]
        for r in s.circ:
            if r > abs(a):
                t = math.sqrt(r * r - a * a)
                br += [-t, t]
        for th in s.rays((x0[2], x0[2] + h)):
            e = (math.cos(th), math.sin(th))
            if abs(e[d]) > 1e-14 and a / e[d] > 0:
                br.append(a * e[o] / e[d])
        br = np.array(sorted(v for v in br if o0 <= v <= o1))
        ln = np.diff(br)
        k = ln > 1e-14
        y = (br[:-1][k][:, None] + ln[k][:, None] * G8).ravel()
        wy = (ln[k][:, None] * W8).ravel()
        k = a * a + y * y < 1
        P = np.empty((k.sum(), 2))
        P[:, d], P[:, o] = x0[d], y[k] + c[o]
        return s.zcut(P, wy[k], x0[2], x0[2] + h, (G8, W8))

    def arcs(s, r, x0, h):
        """angles (Gauss, weight in angle) on the circle r inside the square."""
        L = x0[:2] - [s.ax, s.ay]
        br = [0.0, PI2]
        for q in (L[0], L[0] + h):
            if abs(q) < r:
                a = math.acos(q / r)
                br += [a, PI2 - a]
        for q in (L[1], L[1] + h):
            if abs(q) < r:
                a = math.asin(q / r)
                br += [a % PI2, math.pi - a]
        br = np.array(sorted(br))
        ln = np.diff(br)
        m = br[:-1] + 0.5 * ln
        x, y = r * np.cos(m), r * np.sin(m)
        k = (ln > 1e-13) & (x > L[0]) & (x < L[0] + h) & (y > L[1]) & (y < L[1] + h)
        return (br[:-1][k][:, None] + ln[k][:, None] * G8).ravel(), (ln[k][:, None] * W8).ravel()

    def wall_quad(s, x0, h):
        """points, weights, outward normals on the tube (side and end planes) in the box."""
        th, wt = s.arcs(1.0, x0, h)
        P = np.column_stack([s.ax + np.cos(th), s.ay + np.sin(th)])
        z0, z1 = x0[2], x0[2] + h
        if s.kind == 'hel':
            z0, z1 = max(z0, s.cap0), min(z1, s.cap1)
        X = np.column_stack([np.repeat(P, 8, 0), np.tile(z0 + (z1 - z0) * G8, len(P))])
        W = (wt[:, None] * W8 * (z1 - z0)).ravel()
        N = np.column_stack([np.repeat(np.cos(th), 8), np.repeat(np.sin(th), 8), np.zeros(len(X))])
        if s.kind == 'hel':
            for zc, e in ((s.cap0, -1), (s.cap1, 1)):
                if x0[2] < zc < x0[2] + h:
                    P, w = s.quad2(x0, h, s.rays(()), (G8, W8), (G8, W8))
                    X = np.concatenate([X, np.column_stack([P, np.full(len(P), zc)])])
                    W = np.concatenate([W, w])
                    N = np.concatenate([N, np.tile([0, 0, e], (len(P), 1))])
        return X, W, N

    def bits(s, x0, h, labels):
        """label -> number of the connected part of the cell's fluid."""
        lab = sorted(set(int(v) for v in labels))
        par = {v: v for v in lab}

        def find(v):
            while par[v] != v:
                v = par[v]
            return v

        def unite(X, Y):
            k = s.fluid(X) & s.fluid(Y) & (X[:, 2] > x0[2]) & (X[:, 2] < x0[2] + h)
            for u, v in {(int(a), int(b)) for a, b in zip(s.label(X[k]), s.label(Y[k]))}:
                if u in par and v in par and find(u) != find(v):
                    a, b = sorted((find(u), find(v)))
                    par[b] = a
        if len(lab) > 1:
            z = x0[2] + h * np.linspace(0, 1, 65)
            z = 0.5 * (z[1:] + z[:-1])
            if s.kind == 'hel':
                sh = [x0[2], x0[2] + h] + [s.zb + s.P * n + e * s.tz / 2 for n in range(s.N + 1) for e in (-1, 1)]
                sh = np.sort(np.clip(sh, x0[2], x0[2] + h))
                z = np.concatenate([z, 0.5 * (sh[1:] + sh[:-1])])
            e = 1e-9

            def pts(r, th):
                P = np.column_stack([s.ax + r * np.cos(th), s.ay + r * np.sin(th)])
                return P
            for r in (s.rf, s.rc):
                th, _ = s.arcs(r, x0, h)
                X, _ = s.zcut(pts(r * (1 - e), th), np.ones(len(th)), x0[2], x0[2] + h, (np.array([.5]), np.ones(1)))
                Y = X.copy()
                Y[:, :2] = np.array([s.ax, s.ay]) + (X[:, :2] - [s.ax, s.ay]) * (1 + 2 * e)
                unite(X, Y)
                X, _ = s.zcut(pts(r * (1 + e), th), np.ones(len(th)), x0[2], x0[2] + h, (np.array([.5]), np.ones(1)))
                Y = X.copy()
                Y[:, :2] = np.array([s.ax, s.ay]) + (X[:, :2] - [s.ax, s.ay]) * (1 - 2 * e)
                unite(X, Y)
            if s.kind == 'hel':
                P, _ = s.quad2(x0, h, s.rays((x0[2], x0[2] + h)))
                for zc in (s.z0, s.z1):
                    if x0[2] < zc < x0[2] + h:
                        X = np.column_stack([P, np.full(len(P), zc - e)])
                        unite(X, X + [0, 0, 2 * e])
            L = x0[:2] - [s.ax, s.ay]
            if L[1] < 0 < L[1] + h:
                x = L[0] + h * np.linspace(0, 1, 66)[1:-1]
                xx, zz = np.repeat(x, len(z)), np.tile(z, len(x))
                a = np.column_stack([xx + s.ax, np.full(len(xx), s.ay + 1e-10), zz])
                b = a.copy()
                b[:, 1] = s.ay - 1e-10
                unite(a, b)
        roots = sorted({find(v) for v in lab})
        return {v: roots.index(find(v)) for v in lab}

    def dists(s, X):
        """distances (roughly) to the fin's faces, its rim, the rod; for placement."""
        r, th = s.polar(X)
        z = X[:, 2]
        big = np.full(len(X), 1e9)
        if s.kind == 'ext':
            core = np.abs(r - s.rc)
            if not s.rf:
                return big, big, core
            df, dr = big, big
            for a in s.fins:
                al = np.abs(np.mod(th - a + math.pi, PI2) - math.pi) - s.dl
                la = np.where(np.abs(al) < math.pi / 2, r * np.abs(np.sin(al)), r)
                ov = np.maximum(r - s.rf, 0)
                df = np.minimum(df, np.hypot(la, ov))
                dr = np.minimum(dr, np.hypot(np.where(al > 0, la, 0), r - s.rf))
            return df, dr, core
        core = np.hypot(np.maximum(r - s.rc, 0), np.maximum(np.maximum(s.z0 - z, z - s.z1), 0))
        core = np.where(core > 0, core, np.minimum(np.abs(s.rc - r), np.minimum(np.abs(z - s.z0), np.abs(z - s.z1))))
        if not s.rf:
            return big, big, core
        df, dr = big, big
        ov, un = np.maximum(r - s.rf, 0), np.maximum(s.rc - r, 0)
        for n in range(-1, s.N + 1):
            c = s.zb + s.P * (th / PI2 + n)
            la = np.zeros(len(X))
            if n == -1:
                la, c = np.where(PI2 - th < math.pi / 2, r * np.sin(PI2 - th), r), np.full(len(X), s.zb)
            if n == s.N:
                la, c = np.where(th < math.pi / 2, r * np.sin(th), r), np.full(len(X), s.zb + s.P * s.N)
            dz = np.abs(z - c) - s.tz / 2
            df = np.minimum(df, np.sqrt(np.abs(dz)**2 * ((dz > 0) | (la == 0)) + ov**2 + un**2 + la**2))
            dr = np.minimum(dr, np.sqrt(np.maximum(dz, 0)**2 + (r - s.rf)**2 + la**2))
        return df, dr, core

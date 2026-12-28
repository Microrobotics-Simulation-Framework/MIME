"""Slow viscous flow (viscosity 1) round rigid bodies: single layer on curved quadrilaterals, collocation at Gauss points, dense LU."""
import math, time
import numpy as np
import numba as nb
import scipy.linalg as sl

NP = 24
jit = nb.njit(cache=False, fastmath=False, boundscheck=False)


@jit
def one(m, u):
    """interval map: x0, L, k, ua, ub. u in [-1, 1] -> w in [ua, ub] -> x = x0 + L w^k (L < 0: graded to the right end)."""
    w = m[3] + (m[4] - m[3]) * 0.5 * (u + 1)
    k = int(m[2])
    q = 1.0
    for _ in range(k - 1):
        q *= w
    return m[0] + m[1] * q * w, m[1] * k * q * 0.5 * (m[4] - m[3])


@jit
def geo(kd, P, ma, mb, u, v, X, D):
    """point X and tangents D[0], D[1] (by u, v)."""
    a, da = one(ma, u)
    b, db = one(mb, v)
    if kd == 0:                                                   # affine image of a cube-sphere face; angles a, b
        ta, tb = math.tan(a), math.tan(b)
        n = 1 / math.sqrt(1 + ta * ta + tb * tb)
        n3 = n * n * n
        sa, sb = 1 + ta * ta, 1 + tb * tb
        x, y, z = ta * n, tb * n, n
        xa, ya, za = (n - ta * ta * n3) * sa, -ta * tb * n3 * sa, -ta * n3 * sa
        xb, yb, zb = -ta * tb * n3 * sb, (n - tb * tb * n3) * sb, -tb * n3 * sb
    elif kd == 1:                                                 # ruled round the axis; a angle, b in [0, 1]
        c, s = math.cos(a), math.sin(a)
        r = P[12] + b * P[13]
        x, y, z = r * c, r * s, P[14] + P[15] * a + b * (P[16] + P[17] * a)
        xa, ya, za = -r * s, r * c, P[15] + b * P[17]
        xb, yb, zb = P[13] * c, P[13] * s, P[16] + P[17] * a
    elif kd == 4:                                                 # ring round the axis: big radius P[12], small P[13]; a round the axis, b round the bar
        c, s = math.cos(a), math.sin(a)
        e_, f_ = math.cos(b), math.sin(b)
        r = P[12] + P[13] * e_
        x, y, z = r * c, r * s, P[13] * f_
        xa, ya, za = -r * s, r * c, 0.0
        xb, yb, zb = -P[13] * f_ * c, -P[13] * f_ * s, P[13] * e_
    elif kd == 2:                                                 # flat
        x, y, z = a, b, 0.0
        xa, ya, za, xb, yb, zb = 1.0, 0.0, 0.0, 0.0, 1.0, 0.0
    else:                                                         # petal of a disc: inner half side P[12], radius P[13]; a angle, b in [0, 1]
        c, s = math.cos(a), math.sin(a)
        r = (1 - b) * P[12] / c + b * P[13]
        ra = (1 - b) * P[12] * s / (c * c)
        rb = P[13] - P[12] / c
        x, y, z = r * c, r * s, 0.0
        xa, ya, za = ra * c - r * s, ra * s + r * c, 0.0
        xb, yb, zb = rb * c, rb * s, 0.0
    for i in range(3):
        e, f, g = P[3 + i], P[6 + i], P[9 + i]
        X[i] = P[i] + e * x + f * y + g * z
        D[0, i] = (e * xa + f * ya + g * za) * da
        D[1, i] = (e * xb + f * yb + g * zb) * db


@jit
def lag(x, bw, u, out):
    """Lagrange basis on nodes x at u."""
    s = 0.0
    for j in range(len(x)):
        d = u - x[j]
        if d == 0.0:
            out[:] = 0
            out[j] = 1
            return
        out[j] = bw[j] / d
        s += out[j]
    for j in range(len(x)):
        out[j] /= s


@jit
def chord(kd, P, ma, mb, u0, v0, u1, v1, X, Y, D):
    geo(kd, P, ma, mb, u0, v0, X, D)
    geo(kd, P, ma, mb, u1, v1, Y, D)
    return math.sqrt((X[0] - Y[0])**2 + (X[1] - Y[1])**2 + (X[2] - Y[2])**2)


@jit
def add(xt, X, w, K):
    d0, d1, d2 = xt[0] - X[0], xt[1] - X[1], xt[2] - X[2]
    r2 = d0 * d0 + d1 * d1 + d2 * d2
    i1 = w / math.sqrt(r2)
    i3 = i1 / r2
    K[0] += i1 + d0 * d0 * i3
    K[1] += i1 + d1 * d1 * i3
    K[2] += i1 + d2 * d2 * i3
    K[3] += d0 * d1 * i3
    K[4] += d0 * d2 * i3
    K[5] += d1 * d2 * i3


@jit
def boxes(kd, P, ma, mb, xt, st, ns, crit, x, bw, qx, qw, out, wk):
    """add the integral over the boxes on the stack: out[ps, pt, 6]."""
    p, q = len(x), len(qx)
    X, Y, D = np.empty(3), np.empty(3), np.empty((2, 3))
    BS, BT = np.empty((q, p)), np.empty((q, p))
    K = np.empty((q, 6))
    H = np.empty((p, 6))
    C = np.empty((5, 3))
    cnt = 0
    while ns > 0:
        ns -= 1
        a0, a1, b0, b1 = st[ns, 0], st[ns, 1], st[ns, 2], st[ns, 3]
        ca, cb = 0.5 * (a0 + a1), 0.5 * (b0 + b1)
        geo(kd, P, ma, mb, ca, cb, X, D)
        rad, la, lb = 0.0, 0.0, 0.0
        for k in range(4):
            geo(kd, P, ma, mb, a0 if k < 2 else a1, b0 if k % 2 == 0 else b1, Y, D)
            C[k] = Y
            rad = max(rad, (X[0] - Y[0])**2 + (X[1] - Y[1])**2 + (X[2] - Y[2])**2)
        for i in range(3):
            la += (C[0, i] - C[2, i])**2 + (C[1, i] - C[3, i])**2
            lb += (C[0, i] - C[1, i])**2 + (C[2, i] - C[3, i])**2
        d2 = (X[0] - xt[0])**2 + (X[1] - xt[1])**2 + (X[2] - xt[2])**2
        if d2 < crit * crit * rad and ns < len(st) - 3 and max(a1 - a0, b1 - b0) > 1e-13:
            if la >= lb:
                st[ns, 0], st[ns, 1], st[ns, 2], st[ns, 3] = a0, ca, b0, b1
                st[ns + 1, 0], st[ns + 1, 1], st[ns + 1, 2], st[ns + 1, 3] = ca, a1, b0, b1
            else:
                st[ns, 0], st[ns, 1], st[ns, 2], st[ns, 3] = a0, a1, b0, cb
                st[ns + 1, 0], st[ns + 1, 1], st[ns + 1, 2], st[ns + 1, 3] = a0, a1, cb, b1
            ns += 2
            continue
        cnt += 1
        ha, hb = 0.5 * (a1 - a0), 0.5 * (b1 - b0)
        for i in range(q):
            lag(x, bw, ca + ha * qx[i], BS[i])
            lag(x, bw, cb + hb * qx[i], BT[i])
        for i in range(q):
            H[:] = 0
            u = ca + ha * qx[i]
            for j in range(q):
                geo(kd, P, ma, mb, u, cb + hb * qx[j], X, D)
                K[j] = 0
                add(xt, X, ha * hb * qw[i] * qw[j], K[j])
                for t in range(p):
                    f = BT[j, t]
                    for c in range(6):
                        H[t, c] += f * K[j, c]
            for s in range(p):
                f = BS[i, s]
                for t in range(p):
                    for c in range(6):
                        out[s, t, c] += f * H[t, c]
    return cnt


@jit
def corner(kd, P, ma, mb, xt, u0, v0, A, B, x, bw, dx, dw, out):
    """integral over the box with corner (u0, v0) at the target and signed sides A, B: two Duffy triangles."""
    p, X, D, K = len(x), np.empty(3), np.empty((2, 3)), np.empty(6)
    ls, lt = np.empty(p), np.empty(p)
    for tri in range(2):
        for i in range(len(dx)):
            for j in range(len(dx)):
                xi, et = dx[i], dx[j]
                u, v = (u0 + A * xi, v0 + B * xi * et) if tri == 0 else (u0 + A * xi * et, v0 + B * xi)
                geo(kd, P, ma, mb, u, v, X, D)
                K[:] = 0
                add(xt, X, abs(A * B) * xi * dw[i] * dw[j], K)
                lag(x, bw, u, ls)
                lag(x, bw, v, lt)
                for s in range(p):
                    for t in range(p):
                        f = ls[s] * lt[t]
                        for c in range(6):
                            out[s, t, c] += f * K[c]


@jit
def selfint(kd, P, ma, mb, xt, u0, v0, crit, x, bw, qx, qw, dx, dw, out, st, wk):
    X, Y, D = np.empty(3), np.empty(3), np.empty((2, 3))
    for q in range(4):
        A = (1 - u0) if q < 2 else (-1 - u0)
        B = (1 - v0) if q % 2 == 0 else (-1 - v0)
        for _ in range(60):
            la, ha = chord(kd, P, ma, mb, u0, v0, u0 + A, v0, X, Y, D), chord(kd, P, ma, mb, u0, v0, u0 + A / 2, v0, X, Y, D)
            lb, hb = chord(kd, P, ma, mb, u0, v0, u0, v0 + B, X, Y, D), chord(kd, P, ma, mb, u0, v0, u0, v0 + B / 2, X, Y, D)
            na, nb_ = la / ha, lb / hb
            cuta = la > 1.6 * lb or not (1.6 < na < 2.5)
            cutb = lb > 1.6 * la or not (1.6 < nb_ < 2.5)
            if not cuta and not cutb:
                break
            if cuta:
                st[0, 0], st[0, 1] = min(u0 + A / 2, u0 + A), max(u0 + A / 2, u0 + A)
                st[0, 2], st[0, 3] = min(v0, v0 + B), max(v0, v0 + B)
                A /= 2
            else:
                st[0, 0], st[0, 1] = min(u0, u0 + A), max(u0, u0 + A)
                st[0, 2], st[0, 3] = min(v0 + B / 2, v0 + B), max(v0 + B / 2, v0 + B)
                B /= 2
            boxes(kd, P, ma, mb, xt, st, 1, crit, x, bw, qx, qw, out, wk)
        corner(kd, P, ma, mb, xt, u0, v0, A, B, x, bw, dx, dw, out)


@jit
def fill(A, kd, P, MA, MB, X, W, Xc, Rc, x, bw, qx, qw, dx, dw, crit, far):
    p, m = len(x), len(kd)
    p2 = p * p
    out, st, wk = np.empty((p, p, 6)), np.empty((400, 4)), np.empty(1)
    nbox = 0
    for i in range(m * p2):
        xt = X[i]
        for k in range(m):
            out[:] = 0
            if i // p2 == k:
                l = i - k * p2
                selfint(kd[k], P[k], MA[k], MB[k], xt, x[l // p], x[l % p], crit, x, bw, qx, qw, dx, dw, out, st, wk)
            else:
                d2 = (Xc[k, 0] - xt[0])**2 + (Xc[k, 1] - xt[1])**2 + (Xc[k, 2] - xt[2])**2
                if d2 > far * far * Rc[k]:
                    for s in range(p):
                        for t in range(p):
                            j = k * p2 + s * p + t
                            add(xt, X[j], W[j], out[s, t])
                else:
                    st[0, 0], st[0, 1], st[0, 2], st[0, 3] = -1, 1, -1, 1
                    nbox += boxes(kd[k], P[k], MA[k], MB[k], xt, st, 1, crit, x, bw, qx, qw, out, wk)
            for s in range(p):
                for t in range(p):
                    j = 3 * (k * p2 + s * p + t)
                    o = out[s, t]
                    A[3 * i, j], A[3 * i + 1, j + 1], A[3 * i + 2, j + 2] = o[0], o[1], o[2]
                    A[3 * i, j + 1] = A[3 * i + 1, j] = o[3]
                    A[3 * i, j + 2] = A[3 * i + 2, j] = o[4]
                    A[3 * i + 1, j + 2] = A[3 * i + 2, j + 1] = o[5]
    return nbox


@jit
def rank1(A, a, b, n, W, c):
    for j in range(a, b):
        for t in range(3):
            f = n[j, t] * W[j] * c
            for i in range(a, b):
                for r in range(3):
                    A[3 * i + r, 3 * j + t] += n[i, r] * f


def bary(x):
    d = x[:, None] - x[None]
    np.fill_diagonal(d, 1)
    return 1 / d.prod(1)


class Wall:
    """patches of one closed surface. body: index, or -1 at rest."""

    def __init__(s, body, scale):
        s.body, s.scale, s.kd, s.P, s.ma, s.mb, s.sg = body, scale, [], [], [], [], []

    def put(s, kd, c, E, ext, ma, mb, out):
        """ma, mb: interval maps; out: a direction (function of the point) that points out of the body."""
        P = np.zeros(NP)
        P[:3], P[3:12] = c, np.asarray(E, float).T.ravel()         # columns of E are the frame
        P[12:12 + len(ext)] = ext
        s.kd.append(kd), s.P.append(P), s.ma.append(np.array(ma, float)), s.mb.append(np.array(mb, float))
        X, D = np.empty(3), np.empty((2, 3))
        geo(kd, P, s.ma[-1], s.mb[-1], 0., 0., X, D)
        s.sg.append(np.sign(np.cross(D[0], D[1]) @ out(X)))
        assert s.sg[-1] != 0

    def halve(s, k, way):
        """split patch k across a (0) or b (1)."""
        L = (s.ma, s.mb)[way]
        m = L[k]
        h = 0.5 * (m[3] + m[4])
        l, r = m.copy(), m.copy()
        l[4], r[3] = h, h
        for Q in (s.kd, s.P, s.ma, s.mb, s.sg):
            Q.append(Q[k])
        L[k], L[-1] = l, r

    def size(s, k):
        """lengths of the patch's middle lines."""
        o = []
        for w in (0, 1):
            q = [xp(s.kd[k], s.P[k], s.ma[k], s.mb[k], *((u, 0.) if w == 0 else (0., u))) for u in np.linspace(-1, 1, 9)]
            o.append(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
        return o

    def cloud(s, k, n=7):
        return np.array([xp(s.kd[k], s.P[k], s.ma[k], s.mb[k], u, v) for u in np.linspace(-1, 1, n) for v in np.linspace(-1, 1, n)])


def xp(kd, P, ma, mb, u, v):
    X, D = np.empty(3), np.empty((2, 3))
    geo(kd, P, ma, mb, u, v, X, D)
    return X


def lin(a, b):
    return (a, b - a, 1, 0., 1.)


def cuts(a, b, n, left=1, right=1):
    """n intervals on [a, b]; the first graded to a with power left, the last to b with power right."""
    t = np.linspace(a, b, n + 1)
    o = [lin(t[i], t[i + 1]) for i in range(n)]
    if left > 1 and right > 1 and n == 1:
        return cuts(a, b, 2, left, right)
    if left > 1:
        o[0] = (t[0], t[1] - t[0], left, 0., 1.)
    if right > 1:
        o[-1] = (t[-1], t[-2] - t[-1], right, 0., 1.)
    return o


# frames of the six cube faces, columns e1 e2 e3
FR = [np.eye(3)[:, [1, 2, 0]], np.eye(3)[:, [2, 0, 1]], np.eye(3)]
FR += [f @ np.diag([1, 1, -1.]) for f in FR]
Q4 = math.pi / 4


def ball(body, c, axes, R=np.eye(3), n=1):
    """ellipsoid: half axes along the columns of R."""
    c, M = np.asarray(c, float), np.asarray(R) @ np.diag(np.broadcast_to(axes, 3).astype(float))
    w = Wall(body, float(np.min(axes)))
    for F in FR:
        for a in cuts(-Q4, Q4, n):
            for b in cuts(-Q4, Q4, n):
                w.put(0, c, M @ F, (), a, b, lambda X: X - c)
    ax = np.broadcast_to(axes, 3).astype(float)
    w.dist = (lambda X: d_segment(X, c, c, ax[0])) if np.ptp(ax) == 0 else (lambda X: d_ellipsoid(X, c, ax, np.asarray(R)))
    return w


def frame(t):
    t = np.asarray(t, float) / np.linalg.norm(t)
    e = np.eye(3)[np.argmin(abs(t))]
    e = e - (e @ t) * t
    e /= np.linalg.norm(e)
    return np.column_stack([e, np.cross(t, e), t])


def capsule(body, p, q, r, n=1, nz=2):
    p, q = np.asarray(p, float), np.asarray(q, float)
    F, L = frame(q - p), np.linalg.norm(q - p)
    w = Wall(body, r)
    out = lambda X: X - p - np.clip((X - p) @ F[:, 2], 0, L) * F[:, 2]
    for a in cuts(0, 2 * math.pi, 4 * n):
        for b in cuts(0, 1, nz):
            w.put(1, p, F, (r, 0, 0, 0, L, 0), a, b, out)
    for c, s in ((p, -1.), (q, 1.)):
        G = r * F @ np.diag([1, 1, s])
        for a in cuts(-Q4, Q4, n):
            for b in cuts(-Q4, Q4, n):
                w.put(0, c, G, (), a, b, out)
        for k in range(4):                                        # side faces, half height
            t = k * math.pi / 2
            H = G @ np.array([[-math.sin(t), 0, math.cos(t)], [math.cos(t), 0, math.sin(t)], [0, 1, 0]])
            for a in cuts(-Q4, Q4, n):
                for b in cuts(0, Q4, max(1, n // 2) if n > 1 else 1):
                    w.put(0, c, H, (), a, b, out)
    w.dist = lambda X: d_segment(X, p, q, r)
    return w


def box(body, c, h, R=np.eye(3), n=2, k=4):
    c, h, R = np.asarray(c, float), np.asarray(h, float), np.asarray(R, float)
    w = Wall(body, float(h.min()))
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3
        for s in (-1, 1):
            o = s * R[:, d]
            for a in cuts(-h[i], h[i], n, k, k):
                for b in cuts(-h[j], h[j], n, k, k):
                    w.put(2, c + s * h[d] * R[:, d], np.column_stack([R[:, i], R[:, j], R[:, d]]), (), a, b, lambda X: o)
    w.dist = lambda X: d_box(X, c, h, R)
    return w


def d_segment(X, p, q, r):
    """distance to the surface of a capsule (or ball, p = q), outside or inside."""
    t = q - p
    u = np.clip((X - p) @ t / max(t @ t, 1e-300), 0, 1)
    return abs(np.linalg.norm(X - p - u[:, None] * t, axis=1) - r)


def d_box(X, c, h, R):
    y = abs((X - c) @ R) - h
    return np.linalg.norm(np.maximum(y, 0), axis=1) + np.minimum(y.max(1), 0) * -1


def d_ellipsoid(X, c, a, R):
    """points outside: nearest point y = a^2 x / (a^2 + t), t the root of sum (a x / (a^2 + t))^2 = 1, by halving."""
    x = abs((X - c) @ R)
    lo, hi = np.zeros(len(x)), np.linalg.norm(a * x, axis=1)
    for _ in range(100):
        t = 0.5 * (lo + hi)
        big = ((a * x / (a**2 + t[:, None]))**2).sum(1) > 1
        lo, hi = np.where(big, t, lo), np.where(big, hi, t)
    return np.linalg.norm(x - a**2 * x / (a**2 + hi[:, None]), axis=1)


def near(walls, cg, most=4000, cf=None, film=False):
    """halve patches until each side is under cg * max(gap, sqrt(gap * scale)): gap = the true distance (closed form or root, w.dist) from the
    patch's points to the nearest other wall, scale = the smaller of the two walls'. No other wall's patches enter, so the order does not matter.
    film: scale = 2 / (1 / scale_i + 1 / scale_j), a cavity counting as flat: sqrt(gap * scale) is then the film's own half width, where the gap has doubled."""
    for i, w in enumerate(walls):
        inv = lambda u: 0. if film and u.body < 0 else 1 / u.scale
        oth = [(v.dist, 2 / (inv(w) + inv(v)) if film else min(w.scale, v.scale)) for j, v in enumerate(walls) if j != i]
        k = 0
        while k < len(w.kd) and oth:
            if len(w.kd) > most:
                raise ValueError('too many patches')
            la, lb = w.size(k)
            C, lim = w.cloud(k, 13), 1e9
            for f, sc in oth:
                g = f(C).min()
                lim = min(lim, max((cf or cg) * g, cg * math.sqrt(g * sc)))
            if max(la, lb) > lim:
                w.halve(k, 0 if la >= lb else 1)
            else:
                k += 1
    return walls


def disc(w, c, E, r, sq, k, out, n=1, m=1):
    """flat round end: a square of half side sq r and four petals, graded to the rim with power k."""
    c, E = np.asarray(c, float), np.asarray(E, float)
    for a in cuts(-sq * r, sq * r, n):
        for b in cuts(-sq * r, sq * r, n):
            w.put(2, c, E, (), a, b, out)
    for t in range(4):
        q = t * math.pi / 2
        G = E @ np.array([[math.cos(q), -math.sin(q), 0], [math.sin(q), math.cos(q), 0], [0, 0, 1.]])
        for a in cuts(-Q4, Q4, n):
            for b in cuts(0, 1, m, 1, k):
                w.put(3, c, G, (sq * r, r), a, b, out)


def ints(t, left=1, right=1):
    """intervals between the numbers t; the first graded to its left end, the last to its right end."""
    o = [lin(t[i], t[i + 1]) for i in range(len(t) - 1)]
    if left > 1:
        o[0] = (t[0], t[1] - t[0], left, 0., 1.)
    if right > 1:
        o[-1] = (t[-1], t[-2] - t[-1], right, 0., 1.)
    return o


def toward(w, C, c, least, ks=None):
    """halve patches of w until each side is under c * max(distance to the points C, least)."""
    from scipy.spatial import cKDTree
    T, k = cKDTree(C), 0
    while k < len(w.kd):
        la, lb = w.size(k)
        if max(la, lb) > c * max(T.query(w.cloud(k, 9))[0].min(), least):
            w.halve(k, 0 if la >= lb else 1)
        else:
            k += 1


def tube(body, z0, z1, r, n=1, nz=2, k=1):
    """closed round tube or rod with flat ends, axis z. k: grading to the rims."""
    w = Wall(body, r)
    out = lambda X: X * np.array([1, 1, 0])
    for a in cuts(0, 2 * math.pi, 4 * n):
        for b in cuts(0, 1, nz, k, k):
            w.put(1, [0, 0, z0], np.eye(3), (r, 0, 0, 0, z1 - z0, 0), a, b, out)
    for z, s in ((z0, -1), (z1, 1)):
        disc(w, [0, 0, z], np.eye(3), r, .5, k, lambda X: np.array([0, 0, s]), n)

    def dist(X):                                                  # true distance to the cylinder's surface, from inside or outside
        a, b = np.hypot(X[:, 0], X[:, 1]) - r, abs(X[:, 2] - (z0 + z1) / 2) - (z1 - z0) / 2
        return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.maximum(-np.maximum(a, b), 0)
    w.dist = dist
    return w


def finned(rc=.35, rf=.9, tz=.1, P=1., ex=.2, ends=.3, nt=5, nr=2, m=1, k=4, kc=1, c=1.5, mw=0):
    """rod r < rc, z in [ends, ends + 2 ex + P], one turn of fin |z - zb - P th / 2 pi| < tz / 2 to r = rf, in a closed tube of radius 1, z in [0, 2 ends + 2 ex + P]."""
    z0, zb = ends, ends + ex
    z1 = zb + P + ex
    H, g, T = 2 * math.pi, 1 - rf, tz / 2
    sl, I = P / H, np.eye(3)
    e1, e2 = .25 * m**-.5, .9
    mid = list(np.linspace(e2, H - e2, nt * m + 1))
    th = [0, e1] + mid + [H - e1, H]
    up, dn, rad = (lambda X: np.array([0, 0, 1.])), (lambda X: np.array([0, 0, -1.])), (lambda X: X * np.array([1, 1, 0]))
    rod = Wall(0, min(rc, .5))
    tk = ints(th, kc, kc)
    for a in tk:                                                  # rod's side below and above the fin
        for b in cuts(0, 1, nr * m, k, 1):
            rod.put(1, [0, 0, z0], I, (rc, 0, 0, 0, zb - T - z0, sl), a, b, rad)
        for b in cuts(0, 1, nr * m, 1, k):
            rod.put(1, [0, 0, 0], I, (rc, 0, zb + T, sl, z1 - zb - T, -sl), a, b, rad)
    disc(rod, [0, 0, z0], I, rc, .5, k, dn, m)
    disc(rod, [0, 0, z1], I, rc, .5, k, up, m)
    tf = ints(th, k, k)
    for a in tf:
        for b in cuts(rc, rf, nr * m, 1, k):                      # b is the radius
            rod.put(1, [0, 0, 0], I, (0, 1, zb - T, sl, 0, 0), a, b, dn)
            rod.put(1, [0, 0, 0], I, (0, 1, zb + T, sl, 0, 0), a, b, up)
        for b in cuts(0, 1, 2 * m, k, k):
            rod.put(1, [0, 0, 0], I, (rf, 0, zb - T, sl, tz, 0), a, b, rad)
    E = np.column_stack([I[0], I[2], -I[1]])
    for z, s in ((zb, -1.), (zb + P, 1.)):
        for a in cuts(rc, rf, nr * m, 1, k):
            for b in cuts(-T, T, 2 * m, k, k):
                rod.put(2, [0, 0, z], E, (), a, b, lambda X: np.array([0, s, 0]))
    wall = Wall(-1, 1.)
    m = mw or m                                                   # the tube's own fineness
    mid = list(np.linspace(e2, H - e2, nt * m + 1))
    e1 = .25 * m**-.5
    th = [0, e1] + mid + [H - e1, H]
    w, q = T + 1.5 * g, 1.5 * g
    zs = [-w, -T, T, w] if tz < 2.5 * g else [-w, -T, 0, T, w]
    zs = sorted(set(zs) | ({(a + b) / 2 for a, b in zip(zs, zs[1:])} if m > 1 else set()))
    ta = ints(th)
    top = 2 * ends + 2 * ex + P
    gr, s_ = [], q
    while s_ < .45 / m:
        gr.append(s_)
        s_ = 2.5 * s_
    for a in ta:
        for b0, b1 in zip(zs, zs[1:]):
            wall.put(1, [0, 0, 0], I, (1, 0, zb + b0, sl, b1 - b0, 0), a, lin(0, 1), rad)
        h = 1.5 * a[1] if False else None
        # below: z from 0 to zb - w + sl a; the mean height sets the relative breaks
        am = a[0] + .5 * a[1]
        for lo in (True, False):
            hh = (zb - w + sl * am) if lo else (top - zb - w - sl * am)
            br, y = [0.], 0.
            for s_ in gr:
                if y + 1.7 * s_ < hh:
                    y += s_
                    br.append(y / hh)
            rest = max(1, math.ceil((1 - br[-1]) * hh / (.7 / m) - .2))
            br = br + list(np.linspace(br[-1], 1, rest + 1)[1:])
            for b0, b1 in zip(br, br[1:]):
                if lo:
                    wall.put(1, [0, 0, 0], I, (1, 0, zb - w, sl, -(zb - w), -sl), a, lin(b0, b1), rad)
                else:
                    wall.put(1, [0, 0, 0], I, (1, 0, zb + w, sl, top - zb - w, -sl), a, lin(b0, b1), rad)
    ends_ = np.array([[rf, 0, zb + v] for v in (-T, 0, T)] + [[rf, 0, zb + P + v] for v in (-T, 0, T)])
    toward(wall, ends_, c, g)
    disc(wall, [0, 0, 0], I, 1., .5, 1, dn, m)
    disc(wall, [0, 0, top], I, 1., .5, 1, up, m)
    return rod, wall, [((0, 0, .5 * (z0 + z1)), rf)]


class BI:
    def __init__(s, walls, bodies, p, crit=1.5, far=7.0, dq=6, log=print, inner=None):
        """bodies: list of (centre, length). motions: three unit speeds, three spins of rate 1 / length."""
        t0 = time.time()
        s.walls, s.bodies = walls, bodies
        cat = lambda n: np.array([v for w in walls for v in getattr(w, n)])
        kd, P, MA, MB, sg = cat('kd'), cat('P'), cat('ma'), cat('mb'), cat('sg')
        s.who = np.repeat([i for i, w in enumerate(walls) for _ in w.kd], p * p)
        x, w = np.polynomial.legendre.leggauss(p)
        m = len(kd)
        X, N = np.empty((m * p * p, 3)), np.empty((m * p * p, 3))
        D, Y = np.empty((2, 3)), np.empty(3)
        Xc, Rc = np.empty((m, 3)), np.zeros(m)
        for k in range(m):
            geo(kd[k], P[k], MA[k], MB[k], 0., 0., Y, D)
            Xc[k] = Y
            for u in (-1., 0., 1.):
                for v in (-1., 0., 1.):
                    geo(kd[k], P[k], MA[k], MB[k], u, v, Y, D)
                    Rc[k] = max(Rc[k], ((Y - Xc[k])**2).sum())
            for a in range(p):
                for b in range(p):
                    i = (k * p + a) * p + b
                    geo(kd[k], P[k], MA[k], MB[k], x[a], x[b], Y, D)
                    X[i], N[i] = Y, sg[k] * np.cross(D[0], D[1])
        W = np.tile(np.outer(w, w).ravel(), m)
        s.X, s.N, s.W, s.p, s.m = X, N, W, p, m
        s.n = 3 * len(X)
        A = np.empty((s.n, s.n), order='F')
        qx, qw = np.polynomial.legendre.leggauss(p + dq)
        dx, dw = np.polynomial.legendre.leggauss(p + dq + 4)
        s.nbox = fill(A, kd, P, MA, MB, X, W, Xc, Rc, x, bary(x), qx, qw, 0.5 * (dx + 1), 0.5 * dw, crit, far)
        s.t_fill = time.time() - t0
        s.vol = []
        for i in range(len(walls)):                               # constant pressure of each closed wall: total normal traction set to 0
            q = s.who == i
            J = np.linalg.norm(N, axis=1)
            ix = np.nonzero(q)[0]
            rank1(A, int(ix[0]), int(ix[-1]) + 1, N / J[:, None], W, 1 / (J * W)[q].sum()**0.5)
            s.vol.append(float(((X - X[q].mean(0)) * N * W[:, None])[q].sum() / 3))
        s.U = np.zeros((s.n, 6 * len(bodies)))
        for i, wl in enumerate(walls):
            if wl.body >= 0:
                c, L = bodies[wl.body]
                q = np.nonzero(s.who == i)[0]
                r = (X[q] - np.asarray(c)) / L
                for t in range(3):
                    s.U[3 * q + t, 6 * wl.body + t] = 1
                    e = np.zeros(3)
                    e[t] = 1
                    s.U[(3 * q[:, None] + np.arange(3)), 6 * wl.body + 3 + t] = np.cross(e, r)
        s.rhs = 8 * math.pi * s.U
        if inner is not None:                                     # exact test: the flow of a unit point force at `inner`, inside body 0
            d = X - np.asarray(inner)
            r = np.linalg.norm(d, axis=1)
            for a in range(3):
                u = d * (d[:, a] / r**3)[:, None]
                u[:, a] += 1 / r
                s.rhs = np.column_stack([s.rhs, u.ravel()])
        t0 = time.time()
        lu = sl.lu_factor(A, overwrite_a=True, check_finite=False)
        s.g = sl.lu_solve(lu, s.rhs)
        s.t_lu = time.time() - t0
        if inner is not None:
            h = s.g[:, -3:]
            s.g = s.g[:, :-3]
            q = s.U.T @ (np.repeat(W, 3)[:, None] * h)              # forces on every body: 1 on body 0, 0 on the others; torques from the arm
            arm = (np.asarray(inner) - np.asarray(bodies[0][0])) / bodies[0][1]
            e = np.zeros_like(q)
            for a in range(3):
                e[a, a] = 1
                e[3:6, a] = np.cross(arm, np.eye(3)[a])
            s.inner = q - e
        s.R = s.U.T @ (np.repeat(W, 3)[:, None] * s.g)
        s.asym = float(np.linalg.norm(s.R - s.R.T) / 2 / np.linalg.norm(s.R))
        log('n %d patches %d boxes %d fill %.0f s lu %.0f s asym %.2e' % (s.n, m, s.nbox, s.t_fill, s.t_lu, s.asym), flush=True)

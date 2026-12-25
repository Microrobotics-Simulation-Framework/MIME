"""Plane shapes in an outer box: distances, inverse-distance potentials, and cut-cell quadrature by strips.

Points are kept as base + offset so that slivers of 1e-9 of a cell keep their digits.
"""
import numpy as np

G = {n: ((lambda x, w: ((x + 1) / 2, w / 2))(*np.polynomial.legendre.leggauss(n))) for n in range(1, 25)}


def segpot(P, Q, bx, ox, by, oy):
    """(1/pi) integral of 1/r^2 over the segment P-Q, and its gradient; tends to 1/distance at the segment."""
    t = np.subtract(Q, P)
    L = np.hypot(*t)
    t = t / L
    dx, dy = (bx - P[0]) + ox, (by - P[1]) + oy
    s = t[0] * dx + t[1] * dy
    s2 = -(t[0] * ((bx - Q[0]) + ox) + t[1] * ((by - Q[1]) + oy))
    d = -t[1] * dx + t[0] * dy
    a = np.abs(d)
    c = d * d - s * s2
    side = c > 0
    z = np.where(side, a * L / np.where(side, c, 1.0), 1.0)
    small = side & (z < 1e-2)
    ad = np.where(a > 0, a, 1.0)
    ang = np.arctan2(a * L, c)
    r1, r2 = d * d + s * s, d * d + s2 * s2
    r1, r2 = np.where(r1 > 0, r1, 1e-300), np.where(r2 > 0, r2, 1e-300)
    z2 = z * z
    ser = 1 - z2 / 3 + z2 * z2 / 5 - z2 ** 3 / 7 + z2 ** 4 / 9
    f = np.where(small, L / np.where(side, c, 1.0) * ser, ang / ad)
    # d f / d a = (angle' - angle / a) / a, angle' = -(s / r1 + s2 / r2)
    dser = (-2 / 3 + 4 / 5 * z2 - 6 / 7 * z2 ** 2 + 8 / 9 * z2 ** 3) * z          # d ser / d z
    cc = np.where(side, c, 1.0)
    zp = L / cc - 2 * a * a * L / cc ** 2
    fa = np.where(small, -2 * a * L / cc ** 2 * ser + L / cc * dser * zp, (-(s / r1 + s2 / r2) - ang / ad) / ad)
    ft = 1 / r1 - 1 / r2
    sg = np.where(d >= 0, 1.0, -1.0)
    gx = ft * t[0] + fa * sg * -t[1]
    gy = ft * t[1] + fa * sg * t[0]
    return f / np.pi, gx / np.pi, gy / np.pi


class Poly:
    """convex polygon, counter-clockwise"""
    curved = False

    def __init__(s, V):
        s.V = np.array(V, float)

    def pot(s, bx, ox, by, oy):
        r = [0.0, 0.0, 0.0]
        for i in range(len(s.V)):
            q = segpot(s.V[i - 1], s.V[i], bx, ox, by, oy)
            r = [a + b for a, b in zip(r, q)]
        return r

    def box(s):
        return s.V[:, 0].min(), s.V[:, 0].max(), s.V[:, 1].min(), s.V[:, 1].max()

    def span(s, k, x):
        """the body's inner-coordinate interval at outer coordinate x (axis k), arrays; nan outside"""
        o, i = s.V[:, k], s.V[:, 1 - k]
        lo, hi = np.full(len(x), np.inf), np.full(len(x), -np.inf)
        for q in range(len(o)):
            a, b, ya, yb = o[q - 1], o[q], i[q - 1], i[q]
            if a == b:
                continue
            if a > b:
                a, b, ya, yb = b, a, yb, ya
            m = (x >= a) & (x <= b)
            y = ya + (yb - ya) * (x - a) / (b - a) if ya != yb else np.full(len(x), ya)
            lo = np.where(m, np.minimum(lo, y), lo)
            hi = np.where(m, np.maximum(hi, y), hi)
        return lo, hi

    def breaks(s, k, levels):
        r = list(s.V[:, k])
        for q in range(len(s.V)):
            a, b = s.V[q - 1], s.V[q]
            if a[1 - k] == b[1 - k]:
                continue
            for l in levels:
                t = (l - a[1 - k]) / (b[1 - k] - a[1 - k])
                if 0 < t < 1:
                    r.append(a[k] + (b[k] - a[k]) * t)
        return r

    def corners(s):
        return s.V


class Ell:
    curved = True

    def __init__(s, c, a, b, th=0.0):
        s.c = np.array(c, float)
        s.a, s.b, s.th = a, b, th
        q = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])
        s.M = q.T @ np.diag([1 / a ** 2, 1 / b ** 2]) @ q
        if a == b:
            s.M = np.eye(2) / a ** 2
        s.ext = np.sqrt(np.diag(np.linalg.inv(s.M)))

    def pot(s, bx, ox, by, oy):
        x, y = (bx - s.c[0]) + ox, (by - s.c[1]) + oy
        mx, my = s.M[0, 0] * x + s.M[0, 1] * y, s.M[0, 1] * x + s.M[1, 1] * y
        q = x * mx + y * my - 1
        m = np.sqrt(mx * mx + my * my)
        if s.a == s.b:                      # the disc's exact potential 2 R / (r^2 - R^2)
            R = s.a
            f = 2 / (R * q)
            c = -2 * f / q
            return f, c * mx, c * my
        g = q / (2 * m)
        nx, ny = s.M[0, 0] * mx + s.M[0, 1] * my, s.M[0, 1] * mx + s.M[1, 1] * my
        gx, gy = mx / m - q / (2 * m ** 3) * nx, my / m - q / (2 * m ** 3) * ny
        return 1 / g, -gx / g ** 2, -gy / g ** 2

    def box(s):
        return s.c[0] - s.ext[0], s.c[0] + s.ext[0], s.c[1] - s.ext[1], s.c[1] + s.ext[1]

    def span(s, k, x):
        u = x - s.c[k]
        A, B, C = s.M[k, k], s.M[0, 1], s.M[1 - k, 1 - k]
        D = (B * u) ** 2 - C * (A * u * u - 1)
        r = np.sqrt(np.maximum(D, 0))
        out = np.abs(u) > s.ext[k]
        return np.where(out, np.inf, s.c[1 - k] + (-B * u - r) / C), np.where(out, -np.inf, s.c[1 - k] + (-B * u + r) / C)

    def breaks(s, k, levels):
        r = [s.c[k] - s.ext[k], s.c[k] + s.ext[k]]
        A, B, C = s.M[k, k], s.M[0, 1], s.M[1 - k, 1 - k]
        for l in levels:
            v = l - s.c[1 - k]
            D = (B * v) ** 2 - A * (C * v * v - 1)
            if D > 0:
                q = np.sqrt(D)
                r += [s.c[k] + (-B * v - q) / A, s.c[k] + (-B * v + q) / A]
        return r

    def corners(s):
        return np.zeros((0, 2))


def wallpot(O, bx, ox, by, oy):
    a, b, c, d = O
    r = [0.0, 0.0, 0.0]
    for P, Q in (((a, c), (b, c)), ((b, c), (b, d)), ((b, d), (a, d)), ((a, d), (a, c))):
        r = [u + v for u, v in zip(r, segpot(P, Q, bx, ox, by, oy))]
    return r


class Scene:
    """O = (x0, x1, y0, y1), fluid box; bodies; h = cell size; the lattice has lines at multiples of h"""

    def __init__(s, O, bodies, h, focus=()):
        s.O, s.b, s.h, s.focus = O, bodies, h, focus          # focus: (axis k, coordinate, length): graded breaks along k

    def fields(s, bx, ox, by, oy):
        """w, grad w, and for each body its share with gradient"""
        o = wallpot(s.O, bx, ox, by, oy)
        B = [b.pot(bx, ox, by, oy) for b in s.b]
        P = [o[k] + sum(b[k] for b in B) for k in range(3)]
        w = 1 / (1 + s.h * P[0])
        c = -s.h * w * w
        S = [(b[0] / P[0], (b[1] - b[0] / P[0] * P[1]) / P[0], (b[2] - b[0] / P[0] * P[2]) / P[0]) for b in B]
        return w, c * P[1], c * P[2], S

    def wetface(s, axis, at, a, b, n=10):
        """wet part of the segment {coordinate[axis] = at, other in [a, b]}: list of (lo, hi)"""
        a, b = max(a, s.O[2 - 2 * axis]), min(b, s.O[3 - 2 * axis])
        if not (s.O[2 * axis] < at < s.O[2 * axis + 1]) or b <= a:
            return []
        iv = [(a, b)]
        for B in s.b:
            lo, hi = (float(q[0]) for q in B.span(axis, np.array([at])))
            if hi <= lo:
                continue
            iv = [z for p, q in iv for z in ((p, min(q, lo)), (max(p, hi), q)) if z[1] > z[0]]
        return iv

    def reach(s, axis, at, a, b):
        """for each wet bit of the face: ((int w)^2 / int w^2, lo, hi)"""
        out = []
        t, g = G[10]
        for lo, hi in s.wetface(axis, at, a, b):
            m1 = m2 = 0.0
            for i in range(2):
                c0, c1 = lo + (hi - lo) * i / 2, lo + (hi - lo) * (i + 1) / 2
                o = (c1 - c0) * t
                at_ = np.full(len(t), at)
                w = s.fields(*((at_, 0 * o, np.full(len(t), c0), o) if axis == 0 else (np.full(len(t), c0), o, at_, 0 * o)))[0]
                m1 += (c1 - c0) * (g @ w)
                m2 += (c1 - c0) * (g @ (w * w))
            if m2 > 0:
                out.append((m1 * m1 / m2, lo, hi))
        return out

    def cell(s, i, j, cuts, n=8):
        """quadrature of the wet part of cell (i, j). cuts = extra levels (list for x, list for y).
        returns bx, ox, by, oy, wt, piece label, number of pieces, piece(side, lo, hi)"""
        h = s.h
        R = [max(i * h, s.O[0]), min((i + 1) * h, s.O[1]), max(j * h, s.O[2]), min((j + 1) * h, s.O[3])]
        if R[1] <= R[0] or R[3] <= R[2]:
            return None
        near = [b for b in s.b if (lambda q: q[0] < R[1] and q[1] > R[0] and q[2] < R[3] and q[3] > R[2])(b.box())]
        lev = [sorted({R[2 * k], R[2 * k + 1]} | {c for c in cuts[k] if R[2 * k] < c < R[2 * k + 1]}) for k in (0, 1)]
        for k in (0, 1):
            ex = set()
            for b in s.b:
                for v in list(b.corners()) + [(p, q) for p in s.O[:2] for q in s.O[2:]]:
                    if v[1 - k] < R[3 - 2 * k] + h / 2 and v[1 - k] > R[2 - 2 * k] - h / 2:
                        ex |= {v[k]} | {v[k] + q * h * z for q in (-1, 1) for z in (0.04, 0.3)}
            for f in s.focus:
                if f[0] == k:
                    ex |= {f[1]} | {f[1] + q * f[2] * 2.5 ** z for q in (-1, 1) for z in range(-1, 8)}
            lev[k] = sorted(set(lev[k]) | {c for c in ex if R[2 * k] < c < R[2 * k + 1]})
        k = 0
        if near:
            c = [0.5 * (near[0].box()[0] + near[0].box()[1]), 0.5 * (near[0].box()[2] + near[0].box()[3])]
            e = [near[0].box()[1] - c[0], near[0].box()[3] - c[1]]
            k = 1 if abs((i + 0.5) * h - c[0]) / e[0] > abs((j + 0.5) * h - c[1]) / e[1] else 0
        if s.focus:
            k = s.focus[0][0]
        lo, li = lev[k], lev[1 - k]
        br = set(lo)
        for b in near:
            br |= {c for c in b.breaks(k, li) if lo[0] < c < lo[-1]}
        br = sorted(br)
        q = [br[0]]                                      # breaks that differ by roundoff only are one break (else a whole cell falls in two)
        for c in br[1:]:
            if c - q[-1] > 1e-14 * h:
                q.append(c)
        q[-1] = br[-1]
        br = q
        t, g = G[n]
        pts, rect = [], []
        for u, v in zip(br[:-1], br[1:]):
            cur = [b for b in near if (lambda q: q[2 * k] < 0.5 * (u + v) < q[2 * k + 1])(b.box())]
            if any(b.curved for b in cur):
                o, dw = (v - u) * t * t * (3 - 2 * t), (v - u) * 6 * t * (1 - t) * g
            else:
                o, dw = (v - u) * t, (v - u) * g
            x = np.r_[u + o, u, v, 0.5 * (u + v)]
            sp = [b.span(k, x) for b in cur]
            for ya, yb in zip(li[:-1], li[1:]):
                iv = [(np.full(n + 3, ya), np.full(n + 3, yb))]
                for l, m in sp:
                    nw = []
                    for p, q in iv:
                        for A, B in ((p, np.minimum(q, l)), (np.maximum(p, m), q)):
                            if B[-1] - A[-1] > 0:
                                nw.append((A, np.maximum(A, B)))
                    iv = nw
                for A, B in iv:
                    H = (B - A)[:n]
                    pts.append((np.full(n * n, u), np.repeat(o, n), np.repeat(A[:n], n), (H[:, None] * t).ravel(), ((dw * H)[:, None] * g).ravel()))
                    rect.append((u, v, A[n], B[n], A[n + 1], B[n + 1], A[-1], B[-1]))
        if not rect:
            return None
        lab = list(range(len(rect)))

        def find(a):
            while lab[a] != a:
                a = lab[a]
            return a
        for a in range(len(rect)):
            for b in range(a):
                p, q = rect[b], rect[a]
                if p[0] == q[0]:
                    on = p[7] == q[6] or p[6] == q[7]
                elif p[1] == q[0]:
                    on = min(p[5], q[3]) > max(p[4], q[2])
                else:
                    on = False
                if on:
                    lab[find(a)] = find(b)
        root = sorted({find(a) for a in range(len(rect))})
        L = np.concatenate([np.full(n * n, root.index(find(a))) for a in range(len(rect))])
        Z = [np.concatenate([p[q] for p in pts]) for q in range(5)]
        if k == 1:
            Z = [Z[2], Z[3], Z[0], Z[1], Z[4]]
        rl = [root.index(find(a)) for a in range(len(rect))]

        def piece(side, a, b):
            """the piece that owns the bit [a, b] of side 0..3 (low x, high x, low y, high y)"""
            best = (0.0, 0)
            for q, l in zip(rect, rl):
                up = side % 2
                if side // 2 == k:
                    if q[up] != R[side]:
                        continue
                    o = min(b, q[3 + 2 * up]) - max(a, q[2 + 2 * up])
                else:
                    if q[6 + up] != R[side]:
                        continue
                    o = min(b, q[1]) - max(a, q[0])
                best = max(best, (o, l))
            return best[1]
        return (*Z, L, len(root), piece)

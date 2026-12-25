"""cut2.py: 2-D loads of a kinked old field on the cut cells of a disc that moved; three ways to integrate.
Old field on the whole box: U(x) inside the old disc, U(x) + w_old p_old outside (w_old vanishes on the old outline).
Rows: w_new x (nine Q2 monomials of each cell); lift rows q_new x (1, x, y), q_new = 1 in the new disc, 1 / (1 + 3 w_new) outside.
A: lines along y cut by both outlines, outer breaks at both outlines' own events AND at their crossings.
L: the same lines, outer breaks at each outline's own events only.
K: lines cut by the new outline only; the old field by an inside test at the points.
R: K for the weighted rows; lift rows = q_new U on the new cut + q_new (old field - U) on the OLD cut.
Slabs that end at an extreme point of an outline use x = u + (v - u) sin^2(pi s / 2)."""
import numpy as np


def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n); return 0.5 * (x + 1), 0.5 * w


class Case:
    def __init__(s, R, c0, c1, h):
        s.R, s.c0, s.c1, s.h = R, np.asarray(c0, float), np.asarray(c1, float), h

    def U(s, x, y): return 1 + 0.3 * x - 0.2 * y
    def p(s, x, y): return np.cos(0.7 * x + 0.3) + 0.5 * np.sin(0.9 * y - 0.2) + 0.3 * x * y / s.R ** 2
    def w(s, c, x, y): return ((x - c[0]) ** 2 + (y - c[1]) ** 2 - s.R ** 2) / s.R ** 2

    def old(s, x, y):
        w = s.w(s.c0, x, y); return s.U(x, y) + np.where(w > 0, w * s.p(x, y), 0.)

    def rows(s, x, y, x0, y0):
        """weighted rows (9) and lift rows (3) at points"""
        w = s.w(s.c1, x, y); wp = np.maximum(w, 0.); xi, et = (x - x0) / s.h, (y - y0) / s.h
        W = np.stack([wp * xi ** i * et ** j for i in range(3) for j in range(3)]); q = 1 / (1 + 3 * wp)
        return W, np.stack([q, q * x, q * y])

    def xevents(s, c, x0, x1, y0, y1):
        e = [c[0] - s.R, c[0] + s.R]; ext = list(e)
        for yf in (y0, y1):
            t = s.R ** 2 - (yf - c[1]) ** 2
            if t > 0: e += [c[0] - np.sqrt(t), c[0] + np.sqrt(t)]
        return [v for v in e if x0 < v < x1], [v for v in ext if x0 <= v <= x1]

    def crossings(s):
        d = s.c1 - s.c0; D = np.hypot(*d)
        if D == 0 or D >= 2 * s.R: return []
        m = 0.5 * (s.c0 + s.c1); t = np.sqrt(s.R ** 2 - D * D / 4) * np.array([-d[1], d[0]]) / D
        return [(m + t)[0], (m - t)[0]]

    def ycuts(s, c, x, y0, y1):
        t = s.R ** 2 - (x - c[0]) ** 2
        if t <= 0: return []
        r = np.sqrt(t); return [v for v in (c[1] - r, c[1] + r) if y0 < v < y1]

    def cell(s, x0, y0, n, circles, xbreak, f):
        """integrate f(x, y) (returns an array of rows) over the cell; lines along y cut by `circles`; outer breaks from xbreak"""
        gx, gw = gauss(n); x1, y1 = x0 + s.h, y0 + s.h
        ev, ext = [x0, x1], []
        for c in circles:
            a, b = s.xevents(c, x0, x1, y0, y1); ev += a; ext += b
        ev += [v for v in xbreak if x0 < v < x1]; ev = np.unique(ev); out = 0.
        for u, v in zip(ev[:-1], ev[1:]):
            if any(abs(u - e) < 1e-14 or abs(v - e) < 1e-14 for e in ext): xs = u + (v - u) * np.sin(np.pi * gx / 2) ** 2; ws = (v - u) * np.pi / 2 * np.sin(np.pi * gx) * gw
            else: xs, ws = u + (v - u) * gx, (v - u) * gw
            for x, wx in zip(xs, ws):
                yb = np.unique([y0, y1] + [t for c in circles for t in s.ycuts(c, x, y0, y1)])
                for a, b in zip(yb[:-1], yb[1:]):
                    ys = a + (b - a) * gx; out = out + wx * (f(np.full(n, x), ys) * ((b - a) * gw)).sum(-1)
        return out

    def cells(s):
        o = []
        for c in (s.c0, s.c1):
            for i in range(int(np.floor((c[0] - s.R) / s.h)) - 1, int(np.floor((c[0] + s.R) / s.h)) + 2):
                for j in range(int(np.floor((c[1] - s.R) / s.h)) - 1, int(np.floor((c[1] + s.R) / s.h)) + 2):
                    x, y = i * s.h, j * s.h; r = [np.hypot(px - c[0], py - c[1]) for px in (x, x + s.h) for py in (y, y + s.h)]
                    cx, cy = np.clip(c[0], x, x + s.h), np.clip(c[1], y, y + s.h)
                    if np.hypot(cx - c[0], cy - c[1]) < s.R < max(r): o.append((i, j))
        return sorted(set(o))

    def load(s, form, n):
        """weighted rows of every cut cell (cells x 9) and the three lift rows summed over these cells"""
        Wr, Lr = [], 0.
        for i, j in s.cells():
            x0, y0 = i * s.h, j * s.h
            both = lambda x, y: np.concatenate(s.rows(x, y, x0, y0)) * s.old(x, y)
            if form in 'AL': v = s.cell(x0, y0, n, (s.c0, s.c1), s.crossings() if form == 'A' else [], both); Wr.append(v[:9]); Lr = Lr + v[9:]
            else:
                v = s.cell(x0, y0, n, (s.c1,), [], both); Wr.append(v[:9])
                if form == 'K': Lr = Lr + v[9:]
                else:
                    a = s.cell(x0, y0, n, (s.c1,), [], lambda x, y: s.rows(x, y, x0, y0)[1] * s.U(x, y))
                    b = s.cell(x0, y0, n, (s.c0,), [], lambda x, y: s.rows(x, y, x0, y0)[1] * (s.old(x, y) - s.U(x, y))); Lr = Lr + a + b
        return np.array(Wr), Lr

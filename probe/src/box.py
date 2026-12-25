"""box.py: a cavity with axis-aligned solid boxes; exact interval quadrature. The array C carries the geometry: C[0] far away, C[1] = 0, C[2], C[3] = corners of the cavity, then two corners a box."""
import numpy as np
from numba import njit
GUARD = 1e-300
@njit(cache=False)
def breaks(a, b, d, C, out):
    n = 2; out[0] = a; out[1] = b
    for i in range(2, len(C)):
        z = C[i, d]
        if a < z < b: out[n] = z; n += 1
    s = np.sort(out[:n]); m = 1; out[0] = s[0]
    for i in range(1, n):
        if s[i] > out[m - 1]: out[m] = s[i]; m += 1
    return m
@njit(cache=False)
def wet(x, C):
    for d in range(3):
        if x[d] <= C[2, d] or x[d] >= C[3, d]: return False
    for i in range(4, len(C), 2):
        t = True
        for d in range(3): t = t and C[i, d] < x[d] < C[i + 1, d]
        if t: return False
    return True
@njit(cache=False)
def cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W):
    B = np.empty((3, 2 + len(C))); k = np.empty(3, np.int64); n = 0; m = np.empty(3); g = len(gx)
    for d in range(3): k[d] = breaks(x0[d], x0[d] + h, d, C, B[d])
    for i in range(k[0] - 1):
        for j in range(k[1] - 1):
            for l in range(k[2] - 1):
                m[0] = (B[0, i] + B[0, i + 1]) / 2; m[1] = (B[1, j] + B[1, j + 1]) / 2; m[2] = (B[2, l] + B[2, l + 1]) / 2
                if not wet(m, C): continue
                a = B[0, i + 1] - B[0, i]; b = B[1, j + 1] - B[1, j]; c = B[2, l + 1] - B[2, l]
                for p in range(g):
                    for q in range(g):
                        for r in range(g):
                            P[n, 0] = B[0, i] + a * gx[p]; P[n, 1] = B[1, j] + b * gx[q]; P[n, 2] = B[2, l] + c * gx[r]; W[n] = a * gw[p] * (b * gw[q]) * (c * gw[r]); n += 1
    return n
@njit(cache=False)
def face_quad(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W):
    if inside: return 0
    u = (d + 1) % 3; v = (d + 2) % 3; B = np.empty((2, 2 + len(C))); m = np.empty(3); n = 0; ku = breaks(u0, u0 + hh, u, C, B[0]); kv = breaks(v0, v0 + hh, v, C, B[1]); m[d] = pl
    for i in range(ku - 1):
        for j in range(kv - 1):
            m[u] = (B[0, i] + B[0, i + 1]) / 2; m[v] = (B[1, j] + B[1, j + 1]) / 2
            m[d] = pl - 1e-12; ok = wet(m, C); m[d] = pl + 1e-12; ok = ok and wet(m, C); m[d] = pl                 # a seam between two solid boxes is no fluid
            if not ok: continue
            a = B[0, i + 1] - B[0, i]; b = B[1, j + 1] - B[1, j]
            for p in range(len(gx)):
                for q in range(len(gx)): P[n, d] = pl; P[n, u] = B[0, i] + a * gx[p]; P[n, v] = B[1, j] + b * gx[q]; W[n] = a * gw[p] * (b * gw[q]); n += 1
    return n
@njit(cache=False)
def phis(P, C, R, mode, e1, e2):
    """sum of 1/distance over the walls and its gradient, handed over as (value, 1) times the vector e2"""
    ph = 0.
    for d in range(3): e1[d] = 0.; e2[d] = 0.
    for d in range(3):
        s = max(P[d] - C[2, d], 1e-300); ph += 1 / s; e2[d] -= 1 / s / s; s = max(C[3, d] - P[d], 1e-300); ph += 1 / s; e2[d] += 1 / s / s
    v = np.empty(3)
    for i in range(4, len(C), 2):
        s = 0.
        for d in range(3): v[d] = max(P[d] - C[i + 1, d], 0.) - max(C[i, d] - P[d], 0.); s = max(s, abs(v[d]))
        r = 0.
        for d in range(3): r += (v[d] / s)**2
        r = s * np.sqrt(r); ph += 1 / r
        for d in range(3): e2[d] -= v[d] / r / r / r
    return 0., 0., ph, 1.
LO, HI = np.array([-2.6, -2.4, -2.7]), np.array([2.7, 2.6, 2.3])
class Grid:
    """leaves of a nest of boxes, in the arrays the solver reads. reg: (lowest cell, width) of each refined region in cells of the level above"""
    def __init__(s, C, R, reg, h0=1., box=16, quad=None):
        from core import gauss
        s.r = 100.; s.L = len(reg); s.org = -np.ones(3) * box / 2; s.h0 = h0; s.box = box; s.C, s.R = C, R; s.lk = np.array([h0]); s.o = [np.zeros(3, np.int64)]; s.n = [round(box / h0)]
        for o, m in reg: s.o.append(2 * np.array(o, np.int64)); s.n.append(2 * m)
        s.sh = [(2 * n + 3,) * 3 for n in s.n]; s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in s.sh]); gx, gw = gauss(4); P, W = np.empty((60000, 3)), np.empty(60000); s.leaf, v = [], []
        for K in range(s.L + 1):
            h = h0 / 2**K; I = np.argwhere(np.ones((s.n[K],) * 3, bool)) + s.o[K]; x = s.org + h * I; I = I[((x < C[3]) & (x + h > C[2])).all(1)] if quad is None else I[(np.linalg.norm(np.maximum(abs(x - C[0]), abs(x + h - C[0])), axis=1) > R[0]) & (np.linalg.norm(np.maximum(0, np.maximum(x - C[1], C[1] - x - h)), axis=1) < R[1])]
            if K < s.L: p = 2 * I; I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            for J in I:
                m = (quad or cell_quad)(s.org + h * J, h, C, R, gx, gw, gx, gw, P, W)
                if m: s.leaf.append((K, tuple(int(t) for t in J))); v.append(W[:m].sum())
        s.piv = np.array(v)[:, None]; s.nrow = 4 * len(s.leaf)
    def proj(s, p): return p - s.one * (s.one @ p)
REG = dict(u=[], h=[((8, 6, 6), 4)], r=[((6, 6, 6), 4)], t=[((6, 6, 6), 4), ((14, 14, 14), 4)], q=[((6, 6, 6), 4), ((14, 14, 14), 4), ((30, 30, 30), 4)])
AT = dict(m=lambda w: (.1, .1), e=lambda w: (-.37 * w, .1), v=lambda w: (-.37 * w, -.41 * w), f=lambda w: (0., 0.))
def channels(kind, holes, T=.7, h0=1.):
    """a slab |x| < T with square channels: holes = (y, z, width)"""
    ys = sorted({-9., 9.} | {q for y, z, w in holes for q in (y, y + w)}); B = []
    for a, b in zip(ys[:-1], ys[1:]):
        z = -9.
        for y, c, w in sorted(holes, key=lambda t: t[1]):
            if y <= a and b <= y + w: B += [((-T, a, z), (T, b, c))]; z = c + w
        B.append(((-T, a, z), (T, b, 9.)))
    C = np.array([[1e3, 0, 0], [0, 0, 0], LO, HI] + [q for p in B for q in p], float); return Grid(C, np.array([1., 1e3]), REG[kind], h0)
def install():
    """the quadrature and the wall sums of the assembly replaced before anything is compiled"""
    import fd, bx, mot, core
    for m in (fd, bx, mot, core):
        for f in (cell_quad, face_quad, phis):
            if hasattr(m, f.__name__): setattr(m, f.__name__, f)

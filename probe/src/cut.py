"""lattice cut of a polygonal room with polygonal holes into trapezoids, joints between them, graded boxes"""
import math
import numpy as np


def cut(polys, h):
    """strips between all break abscissae; trapezoids (xa, xb, lo a, lo b, hi a, hi b), their cells, joints (i, j, 0 across x / 1 across y)"""
    V = np.concatenate(polys); E = [(a, b) if a[0] < b[0] else (b, a) for P in polys for a, b in zip(P, np.roll(P, -1, 0)) if abs(a[0] - b[0]) > 1e-13]
    lo, hi = V.min(0), V.max(0); xs = set(V[:, 0]) | {i * h for i in range(math.floor(lo[0] / h), math.ceil(hi[0] / h) + 1)}; j0, j1 = math.floor(lo[1] / h), math.ceil(hi[1] / h)
    for a, b in E:
        if abs(a[1] - b[1]) > 1e-13:
            for j in range(j0, j1 + 1):
                t = (j * h - a[1]) / (b[1] - a[1])
                if 0 < t < 1: xs.add(a[0] + t * (b[0] - a[0]))
    xs = np.array(sorted(x for x in xs if lo[0] - 1e-14 <= x <= hi[0] + 1e-14)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]
    out = []; cell = []; J = []; last = []
    for xa, xb in zip(xs[:-1], xs[1:]):
        xm = (xa + xb) / 2; act = []; now = []
        for a, b in E:
            if a[0] <= xa + 1e-12 and b[0] >= xb - 1e-12:
                f = lambda x: a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]); act.append((f(xm), f(xa), f(xb)))
        act.sort(); ci = math.floor(xm / h)
        for l, u in zip(act[::2], act[1::2]):
            prev = None
            for cj in range(math.floor(l[0] / h), math.floor(u[0] / h) + 1):
                a = l if cj * h < l[0] else (cj * h,) * 3; b = u if (cj + 1) * h > u[0] else ((cj + 1) * h,) * 3
                if b[0] - a[0] > 1e-13:
                    k = len(out); out.append((xa, xb, a[1], a[2], b[1], b[2])); cell.append((ci, cj)); now.append(k)
                    if prev is not None: J.append((prev, k, 1))
                    prev = k
        for p in last:
            for q in now:
                if min(out[p][5], out[q][4]) - max(out[p][3], out[q][2]) > 1e-12 and cell[p][1] == cell[q][1]: J.append((p, q, 0))
        last = now
    return np.array(out), np.array(cell), J


def grade(A, V, cq, small, big):
    """halve towards the corners V until width <= cq x distance or <= small, and <= big; returns boxes and the trapezoid each came from"""
    K = np.arange(len(A)); res = []; lab = []
    while len(A):
        xa, xb, la, lb, ha, hb = A.T; wx = xb - xa; hy = np.maximum(ha - la, hb - lb); xm = (xa + xb) / 2; lm = (la + lb) / 2; hm = (ha + hb) / 2; r = np.full(len(A), 1e9)
        for vx, vy in V:
            dx = np.maximum(np.maximum(xa - vx, vx - xb), 0); dy = np.maximum(np.maximum(np.minimum(la, lb) - vy, vy - np.maximum(ha, hb)), 0); r = np.minimum(r, np.hypot(dx, dy))
        w = np.maximum(wx, hy); q = (w > np.maximum(cq * r, small)) | (w > big); res.append(A[~q]); lab.append(K[~q]); X = q & (wx >= hy); Y = q & (wx < hy); n1, k1 = [], []
        for S, a in ((np.stack([xa, xm, la, lm, ha, hm], 1), X), (np.stack([xm, xb, lm, lb, hm, hb], 1), X), (np.stack([xa, xb, la, lb, (la + ha) / 2, (lb + hb) / 2], 1), Y), (np.stack([xa, xb, (la + ha) / 2, (lb + hb) / 2, ha, hb], 1), Y)): n1.append(S[a]); k1.append(K[a])
        A = np.concatenate(n1); K = np.concatenate(k1)
    return np.concatenate(res), np.concatenate(lab)

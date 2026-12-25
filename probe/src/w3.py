"""3-D cut-cell geometry of a closed surface of flat triangles, fixed in the body frame.

Every triangle is cut by the lattice planes (unit cells, planes at the integers) into polygons, each in one cell.
All numbers of all cells follow from that one list of polygons:
  wall numbers        S = sum of area vectors,  M[a][b] = integral of x_a n_b
  dry area of a face  = sum of n_axis dS of all wall beyond it in its column
  body volume in a cell, by lines along each axis (three numbers that must agree)
Poses may be complex (complex-step derivatives).
"""
import numpy as np

N = 14


def icosphere(level, R):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(level):
        mid = {}; nf = []
        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                p = v[key[0]] + v[key[1]]; v.append(p / np.linalg.norm(p)); mid[key] = len(v) - 1
            return mid[key]
        for (a, b, c) in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return R * np.array(v), np.array(f)


def box(hx, hy, hz):
    v = np.array([(sx * hx, sy * hy, sz * hz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = []
    for (a, b, c, d) in q:
        f += [(a, b, c), (a, c, d)]
    return v, np.array(f)


def finned_rod(r=0.9, n=24, fin_len=2.1, fin_half=0.1, half=1.5):
    """A prism: an n-sided rod with one thin radial fin, one closed surface."""
    be = np.arcsin(fin_half / r)
    P = [(r * np.cos(be), -fin_half), (fin_len, -fin_half), (fin_len, fin_half), (r * np.cos(be), fin_half)]
    P += [(r * np.cos(2 * np.pi * k / n), r * np.sin(2 * np.pi * k / n)) for k in range(1, n)]
    P = np.array(P); m = len(P)
    v = [(x, y, -half) for (x, y) in P] + [(x, y, half) for (x, y) in P] + [(0, 0, -half), (0, 0, half)]
    f = []
    for k in range(m):
        k1 = (k + 1) % m
        f += [(k, k1, m + k1), (k, m + k1, m + k)]          # side
        f += [(2 * m, k1, k), (2 * m + 1, m + k, m + k1)]    # caps
    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return np.array(v, float), np.array(f), area * 2 * half


def rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def mesh_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return np.sum(np.einsum('ij,ij->i', a, np.cross(b, c))) / 6


def clip(p, axis, X, ge):
    """Part of the polygon with coordinate >= X (ge) or < X.  New points get the coordinate X itself."""
    d = p[:, axis].real - X
    ins = (d >= 0) if ge else (d < 0)
    if ins.all():
        return p
    if not ins.any():
        return p[:0]
    out = []
    n = len(p)
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]
        if ins[k]:
            out.append(a)
        if ins[k] != ins[(k + 1) % n]:
            t = (X - a[axis]) / (b[axis] - a[axis])
            q = a + t * (b - a); q[axis] = X
            out.append(q)
    return np.array(out)


def slabs(p, axis):
    r = p[:, axis].real
    lo, hi = int(np.floor(r.min())), int(np.floor(r.max()))
    if lo == hi:
        yield lo, p
        return
    for i in range(lo, hi + 1):
        q = p
        if i > lo:
            q = clip(q, axis, float(i), True)
        if i < hi and len(q):
            q = clip(q, axis, float(i + 1), False)
        if len(q) >= 3:
            yield i, q


def cross(a, b):
    return np.stack((a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), -1)


class Geo3:
    def __init__(self, v, f, c, Q, dU=None, dom=None, eps=1e-30, crack=None):
        """Body vertices v, triangles f, centre c, rotation Q.  dU, dom: complex-step direction (velocity, spin about c)."""
        x = v @ Q.T + c
        x = x.astype(complex)
        if dU is not None:
            x = x + 1j * eps * np.asarray(dU)
        if dom is not None:
            x = x + 1j * eps * np.cross(np.asarray(dom), (x.real - c))
        self.c = np.asarray(c, float)
        tri = x[f]                                   # (nt, 3, 3)
        if crack is not None:                        # one triangle gets its own copy of a vertex, moved
            tri = tri.copy(); tri[crack[0], crack[1]] += crack[2]
        S = np.zeros((N, N, N, 3), complex); M = np.zeros((N, N, N, 3, 3), complex)
        self.npoly = np.zeros((N, N, N), int); self.nvert = np.zeros((N, N, N), int)
        cell = np.floor(tri.real).astype(int)
        same = (cell == cell[:, :1, :]).all((1, 2))
        # triangles inside one cell: all at once
        t = tri[same]; ci = cell[same][:, 0, :]
        a = 0.5 * cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); g = t.sum(1) / 3
        np.add.at(S, (ci[:, 0], ci[:, 1], ci[:, 2]), a)
        np.add.at(M, (ci[:, 0], ci[:, 1], ci[:, 2]), g[:, :, None] * a[:, None, :])
        np.add.at(self.npoly, (ci[:, 0], ci[:, 1], ci[:, 2]), 1)
        np.add.at(self.nvert, (ci[:, 0], ci[:, 1], ci[:, 2]), 3)
        # the others: cut by x planes, then y, then z
        for p in tri[~same]:
            for i, px in slabs(p, 0):
                for j, py in slabs(px, 1):
                    for k, pz in slabs(py, 2):
                        for q in range(1, len(pz) - 1):
                            a = 0.5 * cross(pz[q] - pz[0], pz[q + 1] - pz[0]); g = (pz[0] + pz[q] + pz[q + 1]) / 3
                            S[i, j, k] += a; M[i, j, k] += g[:, None] * a[None, :]
                        self.npoly[i, j, k] += 1; self.nvert[i, j, k] += len(pz)
        self.S, self.M = S, M
        idx = np.arange(N, dtype=float)
        tail = lambda arr, ax: np.flip(np.cumsum(np.flip(arr, ax), ax), ax)
        shift = lambda arr, ax: np.concatenate((np.take(arr, range(1, N), ax), np.zeros_like(np.take(arr, [0], ax))), ax)
        self.dry = []; self.V = []
        for ax in range(3):
            sh = [1, 1, 1]; sh[ax] = N
            d = tail(S[..., ax], ax)                 # dry area of the lower face of each cell across ax
            own = M[..., ax, ax] - idx.reshape(sh) * S[..., ax]
            self.dry.append(d); self.V.append(own + shift(d, ax))
        self.cut = self.npoly > 0

    def flux(self, U, om):
        """Rigid velocity through each cell's wall, by the wall numbers."""
        S, M, c = self.S.real, self.M.real, self.c
        T = np.stack(((M[..., 1, 2] - c[1] * S[..., 2]) - (M[..., 2, 1] - c[2] * S[..., 1]),
                      (M[..., 2, 0] - c[2] * S[..., 0]) - (M[..., 0, 2] - c[0] * S[..., 2]),
                      (M[..., 0, 1] - c[0] * S[..., 1]) - (M[..., 1, 0] - c[1] * S[..., 0])), -1)
        return S @ np.asarray(U, float) + T @ np.asarray(om, float)

    def closure(self):
        V = [a.real for a in self.V]
        return max(np.abs(V[0] - V[1]).max(), np.abs(V[0] - V[2]).max())

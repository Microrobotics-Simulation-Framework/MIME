"""Boxes in a box: a cavity with axis-aligned solid boxes; same lattice, weight law and interface as geom.Rig, exact interval rules."""
import itertools
import numpy as np
from geom import Rig, G4, W4, G8, W8, GUARD

LO, HI = np.array([-2.6, -2.4, -2.7]), np.array([2.7, 2.6, 2.3])


class BoxRig(Rig):
    def __init__(self, boxes, L=0, region=None, h=1.0, lo=LO, hi=HI):
        self.boxes = [(np.array(a, float), np.array(b, float)) for a, b in boxes]
        self.lo, self.hi, self.h, self.L = lo, hi, h, L
        self.org = np.array([-8.0, -8.0, -8.0])
        self.n0 = int(round(16 / h))
        self.o, self.n = [np.zeros(3, int)], [self.n0]
        for o, M in (region or [])[:L]:
            self.o.append(2 * np.array(o, int)), self.n.append(2 * M)
        self.C0, self.C1 = np.array([1e3, 0, 0]), np.zeros(3)       # no moving body

    def fields(self, X):
        ph, g = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in range(3):
            for s, t in ((X[:, d] - self.lo[d], 1.0), (self.hi[d] - X[:, d], -1.0)):
                s = np.maximum(s, GUARD)
                ph += 1 / s
                g[:, d] -= t / s**2
        for a, b in self.boxes:
            v = np.maximum(X - b, 0) - np.maximum(a - X, 0)
            s = np.maximum(np.linalg.norm(v, axis=1), GUARD)
            ph += 1 / s
            g -= v / s[:, None]**3
        w = 1 / (1 + self.h * ph)
        return w, -self.h * w[:, None]**2 * g, np.zeros(len(X)), np.zeros((len(X), 3))

    def V(self, X):
        return np.zeros((len(X), 3, 6))

    def gradV(self):
        return np.zeros((3, 3, 6))

    def pieces(self, a, b, dirs):
        """intervals a direction, wet flags a product"""
        iv = []
        for d in dirs:
            br = {a[d], b[d]}
            for z in [self.lo[d], self.hi[d]] + [q[d] for bx in self.boxes for q in bx]:
                if a[d] < z < b[d]:
                    br.add(float(z))
            br = sorted(br)
            iv.append(list(zip(br[:-1], br[1:])))
        return iv

    def wet(self, m):
        return bool((m > self.lo).all() and (m < self.hi).all() and not any((m > a).all() and (m < b).all() for a, b in self.boxes))

    def vol_quad(self, x0, h):
        iv = self.pieces(x0, x0 + h, range(3))
        P, W = [], []
        for c in itertools.product(*iv):
            if self.wet(np.array([0.5 * (p + q) for p, q in c])):
                x = [p + (q - p) * G4 for p, q in c]
                w = [(q - p) * W4 for p, q in c]
                P.append(np.stack(np.meshgrid(*x, indexing='ij'), -1).reshape(-1, 3))
                W.append((w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]).ravel())
        if not P:
            return None
        return np.concatenate(P), np.concatenate(W), len(P) > 1

    def face_quad(self, x0, s, d):
        E = (np.zeros((0, 3)), np.zeros(0))
        u, v = (d + 1) % 3, (d + 2) % 3
        iv = self.pieces(x0, x0 + s, (u, v))
        P, W = [], []
        for c in itertools.product(*iv):
            m = np.zeros(3)
            m[d], m[u], m[v] = x0[d], 0.5 * sum(c[0]), 0.5 * sum(c[1])
            if self.wet(m):
                p = np.zeros((64, 3))
                p[:, d] = x0[d]
                p[:, u] = np.repeat(c[0][0] + (c[0][1] - c[0][0]) * G8, 8)
                p[:, v] = np.tile(c[1][0] + (c[1][1] - c[1][0]) * G8, 8)
                P.append(p)
                W.append(np.outer((c[0][1] - c[0][0]) * W8, (c[1][1] - c[1][0]) * W8).ravel())
        return ((np.concatenate(P), np.concatenate(W)) if P else E), E


HANG = [((8, 6, 6), 4)]                                             # level-1 region on x > 0: the plane x = 0 is a coarse/fine face
AROUND = [((6, 6, 6), 4)]                                           # level-1 region on both sides
TWO = [((6, 6, 6), 4), ((14, 14, 14), 4)]                           # and a level-2 region inside it


def region(kind):
    return {'u': (0, None), 'h': (1, HANG), 'r': (1, AROUND), 't': (2, TWO)}[kind]


def hole(l, kind='u', T=0.7, at=(0.1, 0.1), slit=False):
    """a slab |x| < T with a square channel (or a slit through the whole width) of width l"""
    y, z = at
    B = [((-T, -9, -9), (T, y, 9)), ((-T, y + l, -9), (T, 9, 9))]
    if not slit:
        B += [((-T, y, -9), (T, y + l, z)), ((-T, y, z + l), (T, y + l, 9))]
    L, R = region(kind)
    return BoxRig(B, L, R)


def plate(s, kind='u', t=0.1, top=1.0, corner=False):
    """a thin plate |x| < t whose upper edge ends s below a lattice plane: the cells left and right of x = 0 share a sliver there"""
    B = [((-t, -9, -9), (t, 9, top - s))]
    if corner:
        B = [((-t, -9, -9), (t, 9, top - s)), ((-t, -9, -9), (t, top - s, 9))]
    L, R = region(kind)
    return BoxRig(B, L, R)


def sealed(kind='u', T=0.7):
    L, R = region(kind)
    return BoxRig([((-T, -9, -9), (T, 9, 9))], L, R)


def throat(l, kind='u', place='m', l2=None, T=0.7):
    """a slab |x| < T with one square channel of width l (m: inside a face, e: over a face's edge, v: over a lattice vertex, f: just inside a face's corner), and a second of width l2"""
    a = {'m': 0.1, 'e': 0.1, 'v': -0.4 * l, 'f': 0.02 * l}[place]
    b = -0.4 * l if place == 'e' else a
    S = [((-T, -9, -9), (T, a, 9))] if l2 is None else [((-T, -9, -9), (T, -1.9, 9)), ((-T, -1.9 + l2, -9), (T, a, 9)), ((-T, -1.9, -9), (T, -1.9 + l2, 0.2)), ((-T, -1.9, 0.2 + l2), (T, -1.9 + l2, 9))]
    S += [((-T, a + l, -9), (T, 9, 9)), ((-T, a, -9), (T, a + l, b)), ((-T, a, b + l), (T, a + l, 9))]
    L, R = region(kind)
    return BoxRig(S, L, R)

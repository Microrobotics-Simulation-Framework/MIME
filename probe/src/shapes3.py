"""A level prism (prism.py) as the solid of the 3-D form: what Box gives, for any convex outline in plan."""
import numpy as np

import prism
from lean import SkewBox


class Prism(SkewBox):
    def __init__(self, c, half, R, skew, shape, shift=(0., 0.)):
        """c: where the carried lattice has a knot; the solid's middle lies at c - (axes of the sides) shift. Its inertia is the middle's (told motions only)."""
        d = self.shift = np.array([*shift[:2], 0.])
        self.c, self.half, self.R, self.shape = np.array(c, float), np.array(half, float), np.array(R, float), shape
        self.skew = np.eye(3) if skew is None else skew                         # sides -> own axes
        self.S = self.R @ self.skew.T                                           # axes of the sides
        V, F = prism.mesh(shape, half)
        V, P = V - d, np.array(prism.planes(shape, half), float)
        P[:, 3] -= P[:, :3] @ d
        self.V, self.P = V, P
        self.mesh = (V @ self.skew, F)
        self.wide = np.abs(self.skew.T) @ (self.half + np.abs(d))
        self.vol = prism.volume(shape, half)
        p = prism.outline(shape, half)
        self.out = p - d[:2]
        self.area = self.vol / half[2] + 2 * half[2] * np.hypot(*(np.roll(p, -1, 0) - p).T).sum()

    def at(self, c, R):
        return Prism(c, self.half, R, self.skew, self.shape, self.shift)

    def planes(self):
        return [(n, b + n @ self.c) for n, b in ((self.S @ q[:3], q[3]) for q in self.P)]

    def reach(self):
        return np.abs(self.V @ self.S.T).max(0)

    def inside(self, X, tol=0.0):
        y = (X - self.c) @ self.S
        return (y @ self.P[:, :3].T <= self.P[:, 3] + tol).all(-1)

    def dist(self, X):
        """true way (its slopes are not used by the form)."""
        y = (X - self.c) @ self.S
        d = np.full(len(y), np.inf)
        a = self.out
        for u, v in zip(a, np.roll(a, -1, 0)):
            e = v - u
            t = np.clip((y[:, :2] - u) @ e / (e @ e), 0, 1)
            d = np.minimum(d, np.hypot(*(y[:, :2] - u - t[:, None] * e).T))
        d[(y[:, :2] @ self.P[:-2, :2].T <= self.P[:-2, 3]).all(1)] = 0.
        return np.maximum(np.hypot(d, np.maximum(np.abs(y[:, 2]) - self.half[2], 0)), 1e-300), None, None

    def inertia(self):
        """volume integral of r r^T about the centre."""
        s = 2 * self.half[2] * prism.second(self.shape, self.half)
        return self.S @ np.diag([*s, self.vol * self.half[2] ** 2 / 3]) @ self.S.T

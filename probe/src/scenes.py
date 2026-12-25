"""Scenes: one ball and up to six capsule rods in a ball cavity. rods(seed, n, r, len) are the first n of one fixed list."""
import numpy as np
from parts import Ellipsoid, Capsule, Body

A, RC = 1.6, 6.0


def scene(seed, n, r=0.16, length=3.4, gaps=(0.016, 0.16, 0.4, 0.016, 0.16, 0.4), full=6):
    """ball radius 1.6 and rods whose least distance to the ball is gaps[i]; all other gaps at least 0.08."""
    g = np.random.default_rng([2512, seed])
    off = g.random(3)
    cav = Ellipsoid(off, RC)
    c = off + 0.6 * (g.random(3) - 0.5)
    seg = []

    def dist(a, b):
        t = np.linspace(0, 1, 401)[:, None]
        X = a[0] + t * (a[1] - a[0])
        d = b[1] - b[0]
        s = np.clip((X - b[0]) @ d / (d @ d), 0, 1)[:, None]
        return np.linalg.norm(X - b[0] - s * d, axis=1).min()
    s = length / 2 - r
    while len(seg) < full:
        m, t = g.standard_normal(3), g.standard_normal(3)
        m /= np.linalg.norm(m)
        t -= (t @ m) * m
        t /= np.linalg.norm(t)
        x = c + (A + gaps[len(seg)] + r) * m + (g.random() - 0.5) * s * t
        q = (x - s * t, x + s * t)
        if max(np.linalg.norm(p - off) for p in q) + r > RC - 0.2 or any(dist(q, o) < 2 * r + 0.08 for o in seg):
            continue
        seg.append(q)
    bodies = [Body([Ellipsoid(c, A)], length=A)] + [Body([Capsule(p, q, r)], length=length / 2) for p, q in seg[:n]]
    return bodies, cav

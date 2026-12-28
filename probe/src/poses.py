"""Six rest poses drawn by one seed (level room 8 x 6 x 6): two thin rods, two plates, two boxes, turned about z; gap to every wall at least .6"""
import numpy as np


def draw(seed):
    g = np.random.default_rng(seed)
    P = {}
    for k in ("roda", "rodb", "platea", "plateb", "boxa", "boxb"):
        while True:
            if k[0] == "r":
                t = np.exp(g.uniform(np.log(.02), np.log(.15)))
                half = np.array([g.uniform(.7, 1.5), t, t])[np.roll(np.arange(3), g.integers(3))]
            elif k[0] == "p":
                half = np.array([g.uniform(.6, 1.2), g.uniform(.6, 1.2), g.uniform(.03, .1)])[np.roll(np.arange(3), g.integers(3))]
            else:
                half = g.uniform(.4, 1.1, 3)
            a = np.radians(g.uniform(0, 90))
            R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
            e = np.abs(R) @ half + .6
            hi = np.array([8.0, 6, 6]) - e
            if (hi > e).all():
                break
        P[k] = (tuple(g.uniform(e, hi)), tuple(half), R)
    return P


POSES = draw(440573)

"""th:cap:GAP:SEED[:SEG[:R]] a capsule at rest in a slightly larger capsule cavity: a film of mean thickness GAP all round, random axis and place. Walls at rest, forces drawn.
th:rod:GAP:SEED a capsule beside the wall of a ball cavity, least distance GAP, no finer level."""
import numpy as np
import geomp
from gparts import Capsule, Ellipsoid, Body


class CapRig:
    def __init__(s, body, cavity, mid, L=0):
        g = s.g = geomp.Rig([body], cavity, mid, 1.0, L)
        s.h, s.L, s.m, s.org, s.n0, s.o, s.n, s.stat, s.hk, s.in_region, s.refined = g.h, g.L, g.m, g.org, g.n0, g.o, g.n, g.stat, g.hk, g.in_region, g.refined
        s.C0, s.C1 = np.array([1e3, 0, 0]), np.zeros(3)

    def fields(s, X):
        w, gw = s.g.fields(X)[:2]
        return w, gw, np.zeros(len(X)), np.zeros((len(X), 3))

    def V(s, X):
        return np.zeros((len(X), 3, 6))

    def gradV(s):
        return np.zeros((3, 3, 6))

    def vol_quad(s, x0, h):
        q = s.g.vol_quad(x0, h)
        return None if q is None else (q[0], q[1], True)

    def face_quad(s, x0, h, d):
        q = s.g.face_quad(np.array(x0, float), h, d)
        return q[0], q[1]


def make(name):
    q = name.split(':')
    kind, gap, g = q[1], float(q[2]), np.random.default_rng((40426, 7, int(q[3])))
    t = g.standard_normal(3); t /= np.linalg.norm(t)
    c = .5 * (g.random(3) - .5)
    e = g.standard_normal(3); e *= .8 * g.random() * gap / np.linalg.norm(e)
    if kind == 'cap':
        a, R = (float(q[4]) if len(q) > 4 else 2.), (float(q[5]) if len(q) > 5 else 4.)
        return CapRig(Body([Capsule(c + e - a * t, c + e + a * t, R - gap)]), Capsule(c - a * t, c + a * t, R), c)
    b, r = Body([Capsule(c - 1.5 * t, c + 1.5 * t, 1.5)]), Ellipsoid(c, 6.4)
    b, mid = geomp.push_to_gap(b, r, e / np.linalg.norm(e), gap)
    return CapRig(b, r, mid)

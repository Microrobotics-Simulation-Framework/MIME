"""rooms.py: rooms whose walls lie e below a plane of the lattice. Name KIND:N:E[:pP][:rREG][:sSLOPE][:qSEED]
flat floor; two = floor and ceiling (two layers); film = a box e over a plane, a floor e under the next plane but one; box = a box's flat top e under a plane, the layer ends in the fluid; step = floor in two heights, one on each of two planes;
tilt = floor of slope S along (1, .37); cap = floor bowed as the top of a ball of radius S; ball = a ball in a shell (seed Q), the ball's pole e past a plane; rand = all walls at random places (seed Q, no layer).
N cells across; P 0 or 1: the plane is or is not one of the coarser lattice; REG u one level, h, r, t nested regions at the plane (half the room, its middle, two of them)."""
import numpy as np
from boxrig import BoxRig
from geom import Rig, GUARD


class Bent(BoxRig):
    """the floor is z = f(x, y), everywhere within one cell of the finest level under the plane z0"""
    def bend(s, z0, f, dist): s.z0, s.f, s.dist = z0, f, dist; return s
    def at(s, fn, x0, h, dims, *a):
        if x0[2] >= s.z0 - 1e-9 or 2 not in dims: return None
        if x0[2] + h < s.z0 - 1e-9: return 0
        return 1
    def move(s, P, W, x0, h):
        f = s.f(P[:, 0], P[:, 1]); assert (f > x0[2]).all() and (f < s.z0).all(); t = (P[:, 2] - x0[2]) / h; P = P.copy(); P[:, 2] = f + t * (s.z0 - f); return P, W * (s.z0 - f) / h
    def vol_quad(s, x0, h):
        k = s.at(0, x0, h, (2,))
        if k == 0: return None
        q = super().vol_quad(x0, h)
        return q if k is None or q is None else s.move(q[0], q[1], x0, h) + (True,)
    def face_quad(s, x0, h, d):
        E = (np.zeros((0, 3)), np.zeros(0)); q = super().face_quad(x0, h, d)
        if d == 2: return (E, E) if x0[2] < s.z0 - 1e-9 else q
        k = s.at(0, x0, h, (2,))
        return (E, E) if k == 0 else q if k is None or not len(q[0][1]) else (s.move(*q[0], x0, h), E)
    def fields(s, X):
        ph, g = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in range(3):
            for a, t in ((X[:, d] - s.lo[d], 1.), (s.hi[d] - X[:, d], -1.)):
                if d == 2 and t > 0: continue
                a = np.maximum(a, GUARD); ph += 1 / a; g[:, d] -= t / a**2
        a, n = s.dist(X); a = np.maximum(a, GUARD); ph += 1 / a; g -= n / a[:, None]**2; w = 1 / (1 + s.h * ph)
        return w, -s.h * w[:, None]**2 * g, np.zeros(len(X)), np.zeros((len(X), 3))


def region(kind, z0):
    """nested regions (origins in their own level's parent cells + 8) at the plane z0"""
    z = int(z0) + 8
    if kind == 'h': return 1, [((8, 6, z - 2), 4)]
    if kind == 'r': return 1, [((6, 6, z - 2), 4)]
    if kind == 't': return 2, [((6, 6, z - 2), 4), ((14, 14, 2 * z - 2), 4)]
    return 0, None


def make(name):
    q = name.split(':'); kind, n, e = q[0], int(q[1]), float(q[2]); o = {x[0]: x[1:] for x in q[3:]}; z0 = float(int(o.get('p', 0))); L, R = region(o.get('r', 'u'), z0); S = float(o.get('s', 0)); g = np.random.default_rng((771203, int(o.get('q', 0))))
    a = n // 2; lo, hi = np.array([-a + .2, -a + .27, z0 - e]), np.array([n - a - .2, n - a - .24, z0 + 1.7]); B = []
    if kind == 'two': hi[2] = z0 + 2 + e
    if kind == 'film': B = [((lo[0] + .9, lo[1] + .8, z0 + 1 + e), (hi[0] - .7, hi[1] - .9, z0 + 1.6))]; hi[2] = z0 + 2.8
    if kind == 'box': B = [((lo[0] + .73, lo[1] + .9, -99), (hi[0] - .9, hi[1] - .8, z0 - e))]; lo[2] = z0 - 1.6
    if kind == 'step': B = [((-99, -99, -99), (.0 + .13, 99, z0 - e))]; lo[2] = z0 - 1 - e
    if kind == 'rand': lo, hi = np.array([-a, -a, z0 - 1.]) + .02 + .96 * g.random(3), np.array([n - a, n - a, z0 + 2.]) - .02 - .96 * g.random(3)
    if kind in ('tilt', 'cap'):
        lo[2] = z0 - 50; r = Bent([], L, R, lo=lo, hi=hi)
        if kind == 'tilt':
            u = np.array([1., .37]); c = min(lo[0] * u[0] + lo[1] * u[1], hi[0] * u[0] + hi[1] * u[1]); m = np.array([S * u[0], S * u[1], 1.]); m /= np.linalg.norm(m); top = u @ hi[:2]
            f = lambda x, y: z0 - e - S * (top - u[0] * x - u[1] * y); m = np.array([-S * u[0], -S * u[1], 1.]); m /= np.linalg.norm(m)
            return r.bend(z0, f, lambda X: ((X[:, 2] - f(X[:, 0], X[:, 1])) * m[2], np.tile(m, (len(X), 1))))
        C = np.array([.13, -.21, z0 - e - S])
        def f(x, y): d = (x - C[0])**2 + (y - C[1])**2; return z0 - e - d / (S + np.sqrt(S * S - d))
        def dist(X): v = X - C; b = np.linalg.norm(v, axis=1); h = X[:, 2] - f(X[:, 0], X[:, 1]); return h * (X[:, 2] - C[2] + np.sqrt(np.maximum(S * S - ((X[:, :2] - C[:2])**2).sum(1), 0))) / (b + S), v / b[:, None]
        return r.bend(z0, f, dist)
    if kind == 'ball':                                                  # n: radius of the ball in tenths
        import os
        d = g.standard_normal(3); d /= np.linalg.norm(d); ecc = 7 - n / 10 - (.3, .1)[int(o.get('q', 0)) % 2]; k = int(o.get('l', 1)); r = Rig(g.random(3) - .5, d, ecc, 1., k)
        assert abs(float(os.environ.get('BODY_R', 3)) - n / 10) < 1e-12
        return pole(r, e, n / 10, k)
    return BoxRig(B, L, R, lo=lo, hi=hi)


def pole(r, e, a, k):
    """the same shell, moved so that the ball's top lies e under a plane of the finest lattice cells there"""
    h = 1. / 2**k; z = r.C0[2] + a - r.org[2]; dz = z - (np.round(z / h) * h - e)
    off = r.off.copy(); off[2] -= dz
    return type(r)(off, r.d, r.ecc, 1., k)


def radius(name): return int(name.split(':')[1]) / 10 if name.startswith('ball') else 3.

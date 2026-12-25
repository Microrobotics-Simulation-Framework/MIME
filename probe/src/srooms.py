"""srooms.py: scoring rooms. Name KIND:SEED:E[:pP][:rREG]. E in cells of the finest lattice: a wall lies E below (or, where fluid is below it, above) a lattice plane; 0 = on it. Everything but E comes from the seed.
The lattice itself is moved by a drawn vector, all walls with it, so planes sit at general coordinates. moved(rig) gives the same scene on the lattice farthest from all walls (option b)."""
import os
import numpy as np
from boxrig import BoxRig
from geom import Rig, GUARD, A as RA

REG = dict(u=(0, None), h=(1, 'h'), r=(1, 'r'), t=(2, 't'))


def region(kind, z0):
    z = int(z0) + 8
    return {'u': (0, None), 'h': (1, [((8, 6, z - 2), 4)]), 'r': (1, [((6, 6, z - 2), 4)]), 't': (2, [((6, 6, z - 2), 4), ((14, 14, 2 * z - 2), 4)])}[kind]


class BallBox(BoxRig):
    """a movable ball of radius RA in a box with boxes; no leaf may touch both the ball and a flat wall"""
    def ball(s, C):
        s.C0 = np.array(C, float); s.hp = Rig(s.C0, np.array([0., 0., 1.]), 0.0, s.h, 0); return s
    def cutball(s, x0, h):
        c = x0 + .5 * h; v = np.maximum(np.abs(c - s.C0) - .5 * h, 0); f = np.abs(c - s.C0) + .5 * h
        return np.linalg.norm(v) < RA < np.linalg.norm(f), np.linalg.norm(f) <= RA
    def clear(s, x0, h):
        assert (x0 >= s.lo).all() and (x0 + h <= s.hi).all() and not any((x0 + h > a).all() and (x0 < b).all() for a, b in s.boxes), 'a cell touches the ball and a wall'
    def vol_quad(s, x0, h):
        cut, dry = s.cutball(x0, h)
        if dry: return None
        if cut: s.clear(x0, h); return s.hp.vol_quad(x0, h)
        return super().vol_quad(x0, h)
    def face_quad(s, x0, a, d):
        c = x0 + .5 * a * (np.arange(3) != d); u = np.abs(c - s.C0); half = .5 * a * (np.arange(3) != d)
        if np.linalg.norm(np.maximum(u - half, 0)) < RA: return s.hp.face_quad(x0, a, d)
        return super().face_quad(x0, a, d)
    def fields(s, X):
        w, gw, _, _ = super().fields(X); ph = (1 / w - 1) / s.h; gp = -gw / w[:, None]**2 / s.h
        v = X - s.C0; r = np.linalg.norm(v, axis=1); a = np.maximum(r - RA, GUARD); pb, gb = 1 / a, -v / r[:, None] / a[:, None]**2; t = ph + pb; gt = gp + gb; w = 1 / (1 + s.h * t)
        return w, -s.h * w[:, None]**2 * gt, pb / t, gb / t[:, None] - (pb / t**2)[:, None] * gt
    def V(s, X): return s.hp.V(X)
    def gradV(s): return s.hp.gradV()


def make(name, move=False):
    q = name.split(':'); kind, seed, e0 = q[0], int(q[1]), float(q[2]); o = {x[0]: x[1:] for x in q[3:]}; P = float(int(o.get('p', 0))); reg = o.get('r', 'u'); L, R = region(reg, P); h = 1 / 2.**L; e = e0 * h; thick = seed % 2
    g = np.random.default_rng((902517, sum(ord(c) * 31**i for i, c in enumerate(kind)), seed)); u = lambda a, b: a + (b - a) * g.random()
    n = 5 + int(g.integers(3)); a = n // 2; f = .25 + .3 * g.random(6); T = _ = None
    lo, hi = np.array([-a + f[0], -a + f[1], P - e]), np.array([n - a - f[2], n - a - f[3], P + 1 + f[4] + .15]); B, C = [], None; org = np.round(64 * np.array([u(-.5, .5), u(-.5, .5), u(-.5, .5)])) / 64  # exact in binary: at E = 0 the walls lie on the planes to the last bit
    if 'z' in o: org = org + 1 / 3 * .1                                # not exact: walls meant to be on a plane miss it by rounding
    if kind in ('ballfloor', 'randball'): P -= 4; L, R = region(reg, P); lo[2] = P - e
    if kind == 'floor': pass
    elif kind[:5] == 'sides':                                       # floor and 1, 2, 3 or 5 more walls, each its own small distance
        k = int(kind[5]); m = np.array([.9, .6, .75, .8, .5]) * e
        for i in range(k):
            d, s = ((0, 0), (1, 1), (2, 1), (0, 1), (1, 0))[i]
            if s == 0: lo[d] = round(lo[d]) - m[i]
            else: hi[d] = round(hi[d]) + m[i]
    elif kind == 'slot':                                            # a slab on the floor side cut by a slot one cell and two slivers wide, open at the top
        lo[2] = P - 2 + f[4]; hi[2] = P + 1.3; y = float(int(g.integers(0, 2))); B = [((-99, -99, -99), (99, y - e, P - .37)), ((-99, y + 1 + 1.4 * e, -99), (99, 99, P - .37))]
    elif kind == 'gap':                                             # a film between the floor and a block's lower face, thinner than a cell; the block's face e over a plane
        t = u(.2, .6); lo[2] = P - t; hi[2] = P + 2.3; B = [((lo[0] + u(.8, 1.3), lo[1] + u(.8, 1.3), P + e), (hi[0] - u(.8, 1.3), hi[1] - u(.8, 1.3), P + 1.2))]
    elif kind == 'plate':                                           # a plate, thin or (odd seeds) over a cell thick, its top face e under a plane, all edges in the fluid
        lo[2] = P - 1.4; t = u(.05, .15) + 1.1 * thick; lo[2] -= thick; B = [((lo[0] + u(.8, 1.4), lo[1] + u(.8, 1.4), P - e - t), (hi[0] - u(.8, 1.4), hi[1] - u(.8, 1.4), P - e))]
    elif kind == 'fin':                                             # a fin from the side wall along a plane, its lower face e over it, 0.04 thick or (odd seeds) over a cell
        lo[2] = P - 1.3; B = [((-99, lo[1] + u(.7, 1.5), P + e), (u(.1, .9), hi[1] - u(.7, 1.5), P + e + .04 + 1.1 * thick))]; hi[2] += thick
    elif kind == 'fin2':                                            # a fin whose two faces straddle a plane, both within a sliver of the planes one cell apart
        lo[2] = P - 1.4; hi[2] = P + 2.35; B = [((-99, lo[1] + u(.7, 1.5), P + e), (u(.1, .9), 99, P + 1 - .8 * e))]
    elif kind == 'corner':                                          # a block in the fluid, three of its faces within slivers of planes
        lo[2] = P - 1.4; B = [((-1 + .8 * e + 0., -99, -99), (1 - 1.5 * e, 1 - .7 * e, P - e))]
    elif kind == 'ballfloor': hi[2] = P + 2 * RA + 2.6 + f[4]; C = (u(-.3, .3), u(-.3, .3), P + 1.05 + RA + u(0, .25))
    elif kind == 'pole': lo[2] = P - 2 * RA - 1.45 - f[4] - e; hi[2] = P + 1.5; C = (u(-.3, .3), u(-.3, .3), P - RA - e)
    elif kind == 'pin': lo[2] = P - 2 * RA - 1.45 - f[4]; hi[2] = P + 1.5 + f[5]; C = (u(-.3, .3), u(-.3, .3), P - RA + e)
    elif kind == 'rand': lo, hi = lo * [1, 1, 0] + [0, 0, P - u(.03, .97)], hi + .3 * (g.random(3) - .5); b = lo + .5 + g.random(3) * .8; B = [(b, b + u(.3, 1.4) * (.4 + g.random(3)) * [1, 1, .5])] if seed % 2 else []
    elif kind == 'randball': lo[2] = P - u(.1, .9); hi[2] = P + 2 * RA + 2.6 + f[4]; C = (u(-.4, .4), u(-.4, .4), P + 1.05 + RA + u(0, .4))
    elif kind in ('cap', 'tilt'):
        import bent
        return bent.make('%s:%d:%r:p%d:r%s:s%r' % (kind, n, e, int(P), reg, 10**u(2, 4) if kind == 'cap' else 10**u(-4, -2.3)))
    else: raise ValueError(kind)
    if C is not None:
        r = 1.06 + RA                                               # keep ball cells off the side walls
        lo[:2] = np.floor(-r) - 1 + f[:2]; hi[:2] = np.ceil(r) + 1 - f[2:4]
    cls = BoxRig if C is None else BallBox; B = [(np.array(x, float) + org, np.array(y, float) + org) for x, y in B]; r = cls(B, L, R, lo=lo + org, hi=hi + org); r.org = r.org + org
    if C is not None: r.ball(np.array(C) + org)
    return moved(r) if move else r


def planes(r):
    o = [[r.lo[d], r.hi[d]] + [q[d] for b in r.boxes for q in b if abs(q[d]) < 50] for d in range(3)]
    if np.abs(r.C0).max() < 50: o = [x + [r.C0[d] - RA, r.C0[d] + RA] for d, x in enumerate(o)]
    return o


def moved(r):
    """the lattice moved, direction by direction, to the largest distance between any flat wall (or pole) and any plane of the finest cells: no number to choose"""
    h = r.h / 2**r.L; s = np.zeros(3); r.far = []
    for d, z in enumerate(planes(r)):
        t = np.unique(np.mod((np.array(z) - r.org[d]) / h, 1.)); gaps = np.diff(np.append(t, t[0] + 1)); i = int(gaps.argmax()); x = t[i] + gaps[i] / 2; x -= np.round(x); s[d] = x * h; r.far.append(float(gaps[i] / 2))
    r.org = r.org + s; return r

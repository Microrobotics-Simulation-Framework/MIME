"""Poses and rigs for the depth and closure measurements. The solver files are unchanged copies; only the rig's input varies."""
import json
import os
import numpy as np
from geom import Rig, pose

SHIFT = {'d1': 0.03, 'd2': 0.11, 'd3': 0.29}                       # fractions of a lattice cell
DIRS = np.array([1.0, 0.6180339887498949, 0.4142135623730951])


def held(n=24, seed=30312):
    r = np.random.default_rng(seed)
    off = r.random((n, 3))
    d = r.standard_normal((n, 3))
    return off, d / np.linalg.norm(d, axis=1)[:, None]


class WallRig(Rig):
    """the same nest of cubes, centred on the outer wall at the line of centres instead of the middle of the gap"""

    def __init__(self, off, d, ecc, h=1.0, L=3, m=3.0):
        super().__init__(off, d, ecc, h, L, m)
        self.o, self.n = [np.zeros(3, int)], [self.n0]
        mid = self.off + 7.0 * self.d
        for k in range(1, L + 1):
            hw, hp = m * h / 2**k, h / 2**(k - 1)
            lo = np.floor((mid - hw - self.org) / hp).astype(int)
            hi = np.ceil((mid + hw - self.org) / hp).astype(int)
            M = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - M)
            self.o.append(2 * lo)
            self.n.append(2 * M)


def gap_of(cfg, L):
    if cfg in ('a1', 'a2'):
        return 2.0
    if cfg in ('f1', 'f2'):                                         # a thinner film at a fixed gap (part 1c)
        return {'f1': 0.0075, 'f2': 0.001875}[cfg]
    return 0.03 * 2.0**(3 - L) if cfg == 'c' else 0.03


def make(cfg, p, L, h=1.0, m=3.0):
    """a1 no film, nest at the middle of the gap; a2 no film, nest on the outer wall; b gap 0.03; c gap halves with the level; d1..d3 = b
    with the lattice's origin shifted (the same as moving both spheres the other way)."""
    off, d = held()
    off, d = off[p].copy(), d[p]
    if cfg in SHIFT:
        off = off - SHIFT[cfg] * DIRS
    return (WallRig if cfg == 'a2' else Rig)(off, d, 4 - gap_of(cfg, L), h, L, m)


def known(name):
    here = os.path.dirname(os.path.abspath(__file__))
    if name.startswith('p'):
        q, g = name[1:].split('_')
        return Rig(*pose(int(q)), 4 - float(g))
    c = json.load(open(os.path.join(here, 'xcases.json')))[name]
    return Rig(c['off'], c['d'], c['ecc'])

"""Rigs for the measurements: the poses of seed 30312 (off uniform (24, 3), then d normal (24, 3) made unit), given to the unchanged solver files."""
import numpy as np
from geom import Rig

DIRS = np.array([1.0, 0.6180339887498949, 0.4142135623730951])
SHIFT = {'d1': 0.03, 'd2': 0.11, 'd3': 0.29}


def held(n=24, seed=30312):
    r = np.random.default_rng(seed)
    off = r.random((n, 3))
    d = r.standard_normal((n, 3))
    return off, d / np.linalg.norm(d, axis=1)[:, None]


def film_half_widths(gap, h, L, m):
    """half-width of region k: at least the usual m cells, and wide enough to hold the disc of the film where the gap is under one level-k cell
    (gap at distance r from the line of centres = gap + r^2 / (2 R), 1 / R = 1 / 3 - 1 / 7)"""
    return [max(m * h / 2**k, float(np.sqrt(max(2 * 5.25 * (h / 2**k - gap), 0.0)))) for k in range(1, L + 1)]


class NestRig(Rig):
    """the same nest of cubes, centred on a given point; hws: a half-width for each region in place of m cells"""

    def __init__(self, off, d, ecc, h, L, m, mid, hws=None):
        super().__init__(off, d, ecc, h, L, m)
        self.o, self.n = [np.zeros(3, int)], [self.n0]
        for k in range(1, L + 1):
            hw, hp = (m * h / 2**k if hws is None else hws[k - 1]), h / 2**(k - 1)
            lo = np.floor((mid - hw - self.org) / hp).astype(int)
            hi = np.ceil((mid + hw - self.org) / hp).astype(int)
            M = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - M)
            self.o.append(2 * lo)
            self.n.append(2 * M)


def gap_of(cfg, L):
    if cfg in ('a1', 'a2'):
        return 2.0
    if cfg in ('f1', 'f1w'):
        return 0.0075
    return 0.03 * 2.0**(3 - L) if cfg in ('c', 'cw') else 0.03


def make(cfg, p, L, h=1.0, m=3.0):
    """a1 no film, nest at the middle of the gap; a2 no film, nest on the outer wall; b gap 0.03; c gap halves with the level; d1..d3 = b shifted"""
    off, d = held()
    off, d = off[p].copy(), d[p]
    if cfg in SHIFT:
        off = off - SHIFT[cfg] * DIRS
    if cfg == 'x':                                                          # a small rig for a first look
        return Rig(off, d, 3.97, 2.0, L, 2.0)
    ecc = 4 - gap_of(cfg, L)
    if cfg == 'a2':
        return NestRig(off, d, ecc, h, L, m, off + 7.0 * d)
    if cfg.endswith('w'):                                                   # f1w, cw, bw: the nest widened to follow the film
        return NestRig(off, d, ecc, h, L, m, off + (ecc + 3 + (4 - ecc) / 2) * d, film_half_widths(4 - ecc, h, L, m))
    return Rig(off, d, ecc, h, L, m)


def shifted(p, L, t, gap=0.03):
    """pose p at gap 0.03 with the lattice's origin shifted by t cells along DIRS (a line of origins)"""
    off, d = held()
    return Rig(off[p] - t * DIRS, d[p], 4 - gap, 1.0, L, 3.0)

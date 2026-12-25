"""Rigs for the measurements: the poses of seed 30312 (off uniform (24, 3), then d normal (24, 3) made unit); gap, centre of the nest and lattice shift by family."""
import numpy as np

DIRS = np.array([1.0, 0.6180339887498949, 0.4142135623730951])
SHIFT = {'d1': 0.03, 'd2': 0.11, 'd3': 0.29}


def case(cfg, p, L):
    r = np.random.default_rng(30312)
    off = r.random((24, 3))
    d = r.standard_normal((24, 3))
    d = d / np.linalg.norm(d, axis=1)[:, None]
    off, d = off[p].copy(), d[p]
    if cfg in SHIFT:
        off = off - SHIFT[cfg] * DIRS
    gap = 2.0 if cfg in ('a1', 'a2') else 0.03 * 2.0**(3 - L) if cfg == 'c' else 0.03
    ecc = 4 - gap
    h, m = (2.0, 2.0) if cfg == 'x' else (1.0, 3.0)
    nest = off + 7.0 * d if cfg == 'a2' else off + (ecc + 3 + gap / 2) * d
    return dict(off=off, d=d, ecc=float(ecc), gap=float(gap), L=L, nest=nest, h=h, m=m)

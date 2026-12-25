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
    gap = 2.0 if cfg in ('a1', 'a2') else 0.0075 if cfg in ('f1', 'f1w') else 0.03 * 2.0**(3 - L) if cfg in ('c', 'cw') else 0.03
    ecc = 4 - gap
    h, m = (2.0, 2.0) if cfg == 'x' else (1.0, 3.0)
    nest = off + 7.0 * d if cfg == 'a2' else off + (ecc + 3 + gap / 2) * d
    hws = [m * h / 2**k for k in range(1, L + 1)]
    if cfg.endswith('w'):                                                   # the nest widened to hold the film's disc where the gap is under one level-k cell
        hws = [max(w, float(np.sqrt(max(2 * 5.25 * (h / 2**k - gap), 0.0)))) for k, w in enumerate(hws, 1)]
    return dict(off=off, d=d, ecc=float(ecc), gap=float(gap), L=L, nest=nest, h=h, m=m, hws=hws)

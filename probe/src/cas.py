"""Rigs from one seed: fP gap 0.03, gP gap 0.01, vQ_S a lattice vertex 10^-S inside the fluid (Q 0, 1 at the inner sphere, 2, 3 at the outer). Two spheres, radii 3 and 7, in the box [-8, 8]^3."""
import re
import numpy as np
from geom import Rig

SEED = 71350264
_g = np.random.default_rng(SEED)
OFF, DIR = _g.random((64, 3)), _g.standard_normal((64, 3))
DIR /= np.linalg.norm(DIR, axis=1)[:, None]


def birth(q):
    r = np.random.default_rng([SEED, q])
    while True:
        off, d, u = r.random(3), r.standard_normal(3), r.standard_normal(3)
        d /= np.linalg.norm(d)
        u /= np.linalg.norm(u)
        R, C = (3., off + 3.97 * d) if q % 4 < 2 else (7., off)
        X = C + R * u
        v = np.round(X)
        if abs(u).min() < .25 or abs(X - off - 6.985 * d).max() < 4.5:
            continue
        base = off + v - X
        if abs(base).max() < .99:
            return base, d, u


def make(name, L):
    m = re.fullmatch(r'([fg])(\d+)', name)
    if m:
        i = int(m[2]) + (44 if m[1] == 'g' else 0)
        off, d, ecc = OFF[i], DIR[i], 3.97 if m[1] == 'f' else 3.99
    else:
        m = re.fullmatch(r'v(\d+)_(\d)', name)
        q = int(m[1])
        off, d, u = birth(q)
        off, ecc = off + (-1 if q % 4 < 2 else 1) * 10.**-int(m[2]) * u, 3.97
    return Rig(off, d, ecc, 1.0, L, 3.0)

"""Case names -> rigs."""
import json
import os
import numpy as np
import boxrig
from geom import Rig, pose
from rigs import make, known, held

SEED = 51207


def fresh():
    r = np.random.default_rng(SEED)
    off = r.random((80, 3))
    d = r.standard_normal((80, 3))
    return off, d / np.linalg.norm(d, axis=1)[:, None]


def born(kind, p, dl, gap=0.03, L=3):
    """the outer (or inner) sphere moved so that it passes a lattice vertex, edge or plane by dl; dl > 0: the piece is there"""
    off, d = fresh()
    off, d = off[60 + p].copy(), d[60 + p]
    ecc = 4 - gap
    C = off.copy() if kind != 'vi' else off + ecc * d
    R = 3.0 if kind == 'vi' else 7.0
    if kind == 'po':                                                # a cap over a lattice plane
        a = int(np.argmin(abs(d)))
        off[a] += np.round(C[a]) + dl - C[a]                         # C[a] + 7 = integer + dl
        return Rig(off, d, ecc, 1.0, L, 3.0)
    g = np.stack(np.meshgrid(*[np.arange(-8, 9.0)] * 3, indexing='ij'), -1).reshape(-1, 3)
    if kind == 'ed':                                                # an edge along the direction least aligned with d
        a = int(np.argmin(abs(d)))
        g = g[g[:, a] == 0]
        g[:, a] = C[a]
    v = g - C
    r = np.linalg.norm(v, axis=1)
    u = v / np.maximum(r, 1e-9)[:, None]
    m = np.sort(abs(u), axis=1)[:, 1 if kind == 'ed' else 0]
    s = u @ d
    ok = (m > (0.35 if kind != 'ed' else 0.45)) & (s < 0.5)          # not along the lattice, not at the film
    j = np.nonzero(ok)[0][np.argmin(abs(r - R)[ok])]
    want = R + dl if kind == 'vi' else R - dl
    return Rig(off + u[j] * (r[j] - want), d, ecc, 1.0, L, 3.0)


A3 = {'d3s1': (3, .05), 'd5s1': (5, .05), 'd5s3': (5, .23)}          # three shifted origins, poses of rigs.held()


class HwRig(Rig):
    """regions given by their half-widths"""

    def __init__(self, off, d, ecc, h, hws):
        super().__init__(off, d, ecc, h, 0, 3.0)
        self.L = len(hws)
        mid = self.off + (ecc + 3 + (4 - ecc) / 2) * self.d
        for k in range(1, self.L + 1):
            hw, hp = hws[k - 1], h / 2**(k - 1)
            lo = np.floor((mid - hw - self.org) / hp).astype(int)
            hi = np.ceil((mid + hw - self.org) / hp).astype(int)
            M = min(int((hi - lo).max()), self.n[k - 1])
            lo = np.clip(lo, self.o[k - 1], self.o[k - 1] + self.n[k - 1] - M)
            self.o.append(2 * lo)
            self.n.append(2 * M)


def placed(i):
    g = np.random.default_rng(12250245)
    off, d = g.random((10, 3)), g.standard_normal((10, 3))
    return off[i], (d / np.linalg.norm(d, axis=1)[:, None])[i]


def rig(name):
    """x:NAME known; q:NAME held pose; m:CFG:POSE:L rigs.make; s:NAME:L shifted origins; f:I fresh; b:KIND:P:DL[:L] births;
    hole / slit : l : kind ; plate / corner : s : kind ; sealed : kind"""
    a = name.split(':')
    if a[0] in ('por', 'net', 'bent', 'wide'):
        import gscene
        return gscene.rig(a[0], int(a[1]), a[2])
    if a[0] == 'x':
        return known(a[1])
    if a[0] == 'm':
        return make(a[1], int(a[2]), int(a[3]))
    if a[0] == 's':
        off, d = held()
        p, t = A3[a[1]]
        return Rig(off[p] + t * np.array([1., .6180, -.3820]), d[p], 3.97, 1.0, int(a[2]), 3.0)
    if a[0] == 'f':
        i = int(a[1])
        off, d = fresh()
        return Rig(off[i], d[i], 4 - (0.1, 0.03, 0.01)[i // 20], 1.0, 3 + i % 4, 3.0)
    if a[0] == 'b':
        return born(a[1], int(a[2]), float(a[3]), L=int(a[4]) if len(a) > 4 else 3)
    if a[0] == 'w':                                                 # w:I:h[:which arms]
        return HwRig(*placed(int(a[1])), 3.97, float(a[2]), (1.85, .85, .35))
    if a[0] == 'small':
        return Rig(*pose(int(a[1])), 3.9, 2.0, 1, 3.0)
    if a[0] in ('hole', 'slit'):
        return boxrig.hole(float(a[1]), a[2], slit=a[0] == 'slit')
    if a[0] == 'th':                                                # th:width:kind:place[:second width]
        return boxrig.throat(float(a[1]), a[2], a[3], float(a[4]) if len(a) > 4 else None)
    if a[0] in ('plate', 'corner'):
        return boxrig.plate(float(a[1]), a[2], corner=a[0] == 'corner')
    if a[0] == 'sealed':
        return boxrig.sealed(a[1])
    raise KeyError(name)


def isbox(name):
    return name.split(':')[0] in ('th', 'hole', 'slit', 'plate', 'corner', 'sealed', 'por', 'net', 'bent', 'wide')

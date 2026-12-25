"""pose3.py: poses of two spheres (body radius 3 inside a cavity radius 7) whose surfaces pass within eps of a lattice
vertex, line or plane; the realised eps in exact arithmetic; reference volumes and face areas of the tiny piece."""
import math
from fractions import Fraction as Fr
import numpy as np

A, B, ECC = 3.0, 7.0, 3.9

def fsqrt(x, bits=300):
    x = Fr(x); return Fr(math.isqrt((x.numerator << (2 * bits)) // x.denominator), 1 << bits)

D0 = np.array([0.06, -0.08, math.sqrt(0.99)])
FILM_OFF = (0.31, 0.27, 0.19)
KIND = dict(
    bv0=dict(v=(1, 2, 2), n=(0.48, 0.6, -0.64), d=D0, axes=(0, 1, 2)),          # body beside a vertex of the coarsest level
    bvf=dict(v=(4, 4, 4), n=(0.48, 0.6, 0.64), d=None, axes=(0, 1, 2)),         # body beside a vertex inside the refined region
    be=dict(v=(2, 2, 4.25), n=(0.6, 0.8, 0.0), d=D0, axes=(0, 1)),              # body beside a lattice line along z
    cc=dict(off=(0.31, 0.27), d=D0 * np.array([1, 1, -1.0])),                   # cavity through the lattice plane z = 7
)

def realised(kind, off, d):
    """exact distance (as a float) from the body's surface to the vertex / line, from the floats the codes use"""
    K = KIND[kind]
    if kind == 'cc': return float(Fr(float(off[2])))
    C0 = off + ECC * d; r2 = sum((Fr(K['v'][i]) - Fr(float(C0[i]))) ** 2 for i in K['axes']); g = r2 - 9
    return float(g / (fsqrt(r2) + 3)), C0, [abs(Fr(K['v'][i]) - Fr(float(C0[i]))) for i in K['axes']], g

def film_gap(ecc):
    """exact gap of the film pose from the floats the codes use: 4 - (C0_z - C1_z), d = e_z"""
    off = np.array(FILM_OFF); d = np.array([0., 0., 1.]); C0 = off + ecc * d; return float(4 - (Fr(float(C0[2])) - Fr(float(off[2]))))

def make(kind, eps):
    if kind == 'film':                                                            # eps is the eccentricity here; gap = 4 - ecc up to rounding
        return np.array(FILM_OFF), np.array([0., 0., 1.]), dict(eps=film_gap(eps), ecc=eps)
    K = KIND[kind]
    if kind == 'cc':
        off = np.array([K['off'][0], K['off'][1], eps]); return off, K['d'].copy(), dict(eps=float(eps))
    v, n = np.array(K['v'], float), np.array(K['n'])
    d = K['d']
    if d is None: d = (v - 3 * n) / np.linalg.norm(v - 3 * n)
    off0 = v - (3 + eps) * n - ECC * d; best = None
    for i in K['axes']:
        for j in range(-300, 301):
            off = off0.copy(); u = np.spacing(abs(off[i]))
            off[i] += j * u * (1 if abs(eps) < 1e-9 else 0); e = realised(kind, off, d)[0]
            if best is None or abs(e - eps) < abs(best[0] - eps): best = (e, off)
            if abs(eps) >= 1e-9: break
    e, off = best; r = realised(kind, off, d)
    return off, d, dict(eps=r[0], C0=[float(x) for x in r[1]], v=K['v'], side=[-float(np.sign(x)) if x else 0. for x in n])

def ref(kind, off, d):
    """reference volume of the tiny piece and wet areas of its faces (mpmath, 40 digits): vertex kinds and the cap"""
    import mpmath as mp
    mp.mp.dps = 40
    if kind == 'cc':
        e = mp.mpf(float(off[2])); return dict(vol=float(mp.pi * e * e * (3 * B - e) / 3), faces=[float(mp.pi * (2 * B * e - e * e))]) if e > 0 else None
    if kind in ('be', 'film'): return None
    _, _, P, g = realised(kind, off, d)
    if g <= 0: return None
    P = [mp.mpf(p.numerator) / p.denominator for p in P]; g = mp.mpf(g.numerator) / g.denominator
    def root(Pk, c): return c / (Pk + mp.sqrt(Pk * Pk - c))
    def area(i, j):
        Ti = root(P[i], g); return mp.quad(lambda x: Ti * root(P[j], g - 2 * P[i] * Ti * x + (Ti * x) ** 2), [0, 1])
    T1 = root(P[0], g)
    def inner(x):
        t1 = T1 * x; c1 = g - 2 * P[0] * t1 + t1 * t1; T2 = root(P[1], c1)
        return T1 * T2 * mp.quad(lambda y: root(P[2], c1 - 2 * P[1] * T2 * y + (T2 * y) ** 2), [0, 1])
    vol = mp.quad(inner, [0, 1])
    return dict(vol=float(vol), faces=[float(area(1, 2)), float(area(2, 0)), float(area(0, 1))])     # faces normal to x, y, z

def probe(kind, info):
    """a point inside the cell that holds the tiny piece"""
    if kind == 'cc': return np.array([0.31, 0.27, 7.5])
    if kind == 'film': return np.array([99., 99., 99.])
    v = np.array(info['v'], float); s = np.array(info['side']); return v + s / 128 + (np.array([0, 0, 1 / 128]) if kind == 'be' else 0)

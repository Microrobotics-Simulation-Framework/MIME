"""case name -> (rig arguments, body radius). d:NAME drawn poses from cases.json; o:I[:L] ordinary poses drawn here; x:NAME, m:CFG:POSE:L known ones;
a:CFG:P:L poses of a second draw; b:KIND:P:DL[:L] a small piece born at a lattice vertex, edge or plane; w:I[:L] the same drawn here.
The body radius must be in the environment before geom is imported, so geom is imported inside."""
import json, os
import numpy as np

SEED = 2512250440
GAPS = (0.3, 0.1, 0.03, 0.01, 0.003)


def radius(name):
    a = name.split(':')
    return json.load(open('cases.json'))[a[1]]['a'] if a[0] == 'd' else 3.0


def draw(seed, i):
    r = np.random.default_rng((seed, i))
    off, d = r.random(3), r.standard_normal(3)
    return off, d / np.linalg.norm(d)


def born(off, d, kind, dl, gap=0.03, L=3):
    """the outer (or inner) sphere moved so that it passes a lattice vertex, edge or plane by dl; dl > 0: the piece is there"""
    from geom import Rig
    off = off.copy()
    ecc = 4 - gap
    C = off.copy() if kind != 'vi' else off + ecc * d
    R = 3.0 if kind == 'vi' else 7.0
    if kind == 'po':
        a = int(np.argmin(abs(d)))
        off[a] += np.round(C[a]) + dl - C[a]
        return Rig(off, d, ecc, 1.0, L, 3.0)
    g = np.stack(np.meshgrid(*[np.arange(-8, 9.0)] * 3, indexing='ij'), -1).reshape(-1, 3)
    if kind == 'ed':
        a = int(np.argmin(abs(d)))
        g = g[g[:, a] == 0]
        g[:, a] = C[a]
    v = g - C
    r = np.linalg.norm(v, axis=1)
    u = v / np.maximum(r, 1e-9)[:, None]
    m = np.sort(abs(u), axis=1)[:, 1 if kind == 'ed' else 0]
    s = u @ d
    ok = (m > (0.35 if kind != 'ed' else 0.45)) & (s < 0.5)
    j = np.nonzero(ok)[0][np.argmin(abs(r - R)[ok])]
    want = R + dl if kind == 'vi' else R - dl
    return Rig(off + u[j] * (r[j] - want), d, ecc, 1.0, L, 3.0)


def inside(rig):
    """least distance of the outer sphere from the lattice's outer box (under 0: void case)"""
    lo, hi = np.asarray(rig.org, float), np.asarray(rig.org, float) + rig.n0 * rig.hk(0)
    return float(min((rig.C1 - 7.0 - lo).min(), (hi - rig.C1 - 7.0).min()))


def make(name):
    import rigs
    from geom import Rig
    a = name.split(':')
    if a[0] == 'd':
        c = json.load(open('cases.json'))[a[1]]
        ecc = c['ecc'] if c['group'] == 'known' else c['b'] - c['a'] - c['gap']
        return Rig(c['off'], c['d'], ecc, c['h'], c['L'], c['m'])
    if a[0] == 'o':
        off, d = draw(SEED, int(a[1]))
        return Rig(off, d, 4 - GAPS[int(a[1]) % 5], 1.0, int(a[2]) if len(a) > 2 else 3, 3.0)
    if a[0] == 'x':
        return rigs.known(a[1])
    if a[0] == 'm':
        return rigs.make(a[1], int(a[2]), int(a[3]))
    if a[0] == 'a':
        old = rigs.held
        rigs.held = lambda: old(12, 40521)
        try:
            return rigs.make(a[1], int(a[2]), int(a[3]))
        finally:
            rigs.held = old
    if a[0] == 'b':
        r = np.random.default_rng(51207)
        off, d = r.random((80, 3)), r.standard_normal((80, 3))
        d = d / np.linalg.norm(d, axis=1)[:, None]
        p = 60 + int(a[2])
        return born(off[p], d[p], a[1], float(a[3]), L=int(a[4]) if len(a) > 4 else 3)
    if a[0] == 'w':
        i = int(a[1])
        off, d = draw(SEED + 1, i)
        return born(off, d, ('vo', 'vi', 'ed', 'po')[i % 4], 10.0**-(3 + 2 * (i // 4 % 4)), L=int(a[2]) if len(a) > 2 else 3)
    if a[0] == 'small':
        off, d = draw(SEED + 2, int(a[1]))
        return Rig(off, d, 3.9, 2.0, 1, 3.0)
    raise KeyError(name)

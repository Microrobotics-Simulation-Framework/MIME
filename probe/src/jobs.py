"""job lists of the sweeps: one list a geometry and solver"""
from job import J, FILM, SHARP, WIN
SETS = {}
C = lambda h: dict(count=1) if h >= .5 else {}


def film(n):
    o = [J('film', n, h, pose=p) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('present', n, h, 'count', **C(h)) for h in (4., 2., 1., .5)]
    return o + [J('film', n, h, 'place', K_max=14, rho=1.6) for h in (4., 2., 1.)] + [J('film', n, 1., 'ref', K_max=14, rho=6.4), J('film', n, .25)]


def pot(n, first=4., finest=(.25, .125)):
    return [J('pot', n, h, pose=p, **C(h)) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('pot', n, h) for h in finest]


def swell():
    n = 'swell'; o = [J('present', n, h, pose=p, **(C(h) if p == 0 else {})) for h in (4., 2., 1., .5) for p in (0, 1)]
    return o + [J('present', n, h, 'place', place=1, K_max=14, rho=1.6) for h in (4., 2., 1.)] + [J('present', n, 1., 'ref', place=1, K_max=14, rho=6.4), J('present', n, .25)]


def sharp(n):
    w = WIN[n]; o = [J('present', n, h, pose=p, **(C(h) if p == 0 else {})) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('present', n, .25)]
    o += [J('present', n, h, 'corner', pose=p, **w) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('present', n, .25, 'corner', **w)]
    o += [J('present', n, h, 'place', place=1, K_max=k, rho=1.6) for h, k in ((4., 6), (2., 5), (1., 4), (2., 8))] + [J('present', n, 1., 'ref', place=1, K_max=10, rho=6.4)]
    return o + ([] if n == 'box' else [J('present', n, 2., 'strip', pose=p, strip=3., levels=k) for k in (1, 2, 3, 4) for p in (0, 1)] + [J('present', n, 1., 'strip', strip=3., levels=4)])


def psharp(n):
    w = WIN[n]; o = pot(n) + [J('pot', n, h, 'corner', pose=p, **w, **C(h)) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('pot', n, .25, 'corner', **w)]
    o += [J('pot', n, h, 'slide', slide=1) for h in (2., 1., .5)] + [J('pot', n, h, 'slide corner', slide=1, **w) for h in (2., 1., .5)]
    if n == 'box': return o + [J('pot', n, h, 'wedge', pose=p, sing=2, rho_w=8., **C(h)) for h in (4., 2., 1., .5) for p in (0, 1)] + [J('pot', n, .25, 'wedge', sing=2, rho_w=8.)]
    return o + [J('pot', n, 2., 'strip', pose=p, strip=3., levels=k, **C(2. / 2 ** k)) for k in (1, 2, 3, 4) for p in (0, 1)] + [J('pot', n, 1., 'strip', strip=3., levels=4), J('pot', n, 1., 'strip', strip=3., levels=5)] + [J('pot', n, 1., 'long', pose=p, strip=1.5, ends=12., levels=k, **C(1. / 2 ** k)) for k in (1, 2, 3, 4) for p in (0, 1)] + [J('pot', n, 1., 'long', strip=1.5, ends=12., levels=5)]


def plant():
    return [J(f, n, h, 'plant', plant=1.01) for n in ('disc0.1', 'disc1') for h in (1., .5) for f in ('film', 'pot')] + [J('present', 'box', h, 'plant', plant=1.01) for h in (1., .5)] + [J('pot', 'box', h, 'plant', plant=1.01, sing=2, rho_w=8.) for h in (1., .5)]


def small(): return [J(f, 'disc1', h, 'plant', plant=1.001) for h in (1., .5) for f in ('film', 'pot')] + [J('present', n, h, 'corner', count=1, **WIN[n]) for n in SHARP for h in (4., 2., 1.)] + [J('present', n, 1., 'long', strip=1.5, ends=12., levels=k, **(dict(count=1) if k < 3 else {})) for n in SHARP[1:] for k in (1, 2, 3)] + [J('pot', n, 1., 'fine long', ng=12, qtol=1e-8, strip=1.5, ends=12., levels=3) for n in SHARP[1:]] + [J('pot', n, 1., 'fine corner', ng=12, qtol=1e-8, **WIN[n]) for n in SHARP[1:]]


def check():
    """integration doubled in tolerance and points"""
    o = [J('pot', n, 1., 'fine', ng=12, qtol=1e-8) for n in FILM + ['swell']] + [J('pot', 'box', 1., 'fine wedge', sing=2, rho_w=8., ng=12, qtol=1e-8), J('pot', 'fin0.3', 2., 'fine strip', strip=3., levels=3, ng=12, qtol=1e-8)]
    return o + [J('pot', n, 1., 'fine corner', ng=12, qtol=1e-8, **WIN[n]) for n in SHARP]


for n in FILM: SETS['f_' + n] = lambda n=n: film(n); SETS['p_' + n] = lambda n=n: pot(n)
for n in SHARP: SETS['f_' + n] = lambda n=n: sharp(n); SETS['p_' + n] = lambda n=n: psharp(n)
SETS.update(f_swell=swell, p_swell=lambda: pot('swell'), small=small, plant=plant, check=check)

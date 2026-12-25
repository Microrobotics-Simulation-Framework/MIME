"""one arm: a family of cases, all variants, written as json lines"""
import sys, json, numpy as np, time
from rig import *
V = dict(P=dict(share='ratio'), W={}, R=dict(Lw='amin'), N=dict(Lw='leaf'), PN=dict(share='ratio', Lw='leaf'), NW=dict(Lw='h', Ll='leaf'),
         Pd=dict(share='ratio', kind='dist'), Wd=dict(kind='dist'), Rd=dict(kind='dist', Lw='amin'), Nd=dict(kind='dist', Lw='leaf'))
fam, seed, out = sys.argv[1], int(sys.argv[2]), open(sys.argv[-1], 'w'); rng = np.random.default_rng(100 + seed)
NEST = dict(c=(1.6, 1., 4), m=(3.2, .5, 8), f=(6.4, .25, 16), rho=(6.4, 1., 4), beta=(1.6, .25, 4), ff=(9.6, .16, 24))


def go(tag, bodies, wall, var, nests, amin=None, n=10, kap=False, nq=8, kmax=24, org=None, modes=('x', 'y', 'spin')):
    org = -np.ones(2) * n / 2 + rng.uniform(-.4, .4, 2) if org is None else org
    for nn in nests:
        rho, beta, ka = NEST[nn]; lv = tree(bodies, wall, org, n, rho, beta, ka if kap else 0, kmax)
        for v in var:
            k = dict(V[v]); k = {a: (amin or min(b.size for b in bodies)) if b == 'amin' else b for a, b in k.items()}; i = {}; t = time.time()
            names, R = solve(bodies, wall, lv, org, n, info=i, nq=nq, modes=modes, **k)
            out.write(json.dumps(dict(tag, fam=fam, seed=seed, v=v, nest=nn, names=names, R=R.tolist(), sec=round(time.time() - t, 1), **i)) + '\n'); out.flush()


wall = Disc((0., 0.), 4.); ALL = list(V); A4 = ['P', 'W', 'R', 'N']
if fam == 'A':
    for a in (1, .3, .1, .03, .01, .003):
        go(dict(a=a), [Disc((0., 0.), a)], wall, ALL, ['c', 'm', 'rho', 'beta', 'f'], modes=('x', 'spin', 'swell'))
        if seed == 0: go(dict(a=a, nq=12), [Disc((0., 0.), a)], wall, A4, ['c'], nq=12, modes=('x', 'spin', 'swell'))
if fam == 'B':      # ellipses and plates; size of the rule: half length or half thickness
    for a in (1., .1, .01):
        for asp, sz in ((.5, 'len'), (.1, 'len'), (.1, 'thick'), (.02, 'thick')):
            th = rng.uniform(0, 3); c = rng.uniform(-.2, .2, 2); s = a if sz == 'len' else a * asp
            for shp, f in (('ell', ellipse), ('box', box)):
                if asp == .5 and shp == 'box' or asp == .1 and shp == 'ell': continue
                go(dict(a=a, asp=asp, size=sz, shape=shp), [f(c, a, a * asp, th, size=s)], wall, A4, ['c', 'm', 'f', 'ff'] if seed == 0 else ['c', 'm'])
if fam == 'C':      # pairs
    for a in (.3, .1, .03, .01):
        for big in (a, 1.):
            th = rng.uniform(0, 6.28); u = np.array([np.cos(th), np.sin(th)]); c = rng.uniform(-.2, .2, 2)
            go(dict(a=a, big=big), [Disc(c, big), Disc(c + u * (big + 2 * a), a)], wall, A4, ['c', 'm', 'f', 'ff'] if seed == 0 else ['c', 'm'])
if fam == 'D':      # ordinary bodies: off centre, films, random turn
    for g in (1., .3, .1, .03, .01, .003, .001):
        th = rng.uniform(0, 6.28); u = np.array([np.cos(th), np.sin(th)])
        go(dict(gap=g, shape='disc', th=th), [Disc(u * (3 - g), 1.)], wall, A4, ['c', 'm', 'f', 'ff'] if seed == 0 else ['c', 'm'], kap=True)
    for shp, f in (('ell', ellipse), ('box', box)):
        go(dict(gap=9, shape=shp), [f(rng.uniform(-1.2, 1.2, 2), 1.2, .6, rng.uniform(0, 3), size=.6)], wall, A4, ['c', 'm', 'f', 'ff'] if seed == 0 else ['c', 'm'])
if fam == 'E':      # tree not allowed to go deep enough
    for a in (.3, .1, .03):
        for km in (0, 1, 2, 3, 4): go(dict(a=a, km=km), [Disc((0., 0.), a)], wall, A4, ['c'], kmax=km, nq=12, modes=('x', 'spin', 'swell'))
if fam == 'F':      # small steps of the pose: how big are the jumps
    for a in (.1, .01):
        o = -5 + rng.uniform(-.4, .4, 2); u = np.array([.8, .6])
        for q in range(120): go(dict(a=a, step=q), [Disc((0., 0.), a)], wall, A4, ['c', 'm'], org=o + u * a * .02 * q, modes=('x', 'spin'))

"""one arm: a family of cases, all variants, written as json lines"""
import sys, json, numpy as np, time
from rig import *
V = dict(P=dict(share='ratio'), W={}, R=dict(Lw='amin'), N=dict(Lw='leaf'), PN=dict(share='ratio', Lw='leaf'), NW=dict(Lw='h', Ll='leaf'),
         Pd=dict(share='ratio', kind='dist'), Wd=dict(kind='dist'), Rd=dict(kind='dist', Lw='amin'), Nd=dict(kind='dist', Lw='leaf'),
         Nx=dict(Lw='leafmax'), N2=dict(Lw='leaf*2'), Nh=dict(Lw='leaf*.5'), Ms=dict(Lw='leaf', own='2V/S'), Mv=dict(Lw='leaf', own='V'))
fam, seed, out = sys.argv[1], int(sys.argv[2]), open(sys.argv[-1], 'w'); rng = np.random.default_rng(100 + seed)
NEST = dict(c=(1.6, 1., 4), m=(3.2, .5, 8), f=(6.4, .25, 16), rho=(6.4, 1., 4), beta=(1.6, .25, 4), ff=(9.6, .16, 24), k=(6.4, .25, 16), k2=(9.6, .16, 24))


def rad(b, k):
    if isinstance(b, Disc): return b.a
    x, y = b.V.T; A = abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2
    return 2 * A / b.l.sum() if k == '2V/S' else (A / np.pi) ** .5


def go(tag, bodies, wall, var, nests, amin=None, n=10, kap=False, nq=8, kmax=24, org=None, modes=('x', 'y', 'spin')):
    org = -np.ones(2) * n / 2 + rng.uniform(-.4, .4, 2) if org is None else org
    for nn in nests:
        rho, beta, ka = NEST[nn]; ex = None
        if nn[0] == 'k': V0 = np.concatenate([b.V for b in bodies if isinstance(b, Poly)]); ex = (V0, min(b.size for b in bodies) / (400 if nn == 'k' else 1600))
        lv = tree(bodies, wall, org, n, rho, beta, ka if kap else 0, kmax, ex)
        for v in var:
            k = dict(V[v]); k = {a: (amin or min(b.size for b in bodies)) if b == 'amin' else b for a, b in k.items()}; i = {}
            if 'own' in k: k['own'] = [rad(b, k['own']) for b in bodies]
            t = time.time()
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

A6 = A4 + ['Ms', 'Mv']
if fam == 'G':      # boxes and plates against a tree that is also fine at the corners; thin plates placed by their length
    for a in (1.2, .1, .01):
        for asp, sz in ((.5, 'thick'), (.1, 'thick'), (.1, 'len'), (.01, 'len'), (1e-3, 'len')):
            th = rng.uniform(0, 3); c = rng.uniform(-.2, .2, 2); s = a if sz == 'len' else a * asp; tag = dict(a=a, asp=asp, size=sz, shape='box'); org = -5 + rng.uniform(-.4, .4, 2)
            b = [box(c, a, a * asp, th, size=s)]; go(tag, b, wall, A6, ['c', 'm', 'f'], org=org, nq=10); go(tag, b, wall, ['W', 'N'] if asp > .05 else ['N'], ['k', 'k2'] if asp > .05 else ['k'], org=org, nq=10)
if fam == 'H':      # what the choice inside the leaf length does; ordinary bodies and small ones
    B7 = ['P', 'W', 'R', 'N', 'Nx', 'N2', 'Nh', 'Ms', 'Mv']
    for a in (1., .1, .01):
        go(dict(a=a, shape='disc'), [Disc(rng.uniform(-.2, .2, 2), a)], wall, B7, ['c', 'm', 'f', 'ff']); go(dict(a=a, shape='ell'), [ellipse(rng.uniform(-.2, .2, 2), a, a / 2, rng.uniform(0, 3), size=a / 2)], wall, B7, ['c', 'm', 'f', 'ff'])
    for g in (.3, .03, .003):
        th = rng.uniform(0, 6.28); u = np.array([np.cos(th), np.sin(th)]); go(dict(gap=g, shape='disc'), [Disc(u * (3 - g), 1.)], wall, B7, ['c', 'm', 'f', 'ff'], kap=True)
if fam == 'I':      # one turn of an ordinary body, four variants
    for q in range(3):
        for shp, f in (('ell', ellipse), ('disc', None)):
            c = rng.uniform(-1.2, 1.2, 2); b = f(c, 1.2, .6, rng.uniform(0, 3), size=.6) if f else Disc(c, rng.uniform(.6, 1.4)); go(dict(q=q, shape=shp), [b], wall, A6, ['c', 'm', 'ff'])
        g = 10 ** rng.uniform(-3, -.5); th = rng.uniform(0, 6.28); u = np.array([np.cos(th), np.sin(th)]); go(dict(q=q, shape='gap', gap=g), [Disc(u * (3 - g), 1.)], wall, A6, ['c', 'm', 'ff'], kap=True)
if fam == 'J':      # tree cut off early: which length serves best
    for a in (.3, .1, .03):
        for km in (0, 1, 2, 3):
            for shp in ('disc', 'ell', 'box'):
                b = Disc((0., 0.), a) if shp == 'disc' else (ellipse if shp == 'ell' else box)((0., 0.), a, a * (.5 if shp == 'ell' else .1), .6, size=a / 2)
                go(dict(a=a, km=km, shape=shp), [b], wall, A6, ['c'], kmax=km, nq=12)
                if km == 0: go(dict(a=a, km=99, shape=shp), [b], wall, ['N'], ['f'])

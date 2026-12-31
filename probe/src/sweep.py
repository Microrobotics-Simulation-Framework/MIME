"""sweep.py: one line of results per case, as json. tab NAME GAPS LEVELS | ref NAME GAPS DXS SIZES | slide NAME GAP LEVEL N STEP | grad NAME GAP LEVEL | arms NAME GAP LEVEL"""
import os, sys, json, time, resource, numpy as np
A3 = (0., 1280., 12800.); fl = lambda s: [float(z) for z in s.split(',')]
def out(**k): k.update(ENV); k['mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024; k['t'] = round(time.time() - T0, 1); print(json.dumps(k), flush=True)
ENV = {q: os.environ[q] for q in ('ROOM', 'HR', 'THICK', 'TIP', 'HC', 'H0', 'GR', 'NG', 'FINE', 'UNSPLIT', 'CORN', 'TAU', 'PCUT') if q in os.environ}
T0 = time.time(); mode, name = sys.argv[1:3]; a = sys.argv[3:]
r = lambda R: np.round(R, 9).tolist()
if mode in ('ref', 'refslide'):                       # one process per case: the direct solver keeps its memory
    import subprocess
    if mode == 'ref': J = [(g, dx, m, 3) for g in fl(a[0]) for dx in fl(a[1]) for m in fl(a[2])]
    else: J = [(float(a[0]), k * float(a[2]), 1.2, 2) for k in range(-int(a[1]), int(a[1]) + 1)]
    for j in J: subprocess.run([sys.executable, sys.argv[0], 'one', name, *map(str, j)], check=False)
    sys.exit()
if mode == 'one':
    from fit import solve
    g, dx, m = map(float, a[:3]); S = A3[:int(a[3])]; o, i = solve(name, g, dx, S, m)
    for s in S: out(mode='ref', name=name, gap=g, dx=dx, m=m, s=s, R=r(o[s]), n=i['n'], area=i['area'])
    sys.exit()
from rule import *
def run(g, dx, lev, S=A3, cond=False, true=False, **k):
    own = k.pop('own', (1, 1)); p = Pair(*scene(name, g, dx, lev, true=true), lev, **k); return p, [(s, p.solve(s, cond=cond and p.n < 5600, cg=cond, own=own)) for s in S]
def put(p, os, **k):
    for s, o in os: out(s=s, R=r(o['R']), n=o['n'], npts=p.npts, area=p.area, res=o['res'], **{q: float(o[q]) for q in ('cond', 'cg', 'small') if q in o}, **k)
if mode == 'tab':
    for g in fl(a[0]):
        for lev in fl(a[1]): p, o = run(g, 0., int(lev), cond=True); put(p, o, mode='tab', name=name, gap=g, dx=0., lev=int(lev))
if mode == 'at':
    for lev in fl(a[2]): p, o = run(float(a[0]), float(a[1]), int(lev), cond=True); put(p, o, mode='tab', name=name, gap=float(a[0]), dx=float(a[1]), lev=int(lev))
if mode == 'slide':
    g, lev, N, st = float(a[0]), int(a[1]), int(a[2]), float(a[3]); x0 = float(a[4]) if len(a) > 4 else 0.
    for k in range(-N, N + 1): p, o = run(g, x0 + k * st, lev, A3[:2]); put(p, o, mode='slide', name=name, gap=g, dx=x0 + k * st, lev=lev)
if mode == 'grad':
    g, lev = float(a[0]), int(a[1])
    for dx in (0.0, .013, .05, .11):
        p, o = run(g, dx, lev, A3[:2])
        for h in (1e-3, 1e-4, 1e-5):
            q = [run(g, dx + z * h, lev, A3[:2]) for z in (-1, 1)]
            for i, (s, oo) in enumerate(o):
                U = oo['U']; E = [U.T @ ((pp.K[0] + s * pp.K[1]) @ U) for pp, _ in q]                       # coefficients held: the form's own slope
                out(mode='grad', name=name, gap=g, dx=dx, lev=lev, h=h, s=s, own=r(np.diag(E[1] - E[0]) / 2 / h), diff=r(np.diag(q[1][1][i][1]['R'] - q[0][1][i][1]['R']) / 2 / h), R=r(np.diag(oo['R'])))
if mode == 'arms':
    g, lev = float(a[0]), int(a[1])
    for tag, k in dict(rule={}, noslope=dict(slope=False), quintic=dict(step='quintic'), linear=dict(step='linear'), onlyA=dict(own=(1, 0)), onlyB=dict(own=(0, 1)), noown=dict(own=(0, 0)), swap=dict(swap=True), ng4=dict(ng=4), ng5=dict(ng=5), ng12=dict(ng=12), true=dict(true=True), true5=dict(true=True, ng=5), true12=dict(true=True, ng=12)).items():
        if tag == 'swap' and name[0] != 'd' or tag[:4] == 'true' and name[0] == 'd': continue
        p, o = run(g, .013, lev, A3[:2], cond=True, **k); put(p, o, mode='arm', arm=tag, name=name, gap=g, dx=.013, lev=lev)

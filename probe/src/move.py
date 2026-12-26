"""python move.py ARM H [fine]: level box in dense fluid (a = 1e4 and a = 0) taken through lattice lines: x and y together by one cell in 80 moves; fine: across the lattice place by +-10^-k. Energy, force, smallest row value (a = 0)"""
import sys, os, json, numpy as np, vel
from iface import scene, box
from one import arm
import cases
n, h = sys.argv[1], float(sys.argv[2]); fine = len(sys.argv) > 3; arm(n); U = np.array([1., .5, 0.]); o = []; os.makedirs('out', exist_ok=True)
for lx, ly in ((2., 1.), (2.4, 1.6)):
    for s in (sorted([z*10.**-k for k in range(1, 13) for z in (-1, 1)]+[0.]) if fine else np.linspace(-.5, .5, 81)*h):
        sc = scene('m', 'm', cases.R8, [box((3+lx/2+s, 3+ly/2+(s if lx == 2 else .6*s)), lx, ly)]); r = dict(box=[lx, ly], s=float(s))
        for a in (1e4, 0.): R, S = vel.work(sc, np.zeros((1, 3)), cases.O, h, a); r['E%g' % a] = float(.5*U@R@U); r['F%g' % a] = (R@U).tolist(); r['res%g' % a] = S.res
        if S.nr < 700: r['hold'] = [x[0] for x in S.hold()]
        o.append(r); print(json.dumps(r), flush=True)
json.dump(o, open('out/move_%s_%g%s.json' % (n.replace('/', 'd'), h, '_fine' if fine else ''), 'w'))

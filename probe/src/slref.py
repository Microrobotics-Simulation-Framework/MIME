"""reference slopes: fitted meshes, five-point differences at two steps.  python slref.py out.jsonl "gap param place" / .."""
import sys, json, numpy as np, slope, fe
fo = open(sys.argv[1], 'a')
for l in ' '.join(sys.argv[2:]).split('/'):
    gap, par, s0 = l.split(); gap, s0 = float(gap), float(s0); o = {}
    for q in (1., .7):
        D = lambda s: fe.FE(dict(kind='rig', V=slope.body(gap, par, s), gap=gap), .2*q, q).solve().J; e = min(.02, gap/8); v = {k: D(s0+k*e) for k in (-4, -2, -1, 0, 1, 2, 4)}; f = lambda m: (8*(v[m]-v[-m])-(v[2*m]-v[-2*m]))/12/m/e; o['%g' % q] = [v[0], f(1), f(2), (v[2]-2*v[0]+v[-2])/4/e/e]
    r = dict(form='FE', gap=gap, par=par, s0=s0, ref=o); print(json.dumps(r), flush=True); fo.write(json.dumps(r)+'\n')

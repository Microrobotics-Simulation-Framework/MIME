"""python run3.py out.jsonl NAME ..  the other side at price C: lattice 1/4, panels 1/16; the mesh for summing does not follow the viscous layer (the stresses are polynomials there)"""
import sys, time, json, traceback, other
from other import Other, windows
from run2 import alls
import mref
m0 = mref.mesh; mref.mesh = lambda sc, q, h0=.3: m0(dict(sc, a=0.), q, h0)
out = open(sys.argv[1], 'a')
for n, sc in alls(sys.argv[2:]):
    t = time.time(); d = dict(scene=n)
    try:
        for nm, hd, pan in (('A2', .5, .125), ('C', .25, .0625)): t = time.time(); o = Other(sc, hd, act=windows(sc, hd, (.17, .29), 3), deg=3, pan=pan); d[nm] = dict(P=o.P.tolist(), W=float(2*o.J), n=o.n, pts=o.pts, sec=round(time.time()-t, 1)); del o
    except Exception: d['crash'] = traceback.format_exc()[-500:]
    print(n, {k: v if isinstance(v, str) else (v['n'], v['pts'], v['sec']) for k, v in d.items() if k != 'scene'}, flush=True); out.write(json.dumps(d)+'\n'); out.flush()

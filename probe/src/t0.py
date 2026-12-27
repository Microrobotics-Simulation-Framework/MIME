import sys, time, numpy as np, mscene as ms, mref
from other import Other
O = ms.openset()
for a in sys.argv[3:]:
    sc = O[a]; r = mref.Ref(sc, .7); t = time.time(); hd = float(sys.argv[1]); dg = int(sys.argv[2])
    for ly in (True,):
        o = Other(sc, hd, layers=ly, deg=dg); print(a, hd, dg, 'n', o.ns, o.nd, 'pts', len(o.X), 'other/true-1 %', np.round(100*(o.P/np.diag(r.Pm)-1), 2), 'J/true', o.J, r.W/2, round(time.time()-t, 1), flush=True)

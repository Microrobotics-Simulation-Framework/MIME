import sys, time, numpy as np, mscene as ms, mref
from other import climb
O = ms.openset(); hd = float(sys.argv[1]); dg = int(sys.argv[2])
for a in sys.argv[4:]:
    sc = O[a]; r = mref.Ref(sc, .7); t = [time.time()]
    def log(k, o): print(a, k, 'n', o.ns, o.nd, 'levels', [len(v) for v in o.act.values()], 'pts', o.pts, '% over', np.round(100*(o.P/np.diag(r.Pm)-1), 2) if o.m else '', 'J', '%.5g true %.5g' % (o.J, r.W/2), round(time.time()-t[0], 1), flush=True)
    climb(sc, start=hd, deg=dg, rounds=int(sys.argv[3]), log=log)

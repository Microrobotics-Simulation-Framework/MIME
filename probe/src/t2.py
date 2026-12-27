import sys, time, numpy as np, mscene as ms, mref
from other import Other, windows
O = ms.openset(); hd = float(sys.argv[1]); dg = int(sys.argv[2]); wd = float(sys.argv[3]); cg = float(sys.argv[4])
for a in sys.argv[5:]:
    sc = O[a]; r = mref.Ref(sc, .7); t = time.time(); act = windows(sc, hd, (.17, .29), dg, wd, cg=cg)
    o = Other(sc, hd, act=act, deg=dg); print(a, hd, dg, wd, cg, 'n', o.ns, o.nd, 'levels', [len(v) for v in o.act.values()], 'pts', o.pts, '% over', np.round(100*(o.P/np.diag(r.Pm)-1), 2) if o.m else '', 'J', '%.5g true %.5g' % (o.J, r.W/2), round(time.time()-t, 1), flush=True)

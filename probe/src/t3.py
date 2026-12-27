import sys, time, numpy as np, mscene as ms, mref
from other import Other, windows
O = ms.openset()
for a in sys.argv[1:]:
    sc = O[a]; r = mref.Ref(sc, .7)
    for hd, dg, wd, pan, cg in ((.5, 3, 2.5, .125, 1),(.5, 3, 2.5, .0625, 1)):
        t = time.time(); act = windows(sc, hd, (.17, .29), dg, wd, cg=cg)
        o = Other(sc, hd, act=act, deg=dg, pan=pan); print(a, hd, dg, wd, 'pan', pan, 'cg', cg, 'n', o.ns, o.nd, 'pts', o.pts, '% over', np.round(100*(o.P/np.diag(r.Pm)-1), 2), round(time.time()-t, 1), flush=True)

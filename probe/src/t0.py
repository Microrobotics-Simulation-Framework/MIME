import sys, time, numpy as np, mscene as ms, mref, atfem as af
O = ms.openset()
for n in sys.argv[1:]:
    sc = O[n]
    for q in (1., .6):
        t = time.time(); f = af.Fem(sc, q, corner=.01).solve(); print(n, q, len(f.T), 'P', np.diag(f.Pm).round(7), round(time.time()-t, 1), flush=True)
    r = mref.Ref(sc, .5); print('   mref', np.diag(r.Pm).round(7), len(r.T))

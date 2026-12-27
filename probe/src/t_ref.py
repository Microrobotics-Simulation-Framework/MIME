import sys, time, mscene as ms, mref, numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
O = ms.openset()
for a in sys.argv[2:]:
    t = time.time(); r = mref.Ref(O[a], float(sys.argv[1])); z = mref.sample(O[a], r); print(a, len(r.T), r.n, 'res %.1e' % r.res, 'eig', np.linalg.eigvalsh(r.Pm) if len(r.Pm) else '', 'W', r.W, 'vol', z['vol'][:, -1], round(time.time()-t, 1), 'it', r.picard, flush=True)

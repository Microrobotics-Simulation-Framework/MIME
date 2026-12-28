"""truth against the size of the mesh at corners: python tcor.py SCENE ..: work of each load alone and worst mixture, by corner size, against the finest; and the bench's own truth"""
import sys, json, numpy as np, ujudge, mscene as ms, atfem as af, mref, mjudge
for n, sc in mjudge.scenes(sys.argv[1:]):
    P = []
    for c in (5e-3, 5e-4, 5e-5): f = af.Fem(sc, .7, corner=c).solve(); P.append(np.array(f.Pm)); print(n, c, len(f.T), flush=True)
    r = mref.sample(sc, mref.Ref(sc, .7))['P']; w = lambda a: [float('%.3g' % (100*x)) for x in (lambda e: (e.min(), e.max()))(np.linalg.eigvals(np.linalg.solve(P[-1], a)).real-1)]; g = lambda a: (100*(np.diag(a)/np.diag(P[-1])-1)).round(2).tolist()
    print(json.dumps(dict(tcor=n, single=[g(P[0]), g(P[1]), g(r)], mix=[w(P[0]), w(P[1]), w(r)])), flush=True)

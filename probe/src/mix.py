import sys, numpy as np, scipy.linalg as la, mref; from form import *; from own import *
sc, B, ar = scene(sys.argv[1]); r = mref.Ref(sc, .5)
for kw in eval(sys.argv[2]):
    s = Form(B, (6., 4.5), ar, **kw).solve(sc['loads'], mref.force); e, V = la.eigh(s.P, (r.Pm+r.Pm.T)/2); d = np.sqrt(np.diag(r.Pm)); v = V[:, 0]*d; v /= abs(v).max(); print(kw, 'e', (100*e-100).round(2), 'mix', v.round(3), 'own power', float((V[:,0]@r.Pm@V[:,0])/sum((V[:,0]*d)**2)), 'n', s.n, 'd', d.round(4), flush=True)

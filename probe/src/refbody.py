"""refbody.py: fitted reference for the soft body of body.py. python refbody.py SHAPE,GAP,A,K ..."""
import sys, json, time, numpy as np
import scene9, fem8
from scene8 import Scene, area
from refsoft import outline, R
for s in sys.argv[1:]:
    sh, g, a, K = s.split(','); g, a, K = float(g), float(a), float(K); P, b = outline(sh, g); B = scene9.body(P, (4.03, b+g*R)); B['stiff'] = K; B['rho'] = a; A, c, _ = area(B['outline']); q = '(1/%.17g)' % A; X, Y = '(x-%.17g)' % c[0], '(y-%.17g)' % c[1]
    L = [dict(name=n, parts=[dict(body=0, f=f)]) for n, f in (('x', [q, '0']), ('y', ['0', q]), ('t', ['-%s*%s' % (Y, q), '%s*%s' % (X, q)]), ('s', ['%s*%s' % (X, q), '-%s*%s' % (Y, q)]))]
    S = Scene(dict(name=s, kind='film', room=[8., 6.], mu=1., rho=a, bodies=[B], loads=L))
    for f in (1.45, 1.):
        t = time.time(); M = fem8.mesh([z.outline for z in S.bodies], S.room, 3. if f == 1 else 2., 1. if f == 1 else f/1.45*1.4, a**-.5 if a else None)
        for fem8.DEL in (1e-7, 1e-6, 1e-5):
            X_ = fem8.Fem(S, M)
            if np.isfinite(X_.P).all() and X_.last < 1e-6: break
        print(json.dumps(dict(shape=sh, gap=g, a=a, K=K, f=f, tri=X_.nt, last=X_.last, P=np.diag(X_.P).tolist(), sec=round(time.time()-t))), flush=True)

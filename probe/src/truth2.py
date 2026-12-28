"""the truth on finer meshes. hst:SEED : dense single step, three meshes; march names: worst difference between mesh .7 and .4, % of the largest value, and its jump"""
import sys, json, numpy as np, ujudge, mscene as ms, mmarch, mref, encl, wscn
for n in sys.argv[1:]:
    if n.startswith('hst'):
        sc, s0 = wscn.make(n); o = []
        for a, b in ((1.5, 2.), (1., 1.4), (.75, 1.)):
            e0 = encl.Enc(s0, a, units=False); e0.above(); e = encl.Enc(sc, b, old=lambda X: e0.flow(X)[0], nq=12).run(); o.append(np.asarray(e.F, float).ravel()[:3])
        print(json.dumps(dict(dense=n, F=[x.tolist() for x in o], off=[float(100*abs(x-o[-1]).max()/abs(o[-1]).max()) for x in o])), flush=True)
    else:
        q = ms.marches()[n]; R = [mmarch.march(lambda sc, old: mref.solve(sc, z, old), q) for z in (.7, .4)]; d = {}
        for k in ('W', 'F', 'mean'):
            a, b = (np.array([np.ravel(s[k]) for s in r]) for r in R); top = abs(b[3:]).max()
            if top > 1e-12: e = 100*(a-b)/top; d[k] = [float(abs(e[3:]).max()), float(abs(np.diff(e[3:], axis=0)).max())]
        print(json.dumps(dict(march=n, **d)), flush=True); json.dump(R[1], open('fine_%s.json' % n, 'w'))

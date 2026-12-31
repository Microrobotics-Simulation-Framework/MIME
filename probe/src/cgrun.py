"""cgrun.py: solver steps of the core: plain diagonal scaling beside the own blocks; the same answer? python cgrun.py SCENES.json OUT.json level NAME:POINT ..."""
import sys, json, time, numpy as np, form as fo, scene10 as sc, cg
out = []
for a in sys.argv[4:]:
    n, p = a.split(':'); d = sc.load(n, sys.argv[1]); rho = dict(d['rho'], REST=0.)[p]; F = fo.Form(d['room'], d['bodies'], rho or 1., level=float(sys.argv[3]), n=64 if p == 'HARD' else 32); t = float(sys.argv[3]); c = F.place(sc.pose(d)(.5)); M, K, _ = F.sums(c, F.pieces(c), 3); Mw, Kw = F.weakm(c); A = K+F.eps*Kw+((M+F.eps*Mw)/.05 if rho else 0*K); v = np.zeros(len(F.told)); v[[i for i in range(len(v))]] = np.ravel(sc.rate(d)(.5)) if np.any(sc.rate(d)(.5)) else 1.
    o = dict(scene=n, point=p, level=t, amounts=F.n, **cg.compare(F, A, np.zeros(F.n), F.told, v)); out.append(o); print(o, flush=True); json.dump(out, open(sys.argv[2], 'w'))

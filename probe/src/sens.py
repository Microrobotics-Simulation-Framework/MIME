"""python sens.py case gap h out : how far the answer of the form with stepped rows moves with the local solve's settings"""
import sys, json, time, numpy as np, fo, cases, run
k, g, h, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; t = time.time(); sc = cases.C[k](g); r1 = run.ref(sc, g, 0); R = r1.resist(**fo.ARMS['S3']); o = []; low = fo.spread(r1.resist(**fo.ARMS['U']), R); print(k, g, 'graded plain', low, flush=True); del r1
S = [dict(), dict(eps=1e-15), dict(eps=1e-14), dict(eps=1e-13), dict(eps=1e-12), dict(eps=1e-10), dict(eps=1e-8), dict(deg=1), dict(deg=2), dict(deg=4), dict(sig=1e2), dict(sig=1e4), dict(sig=1e5)]
for s in run.SH[:2]:
    r = fo.Rig(sc, fo.lines(sc.L[0], h, s[0]), fo.lines(sc.L[1], h, s[1]), h)
    for q in [dict(rows='plain')] + S:
        kw = dict(fo.ARMS['D'], **q); Z = r.resist(**kw); e = fo.spread(Z, R)
        if q == {}: Z0 = Z
        m = fo.spread(Z, Z0) if 'rows' not in q else (0, 0); o.append(dict(case=k, gap=g, h=h, s=s, set=q, e=e, move=m, res=float(r.res))); print(k, g, h, s[0], q, 'error %+.3f %+.3f' % tuple(100 * np.array(e)), 'moved %+.1e %+.1e' % m, 'res %.0e rows %.0e %.0f s' % (r.res, r.rowres, time.time() - t), flush=True)
        json.dump(o, open(out, 'w'))

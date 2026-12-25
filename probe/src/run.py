"""python run.py case gap out.json [h list] [shifts] [arms] : resistance of every arm against graded references"""
import sys, json, time, numpy as np, ga, fo, cases
SH = [(.37, .21), (.11, .68), (.83, .45)]


def ref(sc, g, fine):
    px, py = cases.auto(sc, g); f = (.5, 1.55, 1.) if fine == 0 else (.36, 1.38, .6)
    X, Y = fo.graded(sc.L[0], f[0], [(c, z * f[2]) for c, z in px], f[1]), fo.graded(sc.L[1], f[0], [(c, z * f[2]) for c, z in py], f[1])
    return fo.Rig(sc, X, Y, 1.)


if __name__ == '__main__':
    k, g, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; hs = [float(q) for q in sys.argv[4].split(',')]; ns = int(sys.argv[5]); arms = sys.argv[6].split(','); t = time.time()
    sc = cases.ordinary(int(g)) if k == 'ord' else cases.C[k](g); g0 = 1. if k == 'ord' else g; res = dict(case=k, gap=g, runs=[]); pr = lambda *a: print(*a, flush=True)
    r0 = ref(sc, g0, 0); R0 = r0.resist(**fo.ARMS['S3']); r1 = ref(sc, g0, 1); R = r1.resist(**fo.ARMS['S3']); res['ref'] = R.tolist(); pr(k, g, 'ref', r1.nx, r1.ny, r1.np, 'coarser/finer', fo.spread(R0, R), 'res', r1.res, '%.0f s' % (time.time() - t))
    try: RU = r1.resist(**fo.ARMS['U']); res['low'] = fo.spread(RU, R); pr('  plain on the graded lattice', res['low'], 'res %.0e' % r1.res, '%.0f s' % (time.time() - t))
    except Exception as e: pr('plain failed', repr(e)[:200])
    del r0, r1; res['self'] = fo.spread(R0, R); json.dump(res, open(out, 'w'))
    for h in hs:
        for s in SH[:ns if h > .2 else 1]:
            r = fo.Rig(sc, fo.lines(sc.L[0], h, s[0]), fo.lines(sc.L[1], h, s[1]), h)
            for a in arms:
                try:
                    Q = r.resist(**fo.ARMS[a]); e = fo.spread(Q, R); res['runs'].append(dict(h=h, s=s, arm=a, e=e, diag=(np.diag(Q) / np.diag(R) - 1).tolist(), res=float(r.res), rows=float(r.rowres), n=r.nunk, bits=int(r.nb)))
                    pr('h %g s %.2f %-4s %+9.3f %+9.3f %%  res %.0e rows %.0e' % (h, s[0], a, 100 * e[0], 100 * e[1], r.res, r.rowres), r.nunk, '%.0f s' % (time.time() - t))
                except Exception as e: pr('FAILED', h, s, a, repr(e)[:300]); res['runs'].append(dict(h=h, s=s, arm=a, err=repr(e)[:300]))
                json.dump(res, open(out, 'w'))

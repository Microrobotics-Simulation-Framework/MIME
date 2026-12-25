"""the lower side's force column under a body narrower than the leaf that holds its centre, centre exactly on a lattice line (and, as control, off it)"""
import sys, json, time, numpy as np, fresh, run, bnd, conv, bie, cases25 as C, model as M
def shape(j, move=0.): p = j['par']; return [C.disc((0., p['y']), p['r'])] if j['kind'] == 'thread1' else [C.rectangle(p['a'], p['b'], (0., p['y']))], C.Curve(C.box(-18, 18, 0, 24)['curves'][0].segs)
fresh.shape = shape; run.case = fresh.case; out = sys.argv[1]
for kind, par in (('thread1', dict(r=.1, y=6.)), ('thread1', dict(r=.03, y=3.)), ('plate', dict(a=.05, b=2., y=6.)), ('plate', dict(a=.1, b=1., y=2.)), ('plate', dict(a=.5, b=2., y=6.)), ('thread1', dict(r=1., y=6.))):
    for K in (1, 2):
        for oy in (0., .13):
            j = dict(tag='trap', kind=kind, par=par, pose=[.3, oy, 0.], kw=dict(K_max=K)); r = dict(j); t = time.time()
            try: U, L, i = run.bounds(j, chk=True); r.update(U=np.diag(U).tolist(), L=np.diag(L).tolist(), L1=np.diag(np.array(i['L1vals'])).tolist())
            except Exception as e: r['error'] = repr(e)[:200]
            if oy == 0. and K == 1: R0 = bie.two(*conv.scene(fresh.case(j)))
            r.update(R=np.diag(np.array(R0['R'])).tolist(), err=R0['err'], wall=round(time.time() - t, 1)); open(out, 'a').write(json.dumps(r) + '\n'); print(r['kind'], par, K, oy, 'U/R-1', (np.array(r['U']) / r['R'] - 1) if 'U' in r else r['error'], 'L/R-1', (np.array(r['L']) / r['R'] - 1) if 'L' in r else '', flush=True)

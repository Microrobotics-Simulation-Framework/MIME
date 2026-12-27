"""python atk2.py out.jsonl sum|fine NAME ..   sum: the attacked bound with fewer summing points and more functions, against my enclosure. fine: my truth of a step on a finer mesh"""
import sys, json, time, traceback, numpy as np, mscene as ms, encl, wscn, atk
out = open(sys.argv[1], 'a')
for nm in sys.argv[3:]:
    sc, old = wscn.make(nm); d = dict(scene=nm, what=sys.argv[2])
    try:
        w = old
        if isinstance(old, dict): e0 = encl.Enc(old, 1.5, units=False); e0.above(); w = lambda X: e0.flow(X)[0]
        if sys.argv[2] == 'fine':
            e = encl.Enc(sc, 1.2, old=w, nq=14).run(); d.update(up=atk.nice(np.diag(e.Eup)), lo=atk.nice(np.diag(e.Elo)), F=atk.nice(e.F), tri=e.nt)
        else:
            e = encl.Enc(sc, 1., old=w).run(); j = np.arange(e.m) if e.m else np.array([0]); lo, hi = (-2*np.diag(e.Eup)[j], -2*np.diag(e.Elo)[j]) if e.m else (2*np.diag(e.Elo)[j], 2*np.diag(e.Eup)[j]); d['width'] = float(((hi-lo)/abs(hi)).max()); d['v'] = []
            for hd, pan, q in ((.5, .125, 1.), (.5, .125, 2.), (.5, .125, 3.), (.5, .03125, 1.), (.5, .03125, 2.), (.5, .03125, 3.), (.25, .0625, 2.), (.25, .0625, 3.)):
                b = atk.bound(sc, hd, pan, w, q); y = np.array(b['P']) if e.m else np.array([2*b['J']]); o = 1-y/lo if e.m else y/hi-1; d['v'].append(dict(hd=hd, pan=pan, q=q, n=b['n'], pts=b['pts'], out=atk.nice(100*o)))
    except Exception: d['crash'] = traceback.format_exc()[-500:]
    print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()

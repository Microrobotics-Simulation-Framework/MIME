"""python atk3.py out.jsonl NAME ..  combinations of loads on one soft body: the attacked bound load by load, against the same bound as a whole table; truth = my enclosure. NAME: open scene or FAM:SEED"""
import sys, json, traceback, numpy as np, scipy.linalg as sl, mscene as ms, encl, wscn, atk
import mform_zfrozen as Z
from other import Other, windows
out = open(sys.argv[1], 'a')
for nm in sys.argv[2:]:
    d = dict(scene=nm)
    try:
        sc = wscn.make(nm)[0] if ':' in nm else ms.openset()[nm]; e = encl.Enc(sc, 1.).run(); m = e.m; lo, hi = -2*e.Eup[:m, :m], -2*e.Elo[:m, :m]; T = (lo+hi)/2; e.sig = e.dsig = e.loc = e.wq = None; d['width'] = float(sl.eigh(hi-lo, T, eigvals_only=True)[-1]); Y = {}
        for k, hd, pan in (('A', .5, .125), ('C', .25, .0625)):
            o = Other(sc, hd, act=windows(sc, hd, (.17, .29), 3), deg=3, pan=pan); y = sum((r[:m]*w)@r[:m].T for w, _, r in o.rs); d['same'+k] = float(abs(np.diag(y)/o.P-1).max()); Y[k] = y; d['order'+k] = float(sl.eigh(y-lo, T, eigvals_only=True)[0])
        for h in (1., .5):
            X = np.asarray(Z.solve(sc, h=h).P); X = (X+X.T)/2; q = 'h%g' % h; ev = 1-sl.eigh(X, T, eigvals_only=True)
            d[q] = dict(single=float((1-np.diag(X)/np.diag(T)).max()), mix=float(ev.max()), form_order=float(ev.min()), printed={k: float((1-np.diag(X)/np.diag(y)).max()) for k, y in Y.items()}, table={k: float(1-sl.eigh(X, y, eigvals_only=True)[0]) for k, y in Y.items()})
    except Exception: d['crash'] = traceback.format_exc()[-500:]
    print(json.dumps(d), flush=True); out.write(json.dumps(d)+'\n'); out.flush()

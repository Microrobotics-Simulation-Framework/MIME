"""t3.py out.jsonl which n k lo hi levels: n tips at distances log-uniform in [10^lo, 10^hi] (stream k of the seed 71233): at iterates 3 to 25, E over truth for bound.py (as built) and bound4.py with 3, 6 and 9 rim forces a leaf"""
import sys, numpy as np, score, bound3, bound4
from score import *
out, wh, n, k, lo, hi, lev = sys.argv[1:8]; r = np.random.default_rng([71233, int(k)])
for s in 10 ** r.uniform(float(lo), float(hi), int(n)):
    s = float(f'{s:.6g}'); o = dict(which=wh, s=s)
    try:
        C = cases.build('tip', which=wh, s=s, levels=int(lev)); T = Truth(C.S, it=5); BB = dict(b=Bound(C.S))
        for nm, ns in (('r3', 3), ('r6', 6), ('r9', 9)):
            try: BB[nm] = bound4.Bound4.make(ns)(C.S)
            except Exception as e: o[nm + '_error'] = repr(e)[:200]
        st = {a: [] for a in BB}
        def w(j, x):
            if j >= 3:
                e = T.en(x - T.x)
                for a, B in BB.items(): z = B(x); st[a].append((z['E_raw'] / e, z['void'], z['sum']))
            return j >= 25
        cases.iterate(C, w, 26, BB['b']); o.update(levels=C.info['levels'], tiny=C.info['tiny'], least_piv=float(BB['b'].M.f.U.diagonal().min()))
        for a in BB: q = np.array([v[0] for v in st[a]]); o[a] = dict(evals=len(q), voids=int(sum(v[1].any() for v in st[a])), largest=float(q.max()), least=float(q.min()), median=float(np.median(q)), sum=float(max(v[2].max() for v in st[a])))
        for a in ('r3', 'r6', 'r9'):
            if a in BB: o[a]['over_K'] = BB[a].bytes()['over_K']; o[a]['col_least'] = BB[a].col_least
        o['b']['over_K'] = BB['b'].bytes()['over_K']
    except Exception as e: o['error'] = repr(e)[:300]
    wr(out, o); print(o, flush=True)

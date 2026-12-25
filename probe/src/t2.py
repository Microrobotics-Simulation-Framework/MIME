"""t2.py out.jsonl which n k lo hi levels [ns]: n tips at distances log-uniform in [10^lo, 10^hi] (stream k of the seed 71233): at iterates 3 to 25, E over truth for bound.py (as built) and bound2.py: voids, largest, least"""
import sys, numpy as np, score, bound2
from score import *
out, wh, n, k, lo, hi, lev = sys.argv[1:8]; ns = int(sys.argv[8]) if len(sys.argv) > 8 else 3; r = np.random.default_rng([71233, int(k)])
for s in 10 ** r.uniform(float(lo), float(hi), int(n)):
    s = float(f'{s:.6g}')
    try:
        C = cases.build('tip', which=wh, s=s, levels=int(lev)); B = Bound(C.S); B2 = bound2.Bound2.make(ns)(C.S); T = Truth(C.S, it=5); st = []
        def w(j, x):
            if j >= 3: e = T.en(x - T.x); z = B(x); z2 = B2(x); st.append((z['E_raw'] / e, z['void'], z2['E_raw'] / e, z2['void'], z2['sum'], e / T.size))
            return j >= 25
        cases.iterate(C, w, 26, B); q = np.array([v[0] for v in st]); q2 = np.array([v[2] for v in st]); u = B.M.f.U.diagonal()
        o = dict(which=wh, s=s, levels=C.info['levels'], tiny=C.info['tiny'], evals=len(st), voids=int(sum(v[1].any() for v in st)), largest=float(q.max()), least=float(q.min()), voids2=int(sum(v[3].any() for v in st)), largest2=float(q2.max()), least2=float(q2.min()), median2=float(np.median(q2)), sum2=float(max(v[4].max() for v in st)), least_piv=float(u.min()), rel_last=float(st[-1][5].max()), kkt_over_m=B2.kkt_nnz / (2 * B.M.nnzL))
    except Exception as e: o = dict(which=wh, s=s, error=repr(e)[:300])
    wr(out, o); print({a: (float(f'{b:.4g}') if isinstance(b, float) else b) for a, b in o.items()}, flush=True)

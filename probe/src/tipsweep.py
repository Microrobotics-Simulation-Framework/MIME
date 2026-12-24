"""tipsweep.py out.jsonl which n k lo hi levels: n tips at distances log-uniform in [10^lo, 10^hi] (stream k of the seed): the bound at iterates 3 to 25: voids, largest and least E over truth, against no rim forces"""
import sys, numpy as np, score
from score import *
out, wh, n, k, lo, hi, lev = sys.argv[1:8]; r = np.random.default_rng([SEED, int(k)])
for s in 10 ** r.uniform(float(lo), float(hi), int(n)):
    s = float(f'{s:.6g}')
    try:
        C = cases.build('tip', which=wh, s=s, levels=int(lev)); B = Bound(C.S); T = Truth(C.S, it=5); st = []
        def w(j, x):
            if j >= 3: e = T.en(x - T.x); z = B(x); st.append((z['E_raw'] / e, z['void'], norim(B, x) / e, z['sum']))
            return j >= 25
        cases.iterate(C, w, 26, B); q = np.array([v[0] for v in st]); u = B.M.f.U.diagonal(); o = dict(which=wh, s=s, levels=C.info['levels'], tiny=C.info['tiny'], evals=len(st), voids=int(sum(v[1].any() for v in st)), largest=float(q.max()), least=float(q.min()), median=float(np.median(q)), worse_than_no_rim=int(sum((v[0] > v[2]).any() for v in st)), sum=float(max(v[3].max() for v in st)), neg_piv=int((u <= 0).sum()), least_piv=float(u.min()))
    except Exception as e: o = dict(which=wh, s=s, error=repr(e)[:200])
    wr(out, o); print({a: b for a, b in o.items() if a in ('which', 's', 'tiny', 'voids', 'evals', 'largest', 'least', 'neg_piv', 'least_piv', 'error')}, flush=True)

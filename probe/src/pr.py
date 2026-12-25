"""pr.py out.jsonl budget spec ...: pair forces (pairs.py) at 1, 2, 3, 4, 6 a leaf pair against the frozen form h4, on the same iterates 3 to 25 and over all directions"""
import sys, time, numpy as np, fs, pairs
out, budget = sys.argv[1], float(sys.argv[2])
for a in sys.argv[3:]:
    try:
        C = fs.mk(a); T = fs.Tr(C.S); o = dict(C.info, spec=a, mode='pair', truth=T.err)
        for nm, cl in [('h4', fs.H4)] + [(f'p{k}', pairs.Pair.mk(k)) for k in (1, 2, 3, 4, 6)]:
            if time.time() - fs.T0 > 60 * budget: o[nm] = 'budget'; continue
            try: B = cl(C.S); st, kp = fs.loop(C, B, T, 26, 0, 1e9, steps=25); o[nm] = dict(largest=max(st['q']), void=st['void'], under=st['under_more'], sum=st['sum'], per_leaf=getattr(B, 'per_leaf', 4), fill=B.kkt_nnz / C.S.K.nnz, all=fs.sharp(B, T))
            except Exception as e: o[nm] = repr(e)[:200]
    except Exception as e: o = dict(spec=a, mode='pair', error=repr(e)[:300])
    fs.wr(out, o); print(o, flush=True)

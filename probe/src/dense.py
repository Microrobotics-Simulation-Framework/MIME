"""means of unit squares from 64 x 64 points instead of 16 x 16: python dense.py MODULE SEED NAMES H"""
import sys, os, json, importlib, numpy as np, film
from iface import points
M = importlib.import_module(sys.argv[1]); h = float(sys.argv[4]); os.makedirs('out', exist_ok=True); fo = open('out/dense_%s_%g.jsonl' % (sys.argv[1], h), 'a')
for n in sys.argv[3].split(','):
    sc = dict(film.one(int(sys.argv[2]), n)); off = tuple(h*x for x in sc['off']); sc['probe'] = []; X, c = points(sc, n=64); bare = {k: v for k, v in sc.items() if k not in ('least', 'tries', 'off', 'off2')}
    a = M.rest(bare, h=h, off=off, pts=X); u = np.array(a['u'], float); N = np.bincount(c); top = np.hypot(u[..., 0], u[..., 1]).max(1)
    r = dict(name=n, code=sys.argv[1], h=h, N=N.tolist(), top=top.tolist(), M=[[(np.bincount(c, v[:, d])/np.maximum(N, 1)).tolist() for d in (0, 1)] for v in u]); fo.write(json.dumps(r)+'\n'); fo.flush(); print(n, flush=True)

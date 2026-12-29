"""python cross.py OUT SEED : the two judges on the wide films (gap over .002): judge.py against att.truth, in % of the second"""
import sys, json, numpy as np, films, att
from main import *
for k, t in enumerate(draw(int(sys.argv[2]))):
    if float(t.split(':')[1]) < .002 or t[:3] == 'tee' and float(t.split(':')[-1]) < .002: continue
    films.Q['F'] = None; r = films.build(t, {}); L = att.lds(r); P = att.truth(r, t, {}, L, 1.2, 3).P; Q, c, n = judge(r.W, [b.mu for b in r.b], L, att.ROOM); Q = r.T.T@Q@r.T
    d = dict(name='f%d' % k, task=t, cross=dp(Q, P).round(2).tolist(), mix=mixt(Q, P, r.ns), tri=n); print(json.dumps(d), flush=True); open(sys.argv[1], 'a').write(json.dumps(d)+'\n')

"""second reading with n+1, n-1, n-2 points a direction: size against the true error. python cheap.py out.json seeds.."""
import sys, json, numpy as np, leanb as L, pts
from rest2 import get
o = []
for s in map(int, sys.argv[2:]):
    a, h = (0, 1e2, 1e4, 1e5)[s % 4], (1, 1, .5)[s % 3]; C0, B, _ = get('rnd', s); P = [C0]+[np.array(b, float) for b in B]; ref = [b.mean(0) for b in P[1:]]; off = tuple(np.random.default_rng(s+10**6).uniform(0, h, 2)); Ls = L.lengths(h, a); tru = None
    for sp in ('c1e-6', 'n8', 'n6', 'n5', 'n4', 'c1e-1', 'c1e-2'):
        r = pts.Rule(None, int(sp[1:])) if sp[0] == 'n' else pts.Rule(float(sp[1:]), Ls=Ls, count='auto'); L.quad = r; S = L.Space(P, ref, off, h, a, Ls=Ls); C, R = S.solve(np.eye(3*S.nb)); tru = R if tru is None else tru; d = np.sqrt(np.diag(tru)); q = dict(seed=s, a=a, h=h, spec=sp, err=float(100*abs((R-tru)/d/d[:, None]).max()))
        if sp != 'c1e-6':
            for k in (1, -1, -2): (E1, _, _, n1), (E2, _, _, n2) = pts.second(S, r, C, k); q['e%d' % k] = float(100*abs((E2-E1).sum(0)/d/d[:, None]).max()); q['c%d' % k] = n2/n1
            print(' '.join('%s %.3g' % (k, v) if not isinstance(v, str) else v for k, v in q.items()), flush=True); o.append(q)
        json.dump(o, open(sys.argv[1], 'w'))

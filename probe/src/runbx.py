"""runbx.py SCENE p:n ..: boundary integral for a box over a box; the lower box's face is cut along the shadow of the upper one, every cut graded; out/SCENE_x.json"""
import sys, json, os, gc, resource, numpy as np
from bi import *


def cut2(br, n, k):
    o = []; m = (len(br) - 1) // 2
    for i, (a, b) in enumerate(zip(br[:-1], br[1:])): o += cuts(a, b, n if i == m else 1, k, k)
    return o


def slab(body, c, h, R, bx, by, n, nt, k=4):
    c, h, R = np.array(c), np.array(h), np.array(R); w = Wall(body, float(h.min()))
    for d in range(3):
        i, j = (d + 1) % 3, (d + 2) % 3
        for s in (-1, 1):
            o = s * R[:, d]; top = d == 2 and s == 1
            for a in (cut2(bx, nt, k) if top else cuts(-h[i], h[i], n, k, k)):
                for b in (cut2(by, nt, k) if top else cuts(-h[j], h[j], n, k, k)): w.put(2, c + s * h[d] * R[:, d], np.column_stack([R[:, i], R[:, j], R[:, d]]), (), a, b, lambda X: o)
    return w


def breaks(v, h):
    q = [-h, h] + [t for t in v if abs(t) < h - 1e-9]; q = sorted(q); return [q[0]] + [b for a, b in zip(q[:-1], q[1:]) if b - a > 1e-6]


sc = sys.argv[1]; S = json.load(open('scenes.json'))[sc]; l, u = S['bodies']; R = np.array(l['R']); s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]); V = (np.array(u['c']) + (s * u['half']) @ np.array(u['R']).T - l['c']) @ R
low = V[np.argsort(V[:, 2])][:2 if V[np.argsort(V[:, 2])][2, 2] - V[:, 2].min() > .5 else 4]; bx, by = breaks(low[:, 0], l['half'][0]), breaks(low[:, 1], l['half'][1]); recs = []; Ru = np.array(u['R']); flat = len(low) == 4 and np.ptp(low[:, 2]) < .5
up = lambda n, nt: slab(1, u['c'], np.array(u['half']), Ru @ np.diag([1., -1., -1.]), [-u['half'][0], u['half'][0]], [-u['half'][1], u['half'][1]], n, nt) if flat else box(1, u['c'], u['half'], Ru, 2 * n)
os.makedirs('out', exist_ok=True); print(sc, bx, by)
for q in sys.argv[2:]:
    p, n, nt = (int(v) for v in q.split(':')); W = [slab(0, l['c'], l['half'], R, bx, by, n, nt), up(n, nt), ball(-1, S['cavity']['c'], 7., n=n)]; N = 3 * p * p * sum(len(w.kd) for w in W)
    if N > 33500: print('too large', N); continue
    B = BI(W, [(b['centre'], b['length']) for b in (l, u)], p); recs.append(dict(res=q, n=N, asym=B.asym, R=B.R.tolist())); print(q, N, np.round(np.diag(B.R)[6:], 5).tolist(), flush=True); del B; gc.collect()
    json.dump(dict(scene=sc, runs=recs, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), open('out/%s_x%s.json' % (sc, os.environ.get('TAG', '')), 'w'))

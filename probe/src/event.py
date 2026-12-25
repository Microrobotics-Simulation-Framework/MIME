"""the control of the motion test: find where a threshold drops a function, and the step of the force there; the ridge at the same place.
python event.py out.json "scene gap h deg axis from to" """
import sys, json, numpy as np
import flat, motion
from scenes import make
fo = open(sys.argv[1], 'a'); name, g, h, deg, ax, a, b = ' '.join(sys.argv[2:]).split(); sc, _ = make(name, float(g)); ax = int(ax)


def f(x, m):
    sh = [0., 0.]; sh[ax] = x; s = flat.Flat(sc.placed(0., tuple(sh)), float(h), tuple(int(q) for q in deg)); F, _, _ = motion.force(s, m); return np.diag(F), (s.kept if m[0] == 'c' else s.n)


X = np.linspace(float(a), float(b), 7)
for m in ('c1e-6', 'c1e-4', 'c1e-3', 'c1e-2', 'c3e-2'):
    v = [f(x, m) for x in X]; done = 0
    for i in range(6):
        if v[i][1] != v[i + 1][1] and done < 2:
            lo, hi, vl, vh = X[i], X[i + 1], v[i], v[i + 1]
            while hi - lo > 1e-6:
                c = (lo + hi) / 2; q = f(c, m)
                if q[1] == vl[1]: lo, vl = c, q
                else: hi, vh = c, q
            r = [f(x, '1e-8')[0] for x in (lo, hi)]; o = dict(case=' '.join(sys.argv[2:]), mode=m, x=lo, n=[vl[1], vh[1]], step=(np.abs(vh[0] / vl[0] - 1)).tolist(), ridge=np.abs(r[1] / r[0] - 1).tolist(), off=(vl[0] / r[0] - 1).tolist()); done += 1
            fo.write(json.dumps(o, default=float) + '\n'); fo.flush(); print(name, g, m, 'x %.4f' % lo, o['n'], 'step %.1e' % max(o['step']), 'ridge there %.1e' % max(o['ridge']), 'cost of dropping %.1e' % max(o['off']), flush=True)

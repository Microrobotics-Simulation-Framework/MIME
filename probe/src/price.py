"""price.py OUT: points, multiplications and stored numbers of a whole room 8 x 8 x 8 with the plate, by counting only."""
import sys, json, itertools
import numpy as np
from cell3 import Scene
R = []
for gap in (.1, .01):
    for h, c2 in ((1., 2.), (1., 3.), (.5, 2.), (.5, 3.)):
        sc = Scene(gap, room=((0., 0., 0.), (8., 8., 8.))); org = np.array((.37, .21, -.3)) * h - h
        n = int(round(8 / h)) + 2
        wet = {}; nr = {}
        for c in itertools.product(range(-1, n), repeat=3):
            lo, hi = org + h * (np.array(c) - .25), org + h * (np.array(c) + 1.25)
            if sc.vol(lo, hi) > 1e-12: wet[c] = 1; g = np.sqrt((np.maximum(np.maximum(sc.a - hi, lo - sc.b), 0) ** 2).sum()) + max(min((lo - sc.r0).min(), (sc.r1 - hi).min()), 0); nr[c] = g < c2 * h      # the window is open somewhere in the cell
        for rule in ((5, 3., .3, False), (6, 3., .3, True)):
            q0, be, ep, th = rule; pts = 0; mul = {(a, b): 0. for a, b in ((50, 30), (50, 12), (50, 50), (80, 30), (90, 90))}; nearp = 0; top = 0; cell = {}
            for q in itertools.product(range(-3, 2 * n), repeat=3):
                lo = org + h * (np.array(q) / 2 + .25); hi = lo + h / 2
                if sc.vol(lo, hi) <= 1e-12: continue
                act = [c for c in itertools.product(*[(k // 2,) if k % 2 == 0 else (k // 2, k // 2 + 1) for k in q]) if c in wet]; p = 0
                for b in sc.boxes(lo, hi, be, ep):
                    L = b[:, 1] - b[:, 0]; p += int(np.prod([max(3, q0 - 2 * max(0, int(np.ceil(np.log2(min(gap, .5) / v) - .01)))) if th else q0 for v in L]))
                pts += p
                for c in itertools.product(*[((k // 2, 1.),) if k % 2 == 0 else ((k // 2, .5), (k // 2 + 1, .5)) for k in q]): t = tuple(x[0] for x in c); cell[t] = cell.get(t, 0) + p * np.prod([x[1] for x in c])
                for a, b in mul: mul[a, b] += 3 * sum(a if nr[c] else b for c in act) ** 2 * p
            v = np.sort(list(cell.values())); st = {}
            for a, b in mul:
                m = {c: a if nr[c] else b for c in wet}; k = 0; pair = 0; full = 0
                for c in wet:
                    k += m[c] * (m[c] + 1) // 2
                    for o in itertools.product((-1, 0, 1), repeat=3):
                        d = tuple(np.add(c, o))
                        if o > (0, 0, 0) and d in wet: k += m[c] * m[d]
                        if o in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) and d in wet: s = m[c] + m[d]; pair += s * (s + 1) // 2
                    g = [m[x] for x in (tuple(np.add(c, o)) for o in itertools.product((0, 1), repeat=3)) if x in wet]
                    if len(g) == 8: full += sum(g) * (sum(g) + 1) // 2
                st['%d/%d' % (a, b)] = dict(matrix=k, pairs=pair, eights=full, unknowns=sum(m.values()), mult=mul[a, b])
            R.append(dict(gap=gap, h=h, window=c2, rule=rule, cells=len(wet), near=int(sum(nr.values())), points=pts, median=float(np.median(v)), most=float(v[-1]), ninety=float(v[int(.9 * len(v))]), store=st)); print(json.dumps(R[-1], default=float), flush=True); json.dump(R, open(sys.argv[1], "w"), default=float)

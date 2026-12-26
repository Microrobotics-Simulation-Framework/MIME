"""z.py SCENE [h=1] [lists=59;30,110] [near=1.25] [n=5,6,8] [be=] [bg=] [move=] [tag=]: least energy over velocities that are curls of potentials"""
import numpy as np, com, time, itertools
import zf
from geom import Rig
nm, kw = com.args(); C = com.Case(nm, kw); H = C.h; od = tuple(int(v) for v in kw.get('n', '6,6,10').split(',')); be, bg, top = float(kw.get('be', 2)), float(kw.get('bg', 1.5)), .5 * H; r = Rig(C.b, C.cav, C.mid, .5, 0, 3., orders=od); g = C.c['gap']; parts = [p for b in C.b for p in b.parts]
E = [(p.vert[i], p.vert[j]) for p in parts if type(p).__name__ == 'Box' for i, j in p.edge]
def seg(c, a, b): d = b - a; t = np.clip((c - a) @ d / (d @ d), 0, 1); return np.linalg.norm(c - a - t * d)
Q = []; st = [(r.org + top * np.array(i), top) for i in itertools.product(range(int(round(16 / top))), repeat=3)]; fl = float(kw.get('floor', .06))
while st:
    x0, h = st.pop(); c = x0 + .5 * h; R = h * 3**.5 / 2
    if np.linalg.norm(c - C.cav.c) - R > C.cav.r[0]: continue
    d = max(np.linalg.norm(c - C.mid) - R, 0); w = bg * max(d, 2 * g**.5 * .5 if not E else 2 * g)
    for a, b in E:
        w = min(w, be * max(seg(c, a, b) - R, fl))
    if h > 1.0001 * w: st += [(x0 + .5 * h * np.array(i), .5 * h) for i in itertools.product((0, 1), repeat=3)]; continue
    q = r.vol_quad(x0, h)
    if q is not None and q[1].sum() > 0: Q.append((x0, h, q[0], q[1]))
npt = sum(len(q[3]) for q in Q); print(nm, 'cells', len(Q), 'points', npt, 'volume', sum(q[3].sum() for q in Q), '%.0f s' % (time.time() - C.t), flush=True)
if 'count' in kw: raise SystemExit
fm = (0, -1) if len(C.b) == 1 else (1, 0); sc = zf.Scene(C.b, C.cav, fm); near = float(kw.get('near', 1.25)) * H; dist = lambda x: min(max(p.dist(x[None])[0][0], 0) for p in parts); org = np.array([-.25 * H] * 3); lists = kw.get('lists', '59;30,110').split(';'); NM = {'59': zf.L59, '110': zf.L110, '30': zf.L30, '50': zf.L50}
rich = any('110' in l for l in lists)
if rich: memo = {}; at = lambda x: memo.setdefault(tuple(np.round(x, 6)), dist(x) <= near); lats = [zf.Lattice(H, org, lambda x: not at(x)), zf.Lattice(H, org, at)]; kinds = [zf.L59 if '59' in lists else zf.L30, zf.L110]
else: lats = [zf.Lattice(H, org, lambda x: True)]; kinds = [NM[lists[0]]]
Z = zf.Room(sc, lats, kinds, Q); print('functions', Z.N, 'assembled %.0f s' % Z.tass, flush=True)
for l in lists:
    k = [NM[v] for v in l.split(',')]; k = k * len(lats) if len(k) == 1 else k; D = Z.solve(k, full=True); C.put('Z' + l.split(',')[-1], D, Z.speed(C.X), n=Z.used, res=Z.res, points=npt, stored=int(sum(B.size for B in Z.K.values())), solve_seconds=0)

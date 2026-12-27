"""The second form (copy, unchanged) on the bank scenes. python zbank.py OUT kind=.. g=.. h=.. [NL=6]"""
import sys, json, time, math, numpy as np, scene, zl, iface, zpot, zpot_space
from slim import REF, err
from bank import LAT
zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
def parts(P):
    """convex counter-clockwise parts of a polygon with level and upright sides (a grid through its corners); a convex one as it is"""
    A = .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)); P = P if A > 0 else P[::-1]
    if len(P) == 4: return [P]
    xs, ys = np.unique(P[:, 0]), np.unique(P[:, 1]); o = []                       # all lines, so that parts share whole sides
    for x0, x1 in zip(xs[:-1], xs[1:]):
        m = (x0 + x1) / 2; v = sorted(p[1] for p, q in zip(P, np.roll(P, -1, 0)) if (p[0] - m) * (q[0] - m) < 0)
        o += [scene.rect(x0, x1, y0, y1) for y0, y1 in zip(ys[:-1], ys[1:]) if sum(z < (y0 + y1) / 2 for z in v) % 2]
    return o
def make(kind, g, h, il):
    C, S, mv = scene.scene(kind, g); th, sx, sy = LAT[il]; t = math.radians(th); f = lambda q: zl.rot(np.asarray(q, float), t, np.array([sx, sy]) * h)
    if len(C) == 4: W = iface.wall(f(C))
    else: W = iface.wall(f(scene.rect(0, 6.4, 0, 5)), [f(scene.rect(-1, 2, -1, 1.5)), f(scene.rect(4.4, 7.4, -1, 1.5))], [f(C)])
    L = []; n = 0
    for i, P in enumerate(S):
        A = .5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1)); Q = P if A > 0 else P[::-1]; b = -1
        if i in mv: b = n; n += 1
        L.append(iface._solid([f(q) for q in parts(Q)], [f(Q)], f(P.mean(0)[None])[0], b, (0, 0), 0.))
    c, s = math.cos(t), math.sin(t); T = np.zeros((3 * n, 3 * n))
    for b in range(n): T[3 * b:3 * b + 3, 3 * b:3 * b + 3] = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    return iface.scene(kind, 't', W, L), T
if __name__ == '__main__':
    kw = dict(a.split('=', 1) for a in sys.argv[2:]); out = open(sys.argv[1], 'a')
    for kind in kw['kind'].split(','):
        for g in map(float, kw['g'].split(',')):
            if (kind, g) not in REF: continue
            for h in map(float, kw['h'].split(',')):
                for il in range(int(kw.get('NL', 6))):
                    t = time.time(); r = dict(kind=kind, g=g, h=h, lat=il, form='second')
                    try: sc, T = make(kind, g, h, il); q = zpot.rest(sc, h, (0., 0.), tell=False, count=True); R = T.T @ q['R'] @ T; r.update(e=err(R, REF[kind, g], kind), n=int(q['unknowns']), held=int(q['gathered']), matrix=int(q['matrix']), cells=int(q['cells']))
                    except Exception as x: import traceback; traceback.print_exc(); r['stop'] = repr(x)[:160]
                    r['t'] = round(time.time() - t, 1); out.write(json.dumps(r) + '\n'); out.flush(); print(r, flush=True)

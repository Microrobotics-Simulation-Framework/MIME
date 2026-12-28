"""told squeeze, then slide or stop, in scenes the author of form D did not try. python turn2.py OUT FORM SCENE G0 G1 H [a]   scenes: box, disc, onbox (pressed on a second box), far1, far3 (box over the floor, small fixed bodies far away)"""
import sys, json, time, numpy as np, iface, sc as S, tru, mscene as ms
from iface import rect, scene
from free import step, NR, TX, TH, OFF
kind, k, g0, g1, h = sys.argv[2], sys.argv[3], *map(float, sys.argv[4:7]); a = float(sys.argv[7]) if len(sys.argv) > 7 else 300.; n = 5; v = (g0-g1)/n; box = lambda g: S.at(rect(-1, -.5, 1, .5), 3.3, g); sm = lambda x, y, b: S.at(rect(-.12, -.12, .12, .12), x, y, b)
def sm(x, y, b): return dict(S.at(S.turn(rect(-.12, -.12, .12, .12), .3*b), x, y), body=b)
B = dict(box=lambda: [box(g0)], disc=lambda: [S.at(S.ring((0, 0), .7, 96), 3.3, g0)], onbox=lambda: [box(1.2+g0), dict(S.at(rect(-1.3, -.4, 1.3, .4), 3.5, .4), body=1)], far1=lambda: [box(g0), sm(6.6, 4.6, 1)], far3=lambda: [box(g0), sm(6.6, 4.6, 1), sm(.8, 4.5, 2), sm(3.6, 4.7, 3)])[k]()
base = S.fix(iface.turned(scene('t', 't', S.W0(), B), TH, [3.3, 2.])); nb = len(B); m = 3*nb; room, B0, _ = S.polys(base); r = S.rng(3); XX = r.uniform(room.min(0), room.max(0), (900, 2)); XX = XX[ms.inpoly(XX, room) & (np.min([ms.segd(XX, b) for b in B0], 0) > .5) & ~np.any([ms.inpoly(XX, b) for b in B0], 0)]; t0 = time.time()
def go(i, after, w):
    q = np.zeros(m); q[:2] = -NR if i <= n else TX*after; P = np.zeros((nb, 3)); P[0, :2] = -v*NR*min(i, n)+v*TX*after*max(i-n, 0); R, f0, fl, c0, cnt = step(kind, h, scene('t', 't', base['wall'], iface.placed(base, P)), a if i else 0., w, OFF[0], a, {}); return (R@q+f0).tolist(), fl(q), cnt
w = None; F = []
for i in range(n+1):
    f, w, c = go(i, 1., w); print(kind, k, i, f[:2], round(time.time()-t0), flush=True)
    if i: F.append(f)
o = dict(form=kind, scene=k, g1=g1, h=h, a=a, count=c, room=w(XX).tolist())
for after in (1., 0.):
    G = list(F); u = w
    for i in range(n+1, n+4): f, u, _ = go(i, after, u); G.append(f)
    o['F%g' % after] = G; print(kind, k, 'after', after, np.round(np.array(G)[-3:, :3], 2).tolist(), round(time.time()-t0), flush=True)
o['sec'] = time.time()-t0; open(sys.argv[1], 'a').write(json.dumps(o)+'\n')

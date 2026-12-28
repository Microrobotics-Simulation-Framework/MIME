"""a body pushed on the floor, a second body beside it: the force the second one feels. python near.py OUT GAP,.. ; without a gap: the smooth distance at a sharp tip"""
import sys, json, time, numpy as np, iface, sc as S, tru, atl, leanb
from iface import rect, scene
L = atl.L
if len(sys.argv) > 2:
    for g in map(float, sys.argv[2].split(',')):
        sc = S.fix(iface.turned(scene('near', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 2.4, g), dict(S.at(rect(-.4, -.5, .4, .5), 4.4, .4), body=1)]), .41, [3.3, 2.])); room, B, ref = S.polys(sc); T = [tru.T(room, B, ref, 0., q) for q in (1.3, .8)]; rot = np.array([-np.sin(.41), np.cos(.41), 0]); d = dict(gap=g)
        def two(R): f = R[3:, :3]@rot; return f, -np.linalg.solve(R[3:, 3:], f)
        ft, vt = two(T[1].R); e = lambda R: [100*float(np.hypot(*(two(R)[0]-ft)[:2])/np.hypot(*ft[:2])), 100*float(np.hypot(*(two(R)[1]-vt)[:2])/np.hypot(*vt[:2])), *atl.eig(R, T[1].R)]
        d['truth_self'] = e(T[0].R); d['F2'] = L(ft); d['v2'] = L(vt); print(g, 'truth: force on 2', ft, 'its speed if free', vt, 'self', d['truth_self'], flush=True)
        for h in (1., .5, .25):
            for o in ((.37, .21), (.81, .64)): 
                if h < .5 and (g < .005 or o[0] > .5): continue
                s, C, F, z = atl.Bform([room]+B, ref, np.array(o)*h, h, 0., None, np.eye(6)); d.setdefault('B%g' % h, []).append(e(F)); print(g, 'B', h, d['B%g' % h][-1], flush=True)
        for h in (1., .5): G, _, z = atl.Zform(sc, h, np.array([.37, .21])*h); d['Z%g' % h] = [e(G)]; print(g, 'Z', h, d['Z%g' % h], flush=True)
        open(sys.argv[1], 'a').write(json.dumps(d)+'\n')
else:
    for b in (5, 10, 20, 40, 60, 90, 120, 180):
        a = np.radians(b/2); P = [[0, 0], [1e3*np.sin(a), 1e3*np.cos(a)], [-1e3*np.sin(a), 1e3*np.cos(a)]] if b < 180 else [[-1e3, 0], [1e3, 0], [1e3, 1e3], [-1e3, 1e3]]; W = np.zeros(10)
        for p, q in zip(P, P[1:]+P[:1]):
            if p[1] < 1 or q[1] < 1: leanb._side(0., -1., p[0], p[1], q[0], q[1], W)
        c = leanb._dist(W)[0]; t = np.linspace(0, 1, 200001); s = (1-t)/((1-t)+c*t); y = 3*s*s-2*s**3; k = np.diff(y, 2)/(t[1]-t[0])**2; print('tip %3d degrees: smooth distance / true one %.3f; film energy of its share over the least %.3f' % (b, c, (k**2).mean()/12))

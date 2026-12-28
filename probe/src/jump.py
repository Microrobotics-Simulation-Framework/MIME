"""small moves across the gap where a ring of form D is born (cell / 4^k). python jump.py OUT SCENE EDGE_GAP   both forms, at rest and in one dense step with a fixed old flow"""
import os, sys, json, numpy as np, iface, sc as S, tru, mscene as ms
from iface import rect, scene
from free import step, TH, OFF
KW = json.loads(os.environ.get('KW', '{}')); k, g = sys.argv[2], float(sys.argv[3]); zoom = len(sys.argv) > 4; tri = [[0, 0], [.6, 1.2], [-.6, 1.2]]
P = dict(box=lambda: rect(-1, -.5, 1, .5), tilt=lambda: S.turn(rect(-1, -.5, 1, .5), .002), tilt5=lambda: S.turn(rect(-1, -.5, 1, .5), .08), disc=lambda: S.ring((0, 0), .7, 96), tip=lambda: tri)[k]()
Z = np.r_[np.linspace(-.3, .3, 13), np.linspace(-.02, .02, 21)]; Z = np.unique(Z.round(6)); Z = np.linspace(-.006, .002, 33) if zoom else Z; o = dict(scene=k, g=g, z=Z.tolist()); bs = lambda gg: S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(P, 3.3, gg)]), TH, [3.3, 2.])); a = 300.; q = np.array([.8, -.6, .5])
room, B, ref = S.polys(bs(1.4*g)); w = tru.T(room, B, ref, 0., 1.6).flow(q); r = S.rng(3); XX = r.uniform(room.min(0), room.max(0), (700, 2)); XX = XX[ms.inpoly(XX, room) & (ms.segd(XX, B[0]) > .5) & ~ms.inpoly(XX, B[0])]
for f in ('D' if zoom else 'BD'):
    for t in ('rest', 'dense'):
        A = []
        for z in Z: sc = bs(g*(1+z)); R, f0, fl, _, c = step(f, 1., sc, a if t == 'dense' else 0., w if t == 'dense' else None, OFF[0], a, KW if f == 'D' else {}); A.append(dict(R=R.tolist(), F=(R@q+f0).tolist(), n=c, u=fl(q)(XX).ravel().tolist() if abs(z) <= .0201 else None))
        o[f+t] = A; print(k, g, f, t, [x['n'] for x in A][::6], flush=True)
open(sys.argv[1], 'a').write(json.dumps(o)+'\n')

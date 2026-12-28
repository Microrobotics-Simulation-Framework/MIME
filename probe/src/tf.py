"""mesh flow of the squeeze-then-turn test at fixed points, steps 0, 5 and 6 (stopped): python tf.py OUT a G0 G1"""
import sys, json, numpy as np, iface, sc as S, tru, mscene as ms
from iface import rect, scene
a, g0, g1 = map(float, sys.argv[2:5]); th = .41; nr, tx = np.array([-np.sin(th), np.cos(th)]), np.array([np.cos(th), np.sin(th)]); n = 5; v = (g0-g1)/n
base = S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 3.3, g0)]), th, [3.3, 2.]))
r = S.rng(3); room, B, _ = S.polys(base); XX = r.uniform(room.min(0), room.max(0), (900, 2)); XX = XX[ms.inpoly(XX, room) & (ms.segd(XX, B[0]) > .5) & ~ms.inpoly(XX, B[0])]
YY = r.uniform(room.min(0), room.max(0), (3000, 2)); YY = YY[ms.inpoly(YY, room) & (ms.segd(YY, B[0]) > .03) & (ms.segd(YY, B[0]) < .5) & (ms.segd(YY, room) > .03)]
w = None; o = dict(a=a, g1=g1, XX=XX.tolist(), YY=YY.tolist())
for i in range(n+2):
    q = np.r_[-nr, 0.] if i <= n else np.zeros(3); p = -v*nr*min(i, n); sc = iface.scene('t', 't', base['wall'], iface.placed(base, [[*p, 0.]])); room, B, ref = S.polys(sc); s = tru.T(room, B, ref, a if i else 0., 1., w); w = s.flow(q); f = s.F@np.r_[q, 1.]
    if i in (0, n, n+1): o['X%d' % i] = w(XX).tolist(); o['Y%d' % i] = w(YY).tolist()
    o['F%d' % i] = f.tolist(); print(i, f[:2], flush=True)
open(sys.argv[1], 'a').write(json.dumps(o)+'\n')

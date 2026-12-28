"""are the feet right? body pushed at the floor (st05): residual of the feet, volume the map keeps (sum of smooth functions of the feet against the sum on the old place), by step"""
import sys, json, numpy as np, flow2, flow as Fl, field as Fd, carry as Ca, leanb as L
sc = Fl.Z.scene('st05', 100.); b = sc['bodies'][0]; sh = np.array(b['shape']); room = np.array(sc['room'], float); poly = lambda q: sh@Fl.R_(q[2])+q[:2]; dt = float(sys.argv[2]); rows, maps = flow2.run(None, False, scene='st05', rho='100', dt=str(dt), T='.65'); qo = Fl.Z.pose(b, 0.); o = []
for i, (q, m) in enumerate(maps):
    G = Fd.Field([room, poly(q)], .125, (0., 0.), 6); H = Fd.Field([room, poly(qo)], .125, (0., 0.), 6); X = G.X; r = dict(t=(i+1)*dt, gap=float(poly(q)[:, 1].min()))
    for k, (g, T) in enumerate(m[::-1]):
        Xm = Ca.middle(X, g, T); res = np.abs(Xm+T/2*g(Xm)-X).max(1); r['miss%d' % k] = float(res.max()); r['bad%d' % k] = float(G.W[res > 1e-6].sum()); e = 1e-5; D = np.stack([(g(Xm+e*np.eye(2)[j])-g(Xm-e*np.eye(2)[j]))/(2*e) for j in (0, 1)], 2); d = 1+T*T/4*np.linalg.det(D); r['fold%d' % k] = float(G.W[d < 0].sum()); r['one%d' % k] = float(d.min()); X = 2*Xm-X
    inside = L.inpoly(X, poly(qo)); r['inbody'] = int(inside.sum())
    for n, c, w in (('gap', (q[0], .05), .3), ('edge', (q[0]+.75, .1), .15), ('open', (4.2, 2.), .4)): f = lambda Y: np.exp(-((Y-c)**2).sum(1)/(2*w*w)); r[n] = float((G.W@f(X))/(H.W@f(H.X))-1)
    o.append(r); print({k: float('%.3g' % v) for k, v in r.items()}, flush=True); json.dump(o, open(sys.argv[1], 'w')); qo = q

"""the author's closing box at cell 1/2: which integral is wrong at 12 points, the energy's or the old flow's? python swap.py OUT"""
import sys, json, numpy as np, iface, sc as S, leanb, mar
sc, off, T = mar.path(8); N = 64; dt = 1/N; a = 100./dt; h = .5; w = None
for i in range(9):
    P = S.polys(sc, iface.placed(sc, iface.pose(sc, i*dt))); q = iface.rate(sc, i*dt); room, B, ref = P; k = {} if i else dict(Ls=leanb.lengths(h, a)); Q = {n: leanb.Space([room]+B, ref, off[0], h, a if i else 0., w=w, nq=n, **k) for n in (12, 24)}; s = Q[12]; C, f = s.solve(q.ravel(), 1. if i else 0.)
    if i:
        o = {}; R = {n: Q[n].r.copy() for n in Q}
        for n in (12, 24):
            r0 = R[n]
            for m in (12, 24): Q[n].r = R[m]; o['energy %d, old flow %d' % (n, m)] = Q[n].solve(q.ravel(), 1.)[1][:2, 0].tolist()
            Q[n].r = r0
        g = np.array(o['energy 24, old flow 24']); d = {z: float(100*np.hypot(*(np.array(v)-g))/np.hypot(*g)) for z, v in o.items()}; e = dict(step=i, off=d, largest_speed_seen=float(abs(w(Q[24].pts[0])).max()), at12=float(abs(w(s.pts[0])).max())); print(e, flush=True); open(sys.argv[1], 'a').write(json.dumps(e)+'\n')
    w = leanb.old(s, C[:, 0], q)

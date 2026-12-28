"""Thin layer of stuff round a moving body in a flow that carries its momentum; feet by paths, total by two numbers in the weights. python layer.py OUT scene=st05 dt=.05 hc=.25 laws=quad,share"""
import sys, json, time, math, numpy as np, leanb as L, field as Fd, carry as Ca
a = dict(map='path', trace='1e-4', bal='1', test='layer', hc='.125', spread='.001', dt='.1', n='50', laws='quad,mix,share,point', scene='mov', th='.1', nq='6', dgap='.15', low='0', top='1')
def layer(out):
    import flow3 as flow2, flow as Fl, balance as Ba
    hc, D, dt, th = float(a['hc']), float(a['spread']), float(a['dt']), float(a['th']); dg = float(a['dgap']); sc = Fl.Z.scene(a['scene'], 100.); T = float(a.get('T') or sc['T']); b = sc['bodies'][0]; sh = np.array(b['shape']); room = np.array(sc['room'], float); poly = lambda q: sh@Fl.R_(q[2])+q[:2]; t0 = time.time(); rows, maps = flow2.run(None, False, scene=a['scene'], rho='100', dt=a['dt'], T=str(T), map=a['map'], trace=a['trace']); print('flows', round(time.time()-t0), flush=True)
    def far(X, P): Q = np.roll(P, -1, 0); d = Q-P; s = np.clip(np.einsum('nkd,kd->nk', X[:, None]-P, d)/(d**2).sum(1), 0, 1); return np.hypot(*(X[:, None]-P-s[:, :, None]*d).transpose(2, 0, 1)).min(1)
    def back(X, m):
        for f in m[::-1]: X = f(X)
        return X
    q = Fl.Z.pose(b, 0.); P0 = poly(q); c0 = lambda X: 1.*(far(X, P0) < th); fine = Fd.Field([room, P0], .0625, (0., 0.), 6); m0 = float(fine.W@c0(fine.X)); res = dict(args=a, rows=[], m0=m0); st = {k: c0 for k in a['laws'].split(',') if k != 'point'}
    F = Fd.Field([room, P0], hc, (0., 0.), int(a['nq'])); old = {k: (F.W, c0(F.X)) for k in st}; one = lambda n: np.ones((n, 1))
    for i, (q, m) in enumerate(maps):
        G = Fd.Field([room, poly(q)], hc, (0., 0.), int(a['nq'])); X0 = back(G.X, m); bad = int((L.inpoly(X0, P0 if i == 0 else poly(maps[i-1][0])) | ~L.inpoly(X0, room)).sum()); d = far(G.X, poly(q)); gap = (G.X[:, 1] < poly(q)[:, 1].min()) & (np.abs(G.X[:, 0]-q[0]) < .7)
        for law in st:
            c = Ca.carry(dict(kind='mass', read=st[law]), X0); got = float(G.W@c); w = Ba.balance(G.W, one(len(G.W)), one(len(G.W)), [c], one(len(old[law][0])), old[law][0], [old[law][1]])[0] if a['bal'] == '1' else G.W; big = float(np.abs(w/G.W-1).max()); p, it, ps, ch = G.step(law, c, dt, D, W=w, trace=0.); st[law] = G.value(law, p); v = st[law](G.X); tr = float(w@v)/float(F.W@c0(F.X))-1; old[law] = (w, v)
            r = dict(law=law, t=(i+1)*dt, total=tr, plain=float(G.W@v)/float(F.W@c0(F.X))-1, big=big, solve=float(G.W@v)/got-1, lo=float(v.min()), hi=float(v.max()), near=float(G.W[d < dg]@v[d < dg])/m0, gap=float(G.W[gap]@v[gap])/m0, it=it, bad=bad, n=int(G.n[0]*G.n[1])); res['rows'].append(r); print({k: (float('%.4g' % z) if isinstance(z, float) else z) for k, z in r.items()}, flush=True)
        json.dump(res, open(out, 'w'))
    G = Fd.Field([room, poly(q)], .0625, (0., 0.), 6); X = G.X; d = far(X, poly(q)); gap = (X[:, 1] < poly(q)[:, 1].min()) & (np.abs(X[:, 0]-q[0]) < .7); X1 = X
    for q_, m in maps[::-1]: X1 = back(X1, m)
    v = c0(X1); res['nospread'] = dict(total=float(G.W@v)/m0-1, near=float(G.W[d < dg]@v[d < dg])/m0, gap=float(G.W[gap]@v[gap])/m0); print('no spreading, all matter traced back', res['nospread']); res['off'] = {k: float(G.W@np.abs(st[k](X)-v))/m0 for k in st}; print('off', res['off']); json.dump(res, open(out, 'w'))
if __name__ == '__main__': a.update(z.split('=') for z in sys.argv[2:]); layer(sys.argv[1])

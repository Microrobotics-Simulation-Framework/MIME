"""python dis.py OUT test=turn hc=.125 spread=.001 : a sharp blob in an exactly turning field, 50 steps = one turn; or test=layer scene=mov|wa05|st05: a thin layer round a moving body. carry, field, flow2 unchanged"""
import sys, json, time, math, numpy as np, scipy.special as sp, leanb as L, field as Fd, carry as Ca
a = dict(test='turn', hc='.125', spread='.001', dt='.1', n='50', laws='quad,mix,share,point', scene='mov', th='.1', nq='6', dgap='.15', low='0', top='1')
def tophat(d, r, s):
    """top hat of radius r after spreading of variance s a direction, at distance d"""
    g, w = np.polynomial.legendre.leggauss(400); q = (g+1)*r/2; w = w*r/2; return (sp.ive(0, d[:, None]*q/s)*np.exp(-(d[:, None]-q)**2/(2*s))*q/s)@w
def node(f0, X0, box, hc):
    (x0, y0), (x1, y1) = box; nx, ny = int(math.ceil((x1-x0)/hc)), int(math.ceil((y1-y0)/hc)); N = np.stack(np.meshgrid(x0+np.arange(nx+1)*hc, y0+np.arange(ny+1)*hc, indexing='ij'), 2).reshape(-1, 2); val = f0(X0(N)).reshape(nx+1, ny+1)
    def f(X): I = np.clip(np.floor((X-[x0, y0])/hc).astype(int), 0, [nx-1, ny-1]); t = (X-[x0, y0])/hc-I; A, B = I.T; x, y = t.T; return (1-x)*(1-y)*val[A, B]+x*(1-y)*val[A+1, B]+(1-x)*y*val[A, B+1]+x*y*val[A+1, B+1]
    return f
def turn(out):
    hc, D, dt, n = float(a['hc']), float(a['spread']), float(a['dt']), int(a['n']); t = 2*np.pi*np.arange(100)/100; R = 2.*np.stack([np.cos(t), np.sin(t)], 1); al = 2*np.pi/50; w = 2*math.tan(al/2)/dt; u = lambda X: w*np.stack([-X[:, 1], X[:, 0]], 1); G = Fd.Field([R], hc, (.013, .027), int(a['nq'])); lo, hi = float(a['low']), float(a['top']); c0 = lambda X: lo+(hi-lo)*(np.hypot(X[:, 0]-1, X[:, 1]) < .5); A = float(G.W.sum()); b0 = lo*A; X0 = Ca.foot(G.X, u, dt)[0]; back = lambda X: Ca.foot(X, u, dt)[0]
    res = dict(args=a, rows=[]); m0 = float(G.W@c0(G.X))
    for law in a['laws'].split(','):
        st = c0; its = []; t0 = time.time()
        for i in range(1, n+1):
            if law == 'point': st = node(st, back, ((-2.1, -2.1), (2.1, 2.1)), hc); it = 0
            else: p, it, ps, ch = G.step(law, Ca.carry(dict(kind='mass', read=st), X0), dt, D); st = G.value(law, p)
            its.append(it)
            if i in (1, 2, 5, 10, 25, 50, n):
                v = st(G.X); q = i*al; o = np.array([math.cos(q), math.sin(q)]); ex = lo+(hi-lo)*tophat(np.hypot(*(G.X-o).T), .5, 2*D*i*dt); m = float(G.W@v); y = v-lo; my = float(G.W@y); mc = G.W@(G.X*y[:, None])/my; var = float(G.W@(((G.X-mc)**2).sum(1)*y))/my/2; my0 = m0-b0; r = dict(law=law, i=i, total=m/m0-1, lo=float(v.min()), hi=float(v.max()), off=float(G.W@np.abs(v-ex))/my0, spreadmore=(var-.0625-2*D*i*dt)/(2*i*dt), place=float(np.hypot(*(mc-o))), peak=float(st(o[None])[0]), expeak=lo+(hi-lo)*float(tophat(np.zeros(1), .5, 2*D*i*dt)[0]), it=float(np.mean(its)), itmax=int(max(its)), n=int(G.n[0]*G.n[1]), sec=time.time()-t0); res['rows'].append(r); print({k: (float('%.3g' % z) if isinstance(z, float) else z) for k, z in r.items()}, flush=True); json.dump(res, open(out, 'w'))
def layer(out):
    import flow2, flow as Fl
    hc, D, dt, th = float(a['hc']), float(a['spread']), float(a['dt']), float(a['th']); dg = float(a['dgap']); sc = Fl.Z.scene(a['scene'], 100.); T = float(sc['T']); b = sc['bodies'][0]; sh = np.array(b['shape']); room = np.array(sc['room'], float); poly = lambda q: sh@Fl.R_(q[2])+q[:2]; t0 = time.time(); rows, maps = flow2.run(None, False, scene=a['scene'], rho='100', dt=a['dt'], T=str(T)); print('flows', round(time.time()-t0), flush=True)
    def far(X, P): Q = np.roll(P, -1, 0); d = Q-P; s = np.clip(np.einsum('nkd,kd->nk', X[:, None]-P, d)/(d**2).sum(1), 0, 1); return np.hypot(*(X[:, None]-P-s[:, :, None]*d).transpose(2, 0, 1)).min(1)
    def back(X, m):
        for G, T_ in m[::-1]: X = Ca.foot(X, G, T_)[0]
        return X
    q = Fl.Z.pose(b, 0.); P0 = poly(q); c0 = lambda X: 1.*(far(X, P0) < th); fine = Fd.Field([room, P0], .0625, (0., 0.), 6); m0 = float(fine.W@c0(fine.X)); res = dict(args=a, rows=[], m0=m0); st = {k: c0 for k in a['laws'].split(',') if k != 'point'}
    for i, (q, m) in enumerate(maps):
        G = Fd.Field([room, poly(q)], hc, (0., 0.), int(a['nq'])); X0 = back(G.X, m); bad = int((L.inpoly(X0, P0 if i == 0 else poly(maps[i-1][0])) | ~L.inpoly(X0, room)).sum()); d = far(G.X, poly(q)); gap = (G.X[:, 1] < poly(q)[:, 1].min()) & (np.abs(G.X[:, 0]-q[0]) < .7)
        for law in st:
            c = Ca.carry(dict(kind='mass', read=st[law]), X0); got = float(G.W@c); p, it, ps, ch = G.step(law, c, dt, D); st[law] = G.value(law, p); v = st[law](G.X)
            r = dict(law=law, t=(i+1)*dt, total=float(G.W@v)/m0-1, solve=float(G.W@v)/got-1, lo=float(v.min()), hi=float(v.max()), near=float(G.W[d < dg]@v[d < dg])/m0, gap=float(G.W[gap]@v[gap])/m0, it=it, bad=bad, n=int(G.n[0]*G.n[1])); res['rows'].append(r); print({k: (float('%.4g' % z) if isinstance(z, float) else z) for k, z in r.items()}, flush=True)
        json.dump(res, open(out, 'w'))
    G = Fd.Field([room, poly(q)], .0625, (0., 0.), 6); X = G.X; d = far(X, poly(q)); gap = (X[:, 1] < poly(q)[:, 1].min()) & (np.abs(X[:, 0]-q[0]) < .7); X1 = X
    for q_, m in maps[::-1]: X1 = back(X1, m)
    v = c0(X1); res['nospread'] = dict(total=float(G.W@v)/m0-1, near=float(G.W[d < dg]@v[d < dg])/m0, gap=float(G.W[gap]@v[gap])/m0); print('no spreading, all matter traced back', res['nospread']); res['off'] = {k: float(G.W@np.abs(st[k](X)-v))/m0 for k in st}; print('off', res['off']); json.dump(res, open(out, 'w'))
if __name__ == '__main__': a.update(z.split('=') for z in sys.argv[2:]); (turn if a['test'] == 'turn' else layer)(sys.argv[1])

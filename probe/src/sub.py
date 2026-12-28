"""Dissolved stuff carried by the flow round a moving box; the flow carries its own momentum (flow.py). python sub.py OUT scene=lea rho=100 dt=.1 hc=.25 spread=.01 laws=quad,mix,share,point"""
import sys, json, time, math, numpy as np, leanb as L, field as Fd, carry as Ca, flow as Fl
a = dict(scene='mov', rho='100', dt='.1', T='', hc='.25', laws='quad,mix,share,point', spread='.01', low='0', cut='1.9', blur='0', nq='6', rule='frozen')
def feet(a, T):
    """places at the ends of the steps, and where matter at X stood a step ago"""
    k = dict(scene=a['scene'], rho=a['rho'], dt=a['dt'], T=str(T))
    if a['rule'] == 'frozen': import frul; frul.HOOK.clear(); frul.run('/tmp/fz.json', k); return [dict(q=q[0].tolist()) for q, f in frul.HOOK], [f for q, f in frul.HOOK]
    import flow2; r, m = flow2.run(None, False, e=a.get('e', '.25'), **k)
    def back(X, m):
        for G, T_ in m[::-1]: X = Ca.foot(X, G, T_)[0]
        return X
    return r, [lambda X, m=m_: back(X, m) for q, m_ in m]
def main(out, kw):
    a.update(kw); dt, hc, D, low, bl, cut = (float(a[k]) for k in ('dt', 'hc', 'spread', 'low', 'blur', 'cut')); sc = Fl.Z.scene(a['scene'], 1.); T = float(a['T'] or sc['T']); t0 = time.time(); rows, U = feet(a, T); print('flows', round(time.time()-t0), 's', flush=True)
    b = sc['bodies'][0]; sh = np.array(b['shape']); room = np.array(sc['room'], float); poly = lambda q: sh@Fl.R_(q[2])+q[:2]; q = Fl.Z.pose(b, 0.); prof = (lambda X: 1.*(X[:, 1] > cut)) if not bl else (lambda X: .5*(1+np.tanh((X[:, 1]-cut)/bl))); c0 = lambda X: low+(1-low)*prof(X)
    laws = a['laws'].split(','); res = dict(args=dict(a), rows={k: [] for k in laws}); F = Fd.Field([room, poly(q)], hc, (0., 0.), int(a['nq'])); tot0 = float(F.W@c0(F.X)); vol = float(F.W.sum()); st = {k: c0 for k in laws}; nx, ny = int(round(5/hc)), int(round(4/hc))
    Zg = np.stack(np.meshgrid((np.arange(100)+.5)*.05, (np.arange(80)+.5)*.05, indexing='ij'), 2).reshape(-1, 2)
    for i, u in enumerate(U):
        qo, q = q, np.array(rows[i]['q']); G = Fd.Field([room, poly(q)], hc, (0., 0.), int(a['nq'])); X0 = u(G.X); inb = L.inpoly(X0, poly(qo)); bad = int((inb | ~L.inpoly(X0, room)).sum()); Pq = poly(qo); deep = float(np.min([np.min([L._pq(*x, *p1, *p2) for p1, p2 in zip(Pq, np.roll(Pq, -1, 0))]) for x in X0[inb]]+[9.])) if 0 else float(max([min(L._pq(*x, *p1, *p2) for p1, p2 in zip(Pq, np.roll(Pq, -1, 0))) for x in X0[inb]] or [0.])); print('feet in the old box', int(inb.sum()), 'of', len(X0), 'deepest %.1e' % deep)
        for law in laws:
            tf = None
            if law == 'point':                                                 # control: node values read at their feet, straight-line functions
                N = np.stack(np.meshgrid(np.arange(nx+1)*hc, np.arange(ny+1)*hc, indexing='ij'), 2).reshape(-1, 2); val = st[law](np.clip(u(np.clip(N, 1e-6, [5-1e-6, 4-1e-6])), 0, [5, 4])).reshape(nx+1, ny+1)
                def f(X, val=val): I = np.clip(np.floor(X/hc).astype(int), 0, [nx-1, ny-1]); t = X/hc-I; A, B = I.T; x, y = t.T; return (1-x)*(1-y)*val[A, B]+x*(1-y)*val[A+1, B]+(1-x)*y*val[A, B+1]+x*y*val[A+1, B+1]
                st[law] = f; it, ps, ch = 0, 0, 0.
            else: c = Ca.carry(dict(kind='mass', read=st[law]), X0); tf = float(G.W@c); p, it, ps, ch = G.step(law, c, dt, D); st[law] = G.value(law, p)
            v = st[law](G.X); o = np.maximum(low-v, 0)+np.maximum(v-1, 0); r = dict(t=(i+1)*dt, total=(float(G.W@v)-tot0)/tot0, solve=None if tf is None else (float(G.W@v)-tf)/tot0, lo=float(v.min()), hi=float(v.max()), out=float(G.W[o > 1e-9].sum()/vol), it=it, passes=ps, ch=ch, bad=bad); res['rows'][law].append(r)
            print('%.2f %-6s total %+.1e (solve %+.0e) range %+.4f %.4f outside %.3f it %d/%d ch %.0e bad %d' % (r['t'], law, r['total'], r['solve'] or 0, r['lo'], r['hi'], r['out'], it, ps, ch, bad), round(time.time()-t0), 's', flush=True)
    ins = ~L.inpoly(Zg, poly(q)); res['grid'] = {k: np.where(ins, st[k](Zg), 0).round(5).tolist() for k in laws}; 
    X1 = Zg[ins]                                                               # exact carrying without spreading: feet all the way back
    for i in range(len(U))[::-1]: X1 = U[i](X1)
    g = np.zeros(len(Zg)); g[ins] = c0(X1); res['back'] = g.round(5).tolist(); res['off'] = {k: float(np.abs(np.array(res['grid'][k])-g).mean()/g.mean()) for k in laws}; print('off from no-spreading truth', res['off']); json.dump(res, open(out, 'w'))
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

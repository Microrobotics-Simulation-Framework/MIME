"""Smallest test: stuff in a gap that closes and opens, big steps. python gap.py OUT scene=close|pass n=2 map=M|P|E hc=.25 laws=quad,share,mix start=disc,smooth,even"""
import balance as Ba, sys, json, time, math, numpy as np, leanb as L, field as Fd, carry as Ca, pull, path, flow as Fl
a = dict(scene='close', n='2', map='P', hc='.25', laws='quad,share,mix', start='disc,smooth,even', spread='.001', nq='6', tol='1e-4', sub='4', g0='.3', g1='.02', fq='12', begin='0', bal='2', trace='0')
ROOM = np.array([[0, 0], [5, 0], [5, 4], [0, 4.]]); box = lambda x, y: np.array([[-x/2, -y/2], [x/2, -y/2], [x/2, y/2], [-x/2, y/2]])
def scene(s, n):
    """shapes, places at the ends of the steps (steps, bodies, 3), a step's time"""
    if s == 'close': g0, g1 = float(a['g0']), float(a['g1']); g = g0*(g1/g0)**(np.arange(n+1)/n); g = np.r_[g, g[-2::-1]]; return [box(1.5, 1.)], np.array([[[2.6, .5+z, 0.]] for z in g]), 1./n, np.array([1.85, .15])
    if s == 'tilt': g0, g1 = float(a['g0']), float(a['g1']); g = g0*(g1/g0)**(np.arange(n+1)/n); g = np.r_[g, g[-2::-1]]; t = .2; low = .75*math.sin(t)+.5*math.cos(t); return [box(1.5, 1.)], np.array([[[2.6, low+z, t]] for z in g]), 1./n, np.array([1.85, .25])
    x = np.linspace(-.9, .9, n+1); return [box(1., .8), box(1., .8)], np.array([[[2.5+z, 1.575, 0.], [2.5-z, 2.425, 0.]] for z in x]), 2./n, np.array([2.5, 2.])
def main(out, kw):
    a.update(kw); n, hc, D, nq = int(a['n']), float(a['hc']), float(a['spread']), int(a['nq']); sh, Q, dt, c = scene(a['scene'], n); nb = len(sh); poly = lambda q: [ROOM]+[s@Fl.R_(p[2])+p[:2] for s, p in zip(sh, q)]; t0 = time.time(); off = np.array([.37, .21])
    S0 = dict(disc=lambda X: 1.*(np.hypot(*(X-c).T) < .5), smooth=lambda X: .5+.3*np.sin(1.3*X[:, 0]+.4)*np.cos(1.7*X[:, 1]), even=lambda X: .5+0*X[:, 0]); rng = dict(disc=(0, 1), smooth=(.2, .8), even=(.5, .5))
    keys = [(s, l) for s in a['start'].split(',') for l in a['laws'].split(',')]; st = {k: S0[k[0]] for k in keys}; F = Fd.Field(poly(Q[0]), hc, (0., 0.), nq); tot = {k: float(F.W@S0[k[0]](F.X)) for k in keys}; res = dict(args=dict(a), rows=[]); trail = []
    if a['begin'] == '1':                                                      # the start is put on the stuff's own functions, no spreading: from here on nothing is ever read that a solve did not hand back
        for k in keys: p, it, ps, ch = F.step(k[1], S0[k[0]](F.X), dt, 1e-6*D if k[1] != 'quad' else 0., trace=1.); st[k] = F.value(k[1], p); v = st[k](F.X); t_ = float(F.W@v); print('start', k, 'total against the given one %.1e, range %.3g %.3g, solves %d' % (t_/tot[k]-1, v.min(), v.max(), it), flush=True); tot[k] = t_
    old = F, F.W.copy(), {k: st[k](F.X) for k in keys}
    for i in range(len(Q)-1):
        q0, q1 = Q[i], Q[i+1]; qm = .5*(q0+q1); V = (q1-q0)/dt; S = L.Space(poly(qm), qm[:, :2], off, 1., 0., nq=int(a['fq'])); C = S.solve(V.reshape(-1, 1))[0][:, 0]; ta = time.time(); G = Fd.Field(poly(q1), hc, (0., 0.), nq); u = L.old(S, C, V); info = {}
        if a['map'] == 'P': g = pull.pulled(S, C, qm, sh); fl = lambda X, t, g=g, q0=q0, V=V: g(X, q0+t*V, V); foot = lambda X, fl=fl, q0=q0, V=V: path.follow(X, fl, dt, 0., path.own(lambda t: poly(q0+t*V)), float(a['tol'])); X0 = foot(G.X); info = dict(level=path.follow.level, looks=path.follow.looks/len(G.X), half=float(np.median(path.follow.per)), most=float(path.follow.per.max()), heavy=float(np.average(path.follow.per, weights=G.W)), bad=int(g.gone)); W = G.W; B = G.B[0]
        elif a['map'] == 'S':                                                      # control: the frozen middle map in sub smaller steps, each through the in-between flow of its own middle
            g = pull.pulled(S, C, qm, sh); m = int(a['sub']); cnt = [0]
            def foot(X, g=g, q0=q0, V=V, cnt=cnt):
                for z in range(m)[::-1]:
                    def um(Y, t=(z+.5)*dt/m): cnt[0] += len(Y); return g(Y, q0+t*V, V)
                    X = Ca.foot(X, um, dt/m)[0]
                return X
            X0 = foot(G.X); W = G.W; B = G.B[0]; info = dict(looks=cnt[0]/len(G.X), bad=int(sum((L.inpoly(X0, p) != (j == 0)).sum() for j, p in enumerate(poly(q0)))))
        elif a['map'] == 'M': foot = lambda X, u=u: Ca.foot(X, u, dt)[0]; X0 = foot(G.X); W = G.W; B = G.B[0]; info = dict(bad=int(sum((L.inpoly(X0, p) != (j == 0)).sum() for j, p in enumerate(poly(q0)))))
        else:                                                                      # E: pieces stand at the middle place, both ends given
            Fm = Fd.Field(poly(qm), hc, (0., 0.), nq); um = u(Fm.X); dA = dt*dt/4*np.linalg.det(Fl.slopes(u, Fm.X)); X0 = Fm.X-dt/2*um; X1 = Fm.X+dt/2*um; W = Fm.W*(1+dA); B = G.rows(X1)[0]; foot = None; info = dict(neg=int((W < 0).sum()), bad=int(sum((L.inpoly(X1, p) != (j == 0)).sum() for j, p in enumerate(poly(q1)))))
        trail.append(foot); tm = time.time()-ta; ws = {}; N0 = old[0].rows(X0)[0]
        for k in keys:
            s, law = k; cf = Ca.carry(dict(kind='mass', read=st[k]), X0)
            try:
                if a['map'] == 'E': p, it, ps, ch = step2(G, law, cf, W, B, dt, D)
                elif a['bal'] != '0': N_ = old[0].B[0] if a['bal'] == '1' else np.ones((len(old[0].W), 1)); w, big = Ba.two(G.W, cf, old[1][k] if isinstance(old[1], dict) else old[1], old[2][k]) if a['bal'] == '2' else (lambda z: (z[0], z[2]))(Ba.balance(G.W, G.B[0], N0, [cf], N_, old[1][k] if isinstance(old[1], dict) else old[1], [old[2][k]])); info.update(big=big); W = ws[k] = w; p, it, ps, ch = G.step(law, cf, dt, D, W=w, trace=float(a['trace']))
                else: p, it, ps, ch = G.step(law, cf, dt, D, trace=float(a['trace']))
            except Exception as e: print(k, 'STOP', e); st[k] = None; keys = [z for z in keys if z != k]; continue
            st[k] = G.value(law, p); v = st[k](G.X); lo, hi = rng[s]; r = dict(i=i+1, start=s, law=law, total=float(W@v if a['map'] != 'E' else G.W@v)/tot[k]-1, plain=float(G.W@v)/tot[k]-1, feet=float(W@cf)/tot[k]-1, lo=float(v.min()), hi=float(v.max()), out=float(max(lo-v.min(), v.max()-hi)), it=it, npt=len(G.X), n=S.n, **info); res['rows'].append(r); print(' '.join('%s %s' % (z, '%.3g' % w if isinstance(w, float) else w) for z, w in r.items()), '| %.0f s, map %.0f' % (time.time()-t0, tm), flush=True)
        old = G, ws or G.W, {k: st[k](G.X) for k in keys}; json.dump(res, open(out, 'w'))
    Z = np.stack(np.meshgrid(np.arange(.025, 5, .05), np.arange(.025, 4, .05), indexing='ij'), 2).reshape(-1, 2); inn = np.all([L.inpoly(Z, p) == (j == 0) for j, p in enumerate(poly(Q[-1]))], 0); res['grid'] = {'/'.join(k): np.where(inn, st[k](Z), 0).round(4).tolist() for k in keys}
    if a['map'] != 'E':                                     # matter traced all the way back, no spreading, never re-read
        X = G.X
        for f in trail[::-1]: X = f(X)
        d = {}
        for k in keys: z = S0[k[0]](X); m = tot[k]; d['/'.join(k)] = [float(G.W@np.abs(st[k](G.X)-z))/m, float(G.W@z)/m-1]
        res['off'] = d; print('distance from all traced back, its own total:', d); json.dump(res, open(out, 'w'))
def step2(G, law, c, W, B, T, D):
    """as Field.step, right side from pieces laid down elsewhere"""
    b = B.T@(W*c); k = G.B[0]; import types; H = types.SimpleNamespace(**G.__dict__)
    class V(np.ndarray): pass
    # the step only needs N^T (W c): hand it a c with the same moments (least squares), exact in the sums
    import scipy.sparse as sp, scipy.sparse.linalg as sla
    M = (k.T@k.multiply(G.W[:, None])).tocsc(); d = M.diagonal(); act = np.flatnonzero(d > 1e-14*d.max()); q = np.zeros(len(b)); z = 1/np.sqrt(d[act]); A = sp.diags(z)@M[act][:, act]@sp.diags(z); q[act] = z*sla.spsolve((A+1e-13*sp.eye(len(act))).tocsc(), z*b[act]); return G.step(law, k@q, T, D)
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

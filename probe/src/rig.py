"""Rigid bodies, told or free, through any form: time rule of R7CRR (two solves a step, e = 1/4), carrying flow of march.py.
python rig.py OUT scene=rnd_r0_st rho=1000 dt=.05 form=str h=1 look=0 [loff=0,0] ..."""
import sys, json, time, math, numpy as np, scenes as Z, march as W
a = dict(scene='str', rho='100', dt='.05', e='.25', form='str', h='1', look='0', n='', trace='moved', t0='0', start='')          # trace=still: control, old speed read where it stands
class Start(W.Flow):
    """an outside flow given on triangles"""
    def __init__(s, fld, *z): s.fld = fld; super().__init__(1, None, *z)
    def raw(s, X): return s.fld(X)
def run(out, kw):
    o = {k: v for k, v in kw.items() if k not in a}; a.update({k: v for k, v in kw.items() if k in a}); opt = {k: tuple(map(float, v.split(','))) if ',' in v else int(v) if k in ('depth', 'nq', 'ramps', 'cap') else float(v) for k, v in o.items()}
    rho, dt, e, h, look = (float(a[k]) for k in ('rho', 'dt', 'e', 'h', 'look')); sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B); room = np.array(sc['room'], float).max(0); g1, g2 = (1-e)*dt/2, e*dt; t_ = float(a['t0']); n = int(a['n'] or round((sc['T']-t_)/dt))
    sh = [np.array(b['shape'], float) for b in B]; free = np.array([bool(b.get('free')) for b in B]); fr = np.repeat(free, 3); load = np.zeros(3*nb); rb = np.array([b.get('rb', 0.) if f else 0. for b, f in zip(B, free)])
    for i, b in enumerate(B):
        if free[i]: load[3*i:3*i+3] = b['load']
    AI = []
    for p in sh: q = np.roll(p, -1, 0); c = p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]; AI.append((c.sum()/2, (c*((p**2).sum(1)+(p*q).sum(1)+(q**2).sum(1))).sum()/12))
    poly = lambda q: [s@W.rot(p[2]).T+p[:2] for s, p in zip(sh, q)]
    def solve(q, g, w, told):
        al = rho/g if g else 0.; P = poly(q); f = W.FORMS[a['form']]([dict(poly=p, mu=None, th=z[2]) for p, z in zip(P, q)], room, al, h, look, **opt); x, tg = f.x, f.tag
        def loads(x, t):
            r = []
            for i in range(nb):
                m = (t == i)*1.; y = x-q[i, :2]
                r += [np.stack([m/AI[i][0], 0*m], 1), np.stack([0*m, m/AI[i][0]], 1), np.stack([-y[:, 1], y[:, 0]], 1)*(m/AI[i][1])[:, None]]
            return r
        als = np.r_[rb*al, al]; mu = np.r_[np.zeros(nb), 1.]; ws = None if w is None or not g else W.pmap(w, x, 1500); C, F, inf = W.minimum(f, als, mu, ws, loads); G = F[:, 1:].T@C[:, 1:]; b = F[:, 1:].T@C[:, 0]; lam = np.zeros(3*nb); lam[fr] = load[fr]; t = ~fr
        if t.any(): lam[t] = np.linalg.solve(G[np.ix_(t, t)], told[t]-b[t]-G[np.ix_(t, fr)]@lam[fr])
        U = b+G@lam; c = C[:, 0]+C[:, 1:]@lam; r = 0.; K = Kw = 0.
        for q_ in np.array_split(np.arange(len(x)), max(1, len(x)//8000)): R = f.rows(x[q_]); u = np.stack([R[0]@c, R[1]@c], 1); w_ = f.wt[q_]; m = tg[q_] < 0; r += (w_*m*(2*(R[2]@c)**2+2*(R[5]@c)**2+(R[3]@c+R[4]@c)**2)).sum(); K += .5*rho*(w_*m*(u**2).sum(1)).sum(); Kw += 0 if ws is None else .5*rho*(w_*m*(ws[q_]**2).sum(1)).sum()
        return W.Flow(f, c, q, U, P, np.ones(nb, bool), room), U, -lam, dict(inf, pts=len(x), D=r, K=K, Kw=Kw)
    q0 = np.array([Z.pose(b, 0.) if 'law' in b else [*b['c'], b['th']] for b in B], float); told = lambda t: np.array([Z.rate(b, t) if 'law' in b else [0, 0, 0] for b in B], float).ravel(); pos = lambda t, q: np.array([Z.pose(b, t) if 'law' in b else p for b, p in zip(B, q)])
    U0 = np.array([b['V'] for b in B], float).ravel() if sc['start'] == 'slow' else np.zeros(3*nb); t0 = time.time()
    if sc['start'] == 'slow':                      # slow flow of these speeds, all bodies held to them
        keep = fr.copy(); fr[:] = False; F0, _, _, i0 = solve(q0, 0, None, U0); fr[:] = keep
    else: F0 = W.Flow(None, None, q0, U0, poly(q0), np.ones(nb, bool), room); i0 = {}      # before the start: nothing moves
    if t_: import scene8; fld = scene8.Field(a['start']); q0 = pos(t_, q0); U0 = told(t_); F0 = Start(fld, q0, U0, poly(q0), np.ones(nb, bool), room)
    res = dict(args=dict(a, **o), rows=[]); print(i0, flush=True)
    for i in range(1, n+1):
        t = t_+(i-1)*dt; U0m = U0.reshape(-1, 3); q1 = np.where(free[:, None], q0+g1*U0m, pos(t+g1, q0)); V1 = (q1-q0)/g1; at0 = F0.at; mv0 = lambda X, tau: F0.moved(X, q0+tau*V1, V1)
        w1 = (lambda X: at0(W.ride(X, mv0, g1, g1))) if a['trace'] == 'moved' else at0; F1, U1, f1, s1 = solve(q1, g1, w1, told(t+g1)); Ur = 2*U1-U0; G = g1+g2; q2 = np.where(free[:, None], q1+G*Ur.reshape(-1, 3), pos(t+dt, q1)); V2 = (q2-q1)/G
        mid = lambda X, tau: 2*F1.moved(X, q1+tau*V2, V2)-F0.moved(X, q1+tau*V2, V2)
        def w2(X): Y = W.ride(X, mid, G, G) if a['trace'] == 'moved' else X; return 2*F1.at(Y)-w1(Y)
        F2, U2, f2, s2 = solve(q2, g2, w2, told(t+dt)); Fm = (1-e)*f1+e*f2; res['rows'].append(dict(t=t+dt, q=q2.tolist(), U=U2.reshape(-1, 3).tolist(), F1=f1.tolist(), F2=f2.tolist(), Fm=Fm.tolist(), s1=s1, s2=s2)); F0, U0, q0 = F2, U2, q2
        print('%.4f' % (t+dt), 'F1', np.round(f1, 2), 'F2', np.round(f2, 2), 'Fm', np.round(Fm, 3), 'U', np.round(U2, 4), 'n', s2['n'], 'pts', s2['pts'], 'up', s1['up'], s2['up'], 'K %.4g Kw %.4g' % (s2['K'], s2['Kw']), round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

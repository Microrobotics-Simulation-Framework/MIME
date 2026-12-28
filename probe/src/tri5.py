"""Bodies in viscous fluid (viscosity 1), plane, lean form (leanb.py, pull.py unchanged). A step is a row of pieces: any number of mirrored pieces 'M' and a plain piece 'B' at the end.
python tri.py OUT scene=str rho=100 dt=.05 p=M.45,M.45,B.1      (p=M.75,B.25 is the two-solve rule)
Piece of length a (share of the step): M: solve at its middle, length a/2, then the old speed for what follows is 2 u - w. B: solve at its end, length a, u goes on.
Matter and free bodies go from solve to solve with the flow (speed) that follows the last solve. Force of the step = sum of share x force of the solve: the mean over the step."""
import sys, json, time, math, itertools, numpy as np, leanb as L, scenes as Z
from pull import pulled
import path
a = dict(map='path', tr='1e-4', scene='str', rho='100', dt='.1', p='B.05,M.45,M.45,B.05', h='1', nq='12', reach='2', off='.37,.21', T='', shift='0,0', every='4')
def run(out, kw):
    a.update(kw); rho, dt, h = (float(a[k]) for k in ('rho', 'dt', 'h')); off = np.array([float(v) for v in a['off'].split(',')]); sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B); n = int(round(float(a['T'] or sc['T'])/dt)); sf = np.r_[[float(v) for v in a['shift'].split(',')], 0]
    P = [(s[0], float(s[1:])*dt) for s in a['p'].split(',')]; assert abs(sum(l for _, l in P)-dt) < 1e-9 and P[-1][0] == 'B'; G = [l/2 if k == 'M' else l for k, l in P]; D = [G[0]]+[P[i][1]-G[i]+G[i+1] for i in range(len(P)-1)]          # solve lengths; ways from solve to solve
    room = np.array(sc['room'], float) if sc['room'][0] != 'disc' else L.ring(sc['room'][1:3], sc['room'][3]); sh = [np.array(b['shape'], float) if b['shape'][0] != 'disc' else L.ring((0, 0), b['shape'][1]) for b in B]; free = np.array([bool(b.get('free')) for b in B]); fr = np.repeat(free, 3); Mb = np.zeros((3*nb, 3*nb)); load = np.zeros(3*nb)
    for i, b in enumerate(B):
        if free[i]: Mb[3*i:3*i+3, 3*i:3*i+3] = Z.mass(b, rho); load[3*i:3*i+3] = b['load']
    Ls = L.lengths(h, rho/max(G)); opt = dict(nq=int(a['nq']), reach=float(a['reach']), Ls=Ls)
    space = lambda q, A, w: L.Space([room]+[s@np.array([[math.cos(p[2]), math.sin(p[2])], [-math.sin(p[2]), math.cos(p[2])]])+p[:2] for s, p in zip(sh, q)], q[:, :2], off, h, A, w=w, **opt)
    cnt = [0, 0]
    def back(X, f, g):                                # scorer: the frozen paths in place of one 4-stage look
        if a['map'] != 'path': k1 = f(X, g); k2 = f(X-g/2*k1, g/2); k3 = f(X-g/2*k2, g/2); k4 = f(X-g*k3, 0.); return X-g/6*(k1+2*k2+2*k3+k4)
        Y = path.follow(X, f, g, 0., f.own, float(a['tr'])); cnt[0] += path.follow.looks; cnt[1] += len(X); return Y
    def solve(S, g, ub, told):
        x, F = S.solve(np.eye(3*nb)); y, f0 = S.solve(np.zeros((3*nb, 1)), 1.); f0 = f0[:, 0]; U = told.copy()
        if fr.any(): U[fr] = np.linalg.solve(F[np.ix_(fr, fr)]+Mb[np.ix_(fr, fr)]/g, (Mb@ub/g+load-f0-F[:, ~fr]@U[~fr])[fr])
        C = x@U+y[:, 0]; q = dict(D=float(C@(S.K@C)), K=0., Kw=0., m=0.)
        if S.M is not None: q.update(K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
        return U, C, F@U+f0, q
    told = lambda t: np.array([Z.rate(b, t) if 'law' in b else [0, 0, 0] for b in B], float).ravel(); pos = lambda t, q: np.array([Z.pose(b, t)+sf if 'law' in b else p for b, p in zip(B, q)])
    q = np.array([Z.pose(b, 0.) if 'law' in b else [*b['c'], b['th']] for b in B])+sf; U = np.array([b['V'] for b in B], float).ravel() if sc['start'] == 'slow' else np.zeros(3*nb); t0 = time.time(); S = space(q, 0., None); C = S.solve(U.reshape(-1, 1))[0][:, 0]
    if rho: S = space(q, rho/dt, None)
    K = .5*dt*float(C@(S.M@C)) if rho else 0.; Kb = .5*float(U@Mb@U); E0 = K+Kb or 1.; res = dict(args=dict(a), rows=[], K0=K, Kb0=Kb, Ls=Ls.tolist()); solves = 0
    for i in range(1, n+1):
        t = (i-1)*dt; Fm = np.zeros(3*nb); rub = work = lost = 0.; T = []; Kf, Kb_ = K, Kb; fl = [(1., pulled(S, C, q, sh))]; W = U; w = L.old(S, C, U.reshape(-1, 3)); Kr = K; Fs = []        # fl: the flow that goes on, W the same for the bodies, w its speeds
        for (k, l), g, d in zip(P, G, D):
            t += d; q_ = np.where(free[:, None], q+d*W.reshape(-1, 3), pos(t, q)); V = (q_-q)/d
            f = lambda X, tau, fl=fl, q=q, V=V: sum(c*z(X, q+tau*V, V) for c, z in fl)
            f.own = path.own(lambda t, q=q, V=V: [room]+[s@np.array([[math.cos(p[2]), math.sin(p[2])], [-math.sin(p[2]), math.cos(p[2])]])+p[:2] for s, p in zip(sh, q+t*V)])
            wo = lambda X, f=f, w=w, d=d: w(back(X, f, d)); q = q_; S = space(q, rho/g, wo if rho else None); U, C, F, s = solve(S, g, W, told(t)); solves += 1
            T.append(s['Kw']-Kr); rub += l*s['D']; work += l*float(load@U)+l*float((F*~fr)@U); Fm += l/dt*F; Fs.append((-F).tolist())
            if k == 'M': u = L.old(S, C, U.reshape(-1, 3)); w = lambda X, u=u, wo=wo: 2*u(X)-wo(X); fl = [(2., pulled(S, C, q, sh))]+[(-c, z) for c, z in fl]; W = 2*U-W; Kr = 4*s['K']-2*s['m']+s['Kw']
            else: du = (U-W)*fr; lost += s['K']+s['Kw']-s['m']+.5*float(du@Mb@du); w = L.old(S, C, U.reshape(-1, 3)); fl = [(1., pulled(S, C, q, sh))]; W = U; Kr = s['K']
        K = s['K']; Kb = .5*float(U@Mb@U); dE = K+Kb-Kf-Kb_
        res['rows'].append(dict(t=i*dt, q=q.tolist(), U=U.reshape(-1, 3).tolist(), Fm=(-Fm).tolist(), Fs=Fs, K=K, Kb=Kb, dE=dE, T=T, rub=rub, lost=lost, work=work, gain=(dE-work+rub)/E0, n=S.n, npt=S.npt, sec=time.time()-t0, solves=solves, looks=cnt[0]/max(cnt[1], 1)))
        if i % int(a['every']) == 0 or i in (1, n): print('%.4f' % (i*dt), 'Fm', np.round(-Fm, 3), 'U', np.round(U, 4), 'E %.5f gain %+.1e T %+.1e lost %.1e' % ((K+Kb)/E0, res['rows'][-1]['gain'], sum(T)/E0, lost/E0), round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
    json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=', 1) for z in sys.argv[2:]))

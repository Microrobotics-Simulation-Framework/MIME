"""Bodies in viscous fluid (viscosity 1), plane, lean form (leanb.py, unchanged); step rules that differ only in what the solve is told as old speed.
python rul.py OUT scene=str rho=100 dt=.05 rule=E e=.0625 h=1 ...      (scenes: scenes.py of the reference seat)
rule S: old flow stands (round 6). R: old speed read at x - dt u_old(x), old arrangement (r4tron). E: carried, share e of the step in a plain solve; e=1 one solve (rule B).
trace=pull: carrying flow by pull-back (pull.py); trace=num: same numbers, bodies moved on (round 6; false).
rule D: two-step backward difference, one solve, first step by an e-step of share d0 (d0=0: from rest, still fluid stands for the step before); both old flows read where the matter came from.
corr=1: second share carried by 2 x middle - start (place right to second order); corr=0: by the middle flow.
cov=1 (rule E): the old speed is carried as circulation, w(x) = (dY/dx)^T u_old(Y(x)), Y = where the matter came from (fd: width of the difference that gives dY/dx)."""
import sys, json, time, math, copy, numpy as np, scipy.linalg as sl, leanb as L, scenes as Z
import pull
pulled = pull.pulled
a = dict(scene='str', rho='100', dt='.05', rule='E', e='.25', corr='1', h='1', nq='12', reach='2', sub='1', off='.37,.21', T='', n='', lm='', trace='pull', d0='.0625', shift='0,0', every='4', nk='3', gs='1', ct='0', cap='.0625', ratio='4', stages='4', nat='1', twin='', keep='', tw='0', look='room', bh='1', lad='', lr='4', at='edge', fac='1', lsm='1', ridge='1e-13', minq='4', cov='0', fd='1e-6', one='0')
def run(out, kw):
    global pulled; a.update(kw); L.MINQ = int(a['minq']); pulled = pull.pulled; rho, dt, e, h = (float(a[k]) for k in ('rho', 'dt', 'e', 'h')); rule, corr, sub = a['rule'], a['corr'] == '1', int(a['sub']); off = np.array([float(v) for v in a['off'].split(',')]); sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B)
    prev = None; e = 1. if rule != 'E' else e; g1, g2 = (1-e)*dt/2, e*dt; n = int(a['n'] or round(float(a['T'] or sc['T'])/dt)); room = np.array(sc['room'], float) if sc['room'][0] != 'disc' else L.ring(sc['room'][1:3], sc['room'][3])
    sh = [np.array(b['shape'], float) if b['shape'][0] != 'disc' else L.ring((0, 0), b['shape'][1]) for b in B]; free = np.array([bool(b.get('free')) for b in B]); fr = np.repeat(free, 3); Mb = np.zeros((3*nb, 3*nb)); load = np.zeros(3*nb)
    for i, b in enumerate(B):
        if free[i]: Mb[3*i:3*i+3, 3*i:3*i+3] = Z.mass(b, rho); load[3*i:3*i+3] = b['load']
    Ls = L.lengths(h, rho/float(a['lm'] or (dt/1.5 if rule == 'D' else g1 or g2)), float(a['cap']), float(a['ratio'])); opt = dict(nq=int(a['nq']), reach=float(a['reach']), Ls=Ls, nk=int(a['nk']), gs=int(a['gs']), ct=int(a['ct']), nat=int(a['nat']), look=a['look'].replace(':', ','), bh=float(a['bh']), lad=a['lad'], lr=int(a['lr']), at=a['at'], fac=float(a['fac']), lsm=float(a['lsm']), ridge=float(a['ridge']))
    def poly(q): return [room]+[s@np.array([[math.cos(p[2]), math.sin(p[2])], [-math.sin(p[2]), math.cos(p[2])]])+p[:2] for s, p in zip(sh, q)]
    def space(q, A, w): return L.Space(poly(q), q[:, :2], off, h, A, w=w, **opt)
    def twins(q, A, w, U, g, S, C, t):
        """other forms given this march's own old flow at the same pose: their force, and how far their flow is from this one (share of its motion energy), by rings; the same for the best fit alone.
        twin = forms apart by '/', each cells;key:value;... keys ratio nk reach nq off gs cap, car (carried lattice: turn), bh (its cell, share of the room's)"""
        out = {}
        for spec in a['twin'].replace(':', ':').split('/'):
            p = spec.split(';'); hc = float(p[0]); kw = dict(z.split(':') for z in p[1:]); o2 = dict(opt, Ls=L.lengths(hc, rho/float(a['lm'] or g1 or g2), float(kw.get('cap', a['cap'])), float(kw.get('ratio', a['ratio'])))); of = off; M_ = L
            for k_, c_ in (('nk', int), ('reach', float), ('nq', int), ('gs', int), ('bh', float), ('lad', str), ('lr', int), ('at', str), ('fac', float), ('lsm', float), ('ridge', float)):
                if k_ in kw: o2[k_] = c_(kw[k_])
            if 'off' in kw: of = np.array([float(v) for v in kw['off'].split('_')])
            if 'car' in kw: o2['look'] = kw['car']+',0,0' if kw['car'] != 'least' else 'least'; o2['nq'] = int(kw.get('nq', 8))
            c1 = time.time(); Z_ = M_.Space(poly(q), q[:, :2], of, hc, A, w=w, **o2); C_, F_ = Z_.solve(U.reshape(-1, 1), 1.); X, W = S.pts; uf = S.vel(X, C); d = Z_.vel(X, C_[:, 0])-uf; k = float((W[:, None]*uf**2).sum()); sp = sl.eigvalsh(Z_.A[Z_.A.shape[0]-Z_.n:, Z_.A.shape[0]-Z_.n:]) if t > float(a['T'])-1e-9 else np.zeros(1)
            dd = (W[:, None]*d**2).sum(1); y = np.abs(X-q[0, :2])-np.array([1., .8]); r = np.hypot(*np.maximum(y, 0).T)     # way to the box of the scenes sec, tny (level)
            out[spec] = dict(F=(-F_[:, 0]).tolist(), miss=float(dd.sum()/k), n=Z_.n, nlad=Z_.nlad, npt=Z_.npt, sec=time.time()-c1, held=[int((sp > x).sum()) for x in (1e-4, 1e-6, 1e-8, 1e-10)], rings=[[float(b), float(dd[(r > a_) & (r <= b)].sum()/k), 0.] for a_, b in ((0, .03), (.03, .1), (.1, .3), (.3, 1.), (1., 9.))])
            if a['keep'] and t > float(a['T'])-1e-9: np.savez(a['keep']+'_%d.npz' % len(out), X=X.astype('f4'), W=W.astype('f4'), u=uf.astype('f4'), d=d.astype('f4'))
            print('   twin', spec, 'n', Z_.n, 'lad', Z_.nlad, 'pts', Z_.npt, 'held', out[spec]['held'], 'miss %.3f %%' % (100*out[spec]['miss']), 'F', np.round(out[spec]['F'], 2), round(time.time()-c1), 's', flush=True)
        return out
    def flow(S, C, q, U, V=None):
        """speed at a time tau after the place q: same numbers, bodies moved on with speeds V (told exactly: the carrying flow must touch the bodies' real path)"""
        V = U if V is None else V; D = C.copy(); D[:3*nb] = V.ravel()
        if a['trace'] != 'num': g = pulled(S, C, q, sh); return lambda X, tau: g(X, q+tau*V, V)
        def f(X, tau):
            Y = copy.copy(S); p = q+tau*V; Y.P = poly(p); Y.ref = p[:, :2]; Y.seg, Y.cur, Y.sgn = L.sides(Y.P); return L.old(Y, D, V)(X)
        return f
    def back(X, f, tau):
        g = tau/sub
        for k in range(sub):
            t = tau-k*g; k1 = f(X, t)
            if a['stages'] == '2': X = X-g*f(X-g/2*k1, t-g/2); continue
            k2 = f(X-g/2*k1, t-g/2); k3 = f(X-g/2*k2, t-g/2); k4 = f(X-g*k3, t-g); X = X-g/6*(k1+2*k2+2*k3+k4)
        return X
    def carry(X, f, tau, val):
        """value of the old flow where the matter came from. cov=1: carried as circulation (turned and stretched with the matter): w_i = dY_j/dx_i val_j(Y)"""
        if a['cov'] != '1': return val(back(X, f, tau))
        if a['one'] == '1':
            d = float(a['fd']); n = len(X); Y = back(np.concatenate([X, X+[d, 0], X+[0, d]]), f, tau); v = val(Y[:n]); return np.stack([((Y[n:2*n]-Y[:n])/d*v).sum(1), ((Y[2*n:]-Y[:n])/d*v).sum(1)], 1)
        d = float(a['fd']); n = len(X); Y = back(np.concatenate([X, X+[d, 0], X-[d, 0], X+[0, d], X-[0, d]]), f, tau); v = val(Y[:n]); Jx = (Y[n:2*n]-Y[2*n:3*n])/(2*d); Jy = (Y[3*n:4*n]-Y[4*n:])/(2*d)
        return np.stack([(Jx*v).sum(1), (Jy*v).sum(1)], 1)
    def solve(S, g, ub, told):
        """bodies' speeds told or free (ub = carried old speed of the free ones) -> speeds, numbers, force on the FLUID, sums"""
        x, F = S.solve(np.eye(3*nb)); y, f0 = S.solve(np.zeros((3*nb, 1)), 1.); f0 = f0[:, 0]; U = told.copy()
        if fr.any(): U[fr] = np.linalg.solve(F[np.ix_(fr, fr)]+Mb[np.ix_(fr, fr)]/g, (Mb@ub/g+load-f0-F[:, ~fr]@U[~fr])[fr])
        C = x@U+y[:, 0]; q = dict(D=float(C@(S.K@C)), K=0., Kw=0., m=0.)
        if S.M is not None: q.update(K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
        if a['twin']: S.K = S.M = S.A = S.ch = None                              # memory: only the flow is read from now on
        return U, C, F@U+f0, q
    q0 = np.array([Z.pose(b, 0.) if 'law' in b else [*b['c'], b['th']] for b in B]); q0[:, :2] += [float(v) for v in a['shift'].split(',')]; q00 = q0.copy(); tol = lambda t: np.array([Z.rate(b, t) if 'law' in b else [0, 0, 0] for b in B], float).ravel(); sh0 = np.r_[[float(v) for v in a['shift'].split(',')], 0]
    pos = lambda t, q: np.array([Z.pose(b, t)+sh0 if 'law' in b else p for b, p in zip(B, q)])
    U0 = np.array([b['V'] for b in B], float).ravel() if sc['start'] == 'slow' else np.zeros(3*nb); t0 = time.time(); S = space(q0, 0., None); C0 = S.solve(U0.reshape(-1, 1))[0][:, 0]; S0 = space(q0, rho/dt, None) if rho else S; Kf = .5*dt*float(C0@(S0.M@C0)) if rho else 0.; Kb = .5*float(U0@Mb@U0); E0 = max(Kf+Kb, 1e-300); S = S0; res = dict(args=dict(a), rows=[], K0=Kf, Kb0=Kb, F0=(-(S.solve(U0.reshape(-1, 1))[1][:, 0]) if not rho else np.zeros(3*nb)).tolist(), Ls=Ls.tolist())
    print('unknowns', S.n, 'lad', S.nlad, 'points', S.npt, 'lengths', Ls, 'K0', Kf, Kb, flush=True); sel = lambda A, Bv: np.where(np.repeat(free, 3), A, Bv)
    for i in range(1, n+1):
        t = (i-1)*dt; r = dict(t=i*dt, tm=t+g1); rub = 0.; lost = 0.; work = 0.; T = []
        if rule == 'D': ei = float(a['d0']) or 1. if prev is None and not (a['d0'] == '0' and sc['start'] == 'rest') else 1.; g1, g2 = (1-ei)*dt/2, ei*dt
        if rule == 'S' or rule == 'R':
            q2 = np.where(free[:, None], q0+dt*U0.reshape(-1, 3), pos(t+dt, q0)); f = L.old(S, C0, U0.reshape(-1, 3)); w2 = f if rule == 'S' else (lambda X: f(X-dt*f(X))); Kr = Kf; Ur = U0; F1 = None
        elif rule == 'D' and (prev or g1 == 0 and sc['start'] == 'rest'):                   # before a start from rest: still fluid, bodies at rest
            if prev is None: prev = (S, 0*C0, q0, 0*U0, [])
            Sm, Cm, qm, Um, fm = prev; q2 = np.where(free[:, None], q0+dt*(1.5*U0-.5*Um).reshape(-1, 3), pos(t+dt, q0)); W = (q2-q0)/dt; f0 = (lambda X, tau, a=pulled(S, C0, q0, sh), b=pulled(Sm, Cm, qm, sh), q=q0, W=W: 1.5*a(X, q+tau*W, W)-.5*b(X, q+tau*W, W)); u0 = L.old(S, C0, U0.reshape(-1, 3)); um = L.old(Sm, Cm, Um.reshape(-1, 3)); Kr = Kf; Ur = (4*U0-Um)/3; F1 = None
            def w2(X):
                if a['cov'] == '1':
                    d = float(a['fd']); n = len(X); Y = back(np.concatenate([X, X+[d, 0], X-[d, 0], X+[0, d], X-[0, d]]), f0, dt); Y2 = Y
                    for m, b in fm: Y2 = back(Y2, m, b)
                    pb = lambda Z, v: np.stack([((Z[n:2*n]-Z[2*n:3*n])/(2*d)*v).sum(1), ((Z[3*n:4*n]-Z[4*n:])/(2*d)*v).sum(1)], 1)
                    return (4*pb(Y, u0(Y[:n]))-pb(Y2, um(Y2[:n])))/3
                Y = back(X, f0, dt); w = 4*u0(Y)
                for m, b in fm: Y = back(Y, m, b)
                return (w-um(Y))/3
            prev = (S, C0, q0, U0, [(f0, dt)])
        elif g1 == 0:
            q2 = np.where(free[:, None], q0+dt*U0.reshape(-1, 3), pos(t+dt, q0)); f0 = flow(S, C0, q0, U0.reshape(-1, 3), (q2-q0)/dt); fr0 = L.old(S, C0, U0.reshape(-1, 3)); w2 = lambda X: carry(X, f0, dt, fr0); prev = (S, C0, q0, U0, [(f0, dt)]); Kr = Kf; Ur = U0; F1 = None
        else:
            q1 = np.where(free[:, None], q0+g1*U0.reshape(-1, 3), pos(t+g1, q0)); f0 = flow(S, C0, q0, U0.reshape(-1, 3), (q1-q0)/g1); u0 = L.old(S, C0, U0.reshape(-1, 3)); w1 = lambda X: carry(X, f0, g1, u0); S1 = space(q1, rho/g1, w1 if rho else None)
            U1, C1, F1, s1 = solve(S1, g1, U0, tol(t+g1)); r['twin1'] = twins(q1, rho/g1, w1, U1, g1, S1, C1, t+g1) if a['twin'] and t+dt > float(a['tw'])-1e-9 else None; T.append(s1['Kw']-Kf); Ur = 2*U1-U0; Kr = 4*s1['K']-2*s1['m']+s1['Kw']; G = g1+g2; V = (Ur if corr else U1).reshape(-1, 3); q2 = np.where(free[:, None], q1+G*V, pos(t+dt, q1)); W2 = (q2-q1)/G; f1 = flow(S1, 2*C1-C0 if corr else C1, q1, V, W2); u1 = L.old(S1, C1, U1.reshape(-1, 3)); rub += 2*g1*s1['D']; work += 2*g1*float(load@U1)+2*g1*float((F1*~fr)@U1)
            if a['trace'] != 'num' and corr: pa, pb = pulled(S1, C1, q1, sh), pulled(S, C0, q0, sh); f1 = lambda X, tau: 2*pa(X, q1+tau*W2, W2)-pb(X, q1+tau*W2, W2)
            prev = (S, C0, q0, U0, [(f1, G), (f0, g1)])
            def w2(X): return carry(X, f1, G, lambda Y: 2*u1(Y)-w1(Y))
        gb = g2/1.5 if rule == 'D' and F1 is None and Ur is not U0 else g2; S2 = space(q2, rho/gb, w2 if rho else None); U2, C2, F2, s2 = solve(S2, gb, Ur, tol(t+dt)); r['twin2'] = twins(q2, rho/gb, w2, U2, gb, S2, C2, t+dt) if a['twin'] and t+dt > float(a['tw'])-1e-9 else None; T.append(s2['Kw']-Kr); rub += g2*s2['D']; work += g2*float(load@U2)+g2*float((F2*~fr)@U2); du = (U2-Ur)*fr; lost = s2['K']+s2['Kw']-s2['m']+.5*float(du@Mb@du)
        Fm = F2 if F1 is None else (2*g1*F1+g2*F2)/dt; F1 = F2 if F1 is None else F1; Kb2 = .5*float(U2@Mb@U2); dE = s2['K']+Kb2-Kf-Kb
        r.update(q=q2.tolist(), U=U2.reshape(-1, 3).tolist(), F1=(-F1).tolist(), F2=(-F2).tolist(), Fm=(-Fm).tolist(), K=s2['K'], Kb=Kb2, dE=dE, T=T, rub=rub, lost=lost, work=work, gain=(dE-work+rub)/E0, n=S2.n, npt=S2.npt); res['rows'].append(r); S, C0, U0, q0, Kf, Kb = S2, C2, U2, q2, s2['K'], Kb2
        if i % int(a['every']) == 0 or i in (1, n): print('%.4f' % r['t'], 'F1', np.round(-F1, 3), 'Fm', np.round(-Fm, 3), 'U', np.round(U2, 4), 'E %.5f gain %+.1e T %s lost %.1e' % ((Kf+Kb)/E0, r['gain'], ' '.join('%+.1e' % (v/E0) for v in T), lost/E0), round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
    json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

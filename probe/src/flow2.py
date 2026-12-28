"""One body in viscous fluid, plane, lean form unchanged; share e plain, the rest mirrored (two solves a step), every share moved by one map read at its own middle place, repeated.
No flow is read away from its place. python flow2.py OUT scene= rho= dt= e=.25"""
import sys, json, time, math, numpy as np, leanb as L, scenes as Z, carry as Ca, flow as Fl
a = dict(scene='lea', rho='100', dt='.1', e='.25', it='8', tol='1e-5', h='1', nq='12', off='.37,.21', T='', lm='')
def run(out=None, say=True, **kw):
    a_ = {**a, **kw}; rho, dt, h, e = (float(a_[k]) for k in ('rho', 'dt', 'h', 'e')); off = np.array([float(v) for v in a_['off'].split(',')]); sc = Z.scene(a_['scene'], rho); b = sc['bodies'][0]; assert len(sc['bodies']) == 1; told = 'law' in b; room = np.array(sc['room'], float); sh = np.array(b['shape'], float); n = int(round(float(a_['T'] or sc['T'])/dt)); Mb = np.zeros((3, 3)) if told else Z.mass(b, rho); load = np.zeros(3) if told else np.array(b['load'], float); T1, T2 = (1-e)*dt, e*dt; Ls = L.lengths(h, rho/(T1/2 if T1 else T2))
    poly = lambda q: sh@Fl.R_(q[2])+q[:2]; space = lambda q, A, w: L.Space([room, poly(q)], [q[:2]], off, h, A, w=w, nq=int(a_['nq']), Ls=Ls)
    q = Z.pose(b, 0.) if told else np.r_[b['c'], b['th']].astype(float); U = np.array(b['V'], float) if sc['start'] == 'slow' else np.zeros(3); S = space(q, 0., None); C, F0 = S.solve(U.reshape(3, 1)); S0 = space(q, 1., None); K = .5*rho*float(C[:, 0]@(S0.M@C[:, 0])); Kb = .5*float(U@Mb@U); E0 = max(K+Kb, 1e-300); f0 = Fl.Flow(S, C[:, 0], q, U); st = dict(at=lambda X: f0(X), U=U, guess=f0); rows = []; maps = []; t0 = time.time()
    def brick(q, t, T, mir, st):
        """st: at(X) = speed of the matter now standing at X; -> the same after the share"""
        g = T/2 if mir else T; gs = st['guess']; Ug = gs.U
        for k in range(int(a_['it'])):
            if told: p1 = Z.pose(b, t+T); w_ = 2*math.tan((p1[2]-q[2])/2)/T; Um = np.r_[(p1[:2]-q[:2])/T, w_]; qm = np.r_[.5*(q[:2]+p1[:2]), .5*(q[2]+p1[2])]
            else: qm = np.r_[q[:2]+T/2*Ug[:2], q[2]+math.atan(T*Ug[2]/2)]
            S = space(qm, rho/g, (lambda X, gs=gs: st['at'](X-T/2*gs(X))) if rho else None); wb = st['U']*[1, 1, math.cos(qm[2]-q[2])]; Un, C, F, s = Fl.solve(S, g, Um if told else None, Mb, wb, load, rho); G = Fl.Flow(S, C, qm, Un); X = S.pts[0][::7]; ch = float(np.abs(G(X)-gs(X)).max()); gs = G; Ug = Un
            if ch < float(a_['tol']): break
        half = math.atan(T*Un[2]/2); q1 = Z.pose(b, t+T) if told else np.r_[q[:2]+T*Un[:2], q[2]+2*half]; old = st['at'] if mir else None
        def at(X): Y = Ca.middle(X, G, T, tol=1e-8); return G(Y) if not mir else 2*G(Y)-old(2*Y-X)
        cs = np.array([1, 1, math.cos(half)]); c2 = np.array([1, 1, math.cos(2*half)]); U1 = Un*cs if not mir else 2*Un*cs-st['U']*c2
        Kn = (4*s['K']-2*s['m']+s['Kw'], .5*float((2*Un-wb)@Mb@(2*Un-wb))) if mir else (s['K'], .5*float(Un@Mb@Un)); lost = 0. if mir else s['K']+s['Kw']-s['m']+.5*float((Un-wb)@Mb@(Un-wb)); return q1, dict(at=at, U=U1, guess=G), F, dict(T=s['Kw'], K=Kn[0], Kb=Kn[1], rub=T*s['D'], work=T*float((load+(F if told else 0))@Un), lost=lost, it=k+1, ch=ch, map=(G, T))
    for i in range(1, n+1):
        t = (i-1)*dt; r = dict(t=t+dt/2, it=[]); Fm = 0; T_ = []; rub = work = lost = 0.; K0, Kb0 = K, Kb; mp = []
        for T, mir in ((T1, True), (T2, False)):
            if T == 0: continue
            q, st, F, s = brick(q, t, T, mir, st); t += T; Fm = Fm+T/dt*F; T_.append((s['T']-K)/E0); K, Kb = s['K'], s['Kb']; rub += s['rub']; work += s['work']; lost += s['lost']; r['it'].append(s['it']); r['ch'] = s['ch']; mp.append(s['map'])
        r.update(q=q.tolist(), U=st['U'].tolist(), Fm=(-Fm).tolist(), T=T_, lost=lost/E0, rub=rub/E0, gain=(K+Kb-K0-Kb0-work+rub)/E0, E=(K+Kb)/E0); rows.append(r); maps.append((q, mp))
        if say: print('%.4f' % r['t'], 'Fm', np.round(-Fm, 3), 'U', np.round(st['U'], 4), 'T', ' '.join('%+.0e' % v for v in T_), 'lost %.1e gain %+.1e E %.5f it %s' % (r['lost'], r['gain'], r['E'], r['it']), round(time.time()-t0), 's', flush=True)
        if out: json.dump(dict(args=a_, rows=rows), open(out, 'w'))
    return rows, maps
if __name__ == '__main__': run(sys.argv[1], **dict(z.split('=') for z in sys.argv[2:]))

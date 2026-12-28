"""One body in viscous fluid, plane, lean form unchanged; share e plain, the rest mirrored (two solves a step), every share moved by one map read at its own middle place, repeated.
map=path: feet and heads by paths (path.py) through the flow in between the share's two ends; map=mid: the frozen middle map. python flow3.py OUT scene= rho= dt= e=.25"""
import sys, json, time, math, numpy as np, leanb as L, scenes as Z, carry as Ca, flow as Fl, pull, path
a = dict(scene='lea', rho='100', dt='.1', e='.25', it='8', tol='1e-5', h='1', nq='12', off='.37,.21', T='', lm='', place='again', map='path', trace='1e-4', map2='', sw='9')
def load_old(S, w):
    """the same equations (place, points, matrix), only the old speed read anew"""
    X, W = S.pts; S.r[:] = 0; S.c0 = 0.; I = np.floor((X-S.off)/S.h).astype(int)
    for g in L.groups(I):
        ix = S.index(I[g[0]])
        for u in range(0, len(g), 4000): q = g[u:u+4000]; v = W[q]; B = S.rows(X[q], I[g[0]], False); z = w(X[q]); S.r[ix] += S.a*(B[0].T@(v*z[:, 0])+B[1].T@(v*z[:, 1])); S.c0 += .5*S.a*float(v@(z**2).sum(1))
def run(out=None, say=True, **kw):
    a_ = {**a, **kw}; rho, dt, h, e = (float(a_[k]) for k in ('rho', 'dt', 'h', 'e')); off = np.array([float(v) for v in a_['off'].split(',')]); sc = Z.scene(a_['scene'], rho); b = sc['bodies'][0]; assert len(sc['bodies']) == 1; told = 'law' in b; room = np.array(sc['room'], float); sh = np.array(b['shape'], float); n = int(round(float(a_['T'] or sc['T'])/dt)); Mb = np.zeros((3, 3)) if told else Z.mass(b, rho); load = np.zeros(3) if told else np.array(b['load'], float); T1, T2 = (1-e)*dt, e*dt; Ls = L.lengths(h, rho/(T1/2 if T1 else T2))
    poly = lambda q: sh@Fl.R_(q[2])+q[:2]; space = lambda q, A, w: L.Space([room, poly(q)], [q[:2]], off, h, A, w=w, nq=int(a_['nq']), Ls=Ls)
    q = Z.pose(b, 0.) if told else np.r_[b['c'], b['th']].astype(float); U = np.array(b['V'], float) if sc['start'] == 'slow' else np.zeros(3); S = space(q, 0., None); C, F0 = S.solve(U.reshape(3, 1)); S0 = space(q, 1., None); K = .5*rho*float(C[:, 0]@(S0.M@C[:, 0])); Kb = .5*float(U@Mb@U); E0 = max(K+Kb, 1.); f0 = Fl.Flow(S, C[:, 0], q, U); st = dict(at=lambda X: f0(X), U=U, guess=f0, fore=lambda s_: U); rows = []; maps = []; t0 = time.time(); byp = a_['map'] == 'path'; tr = float(a_['trace']); cnt = [0, 0]
    def way(fl, qs, V):
        """the flow at every moment of a share: outlines start at qs and move with V"""
        if not hasattr(fl, 'g'): fl.g = pull.pulled(fl.S, fl.C, fl.q.reshape(1, 3), [sh])
        f = lambda X, t: fl.g(X, (qs+t*V).reshape(1, 3), V.reshape(1, 3)); f.own = path.own(lambda t: [room, poly(qs+t*V)]); return f
    def go(X, f, t1, t0_): Y = path.follow(X, f, t1, t0_, f.own, tr); cnt[0] += path.follow.looks; cnt[1] += len(X); return Y
    def brick(q, t, T, mir, st):
        """st: at(X) = speed of the matter now standing at X; -> the same after the share"""
        g = T/2 if mir else T; gs = st['guess']; Ug = gs.U
        byp = (a_['map'] if t < float(a_['sw'])-1e-9 else a_['map2'] or a_['map']) == 'path'       # scorer: another map from time sw on
        for k in range(int(a_['it'])):
            if told: p1 = Z.pose(b, t+T); w_ = 2*math.tan((p1[2]-q[2])/2)/T; Um = np.r_[(p1[:2]-q[:2])/T, w_]; qm = np.r_[.5*(q[:2]+p1[:2]), .5*(q[2]+p1[2])]
            elif k == 0 or a_['place'] == 'again': V_ = Ug if k else st['fore'](T/2); qm = np.r_[q[:2]+T/2*V_[:2], q[2]+math.atan(T*V_[2]/2)]
            Vs = (qm-q)*2/T; wold = (lambda X, gs=gs, Vs=Vs: st['at'](go(X, way(gs, q, Vs), T/2, 0.))) if byp else (lambda X, gs=gs: st['at'](X-T/2*gs(X)))
            if k == 0 or (a_['place'] == 'again' and not told): S = space(qm, rho/g, wold if rho else None); st['built'] = st.get('built', 0)+1
            elif rho: load_old(S, wold)
            wb = st['U']*[1, 1, math.cos(qm[2]-q[2])]; Un, C, F, s = Fl.solve(S, g, Um if told else None, Mb, wb, load, rho); G = Fl.Flow(S, C, qm, Un); X = S.pts[0][::7]; ch = float(np.abs(G(X)-gs(X)).max()); gs = G; Ug = Un
            if ch < float(a_['tol']): break
        half = math.atan(T*Un[2]/2); q1 = Z.pose(b, t+T) if told else np.r_[q[:2]+T*Un[:2], q[2]+2*half]; miss = 0. if told else float(np.abs(q[:2]+T/2*Un[:2]-qm[:2]).max()+abs(q[2]+half-qm[2])); U0_ = st['U']; old = st['at'] if mir else None
        Ve = (q1-q)/T; fw = way(G, q, Ve) if byp else None
        def at(X):
            if not byp: Y = Ca.middle(X, G, T, tol=1e-8); return G(Y) if not mir else 2*G(Y)-old(2*Y-X)
            Y = go(X, fw, T, T/2); u = G(Y); return u if not mir else 2*u-old(go(Y, fw, T/2, 0.))
        def feet(X): Y = go(X, fw, T, 0.) if byp else Ca.foot(X, G, T)[0]; return Y
        cs = np.array([1, 1, math.cos(half)]); c2 = np.array([1, 1, math.cos(2*half)]); U1 = Un*cs if not mir else 2*Un*cs-st['U']*c2
        Kn = (4*s['K']-2*s['m']+s['Kw'], .5*float((2*Un-wb)@Mb@(2*Un-wb))) if mir else (s['K'], .5*float(Un@Mb@Un)); lost = 0. if mir else s['K']+s['Kw']-s['m']+.5*float((Un-wb)@Mb@(Un-wb)); sl = (Un-U0_)/(T/2) if mir else None; tl = T/2; return q1, dict(at=at, U=U1, guess=G, built=st.get('built', 0), Um=Un if mir else st.get('Um'), fore=(lambda s_: U1+s_*sl) if mir else (lambda s_: U1+s_*(U1-st['Um'])/(T+T1/2) if st.get('Um') is not None else U1)), F, dict(T=s['Kw'], K=Kn[0], Kb=Kn[1], rub=T*s['D'], work=T*float((load+(F if told else 0))@Un), lost=lost, it=k+1, ch=ch, miss=miss, map=feet)
    for i in range(1, n+1):
        t = (i-1)*dt; r = dict(t=t+dt/2, it=[]); Fm = 0; T_ = []; rub = work = lost = 0.; K0, Kb0 = K, Kb; mp = []
        for T, mir in ((T1, True), (T2, False)):
            if T == 0: continue
            q, st, F, s = brick(q, t, T, mir, st); t += T; Fm = Fm+T/dt*F; T_.append((s['T']-K)/E0); K, Kb = s['K'], s['Kb']; rub += s['rub']; work += s['work']; lost += s['lost']; r['it'].append(s['it']); r['ch'] = max(r.get('ch', 0.), s['ch']); r['miss'] = max(r.get('miss', 0.), s['miss']); mp.append(s['map'])
        r['built'] = st['built']; r['looks'] = cnt[0]/max(cnt[1], 1); r['turn'] = float(Mb[2, 2]*st['U'][2]); r.update(q=q.tolist(), U=st['U'].tolist(), Fm=(-Fm).tolist(), T=T_, lost=lost/E0, rub=rub/E0, gain=(K+Kb-K0-Kb0-work+rub)/E0, E=(K+Kb)/E0); rows.append(r); maps.append((q, mp))
        if say: print('%.4f' % r['t'], 'Fm', np.round(-Fm, 3), 'U', np.round(st['U'], 4), 'T', ' '.join('%+.0e' % v for v in T_), 'lost %.1e gain %+.1e E %.5f it %s ch %.0e miss %.0e built %d' % (r['lost'], r['gain'], r['E'], r['it'], r['ch'], r['miss'], r['built']), round(time.time()-t0), 's', flush=True)
        if out: json.dump(dict(args=a_, rows=rows), open(out, 'w'))
    return rows, maps
if __name__ == '__main__': run(sys.argv[1], **dict(z.split('=') for z in sys.argv[2:]))

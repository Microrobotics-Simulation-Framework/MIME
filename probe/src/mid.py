"""Bodies in viscous fluid (viscosity 1), plane, lean form (leanb.py) unchanged. A step has two shares: 1 - e mirrored, e plain. Every share is solved at its own middle place;
all matter goes through it by ONE map: from x - (T/2) u(x) to x + (T/2) u(x), u the share's own flow. No flow is ever read away from its place.
python mid.py OUT.json scene=NAME rho=100 dt=.05      force: Fm = push of the whole step over the step, dated t - dt/2."""
import sys, json, time, math, numpy as np, leanb as L, scenes as Z, carry as Ca
a = dict(scene='lea', rho='100', dt='.05', e='.25', miss='3e-3', most='12', T='', h='1', nq='12', off='.37,.21', every='1')
class Flow:
    def __init__(s, S, C, U): s.f = L.old(S, C, U.reshape(-1, 3)); s.U = U
    def __call__(s, X): return s.f(X)
def reload(S, w):
    """same place, points and matrix; only the old speed read anew"""
    X, W = S.pts; S.r[:] = 0; S.c0 = 0.; I = np.floor((X-S.off)/S.h).astype(int)
    for g in L.groups(I):
        ix = S.index(I[g[0]])
        for u in range(0, len(g), 4000): q = g[u:u+4000]; v = W[q]; B = S.rows(X[q], I[g[0]], False); z = w(X[q]); S.r[ix] += S.a*(B[0].T@(v*z[:, 0])+B[1].T@(v*z[:, 1])); S.c0 += .5*S.a*float(v@(z**2).sum(1))
def run(out, kw, say=True):
    a_ = {**a, **kw}; rho, dt, h, e = (float(a_[k]) for k in ('rho', 'dt', 'h', 'e')); off = np.array([float(v) for v in a_['off'].split(',')]); sc = Z.scene(a_['scene'], rho); B = sc['bodies']; nb = len(B); told = np.array(['law' in b for b in B]); tl = np.repeat(told, 3); fr = ~tl; n = int(round(float(a_['T'] or sc['T'])/dt)); T1, T2 = (1-e)*dt, e*dt; Ls = L.lengths(h, rho/(T1/2 if T1 else T2))
    room = np.array(sc['room'], float) if sc['room'][0] != 'disc' else L.ring(sc['room'][1:3], sc['room'][3]); sh = [np.array(b['shape'], float) if b['shape'][0] != 'disc' else L.ring((0, 0), b['shape'][1]) for b in B]; Mb = np.zeros((3*nb, 3*nb)); load = np.zeros(3*nb)
    for i, b in enumerate(B):
        if not told[i]: Mb[3*i:3*i+3, 3*i:3*i+3] = Z.mass(b, rho); load[3*i:3*i+3] = b['load']
    polys = lambda q: [s@np.array([[math.cos(p[2]), math.sin(p[2])], [-math.sin(p[2]), math.cos(p[2])]])+p[:2] for s, p in zip(sh, q)]; space = lambda q, A, w: L.Space([room]+polys(q), q[:, :2], off, h, A, w=w, nq=int(a_['nq']), Ls=Ls); # c: the speed a turning body carries, as c x (place about its middle), complex; rigid = i x spin; once turned by p: c exp(-i p)
    mass, iner = np.diag(Mb)[0::3], np.diag(Mb)[2::3]; kin = lambda V, c: .5*float(mass@(V[0::3]**2+V[1::3]**2)+iner@np.abs(c)**2)
    q = np.array([Z.pose(b, 0.) if t_ else [*b['c'], b['th']] for b, t_ in zip(B, told)], float); U = np.array([b['V'] for b in B], float).ravel() if sc['start'] == 'slow' else np.zeros(3*nb); S = space(q, 0., None); C, F0 = S.solve(U.reshape(-1, 1)); K = .5*rho*float(C[:, 0]@(space(q, 1., None).M@C[:, 0])) if rho else 0.; Kb = .5*float(U@Mb@U); E0 = K+Kb if K+Kb > 0 else 1.; f0 = Flow(S, C[:, 0], U); st = dict(at=f0, U=U, guess=f0, fore=lambda s: U, Um=None, c=1j*U[2::3]); rows = []; t0 = time.time()
    def share(q, t, T, mir, st):
        """st['at'](X): speed of the matter that now stands at X"""
        g = T/2 if mir else T; p1 = np.array([Z.pose(b, t+T) if t_ else [0, 0, 0] for b, t_ in zip(B, told)], float); Ut = np.c_[(p1[:, :2]-q[:, :2])/T, 2*np.tan((p1[:, 2]-q[:, 2])/2)/T].ravel(); V = np.where(tl, Ut, st['fore'](T/2)).reshape(nb, 3); qm = np.c_[q[:, :2]+T/2*V[:, :2], q[:, 2]+np.arctan(T*V[:, 2]/2)]      # middle place: told, or foretold from the speeds so far
        gs = st['guess']; S = None; cb = st['c']*np.exp(-1j*(qm[:, 2]-q[:, 2])); wb = st['U'].copy(); wb[2::3] = cb.imag
        for k in range(int(a_['most'])):
            w = lambda X, gs=gs: st['at'](X-T/2*gs(X))
            if S is None:
                S = space(qm, rho/g, w if rho else None); x, F = S.solve(np.eye(3*nb))
            elif rho: reload(S, w)
            y, fo = S.solve(np.zeros((3*nb, 1)), 1.); fo = fo[:, 0]; Un = np.where(tl, Ut, 0.)
            if fr.any(): Un[fr] = np.linalg.solve(F[np.ix_(fr, fr)]+Mb[np.ix_(fr, fr)]/g, (Mb@wb/g+load-fo-F[:, tl]@Un[tl])[fr])
            C = x@Un+y[:, 0]; G = Flow(S, C, Un); X = S.pts[0][::7]; u = G(X); ch = float(np.abs(u-gs(X)).max()/max(np.abs(u).max(), 1e-300)); gs = G
            if ch < float(a_['miss']) or not rho: break
        f = F@Un+fo; half = np.arctan(T*Un[2::3]/2); q1 = np.where(told[:, None], p1, np.c_[q[:, :2]+T*Un.reshape(nb, 3)[:, :2], q[:, 2]+2*half]); far = float(np.abs(np.c_[q[:, :2]+T/2*Un.reshape(nb, 3)[:, :2], q[:, 2]+half]-qm).max()); old = st['at'] if mir else None
        def at(X): Y = Ca.middle(X, G, T, tol=1e-8); return G(Y) if old is None else 2*G(Y)-old(2*Y-X)
        s = dict(D=float(C@(S.K@C)), K=0., Kw=0., m=0.)
        if rho: s.update(K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
        e6 = 1e-6; d = [(G(X+[e6, 0])-G(X-[e6, 0]))/(2*e6), (G(X+[0, e6])-G(X-[0, e6]))/(2*e6)]; de = 1+T*T/4*(d[0][:, 0]*d[1][:, 1]-d[1][:, 0]*d[0][:, 1]); one = float(S.pts[1][::7][de <= 0].sum()/S.pts[1][::7].sum()); cr = (2j*Un[2::3]-cb if mir else 1j*Un[2::3])*np.exp(-1j*half); U1 = 2*Un-wb if mir else Un.copy(); U1[2::3] = cr.imag; d_ = kin(Un-wb, 1j*Un[2::3]-cb); sl = (Un-st['U'])/(T/2); Um = Un
        fore = (lambda s_: U1+s_*sl) if mir else (lambda s_: U1 if st['Um'] is None else U1+s_*(U1-st['Um'])/(T+T1/2)); lost = 0. if mir else s['K']+s['Kw']-s['m']+d_
        return q1, dict(at=at, c=cr, U=U1, guess=G, fore=fore, Um=Um if mir else st['Um']), f, dict(Kw=s['Kw'], K=4*s['K']-2*s['m']+s['Kw'] if mir else s['K'], Kb=kin(U1, cr), rub=T*s['D'], work=T*float((load*fr+f*tl)@Un), lost=lost, it=k+1, ch=ch, far=far, one=one, n=S.n)
    for i in range(1, n+1):
        t = (i-1)*dt; Fm = 0.; T_ = []; z = dict(rub=0., work=0., lost=0.); K0, Kb0 = K, Kb; P = []
        for T, mir in ((T1, True), (T2, False)):
            if T == 0: continue
            q, st, F, s = share(q, t, T, mir, st); t += T; Fm = Fm+T/dt*F; T_.append((s['Kw']-K)/E0); K, Kb = s['K'], s['Kb']; P.append(s)
            for k in z: z[k] += s[k]
        r = dict(t=i*dt, q=q.tolist(), U=st['U'].reshape(nb, 3).tolist(), Fm=(-Fm).tolist(), T=T_, K=K, Kb=Kb, E=(K+Kb)/E0, gain=(K+Kb-K0-Kb0-z['work']+z['rub'])/E0, **{k: v/E0 for k, v in z.items()}, it=[p['it'] for p in P], ch=max(p['ch'] for p in P), far=max(p['far'] for p in P), one=max(p['one'] for p in P), n=P[0]['n'], sec=time.time()-t0); rows.append(r)
        if r['ch'] > float(a_['miss']) and rho or r['one'] > 1e-3: r['warn'] = 1; print('WARN: flow not settled or map near folding', r['ch'], r['one'], flush=True)
        if say and (i % int(a_['every']) == 0 or i == n): print('%.4f' % r['t'], 'Fm', np.round(-Fm, 3), 'U', np.round(st['U'], 4), 'E %.5f gain %+.0e T %s lost %.0e it %s ch %.0e far %.0e folded %.0e %ds' % (r['E'], r['gain'], ' '.join('%+.0e' % v for v in T_), r['lost'], r['it'], r['ch'], r['far'], r['one'], r['sec']), flush=True)
        if out: json.dump(dict(args=a_, force='mean', K0=Kf_(E0), F0=(-F0[:, 0]).tolist(), rows=rows), open(out, 'w'))
    return rows
Kf_ = float
if __name__ == '__main__':
    kw = dict(z.split('=', 1) for z in sys.argv[2:]); L_ = [(s, r, d) for s in kw.get('scene', 'lea').split(',') for r in kw.get('rho', '100').split(',') for d in kw.get('dt', '.05').split(',')]
    for s, r, d in L_: print('==', s, r, d, flush=True); run(sys.argv[1] if len(L_) == 1 else '%s_%s_%s_%s' % (sys.argv[1], s, r, d), {**kw, 'scene': s, 'rho': r, 'dt': d})

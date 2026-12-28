"""march of rigid boxes that wear a coat, with r7crr's frozen time rule (share e = 1/4 in the end solve). Output as r7crr's rul.py.
python com.py OUT.json scene=str rho=100 dt=.05 [trace=pull|ride h=1 off=.37,.21 e=.25 nq=6 kap=1]"""
import sys, json, time, numpy as np, scenes as Z
from coat import *
D = dict(scene='str', rho='100', dt='.05', e='.25', h='1', off='.37,.21', trace='ride', nq='6', kap='1', n='', w='', hb='', lay='', rule='E', every='4', shift='0,0', sub='1', wit='1')
SUB = 1
def sum_(X, f, tau):                               # SUB equal pieces
    g = tau/SUB
    for k in range(SUB): t = tau-k*g; k1 = f(X, t); k2 = f(X-g/2*k1, t-g/2); k3 = f(X-g/2*k2, t-g/2); k4 = f(X-g*k3, t-g); X = X-g/6*(k1+2*k2+2*k3+k4)
    return X
def back(X, f, tau):                               # f(X, t): flow at time t after its place
    if SUB > 1: return sum_(X, f, tau)
    g = tau; k1 = f(X, tau); k2 = f(X-g/2*k1, tau/2); k3 = f(X-g/2*k2, tau/2); k4 = f(X-g*k3, 0.); return X-g/6*(k1+2*k2+2*k3+k4)
def run(out, kw):
    global SUB; a = dict(D, **kw); SUB = int(a['sub']); rho, dt, e, h = (float(a[k]) for k in ('rho', 'dt', 'e', 'h')); off = [float(v) for v in a['off'].split(',')]; sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B); room = np.array(sc['room']).max(0); g1, g2 = (1-e)*dt/2, e*dt; w = float(a['w'] or h); lay = (g2/rho)**.5 if rho else 9.; lay = float(a['lay'] or lay)
    sh = [Shape(*np.ptp(np.array(b['shape']), 0), w=w, hb=float(a['hb'] or h/2), lay=lay) for b in B]; free = np.array([bool(b.get('free')) for b in B]); fr = np.repeat(free, 3); Mb = np.zeros((3*nb, 3*nb)); load = np.zeros(3*nb)
    for i, b in enumerate(B):
        if free[i]: Mb[3*i:3*i+3, 3*i:3*i+3] = Z.mass(b, rho); load[3*i:3*i+3] = b['load']
    space = lambda q, A, w: Scene(sh, q, room, h, off, A, w, wl=thirds(h, lay), nq=int(a['nq']), kap=float(a['kap'])); s0 = np.r_[[float(v) for v in a['shift'].split(',')], 0.]
    def solve(S, g, ub, told):
        x, F = S.solve(np.eye(3*nb)); y, f0 = S.solve(np.zeros((3*nb, 1)), 1.); f0 = f0[:, 0]; U = told.copy()
        if fr.any(): U[fr] = np.linalg.solve(F[np.ix_(fr, fr)]+Mb[np.ix_(fr, fr)]/g, (Mb@ub/g+load-f0-F[:, ~fr]@U[~fr])[fr])
        C = x@U+y[:, 0]; q = dict(D=float(C@(S.K@C)), K=0., Kw=0., m=0.)
        if S.M is not None: q.update(K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
        return U, C, F@U+f0, q
    def flow(S, C, q, W):                          # carrying flow of place q as a function of (X, time since q), bodies on q + t W
        if a['trace'] == 'ride': f = ride(S, C, W); return lambda X, t: f(X, q+t*W)
        f = pull(S, C); return lambda X, t: f(X, q+t*W, W)
    q0 = np.array([Z.pose(b, 0.)+s0 if 'law' in b else np.array([*b['c'], b['th']])+s0 for b in B]); tol = lambda t: np.array([Z.rate(b, t) if 'law' in b else [0, 0, 0] for b in B], float).ravel(); pos = lambda t, q: np.array([Z.pose(b, t)+s0 if 'law' in b else p for b, p in zip(B, q)])
    U0 = np.array([b['V'] for b in B], float).ravel() if sc['start'] == 'slow' else np.zeros(3*nb); t0 = time.time(); S = space(q0, 0., None); C0, F0 = S.solve(U0[:, None]); C0 = C0[:, 0]; S = space(q0, rho/dt, None) if rho else S; Kf = .5*dt*float(C0@(S.M@C0)) if rho else 0.; Kb = .5*float(U0@Mb@U0); E0 = max(Kf+Kb, 1e-300)
    res = dict(args=a, rows=[], K0=Kf, Kb0=Kb, F0=(-F0[:, 0]).tolist(), near=sh[0].near); print('n', S.n, 'pts', S.npt, 'near', sh[0].near, 'F0', -F0[:, 0], 'K0', Kf, round(time.time()-t0, 1), 's', flush=True)
    for i in range(1, int(a['n'] or round(sc['T']/dt))+1):
        t = (i-1)*dt; r = dict(t=i*dt); fl = free[:, None]; q1 = np.where(fl, q0+g1*U0.reshape(-1, 3), pos(t+g1, q0)); f0 = flow(S, C0, q0, (q1-q0)/g1); w1 = lambda X: S.vel(back(X, f0, g1), C0); S1 = space(q1, rho/g1, w1 if rho else None); U1, C1, F1, s1 = solve(S1, g1, U0, tol(t+g1)); Ur = 2*U1-U0; Kr = 4*s1['K']-2*s1['m']+s1['Kw']; G = g1+g2; q2 = np.where(fl, q1+G*Ur.reshape(-1, 3), pos(t+dt, q1)); W = (q2-q1)/G; fa, fb = flow(S1, C1, q1, W), flow(S, C0, q0, W); fb_ = (lambda X, p: ride(S, C0, W)(X, p)) if a['trace'] == 'ride' else (lambda X, p: pull(S, C0)(X, p, W)); f1 = lambda X, t: 2*fa(X, t)-fb_(X, q1+t*W)
        def w2(X): Y = back(X, f1, G); return 2*S1.vel(Y, C1)-w1(Y)
        S2 = space(q2, rho/g2, w2 if rho else None); U2, C2, F2, s2 = solve(S2, g2, Ur, tol(t+dt)); rub = 2*g1*s1['D']+g2*s2['D']; work = 2*g1*float(load@U1)+2*g1*float((F1*~fr)@U1)+g2*float(load@U2)+g2*float((F2*~fr)@U2); T = [s1['Kw']-Kf, s2['Kw']-Kr]; du = (U2-Ur)*fr; Fm = (2*g1*F1+g2*F2)/dt; Kb2 = .5*float(U2@Mb@U2); dE = s2['K']+Kb2-Kf-Kb
        r['wit'] = S2.witness(C2, w2 if rho else None) if int(a['wit']) and i % int(a['wit']) == 0 else None
        r.update(q=q2.tolist(), U=U2.reshape(-1, 3).tolist(), F1=(-F1).tolist(), F2=(-F2).tolist(), Fm=(-Fm).tolist(), K=s2['K'], Kb=Kb2, dE=dE, T=T, rub=rub, work=work, gain=(dE-work+rub)/E0, n=S2.n, npt=S2.npt, res=S2.res, sec=round(time.time()-t0, 1)); res['rows'].append(r); S, C0, U0, q0, Kf, Kb = S2, C2, U2, q2, s2['K'], Kb2
        if i % int(a['every']) == 0 or i < 3 or (r['wit'] and max(r['wit']) > 1e-3): print('%.4f' % r['t'], 'Fm', np.round(-Fm, 3), 'U', np.round(U2, 4), 'gain %+.1e T %s res %.0e' % (r['gain'], ' '.join('%+.1e' % (v/max(E0, Kf)) for v in T), S2.res), r['sec'], 's', 'WITNESS '+' '.join('%.0e' % v for v in r['wit'])+(' TOO FEW POINTS' if max(r['wit']) > 1e-3 else '') if r['wit'] else '', flush=True)
        json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

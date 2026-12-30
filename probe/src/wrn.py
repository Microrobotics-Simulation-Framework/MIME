"""Plane march (rule E: carried, share e of the step in a plain solve) of told bodies, whole cells, with signs read on the way.
python wrn.py OUT scene=box-go rho=1000 dt=.05 h=1 look=0,0,0 T=.5 at=.35,.45 br="h:.5/h:.5;dt:.5" m=2
br: finer copies, apart by '/', that start at each time of 'at' (end of the step before) from the march's own flow and run on for m steps; keys h (cell), dt (share of the step), look, nq."""
import sys, json, time, math, os, numpy as np, scipy.linalg as sl, leanb as L, shp, scenes as Z, pull
a = dict(scene='box-go', rho='1000', dt='.05', e='.25', h='1', nq='8', reach='2', off='.37,.21', T='.5', look='0,0,0', at='', br='h:.5', m='3', nk='3', drop='', spoil='', lost='0')
full = L.shapes
def nowall(X, seg, cur, nc, nk, Ls, D, gs, ct):
    """planted fault: no wall factor and no layers of the room's walls"""
    H, S = full(X, seg, cur, nc, nk, Ls, D, gs, ct); S[:, :nk] = 0; S[:, nc*nk:nc*nk+nk*len(Ls)] = 0; return H, S
def miss(S, w, nq):
    """what the functions cannot hold of the old flow w: shares of its energy at the form's points, and of the same fit read at a second set (lattice of the pieces moved by half a cell); energy read there over energy read here"""
    i = S.i; u = S.M.u; at = np.full(S.N, -1); at[u] = np.arange(len(u)); A = S.M.A[np.ix_(at[i], at[i])]; d = A.diagonal().copy(); k = d > 1e-14*d.max(); i = i[k]; q = 1/np.sqrt(d[k]); A = A[np.ix_(k, k)]*q*q[:, None]+1e-11*np.eye(len(i)); C = np.zeros(S.N); C[i] = q*sl.cho_solve(sl.cho_factor(A), q*S.r[i]); m1 = 1-float(S.r@C)*.5/S.c0
    X, W, _ = L.quad(S.P, S.off+S.h/2, S.h, S.Ls.min(), nq, .05, 2.); y = w(X); f = S.vel(X, C); e = float((W[:, None]*y**2).sum()); return m1, float((W[:, None]*(y-f)**2).sum())/e, e/float(2*S.c0/S.al)
class March:
    def __init__(s, sc, rho, e, off): s.sc, s.rho, s.e, s.off = sc, rho, e, off; s.B = sc['bodies']; s.nb = len(s.B); s.sh = [np.array(b['shape'], float) if b['shape'][0] != 'disc' else L.ring((0, 0), b['shape'][1]) for b in s.B]; s.room = np.array(sc['room'], float)
    def poly(s, q): return [s.room]+[z@np.array([[math.cos(p[2]), math.sin(p[2])], [-math.sin(p[2]), math.cos(p[2])]])+p[:2] for z, p in zip(s.sh, q)]
    def pos(s, t): return np.array([Z.pose(b, t) for b in s.B])
    def told(s, t): return np.array([Z.rate(b, t) for b in s.B], float).ravel()
    def space(s, q, A, w, c, Ls=None):
        return L.Space(s.poly(q), q[:, :2], s.off, c['h'], A, w=w, nq=c['nq'], reach=c['reach'], Ls=Ls, look=c['look'], fac=2., nk=int(a['nk']))
    def back(s, X, f, g): k1 = f(X, g); k2 = f(X-g/2*k1, g/2); k3 = f(X-g/2*k2, g/2); k4 = f(X-g*k3, 0.); return X-g/6*(k1+2*k2+2*k3+k4)
    def solve(s, S, g, U): C, F = S.solve(U.reshape(-1, 1), 1.); C = C[:, 0]; return C, F[:, 0], dict(D=float(C@(S.K@C)), K=.5*g*float(C@(S.M@C)), Kw=g*S.c0, m=g*float(S.r@C))
    def start(s, c): q = s.pos(0.); S = s.space(q, 0., None, c, L.lengths(c['h'], s.rho/(c['dt']*(1-s.e)/2))); U = s.told(0.) if s.sc['start'] == 'slow' else np.zeros(3*s.nb); return dict(S=S, C=S.solve(U.reshape(-1, 1))[0][:, 0], U=U, q=q, t=0.)
    def step(s, z, c, look=None):
        """state and setting -> next state, force of the fluid on the bodies (mean of the step). look(k, S, C, F, w, g, q, U) is called after each of the two solves"""
        dt = c['dt']; g1, g2 = (1-s.e)*dt/2, s.e*dt; G = g1+g2; S, C0, U0, q0, t = (z[k] for k in ('S', 'C', 'U', 'q', 't')); Ls = L.lengths(c['h'], s.rho/g1); nb = s.nb
        def flow(S, C, q, V): D = C.copy(); D[:3*nb] = V.ravel(); g = pull.pulled(S, C, q, s.sh); return lambda X, tau: g(X, q+tau*V, V)
        q1 = s.pos(t+g1); f0 = flow(S, C0, q0, (q1-q0)/g1); u0 = L.old(S, C0, U0.reshape(-1, 3)); w1 = lambda X: u0(s.back(X, f0, g1)); S1 = s.space(q1, s.rho/g1, w1, c, Ls); U1 = s.told(t+g1); C1, F1, s1 = s.solve(S1, g1, U1)
        lo = None
        if a['lost'] == '1' and t > 1e-9: S1.al = s.rho/g1; lo = miss(S1, w1, c['nq'])
        q2 = s.pos(t+dt); W2 = (q2-q1)/G; u1 = L.old(S1, C1, U1.reshape(-1, 3)); pa, pb = pull.pulled(S1, C1, q1, s.sh), pull.pulled(S, C0, q0, s.sh); f1 = lambda X, tau: 2*pa(X, q1+tau*W2, W2)-pb(X, q1+tau*W2, W2)
        def w2(X): Y = s.back(X, f1, G); return 2*u1(Y)-w1(Y)
        S2 = s.space(q2, s.rho/g2, w2, c, Ls); U2 = s.told(t+dt); C2, F2, s2 = s.solve(S2, g2, U2)
        for S_ in (S1, S2): S_.K = S_.M = S_.A = S_.ch = None
        return dict(S=S2, C=C2, U=U2, q=q2, t=t+dt), -(2*g1*F1+g2*F2)/dt, dict(miss=lo, K=s1['K'], F1=(-F1).tolist(), F2=(-F2).tolist(), lost=s2['K']+s2['Kw']-s2['m'], rub=2*g1*s1['D']+g2*s2['D'], n=S2.n, npt=S2.npt)
def main(out, kw):
    a.update(kw); rho, dt, h, T = (float(a[k]) for k in ('rho', 'dt', 'h', 'T')); M = March(shp.scene(a['scene'], rho), rho, float(a['e']), np.array([float(v) for v in a['off'].split(',')])); c = dict(h=h, dt=dt, look=a['look'], nq=int(a['nq']), reach=float(a['reach'])); at = [float(v) for v in a['at'].split(',') if v]; t0 = time.time(); z = M.start(c); res = dict(args=a, rows=[], br=[]); n = int(round(T/dt))
    if a['drop'] == 'wall': L.shapes = nowall
    def save(): json.dump(res, open(out, 'w'))
    for i in range(1, n+1):
        if a['spoil'] and abs(z['t']-float(a['spoil'].split('@')[1])) < 1e-9: C_ = z['C'].copy(); C_[4*M.nb:] *= float(a['spoil'].split('@')[0]); z = dict(z, C=C_)      # planted fault: the flow round the bodies made weaker
        if any(abs(z['t']-x) < 1e-9 for x in at):
            for spec in a['br'].split('/'):
                k = dict(p.split(':') for p in spec.split(';')); cb = dict(c, h=float(k.get('h', h)), dt=dt*float(k.get('dt', 1)), look=k.get('look', c['look']).replace('_', ','), nq=int(k.get('nq', c['nq']))); y = z; sub = int(round(dt/cb['dt'])); o = dict(t0=z['t'], spec=spec, rows=[])
                for _ in range(int(a['m'])):
                    if y['t'] > T-1e-9: break
                    F = 0.
                    for _ in range(sub): y, f, r = M.step(y, cb); F = F+f/sub
                    o['rows'].append(dict(t=y['t'], Fm=F.tolist(), n=r['n'])); print('   branch', spec, 'from %.3f' % o['t0'], 't %.3f' % y['t'], np.round(F, 2), round(time.time()-t0), 's', flush=True)
                res['br'].append(o); save()
        z, F, r = M.step(z, c); r.update(t=z['t'], Fm=F.tolist()); res['rows'].append(r); print('%.3f' % z['t'], 'F', np.round(F, 2), 'n', r['n'], 'miss', r['miss'], round(time.time()-t0), 's', flush=True)
        save()
if __name__ == '__main__': main(sys.argv[1], dict(z.split('=', 1) for z in sys.argv[2:]))

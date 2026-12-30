"""Rigid told bodies through ANY form of the round by its public door alone (IFACE.md): solve(S, cell) -> P, at(x). Rule as in rig.py; the form keeps its own functions, points, solver and settings.
python rigi.py OUT form=joi|lat|str scene=rnd_r0_tu rho=1000 dt=.05 [cell=1] [look=0]"""
import sys, json, time, math, os, importlib, multiprocessing as mp, numpy as np, scenes as Z, march as W, scene8
MOD = dict(joi='joi8', lat='latform', str='strform', lat1b='lat1bform')
class Stand(scene8.Scene):
    """a scene of the round's format, made in memory: told bodies (density nought inside), unit forces and the torque on each, and the old flow"""
    def __init__(s, polys, rest, q, room, al, old):
        super().__init__(dict(name='step', kind='dense', room=list(room), rho=al, bodies=[dict(outline=p.tolist(), rest=r.tolist(), pose=dict(type='rigid', c=list(z[:2]), th=float(z[2])), stiff='rigid', rho=0.) for p, r, z in zip(polys, rest, q)], loads=[])); s.w = old; s.q = q; s.names = ['old']+['%d%s' % (i, k) for i in range(len(q)) for k in 'xyt']; s.A = [(scene8.area(p)[0], scene8.area(p)[2]) for p in polys]
    def force(s, j, x, lab):
        o = np.zeros((len(x), 2))
        if j == 0:
            k = np.flatnonzero(lab == -1)
            if len(k) and s.w is not None and s.rho0: o[k] = s.rho0*(s.w(x[k]) if mp.current_process().daemon else W.pmap(s.w, x[k], 1500))
            return o
        i, c = divmod(j-1, 3); k = lab == i; y = x[k]-s.q[i][:2]; o[k] = np.stack([-y[:, 1], y[:, 0]], 1)/s.A[i][1] if c == 2 else np.array([c == 0, c == 1])/s.A[i][0]; return o
class Flow(W.Flow):
    def raw(s, X): return s.f(X)@s.c
a = dict(scene='str', rho='100', dt='.05', e='.25', form='joi', cell='1', look='0', n='', t0='0', start='')
def run(out, kw):
    opt = {k: float(v) for k, v in kw.items() if k not in a}; opt.update({k: int(opt[k]) for k in ('ng',) if k in opt}); a.update(kw); rho, dt, e, cell, look = (float(a[k]) for k in ('rho', 'dt', 'e', 'cell', 'look')); sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B); room = np.array(sc['room'], float).max(0); g1, g2 = (1-e)*dt/2, e*dt; t_ = float(a['t0']); n = int(a['n'] or round((sc['T']-t_)/dt)); sh = [np.array(b['shape'], float) for b in B]; form = importlib.import_module(MOD[a['form']]); poly = lambda q: [s@W.rot(p[2]).T+p[:2] for s, p in zip(sh, q)]; hard = np.ones(nb, bool)
    def solve(q, g, w, U):
        P = poly(q); S = Stand(P, [s@W.rot(look) for s in sh], [np.r_[z[:2], z[2]+look] for z in q], room, rho/g, w); r = form.solve(S, cell, **opt); M = np.asarray(r['P']); lam = np.linalg.solve(M[1:, 1:], U-M[1:, 0]); return Flow(r['at'], np.r_[1., lam], q, U, P, hard, room), -lam, dict(n=int(r['n']), pts=int(r['pts']), warn=[str(v) for v in r['warn']], t=[round(float(r['t_setup']), 1), round(float(r['t_solve']), 1)])
    pos = lambda t: np.array([Z.pose(b, t) for b in B], float); told = lambda t: np.array([Z.rate(b, t) for b in B], float).ravel(); q0 = pos(t_); F0 = Flow(None, None, q0, np.zeros(3*nb), poly(q0), hard, room)
    if t_: fld = scene8.Field(a['start']); F0 = Flow(lambda X: fld(X)[:, :, None], np.ones(1), q0, told(t_), poly(q0), hard, room)     # the outside flow at t0
    t0 = time.time(); res = dict(args=dict(a, trace='moved'), rows=[])
    assert sc['start'] == 'rest'
    for i in range(1, n+1):
        t = t_+(i-1)*dt; q1 = pos(t+g1); V1 = (q1-q0)/g1; mv0 = lambda X, tau: F0.moved(X, q0+tau*V1, V1); w1 = lambda X: F0.at(W.ride(X, mv0, g1, g1)); F1, f1, s1 = solve(q1, g1, w1, told(t+g1)); G = g1+g2; q2 = pos(t+dt); V2 = (q2-q1)/G; mid = lambda X, tau: 2*F1.moved(X, q1+tau*V2, V2)-F0.moved(X, q1+tau*V2, V2)
        def w2(X): Y = W.ride(X, mid, G, G); return 2*F1.at(Y)-w1(Y)
        F2, f2, s2 = solve(q2, g2, w2, told(t+dt)); Fm = (1-e)*f1+e*f2; res['rows'].append(dict(t=t+dt, F1=f1.tolist(), F2=f2.tolist(), Fm=Fm.tolist(), s1=s1, s2=s2)); F0, q0 = F2, q2; print('%.4f' % (t+dt), 'F1', np.round(f1, 2).tolist(), 'F2', np.round(f2, 2).tolist(), 'Fm', np.round(Fm, 3).tolist(), 'n', s2['n'], 'pts', s2['pts'], s1['t'], s2['t'], s1['warn'], s2['warn'], round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

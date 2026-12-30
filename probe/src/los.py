"""los.py: rig.py of the round-8 march (stripped coat, told rigid bodies) with switches that change ONE thing each, and an energy audit of every hand-over.
python los.py OUT scene=rnd_r0_tu rho=1000 dt=.05 [t0=.3 start=flow/..npz] [look=.785] and any of:
  sub=N    tracing back in N sub-steps (default 1)            hong=M  the hand-over (old-flow squares) summed with M Gauss points a side, the rest as before
  ng=M     all sums with M points a side (default 4)          lay=x   shortest ramp at most x layers of one solve (default 3)
  exact=1  tracing with the body's true pose and speed at every instant, not the mean rate of the part step (way / time)
  plant=p pd=d   control: the carried flow times (1-p) within d of a body      e=  share of the second solve    h=  room cell
Audit, both solves of a step (energies of the water, 1/2 rho u^2):  Kw carried flow at the hand-over points;  Kp of that, what the functions hold (its least-squares fit);  Kn after the solve."""
import sys, json, time, math, os, multiprocessing as mp, numpy as np, scipy.sparse as sp, scipy.linalg as la, scenes as Z, march as W
from strform import segd
a = dict(scene='str', rho='100', dt='.05', e='.25', form='str', h='1', look='0', n='', t0='0', start='', sub='1', hong='0', plant='0', pd='.05', map='0', exact='0')
BANDS = np.array([.005, .01, .02, .05, .1, .25, .5])       # map=1: carried energy and the part the functions miss, by distance from the body (8 bands) x (within .25 of a corner or not)
def psum(fun, n, block=4000):
    P = np.array_split(np.arange(n), max(1, n//block)); tot = None; add = lambda t, r: r if t is None else [x+y for x, y in zip(t, r)]
    if W.CORES > 1:
        global JOB; JOB = fun
        with mp.get_context('fork').Pool(W.CORES) as p:
            for r in p.imap_unordered(_call, P): tot = add(tot, r)
    else:
        for q in P: tot = add(tot, fun(q))
    return tot
def _call(q): return JOB(q)
def chol(A, b, lift, it):
    dg = np.diag(A); i = np.flatnonzero(dg > float(os.environ.get('DROP', 1e-26))*dg.max()); d = 1/np.sqrt(dg[i]); S = A[np.ix_(i, i)]*d[:, None]*d; r = d[:, None]*b[i]; I = np.diag_indices(len(i)); up = lift
    while True:
        M = S.copy(); M[I] += up
        try: L = la.cho_factor(M, lower=True, check_finite=False); break
        except la.LinAlgError: up *= 10
    z = la.cho_solve(L, r)
    for _ in range(it): z += la.cho_solve(L, r-S@z)
    C = np.zeros_like(b); C[i] = d[:, None]*z; return C, len(i), up/lift
def minimum(f, fh, al, mu, w, loads, g, plant=None, geo=None):
    """as march.minimum; the squares al |u - w|^2 are summed at the points of fh (the hand-over's), rubbing and loads at f's"""
    N = f.N; same = fh is f; ws = None if w is None else W.pmap(w, fh.x, 1500)
    if ws is not None and plant is not None: ws = ws*plant(fh.x, fh.tag)[:, None]
    def mass(q, r=None):
        x, wt, t = fh.x[q], fh.wt[q], fh.tag[q]; r = fh.rows(x) if r is None else r; am = wt*al[t]; M = (r[0].T@sp.diags(am)@r[0]+r[1].T@sp.diags(am)@r[1]).tocsr()
        if ws is None: return [M, np.zeros(N), 0.]
        return [M, r[0].T@(am*ws[q, 0])+r[1].T@(am*ws[q, 1]), .5*float((am*(ws[q]**2).sum(1)).sum())]
    def visc(q, r=None):
        x, wt, t = f.x[q], f.wt[q], f.tag[q]; r = f.rows(x) if r is None else r; D = lambda v: sp.diags(np.sqrt(wt*v)); m = mu[t]; A = sp.vstack([D(2*m)@r[2], D(2*m)@r[5], D(m)@(r[3]+r[4])]).tocsr(); F = []
        for v in loads(x, t): v = v*wt[:, None]; F.append(r[0].T@v[:, 0]+r[1].T@v[:, 1])
        return [(A.T@A).tocsr(), np.stack(F, 1)]
    if same:
        def both(q): r = f.rows(f.x[q]); return visc(q, r)+mass(q, r)
        Kv, Fl, M, b, kw = psum(both, len(f.x))
    else: Kv, Fl = psum(visc, len(f.x)); M, b, kw = psum(mass, len(fh.x))
    Kv = Kv.toarray(); M = M.toarray(); F = np.concatenate([b[:, None], Fl], 1); C, n, up = chol(Kv+M, F, float(os.environ.get('LIFT', 1e-13)), 6)
    cp, _, _ = chol(M, b[:, None], 1e-10, 2); kp = .5*float(b@cp[:, 0])
    inf = dict(n=n, up=up, Kw=g*kw, Kp=g*kp)
    if geo is not None and ws is not None:
        def res(q):
            x, t = fh.x[q], fh.tag[q]; r = fh.rows(x); am = .5*g*fh.wt[q]*al[t]; d = ws[q]-np.stack([r[0]@cp[:, 0], r[1]@cp[:, 0]], 1); dw, dc = geo(x); k = np.searchsorted(BANDS, dw)+8*(dc < .25); return [np.bincount(k, am*(ws[q]**2).sum(1), 16), np.bincount(k, am*(d**2).sum(1), 16)]
        mc, mm = psum(res, len(fh.x)); inf.update(map_carried=mc.round(4).tolist(), map_miss=mm.round(5).tolist())
    return C, F, M, Kv, inf
def run(out, kw):
    o = {k: v for k, v in kw.items() if k not in a}; a.update({k: v for k, v in kw.items() if k in a}); opt = {k: tuple(map(float, v.split(','))) if ',' in v else int(v) if k in ('depth', 'nq', 'ramps', 'cap', 'ng') else float(v) for k, v in o.items()}
    rho, dt, e, h, look, plant, pd = (float(a[k]) for k in ('rho', 'dt', 'e', 'h', 'look', 'plant', 'pd')); sub, hong = int(a['sub']), int(a['hong']); sc = Z.scene(a['scene'], rho); B = sc['bodies']; nb = len(B); room = np.array(sc['room'], float).max(0); g1, g2 = (1-e)*dt/2, e*dt; t_ = float(a['t0']); n = int(a['n'] or round((sc['T']-t_)/dt))
    sh = [np.array(b['shape'], float) for b in B]; AI = []
    for p in sh: q = np.roll(p, -1, 0); c = p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1]; AI.append((c.sum()/2, (c*((p**2).sum(1)+(p*q).sum(1)+(q**2).sum(1))).sum()/12))
    poly = lambda q: [s@W.rot(p[2]).T+p[:2] for s, p in zip(sh, q)]
    def ride(X, f, tau, g):
        for j in range(sub): X = W.ride(X, f, tau-j*g/sub, g/sub)
        return X
    def solve(q, g, w, told):
        al = rho/g; P = poly(q); bod = [dict(poly=p, mu=None, th=z[2]) for p, z in zip(P, q)]; f = W.FORMS['str'](bod, room, al, h, look, **opt); fh = W.FORMS['str'](bod, room, al, h, look, **dict(opt, ng=hong)) if hong else f
        if hong: assert fh.N == f.N
        def loads(x, t):
            r = []
            for i in range(nb): m = (t == i)*1.; y = x-q[i, :2]; r += [np.stack([m/AI[i][0], 0*m], 1), np.stack([0*m, m/AI[i][0]], 1), np.stack([-y[:, 1], y[:, 0]], 1)*(m/AI[i][1])[:, None]]
            return r
        def pl(x, t):
            d = np.min([segd(x, p) for p in P], 0); return np.where((t < 0) & (d < pd), 1-plant, 1.)
        geo = lambda x: (np.min([segd(x, p) for p in P], 0), np.min([np.hypot(*(x-c).T) for p in P for c in p], 0))
        als = np.r_[np.zeros(nb), al]; mu = np.r_[np.zeros(nb), 1.]; C, F, M, Kv, inf = minimum(f, fh, als, mu, w, loads, g, pl if plant else None, geo if int(a['map']) else None); G = F[:, 1:].T@C[:, 1:]; b = F[:, 1:].T@C[:, 0]; lam = np.linalg.solve(G, told-b); U = b+G@lam; c = C[:, 0]+C[:, 1:]@lam
        inf.update(pts=len(f.x), hpts=len(fh.x), Kn=.5*g*float(c@M@c), D=float(c@Kv@c)); return W.Flow(f, c, q, U, P, np.ones(nb, bool), room), U, -lam, inf
    told = lambda t: np.array([Z.rate(b, t) for b in B], float).ravel(); pos = lambda t: np.array([Z.pose(b, t) for b in B]); q0 = pos(0.); U0 = np.zeros(3*nb); t0 = time.time(); assert sc['start'] == 'rest'
    F0 = W.Flow(None, None, q0, U0, poly(q0), np.ones(nb, bool), room)
    if t_:
        import rig, scene8; fld = scene8.Field(a['start']); q0 = pos(t_); U0 = told(t_); F0 = rig.Start(fld, q0, U0, poly(q0), np.ones(nb, bool), room)
    res = dict(args=dict(a, **o, trace='moved'), rows=[])
    ex = int(a['exact'])
    for i in range(1, n+1):
        t = t_+(i-1)*dt; q1 = pos(t+g1); V1 = (q1-q0)/g1; at0 = F0.at; mv0 = (lambda X, tau: F0.moved(X, pos(t+tau), told(t+tau))) if ex else (lambda X, tau: F0.moved(X, q0+tau*V1, V1)); w1 = lambda X: at0(ride(X, mv0, g1, g1)); F1, U1, f1, s1 = solve(q1, g1, w1, told(t+g1)); G = g1+g2; q2 = pos(t+dt); V2 = (q2-q1)/G
        mid = (lambda X, tau: 2*F1.moved(X, pos(t+g1+tau), told(t+g1+tau))-F0.moved(X, pos(t+g1+tau), told(t+g1+tau))) if ex else (lambda X, tau: 2*F1.moved(X, q1+tau*V2, V2)-F0.moved(X, q1+tau*V2, V2))
        def w2(X): Y = ride(X, mid, G, G); return 2*F1.at(Y)-w1(Y)
        F2, U2, f2, s2 = solve(q2, g2, w2, told(t+dt)); Fm = (1-e)*f1+e*f2; res['rows'].append(dict(t=t+dt, q=q2.tolist(), F1=f1.tolist(), F2=f2.tolist(), Fm=Fm.tolist(), s1=s1, s2=s2)); F0, U0, q0 = F2, U2, q2
        print('%.4f' % (t+dt), 'Fm', np.round(Fm, 3), 'n', s2['n'], 'pts', s2['pts'], s2['hpts'], 'up', s1['up'], s2['up'], 'solve1 Kw %.5g Kp %.5g Kn %.5g  solve2 Kw %.5g Kp %.5g Kn %.5g' % (s1['Kw'], s1['Kp'], s1['Kn'], s2['Kw'], s2['Kp'], s2['Kn']), round(time.time()-t0), 's', flush=True); json.dump(res, open(out, 'w'))
if __name__ == '__main__': run(sys.argv[1], dict(z.split('=') for z in sys.argv[2:]))

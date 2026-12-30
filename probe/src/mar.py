"""mar.py WHO SCENE.json POINT dt=.05 cell=1 t0=.4 T=.7 [ng=] [plant=2e-4]: a told body travels; any frozen form, carried by round 8's rule (two solves a step, share e = 1/4; march.py's carrying, unchanged). A judge's program: the forms' own functions, points and (1c, 1b) solver; only the sums are spread over processes and the energies kept apart.
Books of a step: K = energy of the water at the form's own points. handed = what the old flow brings to this step (both parts), spent = rubbed away, work = of the driver, loss = what the rule's plain share takes (never negative)."""
import sys, os, json, time, math, resource, multiprocessing as mp, numpy as np, scipy.sparse as sp, scipy.linalg as la
import scene8, scene9, march as W
CORES = int(os.environ.get('CORES', 4))
def pool(fun, tasks):
    global JOB; JOB = fun
    if CORES == 1: yield from map(fun, tasks); return
    with mp.get_context('fork').Pool(CORES) as p: yield from p.imap_unordered(_go, tasks)
def _go(t): return JOB(t)
class Stand(scene8.Scene):                         # water of density al, one told body, loads: old flow, unit force x, y, unit torque
    def __init__(s, P, rest, q, room, al, w): super().__init__(dict(name='step', kind='dense', room=list(room), rho=al, bodies=[dict(outline=P.tolist(), rest=rest.tolist(), pose=dict(type='rigid', c=list(map(float, q[:2])), th=float(q[2])), stiff='rigid', rho=0.)], loads=[])); s.w, s.q = w, q; s.names = ['old', 'x', 'y', 't']; s.A = scene8.area(P)[0], scene8.area(P)[2]; s.last = None
    def force(s, j, x, lab):
        o = np.zeros((len(x), 2))
        if j == 0:
            k = np.flatnonzero(lab == -1)
            if len(k): o[k] = s.w(x[k])
            s.last = o.copy(); return s.rho0*o
        k = lab == 0; y = x[k]-s.q[:2]; o[k] = np.stack([-y[:, 1], y[:, 0]], 1)/s.A[1] if j == 3 else np.array([j == 1, j == 2])/s.A[0]; return o
def lat_solve(M, S, cell, k):                      # Form.build of the frozen file, block by block in several processes; nothing else changed
    f = M.Form(S, cell, 1., 1., **k); x, w, lab, own = f.points(); f.pts = len(x); c = np.floor(x/f.h*2048).astype(np.int64); o = np.argsort(sum(((c[:, a] >> b) & 1) << (2*b+a) for a in (0, 1) for b in range(17)), kind='stable'); x, w, lab, own = x[o], w[o], lab[o], own[o]; B = np.array_split(np.arange(len(x)), len(x)//1200+1); T = [B[i::16*CORES] for i in range(16*CORES)]
    def part(L):
        K, Q, F, ww = M.Sum(f.N), sp.csr_matrix((f.N, f.N)), np.zeros((f.N, 4)), 0.
        for q in L:
            G, Hs, r = f.rows(x[q], lab[q]); _, gx, gy, xx, xy, yy = G; wt = w[q].copy(); r = np.clip(r, 0, None); su = np.maximum(r+sum(Hs), 1e-300)
            for i, h in [(-1, r), (0, Hs[0])]: m = own[q] == i; wt[m] *= (h/su)[m]
            mu = np.where(lab[q] < 0, 1., 0.); a = np.sqrt(wt*mu); A = [sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]; b = np.sqrt(wt*S.rho(lab[q])); R = [sp.diags(b)@gx, sp.diags(b)@gy]; K.add(sp.vstack(A+R).tocsr()); R = sp.vstack(R).tocsr(); Q = Q+R.T@R
            for j in range(4):
                g = S.force(j, x[q], lab[q])*wt[:, None]
                if j == 0: ww += float((b**2)@(S.last**2).sum(1))
                if g.any(): F[:, j] += gy.T@g[:, 0]-gx.T@g[:, 1]
        return K.done(), [np.concatenate(z) for z in zip(*K.Q)], Q, F, ww
    K, Q, F, ww, V = 0, 0, 0, 0., []
    for a, b, c, d, e in pool(part, [t for t in T if len(t)]): K = K+a; V.append(b); Q = Q+c; F = F+d; ww += e
    v, c, k_ = [np.concatenate(z) for z in zip(*V)]; f.K, f.F, f.A = K.tocsr(), F, sp.csr_matrix((v, c, np.r_[0, np.cumsum(k_)]), (len(k_), f.N)); f.solve(); return f, f.x, f.F, Q, f.K-Q, ww, dict(n=f.n, pts=f.pts, res=f.res, steps=f.steps)
def str_solve(S, cell, k):                         # the stripped coat as in round 8's march: its functions, thin points along the walls, the march's dense factor
    b = S.bodies[0]; f = W.Str([dict(poly=b.outline, mu=None, th=b.pose.th)], S.room, S.rho0, cell, **k); N = f.N
    def part(q):
        x, w, t = f.x[q], f.wt[q], f.tag[q]; r = f.rows(x); m = np.where(t < 0, 1., 0.); D = lambda v: sp.diags(np.sqrt(w*v)); A = sp.vstack([D(2*m)@r[2], D(2*m)@r[5], D(m)@(r[3]+r[4])]).tocsr(); R = sp.vstack([D(m*S.rho0)@r[0], D(m*S.rho0)@r[1]]).tocsr(); F = []
        for j in range(4): g = S.force(j, x, t)*w[:, None]; F.append(r[0].T@g[:, 0]+r[1].T@g[:, 1]); ww = float((w*m*S.rho0)@(S.last**2).sum(1)) if j == 0 else ww
        return A.T@A, R.T@R, np.stack(F, 1), ww
    V, Q, F, ww = 0, 0, 0, 0.
    for a, b_, c, d in pool(part, np.array_split(np.arange(len(f.x)), max(1, len(f.x)//4000))): V, Q, F, ww = V+a, Q+b_, F+c, ww+d
    K = (V+Q).toarray(); dg = np.diag(K); i = np.flatnonzero(dg > 1e-26*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b_ = d[:, None]*F[i]; I = np.diag_indices(len(i)); up = 1e-13
    while True:
        M = A.copy(); M[I] += up
        try: L = la.cho_factor(M, lower=True, check_finite=False); break
        except la.LinAlgError: up *= 10
    z = la.cho_solve(L, b_)
    for _ in range(6): z += la.cho_solve(L, b_-A@z)
    x = np.zeros_like(F); x[i] = d[:, None]*z; f.at = lambda X: (lambda r: np.stack([r[0]@x, r[1]@x], 1))(f.rows(X)); return f, x, F, Q, V, ww, dict(n=len(i), pts=len(f.x), up=up/1e-13, res=float(abs(b_-A@z).max()/abs(b_).max()))
class Flow(W.Flow):
    def raw(s, X): return s.f(X)@s.c
def ride(X, f, tau, g, sub): return W.ride(X, f, tau, g)
def run(who, path, point, o):
    d = json.load(open(path)); nm = d['name']; dt, cell, t0, T, e = float(o.pop('dt', .05)), float(o.pop('cell', 1)), float(o.pop('t0', .4)), float(o.pop('T', .7)), .25; plant = float(o.pop('plant', 0)); start = o.pop('start', 'out/%s-%s-start.npz' % (nm, point)); tag = o.pop('tag', ''); k = {a: int(b) if a in ('ng', 'cap') else float(b) for a, b in o.items()}; rho = scene9.POINT[point]; room = np.array(d['room']); rest = np.array(d['rest']); q00, V = np.array(d['q0']), np.array(d['V']); ra = scene9.ramp; pos = lambda t: (q00+ra(t)[0]*V)[None]; told = lambda t: ra(t)[1]*V; poly = lambda q: [rest@W.rot(q[0, 2]).T+q[0, :2]]; hard = np.array([True]); g1, g2 = (1-e)*dt/2, e*dt; n = int(round((T-t0)/dt)); os.makedirs('out', exist_ok=True)
    if who != 'str': M = __import__({'1c': 'form1c', '1b': 'form1b', '1': 'latform'}[who])
    def solve(q, g, w, U):
        P = poly(q); S = Stand(P[0], rest, q[0], room, rho/g, w); f, x, F, Q, Vm, ww, c = str_solve(S, cell, k) if who == 'str' else lat_solve(M, S, cell, k); P4 = F.T@x; lam = np.linalg.solve(P4[1:, 1:], U-P4[1:, 0]); u = x@np.r_[1., lam]; return Flow(f.at, np.r_[1., lam], q, U, P, hard, room), lam, dict(c, M=float(u@(Q@u)), V=float(u@(Vm@u)), uw=float(F[:, 0]@u), ww=ww, W=float(lam@U))
    q0 = pos(t0)
    if t0: fld = scene8.Field(start); F0 = Flow(lambda X: fld(X)[:, :, None], np.ones(1), q0, told(t0), poly(q0), hard, room)
    else: F0 = Flow(None, None, q0, np.zeros(3), poly(q0), hard, room)
    K0 = None if t0 else 0.; tt = time.time(); rows = []; res = dict(who=who, scene=nm, point=point, dt=dt, cell=cell, t0=t0, plant=plant, k=k, rows=rows)
    for i in range(1, n+1):
        t = t0+(i-1)*dt; q1 = pos(t+g1); V1 = (q1-q0)/g1; mv0 = lambda X, tau: F0.moved(X, q0+tau*V1, V1); w1 = lambda X: (1+plant)*F0.at(W.ride(X, mv0, g1, g1)); F1, f1, s1 = solve(q1, g1, w1, told(t+g1)); G = g1+g2; q2 = pos(t+dt); V2 = (q2-q1)/G; mid = lambda X, tau: 2*F1.moved(X, q1+tau*V2, V2)-F0.moved(X, q1+tau*V2, V2)
        def w2(X): Y = W.ride(X, mid, G, G); return 2*F1.at(Y)-w1(Y)
        F2, f2, s2 = solve(q2, g2, w2, told(t+dt)); Kw1, K1, K2, Kw2 = g1/2*s1['ww'], g1/2*s1['M'], g2/2*s2['M'], g2/2*s2['ww']; Km = 4*K1-2*g1*s1['uw']+Kw1; K0 = Kw1 if K0 is None else K0; h1, h2 = Kw1-K0, Kw2-Km; row = dict(t=t+dt, F=((1-e)*f1+e*f2).tolist(), F1=f1.tolist(), F2=f2.tolist(), K=K2, K0=K0, hand=[h1, h2], loss=K2-g2*s2['uw']+Kw2, spent=2*g1*s1['V']+g2*s2['V'], work=2*g1*s1['W']+g2*s2['W'], n=s2['n'], pts=s2['pts'], res=s2['res'], up=s2.get('up'))
        rows.append(row); F0, q0, K0 = F2, q2, K2; print('%.4f F %s K %.5g hand %+.3g %+.3g loss %.3g spent %.4g work %.4g rest %.1e n %d pts %d res %.0e up %s %.0fs %.1f GiB' % (row['t'], np.round(row['F'], 4).tolist(), K2, h1, h2, row['loss'], row['spent'], row['work'], K2-row['K0']+row['spent']-row['work']-h1-h2+row['loss'], row['n'], row['pts'], row['res'], row['up'], time.time()-tt, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss+CORES*resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)/2**20), flush=True); json.dump(res, open('out/mar-%s-%s-%s-%g-%g%s.json' % (who, nm, point, dt, cell, tag), 'w'))
if __name__ == '__main__': run(sys.argv[1], sys.argv[2], sys.argv[3], dict(v.split('=') for v in sys.argv[4:]))

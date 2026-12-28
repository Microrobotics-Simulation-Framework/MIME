"""scoring. python atl.py OUT TASK SEED NUMBERS"""
import sys, json, time, math, traceback, numpy as np, iface, mscene as ms, sc as S, tru, leanb
import os, importlib, zpot, zpot_space as zs
leanb = importlib.import_module(os.environ.get('LEAN', 'leanb')); HS = (1.,); NZ = os.environ.get('LEAN', 'leanb') == 'leanb'
zs.OPT.update(nq=14, nqo=10, nlow=9)
L = lambda x: np.asarray(x, float).tolist()
def eig(R, Q):
    """smallest and largest error over all motions, %"""
    C = np.linalg.cholesky((Q+Q.T)/2); M = np.linalg.solve(C, np.linalg.solve(C, (R+R.T)/2).T); e = np.linalg.eigvalsh((M+M.T)/2)-1; return [100*float(e[0]), 100*float(e[-1])]
def ferr(u, v, big):
    """flow: rms error over rms, and largest error over the body speed, %"""
    d = np.hypot(*np.moveaxis(u-v, -1, 0)); return [100*float(np.sqrt((d**2).mean()/max((v**2).sum(-1).mean(), 1e-300))), 100*float(d.max()/big)]
def Bform(P, ref, off, h, a, w=None, U=None, **k):
    t = time.time(); s = leanb.Space(P, ref, off, h, a, w=w, **k); d = dict(nnz=s.nnz, n=s.n, pts=s.npt, ns=s.ns); C, F = s.solve(U, 1. if w else 0.); d['sec'] = time.time()-t; return s, C, F, d
def bflow(s, C, X):
    """speeds for several columns: (points, columns, 2)"""
    o = np.zeros((len(X), C.shape[1], 2)); I = np.floor((X-s.off)/s.h).astype(int)
    for g in leanb.groups(I): c = C[s.index(I[g[0]])]; T = s.rows(X[g], I[g[0]], False); o[g, :, 0] = T[0]@c; o[g, :, 1] = T[1]@c
    return o
def true_energy(s, C, nq=20):
    """same functions, same numbers, energy by far more points: what the found flow really costs over what the form says"""
    z = leanb.Space(s.P, s.ref, s.off, s.h, s.a, Ls=s.Ls, nq=nq, reach=s.D/s.h, nk=s.nk, small=.02, fac=1.4); E = lambda t: np.einsum('ij,ij->j', C[t.i]/t.q[:, None], t.A@(C[t.i]/t.q[:, None])); return E(z)/E(s)-1
def Zform(sc, h, off, a=0., w=None, field=False, solids=None):
    t = time.time(); SO = solids or iface.placed(sc, np.zeros((iface.nbody(sc), 3))); nb = len(SO); bit, _ = zpot.alive_bits(sc)[0]; s = zs.Space(sc, bit, SO, h, off, rho_dt=a, old=w); A = s.level(); m = 3*nb+(w is not None); U = np.eye(m)
    x = zs.direct(A, U); G = sum((lambda e: e.T@e)(r@x[ix]+T@U) for r, T, ix in zip(A.R, A.T, A.ix)); d = dict(nnz=iface.held(A.S), tri=int(sum(r.shape[0]*r.shape[1]-r.shape[0]*(r.shape[0]-1)//2 if r.shape[0] <= r.shape[1] else r.size for r in A.R)), n=int(A.n), pts=s.np, sec=time.time()-t)
    return G, (s, A, x) if field else None, d
def zflow(f, X, U): return np.moveaxis(zpot.Field(*f[:2], f[2]@U[:f[2].shape[1]], U[:f[2].shape[1]] if len(U) == f[2].shape[1] else U)(X)[:, :2], 2, 0)
def rest(sc, off, inf, X, hs=(1., .5), hz=((1., 3), (2., 1)), qs=(1., .6), nr=96, nt=None, hid=(1., .5), **k):
    """truth, form, frozen form at rest"""
    room, B, ref = S.polys(sc, n=nr); d = dict(inf); m = 3*len(B); mt = [tru.T(room, B, ref, 0., q) for q in qs]; Q = mt[-1].R; d['truth_self'] = eig(mt[0].R, Q); d['tri'] = mt[-1].tri; ut = [mt[-1].at(x)[:, :-1] for x in X]; u0 = [mt[0].at(x)[:, :-1] for x in X]; size = max(np.hypot(*(B[0]-ref[0]).T)); big = np.array([1., 1., size]*len(B)); fe = lambda u: [[ferr(u[j][:, c], ut[j][:, c], big[c]) for c in range(m)] for j in (0, 1)]; Q2 = Q; d['flow_self'] = fe(u0)
    if nt: Q2 = tru.T(room, S.polys(sc, n=nt)[1], ref, 0., .6).R; d['poly_vs_disc'] = eig(Q, Q2)
    for h in hs:
        for j, o in enumerate(off):
            try:
                s, C, F, e = Bform([room]+B, ref, o*h, h, 0., None, np.eye(m), **k); e['e'] = eig(F, Q); e['diag'] = L(100*(np.diag(F)/np.diag(Q)-1))
                if nt: e['e_disc'] = eig(F, Q2)
                if j == 0: e['flow'] = fe([bflow(s, C, x) for x in X]); e['hid'] = L(100*true_energy(s, C)) if h in hid else None
            except Exception as x: e = dict(stop=repr(x)[:200])
            d.setdefault('B%g' % h, []).append(e); print(inf['kind'], h, j, {k: v for k, v in e.items() if k != 'flow'}, flush=True)
    for h, n in hz:
        for j, o in enumerate(off[:n]):
            try:
                G, f, e = Zform(sc, h, o*h, field=j == 0); e['e'] = eig(G, Q2); e['diag'] = L(100*(np.diag(G)/np.diag(Q2)-1))
                if f: e['flow'] = fe([zflow(f, x, np.eye(m)) for x in X])
            except Exception as x: e = dict(stop=repr(x)[:200], tb=traceback.format_exc()[-300:])
            d.setdefault('Z%g' % h, []).append(e); print(inf['kind'], 'Z', h, j, {k: v for k, v in e.items() if k != 'flow'}, flush=True)
    return d
def vec(F, T, size):
    """error of force and of torque, % of the true force (torque: of the true torque or force x size, the larger)"""
    F, T = np.reshape(F, (-1, 3)), np.reshape(T, (-1, 3)); f = np.hypot(*T[:, :2].T); return [100*float((np.hypot(*(F-T)[:, :2].T)/f).max()), 100*float((abs((F-T)[:, 2])/np.maximum(abs(T[:, 2]), size*f)).max())]
def dense(sc, off, inf, X, a, q, old, hs=(1., .5), hz=((1., 1), (.5, 1), (2., 1)), qs=(1., .7), **k):
    """one dense step with told speeds; old: flow function or None"""
    room, B, ref = S.polys(sc); q = np.ravel(q); w = old or (lambda X: np.zeros((len(X), 2))); mt = [tru.T(room, B, ref, a, z, w) for z in qs]; q1 = np.r_[q, 1.]; F = [t.F@q1 for t in mt]; Ft = F[-1]; size = max(np.hypot(*(B[0]-ref[0]).T)); d = dict(inf, a=a, F=L(Ft), unit=L(np.diag(mt[-1].R)), truth_self=vec(F[0], Ft, size), tri=mt[-1].tri); ut = [np.einsum('njd,j->nd', mt[-1].at(x), q1) for x in X]; big = np.hypot(*q.reshape(-1, 3)[:, :2].T).max()+size*abs(q[2::3]).max(); big = big if big > 0 else max(np.hypot(*u.T).max() for u in ut)
    d['F_scale'] = float(np.hypot(*Ft[:2])/np.diag(mt[-1].R)[:2].mean()/big)
    for h in hs:
        for j, o in enumerate(off):
            try:
                s, C, f, e = Bform([room]+B, ref, o*h, h, a, w, q, **k); f = f[:, 0]; e.update(F=L(f), e=vec(f, Ft, size), eU=eig(leanb.Space.solve(s, np.eye(len(q)))[1], mt[-1].R))
                if j == 0: e['flow'] = [ferr(bflow(s, C, x)[:, 0], u, big) for x, u in zip(X, ut)]; e['hid'] = L(100*true_energy(s, C))
            except Exception as x: e = dict(stop=repr(x)[:200])
            d.setdefault('B%g' % h, []).append(e); print(a, h, j, e, flush=True)
    for h, n in hz:
        for o in off[:n]:
            try: G, f, e = Zform(sc, h, o*h, a, w, field=True); f_ = (G@q1)[:len(q)]; e.update(F=L(f_), e=vec(f_, Ft, size), eU=eig(G[:len(q), :len(q)], mt[-1].R), flow=[ferr(np.moveaxis(zpot.Field(f[0], f[1], f[2]@q1[:, None], q[:, None])(x)[0, :2], 0, 1), u, big) for x, u in zip(X, ut)])
            except Exception as x: e = dict(stop=repr(x)[:200], tb=traceback.format_exc()[-300:])
            d.setdefault('Z%g' % h, []).append(e); print(a, 'Z', h, e, flush=True)
    return d
def past(sc, q, dt, a, n=2, z=.8):
    """true old flow: slow flow 1 + n steps back, then n true steps; the scene stands at the end"""
    nb = iface.nbody(sc); q = np.reshape(q, (nb, 3)); w = None
    for i in range(n, -1, -1): room, B, ref = S.polys(sc, iface.placed(sc, -(i+1)*dt*q)); w = tru.T(room, B, ref, 0. if i == n else a, z, w).flow(q)
    return w
def least(room, B): return min([float(min(ms.segd(room, b).min(), ms.segd(b, room).min())) for b in B]+[float(min(ms.segd(b, c).min(), ms.segd(c, b).min())) for j, b in enumerate(B) for c in B[:j]])
def put(d): open(sys.argv[1], 'a').write(json.dumps(d, default=lambda o: np.asarray(o).tolist())+'\n')
def cs(seed, i):
    """dense case number i"""
    sc, off, inf = S.make(seed, i, True); room, B, ref = S.polys(sc); r = S.rng(seed, i, 8); X = S.pts(r, room, B); a = float(np.exp(r.uniform(np.log(100), np.log(1e5)))); q = []
    for b in B: z = r.uniform(0, 6.28); q.append([math.cos(z), math.sin(z), r.uniform(-1, 1)])
    dt = min(1/64, .15*least(room, B)); return sc, off, dict(inf, dt=dt, q=q), X, a, np.array(q), dt
if __name__ == '__main__':
    task, seed = sys.argv[2], int(sys.argv[3])
    for i in map(int, sys.argv[4].split(',')):
        t = time.time(); inf = {}
        try:
            if task == 'rest': sc, off, inf = S.make(seed, i); room, B, ref = S.polys(sc); X = S.pts(S.rng(seed, i, 7), room, B); d = rest(sc, off[:2], inf, X, hs=HS, hz=((1., 1),) if NZ else (), hid=HS, qs=(1.3, .7))
            if task == 'dense': sc, off, inf, X, a, q, dt = cs(seed, i); d = dense(sc, off[:2], inf, X, a, q, past(sc, q, dt, a), hs=HS, hz=((1., 1),) if NZ else ())
        except Exception: d = dict(inf, crash=traceback.format_exc()[-800:]); print(d['crash'])
        d.update(task=task, i=i, sec=time.time()-t); put(d)

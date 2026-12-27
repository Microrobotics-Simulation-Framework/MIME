"""what one step costs: python cost.py FORM A KEY,.. H,..  -> unknowns, stored numbers, set-up, direct solve, and for the forms with a plane iterative solver the steps until the force is right to a given share.
Solver error = worst mixture of motions, read in the best way each form allows (second order in the error of the field)."""
import sys, json, os, time, zlib, numpy as np, scipy.linalg as sl, scipy.sparse as sp, iface, fresh
fm, a = sys.argv[1], float(sys.argv[2]); os.makedirs('out', exist_ok=True); o = []; EPS = (5e-3, 2e-3, 1e-3, 1e-8)
def steps(H, R):
    """H: per column a list of error fields' maps e -> needed: list over iterations of the error matrix"""
    L = np.linalg.cholesky(R); e = [float(np.abs(np.linalg.eigvals(sl.solve_triangular(L, sl.solve_triangular(L, M, lower=True).T, lower=True))).max()) for M in H]; return {('%g' % t): next((k for k, v in enumerate(e) if max(e[k:]) <= t), None) for t in EPS}, e
def second(sc, key, h, off):
    import zpot, zpot_space as zs
    S = iface.placed(sc, np.zeros((iface.nbody(sc), 3))); nb = iface.nbody(sc); (bit, _), = zpot.alive_bits(sc); s = zs.Space(sc, bit, S, h, off, rho_dt=a); sv = zs.Solver(s); A = sv.A; U = np.eye(3*nb); X = zs.direct(A, U); R = sum((R_@X[ix]+T@U).T@(R_@X[ix]+T@U) for R_, T, ix in zip(A.R, A.T, A.ix)); c = zpot.counts(s, sv, 0); f = iface.fill(A.S); g = [iface.held(l.S) for l in sv.L]; lean = int(2*g[0]+sum(4*l.pstore+2*sum(C.size for _, _, _, C in l.pat) for l in sv.L[:-1])+2*sum(P.nnz for P in sv.P)+2*sum(g[:-1])+2*iface.fill(sv.L[-1].S)['fill']); N = 60; Y = np.zeros((N+1, A.n, 3*nb))
    for m in range(3*nb):
        x = np.zeros(A.n); r = A.resid(x[:, None], U[:, m:m+1])[:, 0]
        for it in range(1, N+1):
            z = sv.cycle(r); rn = r@z; p = z if it == 1 else z+rn/rz*p; rz = rn; y = A.apply(p); al = rn/(p@y); x = x+al*p; r = r-al*y; Y[it, :, m] = x
            if it % 8 == 0: r = A.resid(x[:, None], U[:, m:m+1])[:, 0]
    H = [(X-y).T@A.apply(X-y) for y in Y]; k, e = steps(H, R); return dict(unknowns=int(c['unknowns']), matrix=int(c['gathered']), triangles=int(c['matrix']), solver=int(c['solver']), touched=lean, touched_own=int(c['touched']), setup=float(c['setup']), patches=float(c['patches']), points=int(c['points']), cells=int(c['cells']), its=k, curve=e, **f)
def parked(sc, key, h, off):
    import vform, slv
    nb = iface.nbody(sc); po = vform.Pose(sc, np.zeros((nb, 3)), h, off, a); po.solve(np.eye(3*nb)); S, = po.sp; sv = slv.Solver(S); n = sv.n; fx = np.arange(S.N, S.N+3*nb); K = S.K; R = np.eye(3*nb); C = S.c; R = C.T@(K@C); al = np.repeat(S.cells, np.diff(S.cut), 0)
    film = S.T > 0; both = film & (S.T < 1); nx = 18+9*film*(S.pot is not None)+S.ng; setup = float(((nx+4.)**2).sum()+(nx[both].astype(float)**2).sum())
    mat = iface.held(S.A)+S.C.nnz; q = S.q; Z = sp.bmat([[S.A, S.C.T], [S.C, -1e-14*sp.eye(S.C.shape[0])]]).tocsc(); f = iface.fill(Z); Qr = sv.rs[0][0].shape[0]; store = 0; t = 0; pw = 0.
    for l in sv.L[:-1]:
        for e, z, F, R_ in l['pat']: store += len(e)*(len(e)+1)//2; t += 2*(len(e)**2+R_.nnz); pw += len(e)**3/3
        store += l['P'].nnz; t += 2*l['P'].nnz+l['A'].nnz
    store += sum(iface.held(l['A']) for l in sv.L[1:-1]); m = len(sv.L[-1]['q']); store += m*(m+1)//2; t += m*m; pw += m**3/3; lgn = Qr*max(np.log2(Qr), 1)*4; store += int(lgn); t += int(2*lgn)+S.A.nnz+3*S.C.nnz
    N = 80; ref = S.c[S.act]/S.sc[:, None]; pr = S.p[S.ok]*S.rn[S.ok][:, None]; Eu = np.zeros((N+1, n, 3*nb)); Ep = np.zeros((N+1, len(pr), 3*nb))
    for j in range(3*nb):
        b = np.r_[-S.sc*(K[S.act][:, fx].toarray()[:, j]), slv.level(S, -(S.B[S.ok][:, fx].toarray()[:, j])/S.rn[S.ok])]; op = lambda x: np.r_[sv.A0@x[:n]+sv.C.T@x[n:], sv.C@x[:n]]; V = [b/np.linalg.norm(b)]; Z_ = []; H = np.zeros((N+1, N)); Eu[0, :, j] = -ref[:, j]; Ep[0, :, j] = -pr[:, j]
        for k in range(N):
            z = sv.pre(V[k]); Z_.append(z); w = op(z)
            for _ in (0, 1):
                for i, v in enumerate(V): c = v@w; H[i, k] += c; w = w-c*v
            H[k+1, k] = np.linalg.norm(w); V.append(w/max(H[k+1, k], 1e-300)); y = np.linalg.lstsq(H[:k+2, :k+1], np.r_[np.linalg.norm(b), np.zeros(k+1)], rcond=None)[0]; d = sum(q_*zz for q_, zz in zip(y, Z_)); Eu[k+1, :, j] = d[:n]-ref[:, j]; Ep[k+1, :, j] = d[n:]-pr[:, j]
    M = [u.T@(sv.A0@u)+p.T@(sv.C@u)+(sv.C@u).T@p for u, p in zip(Eu, Ep)]; k, e = steps([(m_+m_.T)/2 for m_ in M], (R+R.T)/2); return dict(unknowns=n+len(pr), matrix=int(mat), solver=int(store), touched=int(t), setup=setup, patches=float(pw), points=int(S.np), cells=len(S.cells), its=k, curve=e, **f)
def present_(sc, key, h, off):
    import present, pr as prm, near
    T = [0., 0, 0.]; old = present.Ratio.__call__
    def cl(s, X, H): t = time.time(); r = old(s, X, H); T[0] += time.time()-t; T[1] += len(X); return r
    present.Ratio.__call__ = cl; t0 = time.time(); S = present.space(sc, np.zeros((iface.nbody(sc), 3)), h, off, rho=a, dt=1.); present.Ratio.__call__ = old; t1 = time.time()-t0; K = (S.MM+S.A).tocsr() if a else S.A; c = present.count(S, K); return dict(unknowns=int(c['unknowns']), matrix=int(c['matrix']), solver=None, touched=None, setup=float(c['setup']), patches=None, points=int(c['points']), cells=int(c['cells']), hmin=c['hmin'], its=None, fill=c['fill'], fillwork=c['fillwork'], place_asked=int(T[1]), place_share=round(T[0]/t1, 3))
if 'plus' in sys.argv: import zpot_space; zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
for h in map(float, sys.argv[4].split(',')):
    for key in sys.argv[3].split(','):
        sc, _ = fresh.get(key)
        for k in (0,):
            t = time.time(); r = dict(form=fm, a=a, key=key, h=h, k=k, plus='plus' in sys.argv)
            try: r.update(dict(Z=second, V=parked, P=present_)[fm](sc, key, h, fresh.offs(h)[k]))
            except Exception as e: import traceback; r['stop'] = repr(e)[:200]; traceback.print_exc()
            r['sec'] = round(time.time()-t); o.append(r); print({z: v for z, v in r.items() if z != 'curve'}, flush=True); json.dump(o, open('out/cost_%s_%x.json' % (fm, zlib.crc32(' '.join(sys.argv[1:]).encode())), 'w'))

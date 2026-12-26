"""python runq.py p|z|r|m SET NAMES H,H : one file a scene with the mean velocity of each unit square, old rule (256 points) and new. SET s: scenes of SEED1; c: SEED2; g: narrow gaps"""
import sys, os, time, json, resource, traceback, numpy as np
import iface, measure, mea
from iface import placed, pose, nbody, nend
code, st, names, hs = sys.argv[1:5]; SEED1, SEED2 = 1591673979, 942578673; opt = sys.argv[5] if len(sys.argv) > 5 else ''; TOP = 10 if opt == 'top10' else 6


def get(n):
    if st == 'g': import scn; return scn.get(n)
    if st == 'c': import genc as g; return g.one(SEED2, [q for q in g.REST if q[:2] == n[:2]][0], int(n[3:]))
    import gen as g; return g.one(SEED1, [q for q in g.GROUP if q[:2] == n[:2]][0], int(n[3:]), False)


def solve(sc, h, off):
    """resistance matrix and a function points -> (columns, points, 2); the lines of each code's own rest()"""
    P = pose(sc, 0.); info = {}
    if code == 'p':
        import present as c; c.NG = 13 if opt == 'ng13' else c.NG; S = c.space(sc, P, h, off); R = S.resist(); c.sound(R)
        w = c.reach(S); w = np.r_[w, np.maximum(np.abs(np.diag(R)[S.nm:]), 1e-300)] if S.nend else w; k, mk = c.marks(S, S.u, S.p, w); info.update(warn=k, res=float(S.res), net=mk['net']); return R, lambda X: np.array(S.at(X, list(S.u.T))), info
    if code == 'z':
        import zpot as c, zpot_kern as kn; nb, ne = nbody(sc), nend(sc); m = 3*nb+ne; S = placed(sc, P); R = np.zeros((m, m)); F = []
        for bit, _ in c.alive_bits(sc):
            sp = c.Space(sc, bit, S, h, off, keep=False); A = sp.level(); U = np.hstack([np.eye(3*nb), np.zeros((3*nb, ne))]); b = np.zeros((A.n, m)); G = sp.G
            for e in range(ne): b[A.nc*A.nt:, 3*nb+e] = G.Qz[e]/A.dz
            act = [k for k in range(m) if (k >= 3*nb and k-3*nb in G.has) or (k < 3*nb and k//3 in set(G.bod.tolist()))]; X = np.zeros((A.n, m)); X[:, act] = c.direct(A, U[:, act], b[:, act]); g, e = A.pair(X, U); z = X[A.nc*A.nt:]/A.dz[:, None]; r = np.vstack([g, G.Qz@z])
            D = sum((lambda f: f.T@f)(a@X[ix]+T@U) for a, T, ix in zip(A.R, A.T, A.ix)); r[:3*nb, :3*nb] = D[:3*nb, :3*nb]; r[3*nb:, 3*nb:] = D[3*nb:, 3*nb:]; R += r; F.append((G, c.Field(sp, A, X, U)))
        def f(X):
            u = np.zeros((m, len(X), 2))
            for G, q in F:
                i = np.flatnonzero(kn.where(X, G.seg, G.circ))
                if len(i): u[:, i] = np.moveaxis(q(X[i])[:, :2], 1, 2)
            return u
        return R, f, info
    if code == 'r':
        import ref as c, ngsolve as ng; k = c.size(c.REST, h, {}); p = k.pop('p'); f = c.flow(sc, P, p, h=h, **k); G = f.units(); m, e = 3*f.g.nb, nend(sc); E = c.ends(f, e); G = G+[f.solve(None, l) for l in E]; f.lifts(); R = np.zeros((m+e, m+e)); q = np.eye(m+e)[:, :m]
        for j, s in enumerate(G): R[:m, j] = -f.force(s, None if j < m else E[j-m]); R[m:, j] = [ng.InnerProduct(l.vec, s.vec) for l in E]
        info.update(leak=float(f.worst)); miss = [0]
        def g(X): u = f.at(G, X, q); info['miss'] = info.get('miss', 0)+int(getattr(f, 'miss', 0)); return np.array(u)
        return R, g, info
    import mine as c; import ngsolve as ng; S = placed(sc, P); nb = nbody(sc); ne = nend(sc); m = 3*nb+ne; M, X_, D, fl, sol = c.setup(sc, S, h); G = [sol(W=np.eye(3*nb)[j]) if j < 3*nb else sol(rhs=fl[j-3*nb].vec) for j in range(m)]
    return np.zeros((m, m)), lambda X: np.stack([g.components[0](M(X[:, 0], X[:, 1])) for g in G]).reshape(m, -1, 2), info


os.makedirs('out', exist_ok=True)
for n in names.split(','):
    sc = get(n); off = sc['off']; S = placed(sc, pose(sc, 0.)); bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[]); o, m, X, c = mea.squares(sc, S, off if st == 'g' else None); N = np.bincount(c, minlength=m[0]*m[1]); sp = measure.speeds(sc, S)
    for h in map(float, hs.split(',')):
        t = time.time(); f = 'out/%s_%s_%s_%g.npz' % (code+('n' if opt == 'ng13' else ''), st, n, h)
        try:
            if opt == 'cuts':                      # only the flow through 60 cuts along every narrow gap
                C = mea.sections(sc, S, along=60)
                if not len(C): print(n, 'no gap', flush=True); continue
                R, g, info = solve(bare, h, tuple(h*x for x in off)); nc = len(R); Q, L = mea.flux(C[:, :4].reshape(-1, 2, 2), g, nc); np.savez_compressed(f.replace('.npz', '_cuts.npz'), cut=C, flux=Q, len=L, R=R, scale=np.array([np.nan if z is None else z for z in sp])); print(n, h, 'cuts', len(C), flush=True); continue
            R, g, info = solve(bare, h, tuple(h*x for x in off)); u = mea.ev(g, X); nc = len(u); top = np.hypot(u[..., 0], u[..., 1]).max(1); s = np.array([t_ if z is None else z for z, t_ in zip(sp, top)]); old = np.stack([np.stack([np.bincount(c, v[:, d], len(N)) for d in (0, 1)], 1) for v in u])/np.maximum(N, 1)[None, :, None]
            K, A, M, mv, lev, used = mea.means(bare, S, o, m, g, s, top=TOP, cap=6000000); C = mea.sections(sc, S); Q, L = mea.flux(C, g, nc); x = {}
            if int(n[3:5])%5 == 0:                     # check: the same means with the strips laid the other way
                w = lambda p: np.array(p, float).reshape(-1, 2)[:, ::-1].tolist(); S2 = [dict(q, disc=q['disc'] and [q['disc'][1], q['disc'][0], q['disc'][2]], rim=[w(p) for p in q['rim']]) for q in S]; b2 = dict(bare, wall=dict(bare['wall'], hull=w(bare['wall']['hull']), rooms=[w(p) for p in bare['wall']['rooms']]))
                K2, A2, M2, mv2, _, _ = mea.means(b2, S2, o[::-1], m[::-1], lambda Y: g(Y[:, ::-1])[..., ::-1], s); k2 = (K2 % m[0])*m[1]+K2//m[0]; i2 = np.argsort(k2); assert (k2[i2] == K).all(); x = dict(mean2=M2[:, i2][..., ::-1], area2=A2[i2], moved2=mv2[i2])
            np.savez_compressed(f, R=R, N=N, old=old, top=top, scale=np.array([np.nan if z is None else z for z in sp]), key=K, area=A, mean=M, moved=mv, level=lev, cut=C, flux=Q, len=L, nb=nbody(sc), o=o, m=m, info=json.dumps(info), **x)
            print(n, h, 'ok %.0f s' % (time.time()-t), 'peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, 'points', used, 'level', lev.max(), 'moved %.1e' % mv.max(), json.dumps(info), flush=True)
        except Exception as e: print('FAILED', n, h, repr(e)[:300], traceback.format_exc()[-400:], flush=True); np.savez_compressed(f, refused=repr(e)[:200])

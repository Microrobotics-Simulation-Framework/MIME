"""python one.py KIND CODE NAMES H [LEVEL PLACE]
KIND rest: resistance, mean speeds by exact areas, mark, counts, solver steps.  snap: resistance with inertia (density over step 100, old flow nought), old flow means.
KIND path: whole paths.  line: drag along a line, at rest and with inertia.   CODE r (reference), b (unchanged), m (changed)."""
import sys, os, json, time, resource, traceback, numpy as np
import cases, measure, mea
from iface import *
WORD = dict(b='base', m='sc4~+e0_fX0_fY0_iX0_iY0'); OK = ('unknowns', 'matrix', 'solver', 'touched', 'setup', 'patches', 'fill', 'fillwork', 'points', 'cells', 'iters', 'iters_each', 'warn', 'marks')
def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)): return plain(x.tolist())
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return float('%.10g' % x) if isinstance(x, float) else x
def setup(code, h, off):
    import snap; o, h = snap.setup(('h%g+' % h)*(h != 1)+WORD[code], off); return tuple(float(x) for x in o), h
def solve(code, sc, h, off):
    """resistance matrix, function points -> (columns, points, 2), notes"""
    P = pose(sc, 0.); nb, ne = nbody(sc), nend(sc); m = 3*nb+ne
    if code == 'r':
        import ref as c, ngsolve as ng; k = c.size(c.REST, h, {}); p = k.pop('p'); f = c.flow(sc, P, p, h=h, **k); G = f.units(); E = c.ends(f, ne); G = G+[f.solve(None, l) for l in E]; f.lifts(); R = np.zeros((m, m)); q = np.eye(m)[:, :3*nb]
        for j, s in enumerate(G): R[:3*nb, j] = -f.force(s, None if j < 3*nb else E[j-3*nb]); R[3*nb:, j] = [ng.InnerProduct(l.vec, s.vec) for l in E]
        return R, lambda X: np.array(f.at(G, X, q)), dict(leak=float(f.worst))
    import zpot as c, zpot_kern as kn; o = c.rest(sc, h=h, off=off); info = {k: o.get(k) for k in OK}; S = placed(sc, P); R = np.zeros((m, m)); F = []
    for bit, _ in c.alive_bits(sc):
        sp = c.Space(sc, bit, S, h, off, keep=False); A = sp.level(); U = np.hstack([np.eye(3*nb), np.zeros((3*nb, ne))]); b = np.zeros((A.n, m)); G = sp.G
        for e in range(ne): b[A.nc*A.nt:, 3*nb+e] = G.Qz[e]/A.dz
        act = [k for k in range(m) if (k >= 3*nb and k-3*nb in G.has) or (k < 3*nb and k//3 in set(G.bod.tolist()))]; X = np.zeros((A.n, m)); X[:, act] = c.direct(A, U[:, act], b[:, act]); F.append((G, c.Field(sp, A, X, U)))
    def f(X):
        u = np.zeros((m, len(X), 2))
        for G, q in F:
            i = np.flatnonzero(kn.where(X, G.seg, G.circ))
            if len(i): u[:, i] = np.moveaxis(q(X[i])[:, :2], 1, 2)
        return u
    return np.array(o['R']), f, info
def rest(n, code, h, off):
    sc = cases.rest(n); S = placed(sc, pose(sc, 0.)); b = cases.bare(sc); o, m, X, c = mea.squares(sc, S); N = np.bincount(c, minlength=m[0]*m[1]); sp = measure.speeds(sc, S)
    if code != 'r': off, h = setup(code, h, off)
    R, g, info = solve(code, b, h, off); u = mea.ev(g, X); top = np.hypot(u[..., 0], u[..., 1]).max(1); s = np.array([t if z is None else z for z, t in zip(sp, top)])
    K, A, M, mv, lev, used = mea.means(b, S, o, m, g, s, top=5, cap=3000000); C = mea.sections(sc, S); Q, L = mea.flux(C, g, len(u)); return dict(R=R, key=K, few=N[K], area=A, mean=M, moved=mv.max(), top=top, scale=[None if z is None else float(z) for z in sp], flux=Q, len=L, info=info)
def snaps(n, code, h, off):
    import snap; sc = cases.rest(n); b = cases.bare(sc); b['rho'] = 1.; b['paths'] = [dict(p, v=[1., .5, .3]) for p in b['paths']]; R, o = snap.rr(b, h, 100.) if code == 'r' else snap.zr(b, WORD[code], 100., off); return dict(R=R, **o)
def line(n, code, h, off):
    import snap; o = []
    for al in (0., 100.):
        for s in cases.line(n)[0]: s = cases.bare(s); R, _ = snap.rr(s, h, al) if code == 'r' else snap.zr(s, WORD[code], al, off); v = np.array(s['paths'][0]['v']); o.append([al, float(v@np.array(R)[:3, :3]@v)])
    return dict(D=o)
def path(n, code, h, off, lev):
    sc = cases.path(n); dt, st = cases.level(sc, lev); X = points(dict(sc, solids=[]), n=8)[0]; k = dict(dt=dt, steps=st, pts=X, every=max(1, st//4))
    if code == 'r': import ref; o = ref.path(cases.bare(sc), h=h, **k)
    else: import zpot; off, h = setup(code, h, off); o = zpot.path(cases.bare(sc), h=h, off=off, count=2, **k)
    if code != 'r' and lev == 2: pass
    return dict({a: o.get(a) for a in ('t', 'pose', 'q', 'F', 'Q', 'steps_cg', 'est', 'warn_each', 'leak', 'miss')+OK}, u=np.round(o['u'], 6), tu=o['tu'])
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); kind, code, names, hs = sys.argv[1:5]; lev = int(sys.argv[5]) if len(sys.argv) > 5 else 1; pl = sys.argv[6] if len(sys.argv) > 6 else 'off'
    for n in names.split(','):
        for h in map(float, hs.split(',')):
            t = time.time(); fn = 'out/%s_%s_%s_%g_%d_%s.json' % (kind, code, n, h, lev, pl)
            try:
                off = tuple((cases.rest if kind in ('rest', 'snap') else cases.path)(n)[pl]); r = dict(rest=rest, snap=snaps, line=line)[kind](n, code, h, off) if kind != 'path' else path(n, code, h, off, lev); r['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
                json.dump(plain(r), open(fn, 'w')); print(fn, 'ok %.0f s' % (time.time()-t), 'peak', r['peak'], flush=True)
            except Exception: print('FAILED', fn, traceback.format_exc()[-900:], flush=True); json.dump(dict(failed=traceback.format_exc()[-300:]), open(fn, 'w'))

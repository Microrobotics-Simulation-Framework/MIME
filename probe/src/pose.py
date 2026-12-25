"""pose.py: ball in a ball cavity, held poses, one step's matrix at several alpha = density h_f^2 / (viscosity dt). Loops: tree (unchanged), zg (graph start, corrections put back), and for the rows' floor zs = zg with the graph's particular solution kept apart and only the rest solved for (rows data zero)."""
import argparse, json, time, os, numpy as np
ap = argparse.ArgumentParser(); A = ap.add_argument; A('cases'); A('--alpha', default='0,1,100,10000'); A('--loops', default='tree,zg'); A('--name'); A('--stop', type=float, default=1e-10); a = ap.parse_args()
import gcase; from step import Rig; nr = np.linalg.norm; os.makedirs('out', exist_ok=True); t0 = time.time(); rec = {}
def share(r, X):
    """where the rounding of the rows' terms sits: own functions of a leaf against shared ones, and the same after each leaf's own functions are made orthonormal in energy (rows of U's own part as one product)"""
    import scipy.linalg as sla
    y = abs(X[:, :6]); own = r.g.own; g = nr(r.G[:, :6], axis=0); e = 2.**-53; q = lambda m: float((nr(r.aB[:, m] @ y[m], axis=0) / g).max() * e); at = np.empty(r.n, np.int64); at[r.M.perm] = np.arange(r.n); D = r.D.tocsc(); B = r.B.tocsc(); z = r.aB[:, ~own] @ y[~own]
    for u in r.Lf.ownu:
        if len(u): A = D[:, at[u]]; k = np.unique(A.indices); A = A.tocsr()[k].toarray(); s = np.maximum(nr(A, axis=0), 1e-300); Q = np.linalg.qr(A / s, mode='r'); c = Q @ (s[:, None] * X[u, :6]); b = B[:, u].tocsr(); j = np.unique(b.nonzero()[0]); b = sla.solve_triangular(Q, (b[j].toarray() / s).T, trans='T').T; z[j] += abs(b) @ abs(c)
    return dict(own=q(own), shared=q(~own), after=float((nr(z, axis=0) / g).max() * e))
def fresh(i):
    g = np.random.default_rng([20251225, 5, i]); d = g.standard_normal(3); return dict(off=g.random(3), d=d / nr(d), ecc=4 - (.1, .03, .01, .003)[i % 4], L=3 + (i // 4) % 3)
for c in a.cases.split(','):
    q = fresh(int(c[1:])) if c[0] == 'a' else gcase.case(c); off, d, ecc, L = q['off'], q['d'], q['ecc'], q['L']; rec[c] = dict(gap=4 - ecc, L=L, off=list(off), d=list(d)); mid = off + (ecc + 3 + (4 - ecc) / 2) * d
    for al in map(float, a.alpha.split(',')):
        o = rec[c]['%g' % al] = {}
        try:
            r = Rig([off + ecc * d, off], [3., 7.], mid, 1., L, 3., al * 4.**L); o.update(n=r.n, least=r.least); r.F[:, 6] = 0; r.G[:, 6] = 0; Ds = {}
            for w in a.loops.split(','):
                X, o[w] = r.solve('tree' if w == 'tree' else 'zg', None, a.stop, 45, w == 'zs'); D = r.E(X[:, :6]); Ds[w] = (D + D.T) / 2; o[w]['D'] = Ds[w].tolist(); o[w]['share'] = share(r, X)
        except Exception as e: o['fail'] = [type(e).__name__, str(e)[:200]]
        json.dump(rec, open('out/%s.json' % a.name, 'w')); print(c, 'gap %.3f L %d alpha %g' % (4 - ecc, L, al), {w: (v['k8'], v['k10'], '%.0e' % v['last'], 'rows %.0e' % v['rows'], 'start %.0e' % v['start_rows'], v['share']) if isinstance(v, dict) else v for w, v in o.items()}, '%.0f s' % (time.time() - t0), flush=True)
print('done')

"""Rest state of a meshed disc carried by lattice moves (hold.py, unchanged): which node moves the lattice cannot make, and what force those hold.
python diag.py OUT plain|rigid key=value ...   'rigid' adds one column of ones to the moves of each component (a uniform shift of all nodes), nothing else changed."""
import numpy as np, scipy.sparse as sp, json, sys
import hold, ref as Re, space as Sp, soft as So, motion as Mo
out, mode = sys.argv[1:3]; orig = hold.basis
if mode == 'rigid': hold.basis = lambda V, rel=1e-12: orig(sp.hstack([V, sp.csc_matrix(np.ones((V.shape[0], 1)))]).tocsc(), rel)
o = Re.args(sys.argv[3:], hold.DEF); x, B, L, r = hold.run(o, log=False)
b, P, pm, dep, s_, p0 = Re.params(o); X = B.X; n = len(X); s = hold.scene(o); f = s.f; g = s.geom()
m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); fb = np.r_[0 * m, -P * m / m.sum()]; tie = o['tieh'] * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel()
tr = Sp.Tree(hold.cells(s, o, f.X(x), b), 1.); cv = np.array([[0, 0, *p, *q, 0, 0] for p, q in zip(f.X(x)[B.loops[0]], np.roll(f.X(x)[B.loops[0]], -1, 0))]); tr.add_ridge(So.soft_sd([cv])); op = s.ops(tr, g, f.X(x), mat=np.zeros(n, int)); iv = np.argsort(op.order); V, _ = Mo.sparse(op, False); V = V[0][iv][:, :tr.n].tocsc(); V = V[:, np.flatnonzero(np.diff(V.indptr))]
U, rk, cond = orig(V); ge = Re.elastic(B, x, False)[0]; gl = L.deriv(x)[0]; tf = tie * (x.T.ravel() - X0); res = fb - ge - gl - tf; one = np.ones(n); e = one - U @ (U.T @ one)
w0 = np.asarray(abs(V).max(1).todense()).ravel(); rs = np.asarray(V.sum(1)).ravel()
d = dict(mode=mode, P=P, b=b, s=s_, dep=dep, law=float(-gl[n:].sum() / P), push=float(fb[n:].sum() / P), elastic_y=float(ge[n:].sum() / P), tie_y=float(tf[n:].sum() / P), res_y=float(res[n:].sum() / P), res_x=float(res[:n].sum() / P), tie_x=float(tf[:n].sum() / P), law_x=float(gl[:n].sum() / P),
         held_y=float(res[n:] @ e / P), held_x=float(res[:n] @ e / P), inspan_y=float(res[n:] @ (one - e) / P), inspan_x=float(res[:n] @ (one - e) / P), emax=float(abs(e).max()), enorm=float(np.sqrt(e @ e / n)), Ures=float(max(abs(U.T @ res[:n]).max(), abs(U.T @ res[n:]).max()) / P), rank=rk, n=n, cols=V.shape[1])
d.update({k: v for k, v in r.items() if k not in ('hist', 'opt')}); d['hist'] = [dict(load=h.get('load'), dx=h['dx'], xc=h.get('xc_')) for h in r['hist']]
np.savez_compressed(out + '.npz', x=x, X=X, res=res, e=e, w0=w0, rowsum=rs, loop=B.loops[0], m=m, law=gl, T=B.T); json.dump(d, open(out + '.json', 'w'), default=float); print({k: v for k, v in d.items() if k != 'hist'})

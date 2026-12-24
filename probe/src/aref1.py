"""aref1.py CASE: the first code unchanged (its run3.py through runpy) at a pose of casetab.py; its direct solve's factor is reused for a reference refined with double-double residuals; then its own block loop, every step's drag read
in doubles (its own read) and in double-double, against that reference. Numbers only."""
import sys, json, time, runpy, resource, argparse, numpy as np, scipy.sparse as sp
import poses, mg, casetab, sysb, twist, mot, direct
from dd import DD, mv, tm; import ref
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--lev', default='3'); A('--h', default='1'); A('--m', default='3'); A('--steps', type=int, default=30); A('--rounds', type=int, default=45); A('--out', default='out/x.json')
a = ap.parse_args(); c = casetab.CASES[a.case]; t0 = time.time(); nr = np.linalg.norm; res = dict(case=a.case, ecc=c['ecc']); fl = lambda x: np.asarray(x, float).tolist()
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR); X = {}
def lu(S, Lf, F, G, shift=1e-7):
    """the first code's factor (same matrix, same scaling, same shift), refined with double-double residuals of the plain system"""
    from pypardiso import PyPardisoSolver
    D = Lf.D.tocsr()[:Lf.nk]; B = Lf.B; K = (Lf.D.T @ Lf.D).tocsr(); sc = 1 / np.sqrt(Lf.kdiag); Bs = (B @ sp.diags(sc)).tocsr(); n_ = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); li = n_ > 0; ri = np.where(li, 1 / np.where(li, n_, 1), 0); Bs = (sp.diags(ri) @ Bs).tocsr(); dead = sp.diags((~li).astype(float)); n, m = Lf.n, B.shape[0]
    K = (sp.diags(sc) @ K @ sp.diags(sc)).tocsr(); M = sp.bmat([[K, Bs.T], [Bs, dead - shift * sp.identity(m)]]).tocsr(); M.sort_indices(); ps = PyPardisoSolver(mtype=11); ps.factorize(M)
    def solve(ru, rp): z = ps.solve(M, np.asfortranarray(np.vstack([sc[:, None] * ru, ri[:, None] * rp]))); return sc[:, None] * z[:n], ri[:, None] * z[n:]
    D0 = X['D0']; Y = ref.System(D, B, F, G, D0, S.one); Us, Ps, h = Y.refine(solve, a.rounds, wt=(sc[:, None], ri[:, None]), log=lambda *q: print('refine', *q, '%.0f s' % (time.time() - t0), flush=True)); X.update(Y=Y, Us=Us, Ps=Ps); res['refine'] = h; res['dead_rows'] = int((~li).sum()); res['perturbed'] = int(ps.get_iparm(14)); ps.free_memory(everything=True); save()
    return (Us.f(), Ps.f()), dict(res=h[-1]['ru'], first=None, its=len(h), nnz=0, perturbed=res['perturbed'], t=time.time() - t0)
direct.lu = lu; six_ = mot.six
def six(S, Lf): r = six_(S, Lf); X['D0'] = r[2]; return r
mot.six = six
sys.argv = ['run3.py', '0', a.lev, '--h', a.h, '--m', a.m, '--ecc', str(c['ecc']), '--do', 'lu', '--out', a.out.replace('.json', '_first.json')]; g = runpy.run_path('run3.py', run_name='__main__'); res['t_first'] = time.time() - t0
S, M, F, G, D0, B, bcg, start, true_, Kx, Ecode, one, pj = (g[k] for k in ('S', 'M', 'F', 'G', 'D0', 'B', 'bcg', 'start', 'true', 'K', 'E', 'one', 'pj'))
import measure; J = measure.Judge(X['Y'], X['Us'], X['Ps'], res); Dp, pm = g['D_'], M.perm; q = (Dp.tocsr() - X['Y'].D[:, pm]); res['loop_rows_equal'] = float(abs(q).max()); Ug = start(G); last = {}; steps = []
def cb(k, U, p): steps.append(dict(k=k, true=float(true_(U, p, F, G).max()), **J.read(U, Ecode(U), Kx(U), pj(B @ U) - G))); last.update(U=U, p=p); print('step', {x: ('%.1e' % v if isinstance(v, float) else v) for x, v in steps[-1].items() if not isinstance(v, list)}, flush=True); return False
_, _, h = bcg(F, Ug, a.steps, 1e-12, True, cb); res['steps'] = steps; save()
Z1 = start(pj(X['Ps'].f()[:, :1])); w = np.random.default_rng(11).standard_normal((S_n := F.shape[0], 1)) / np.sqrt(np.asarray(X['Y'].D.multiply(X['Y'].D).sum(0)).ravel())[:, None]; w = w - start(pj(B @ w)); w = w - start(pj(B @ w))
res['control'] = J.control(last['U'], Z1, w, Ecode, Kx, lambda U: pj(B @ U) - G); print('control', res['control']); save(); print('done %.0f s' % res['wall'], res['rss_gib'])

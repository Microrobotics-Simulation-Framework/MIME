"""mul.py CASE: the drag read with the multiplier term, E(U) + P'V + V'P, V = rows of U less their data, P the LOOP'S OWN multiplier of that step, beside the unchanged read E(U), at every step of the unchanged loop,
against a reference refined with double-double residuals. Also: the same term with its sign turned; the term with the reference's multiplier; the exact (double-double) value of the new read; a planted step out of the rows. 'repaired': the new read plus the energy of w = tree(V), which is the plain read at U - w. Numbers only."""
import sys, json, time, runpy, resource, argparse, numpy as np, scipy.sparse as sp
import poses, mg, casetab, cases3, sysb, twist, mot, direct
from dd import DD, mv, tm; import ref, corr
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--steps', type=int, default=45); A('--rounds', type=int, default=25); A('--ecc', type=float, default=0.); A('--out', default='out/x.json')
a = ap.parse_args(); c = casetab.CASES[a.case] if a.case in casetab.CASES else cases3.case(a.case); ecc = a.ecc or c['ecc']; t0 = time.time(); nr = np.linalg.norm; res = dict(case=a.case, ecc=ecc)
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR); X = {}; six_ = mot.six
def lu(S, Lf, F, G, shift=1e-7):
    """in place of the code's direct solve: the reference on the code's stored rows"""
    D = Lf.D.tocsr()[:Lf.nk]; B = Lf.B.tocsr(); C = corr.Corr(D, B, corr.level(D, np.repeat(np.arange(Lf.nk // 81), 81), Lf.n), True, 1e-9); Y = ref.System(D, B, F, G, X['D0'], S.one)
    Us, Ps, h = Y.refine(C, a.rounds, log=lambda *q: print('refine', *q, flush=True)); X.update(Y=Y, Us=Us, Ps=Y.pj(Ps)); res['refine_last'] = {k: h[-1][k] for k in ('ru', 'rp', 'dE')}; C.free(); save(); return (Us.f(), Ps.f()), dict(res=h[-1]['ru'], first=None, its=len(h), nnz=0, perturbed=0, t=0.)
def six(S, Lf): r = six_(S, Lf); X['D0'] = r[2]; return r
direct.lu = lu; mot.six = six; sys.argv = ['run3.py', '0', '3', '--h', '1', '--m', '3', '--ecc', repr(ecc), '--ref', '1', '--do', 'lu', '--out', a.out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__'); S, M, F, G, D0, B, Bt, bcg, start, true_, K, E, treeT, pj, tree = (g[k] for k in ('S', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'bcg', 'start', 'true', 'K', 'E', 'treeT', 'pj', 'tree'))
Y, Us, Ps = X['Y'], X['Us'], X['Ps']; Es = Y.E(Us); Ds = Es.f(); n = nr(Ds); nG = nr(G, axis=0); sy = lambda Q: (Q + Q.T) / 2; ev = lambda Q: [float(x) for x in np.linalg.eigvalsh(sy(Q))[[0, -1]] / n]; P_ = Ps.f(); uK = nr(Y.D @ Us.f(), axis=0)
res['reference'] = dict(D=Ds.tolist(), size=n, asym=float(nr((Es - Es.T).f()) / 2 / n)); save()
def read(U, p):
    V = pj(B @ U) - G; T = p.T @ V; T = T + T.T; e = E(U); Tr = P_.T @ V; Tr = Tr + Tr.T; w = tree(V); Q_ = Y.D @ w; W = Q_.T @ Q_; pd = Y.pj(p); Vd = Y.rows(U); t = tm(pd, Vd); xo = Y.E(U); xn = xo + (t + t.T)
    return dict(true=float(true_(U, p, F, G).max()), rows=float((nr(V, axis=0) / nG).max()), old=ev(e - Ds), new=ev(e + T - Ds), turned=ev(e - T - Ds), repaired=ev(e + T + W - Ds), w_energy=float(nr(W) / n), rows_after=float((nr(V - pj(B @ w), axis=0) / nG).max()), with_ref=ev(e + Tr - Ds), old_exact=ev((xo - Es).f()), new_exact=ev((xn - Es).f()), new_minus_old=float(nr(T) / n), asym_old=float(nr(e - e.T) / 2 / n), asym_new=float(nr((e + T) - (e + T).T) / 2 / n), p_err=float((nr(p - P_, axis=0) / nr(P_, axis=0)).max()), errK=float((nr(Y.D @ (U - Us.f()), axis=0) / uK).max()))
steps = []; last = {}
def cb(k, U, p): steps.append(dict(k=k, **read(U, p))); last.update(U=U); s = steps[-1]; print(k, 'true %.1e rows %.1e old %.1e new %.1e turned %.1e exact %.1e %.1e' % (s['true'], s['rows'], s['old'][0], s['new'][0], s['turned'][0], s['old_exact'][0], s['new_exact'][0]), flush=True); return s['true'] < 1e-11
try: bcg(F, start(G), a.steps, 0., True, cb)
except BaseException as e: res['fail'] = [type(e).__name__, str(e)[:160]]
res['steps'] = steps; res['count'] = next((s['k'] for s in steps if s['true'] < 1e-8), None); save()
# a planted step out of the rows (motion 0) along the start's answer to the reference multiplier, sized so that the exact drag falls by 1e-10 and by 1e-7; the multiplier read as the loop reads it, at the moved iterate
Z = start(pj(P_[:, :1])); U = last['U']; V = Y.D @ U; b = 2 * float((V[:, :1] * (Y.D @ Z)).sum() - (F[:, :1] * Z).sum()); q = float(((Y.D @ Z)**2).sum()); res['plant'] = {}
for y0 in (1e-10, 1e-7):
    y = y0 * n; dc = max(b * b - 4 * q * y, 0.); t = -2 * y / (b + np.sign(b) * np.sqrt(dc)); U1 = U.copy(); U1[:, :1] += t * Z; res['plant']['%g' % y0] = dict(reached=bool(b * b > 4 * q * y), step=float(t), **read(U1, pj(treeT(F - K(U1)))))
save(); print('plant', {k: (v['old'][0], v['new'][0], v['turned'][0]) for k, v in res['plant'].items()}); print('done', res['count'], '%.0f s' % res['wall'], '%.2f' % res['rss_gib'])

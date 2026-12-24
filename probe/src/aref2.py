"""aref2.py CASE: the second code unchanged (geom, disc, levels, loop) at a pose of casetab.py: its stored system, a reference refined with double-double residuals from its own direct solve's factor, its own block loop (stop 0, up to 30 steps)
and every step's drag read in doubles and in double-double. Numbers only."""
import sys, json, time, resource, argparse, numpy as np, scipy.sparse as sp
import casetab, ref, corr, measure; from geom import Rig; from disc import Disc; from levels import Solver; from loop import Sys, block_cg
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--lev', type=int, default=3); A('--h', type=float, default=1.); A('--m', type=float, default=3.); A('--steps', type=int, default=30); A('--rounds', type=int, default=25); A('--gcr', type=int, default=1); A('--shift', type=float, default=1e-9); A('--out', default='out/x.json')
a = ap.parse_args(); c = casetab.CASES[a.case]; t0 = time.time(); res = dict(case=a.case, ecc=c['ecc'], code=2)
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
log = lambda *q: print(*q, '%.0f s' % (time.time() - t0), flush=True)
dc = Disc(Rig(np.array(c['off']), np.array(c['d']), c['ecc'], a.h, a.lev, a.m)); dc.assemble(); sv = Solver(dc, lambda *q: None); S = Sys(sv); l = S.l; F, G, D0 = dc.F, dc.G, dc.D0; log('system', dc.n)
i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]); D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros(); x = np.random.default_rng(0).standard_normal((l.n, 1)); res['rows_match'] = float(abs(D @ x - l.Dx(x)).max())
C = corr.Corr(D, S.B, l, bool(a.gcr), a.shift); res['rebase'] = C.info          # the factor of its own direct solve (same change of unknowns, scaling, shift, settings)
Y = ref.System(D, S.B, F, G, D0, dc.one); Us, Ps, h = Y.refine(C, a.rounds, log=lambda *q: log('refine', *q, C.log[-1:])); res['refine'] = h; res['gcr'] = C.log; C.free(); J = measure.Judge(Y, Us, Ps, res); save()
import loop; own = loop.direct(S, F, G, lambda *q: None); res['own_direct'] = dict(J.direct(own[0], own[1]), residual=own[2]['residual']); print('own direct', res['own_direct'])
_, _, H = block_cg(S, F, G, limit=a.steps, stop=0.); steps = []; rows = lambda U: S.pj(S.B @ U) - G
def Ecode(U): V = l.Dx(U); E = -F.T @ U; return D0 + E + E.T + V.T @ V
for k, x in enumerate(H): U = x['U']; steps.append(dict(k=k, true=x['whole'], **J.read(U, D0 + x['E'], S.K(U), rows(U)))); print('step', {q: ('%.1e' % v if isinstance(v, float) else v) for q, v in steps[-1].items() if not isinstance(v, list)}, flush=True)
res['steps'] = steps; save(); Z1 = sv.start(S.pj(Ps.f()[:, :1])); w = np.random.default_rng(11).standard_normal((l.n, 1)) / np.sqrt(dc.diag)[:, None]
for _ in range(2): w = w - sv.start(S.pj(S.B @ w))
res['control'] = J.control(H[-1]['U'], Z1, w, Ecode, S.K, rows); print('control', res['control']); save(); print('done %.0f s' % res['wall'], res['rss_gib'])

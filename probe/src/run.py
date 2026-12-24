"""run.py POSE LEVELS: tree start, cycle, Ritz values, a solve; numbers to json."""
import numpy as np, argparse, json, time, resource, mg, use
ap = argparse.ArgumentParser(); A = ap.add_argument; A('pose', type=int); A('lev', type=int); A('--h', type=float, default=2.); A('--m', type=float, default=2.); A('--ecc', type=float, default=3.9); A('--patch', default='star'); A('--kcut', type=float, default=1e-10); A('--tol', type=float, default=1e-10); A('--ng', type=int, default=4)
A('--depth', type=int, default=99); A('--bal', type=int, default=0); A('--null', default='keep'); A('--split', type=int, default=0); A('--every', type=int, default=0); A('--lan', type=int, default=80); A('--solve', type=int, default=40); A('--out', default='out/run.json'); a = ap.parse_args(); mg.KCUT = a.kcut; res = dict(vars(a)); nr = np.linalg.norm; t0 = time.time()
def save(): res['wall'] = time.time() - t0; res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
Y = use.Sys(a.pose, a.lev, a.m, a.h, a.ecc, tol=a.tol, ng=a.ng, depth=a.depth, patch=a.patch, every=bool(a.every), split=bool(a.split), null=a.null, bal=bool(a.bal), log=lambda *x: print(*x, flush=True)); M, S, Lf, g = Y.M, Y.S, Y.Lf, Y.g
lv = np.array([k for k, x in S.leaf]); res.update(pieces=Y.pieces, n=Lf.n, leaves=S.nleaf, eps0=Y.eps0, eps=[(l.M.K, float(np.median(l.eps)), float(l.eps.max())) for l in M.lev[:-1]], ref=Y.ref, piece_min=float((S.piv[:, 0] / (S.h0 / 2.**lv)**3).min()), stored=M.stored(), levels=[(l.M.K, l.M.nc, l.n, len(l.pl)) for l in M.lev], bad=[(l.M.K, l.badT) for l in M.lev if l.badT])
for k, v in M.info.items(): v = np.atleast_2d(v); res['info_' + k] = dict(count=len(v), row_kept_min=float(v[:, 0].min()), row_dropped_max=float(v[:, 1].max()), nmax=int(v[:, 2].max()), energy_min=float(v[:, 7].min()), left_out=int(v[:, 6].sum()), rowkept5=np.sort(v[:, 0])[:5].tolist())
save(); u0, y0 = M.tree(g); res['tree'] = Y.rowerr(u0, g); d = g - S.proj(Lf.B @ u0); u1, y1 = M.tree(d); u0 = u0 + u1; y0 = y0 + y1; res['tree2'] = Y.rowerr(u0, g); res['tree_drag'] = Lf.drag(u0)
r = S.proj(np.random.default_rng(0).standard_normal(len(g))); res['tree_random'] = Y.rowerr(M.tree(r)[0], r); nT = len(M.lev[0].Tcells); res['tree_skip'] = [Y.rowerr(M.tree(r, skip=(0, i))[0], r)['over_g'] for i in range(min(nT, 12))]; res['tree_skip_rig'] = [Y.rowerr(M.tree(g, skip=(0, i))[0], g)['over_g'] for i in range(min(nT, 12))]; print({k: v for k, v in res.items() if k.startswith('tree')}, flush=True); save()
for nm, c in (('all', True), ('fine_only', False))[:2 if a.every else 1]:
    if a.lan:
        ev, V, rs = use.lanczos(M, Y.nk, a.lan, coarse=c); res['lan_' + nm] = dict(low=ev[:8].tolist(), res=rs[:8].tolist(), top=ev[-3:].tolist(), where=[use.where(Y, V[:, i]) for i in range(4)]); print(nm, res['lan_' + nm], flush=True); save()
# the load in row form: D_K' b = f, leaf by leaf
if a.solve:
    import scipy.linalg as sla
    D = Y.Dk; q = np.linalg.norm(Y.Dkt @ np.ones(Y.nk)) ; b = use.load(Y); res['load_err'] = float(nr(Y.Dkt @ b - Lf.f) / nr(Lf.f)); H = []
    def cb(k, x, y): H.append((k, Lf.drag(u0 + x), Y.rowerr(u0 + x, g)['over_g'], Y.rowerr(u0 + x, g)['natural']))
    x, y, ev, h, dec = use.cg(M, b, a.solve, y0=y0, cb=cb); res['solve'] = dict(hist=H, rz=h.tolist(), ritz=ev.tolist()); print('solve', H[-1], ev[:4], flush=True); save()

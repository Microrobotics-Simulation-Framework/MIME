# ags.py with run3's own block and single loops also run
"""ags.py CASE...: the unchanged loop beside three changed ones on the same matrices.
tree: unchanged. gs: start and multiplier read by one scalar solve (gs.py). gsr: gs, and the rows met again after every step by the same map. trr: the unchanged start and read, rows met again each step as in gsr (parts the two effects).
Reference: solution refined with double-double residuals. Numbers only."""
import sys, json, time, os, runpy, resource, argparse, traceback, numpy as np, scipy.sparse as sp
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--steps', type=int, default=45); A('--loops', default='tree,gs,gsr,trr'); A('--check', type=int, default=1); A('--ref', type=int, default=1); A('--out', default='')
a = ap.parse_args(); os.makedirs('out', exist_ok=True); a.out = a.out or 'out/%s.json' % a.case
import poses, mg, bx, light, gcase, cases3, sysb, twist, mot, direct, gs
from core import gauss
import ref, corr
t0 = time.time(); nr = np.linalg.norm
if a.case[0] == 't': import thr; fq, c = thr.patch(a.case)
else: fq, c = bx.face_quad, gcase.case(a.case)
res = dict(case=a.case, gap=4 - c['ecc'], L=c['L'], off=c['off'].tolist(), d=c['d'].tolist(), stage='start')
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'))
poses.poses = lambda n=16, seed=None: (np.tile(c['off'], (16, 1)), np.tile(c['d'], (16, 1))); X = {}; six_ = mot.six
if 'hw' in c:
    mid = c['off'] + (c['ecc'] + 3 + (4 - c['ecc']) / 2) * c['d']; light.build = lambda pose, L_, m, r_, h, ecc: (light.Light(3, 7, ecc, c['off'], c['d'], h, [(mid, w) for w in c['hw']], [h] * (L_ + 1), r_), None, c['d'])
def six(S, Lf): r = six_(S, Lf); X['D0'] = r[2]; return r
def lu(S, Lf, F, G, shift=1e-7):
    D = Lf.D.tocsr()[:Lf.nk]; B = Lf.B.tocsr(); X['edge'] = mg.wet(S)
    try:
        C = corr.Corr(D, B, corr.level(D, np.repeat(np.arange(Lf.nk // 81), 81), Lf.n), True, 1e-9); Y = ref.System(D, B, F, G, X['D0'], S.one); Us, Ps, h = Y.refine(C, 25); X.update(Us=Us.f(), Ps=Y.pj(Ps).f(), Ds=Y.E(Us).f()); res['reference'] = dict(ru=h[-1]['ru'], rp=h[-1]['rp'], dE=h[-1]['dE'], its=len(h)); C.free()
    except Exception as e: res['reference'] = dict(fail=str(e)[:200])
    save(); return (X.get('Us', np.zeros_like(F)), X.get('Ps', np.zeros_like(G))), dict(res=0., first=None, its=0, nnz=0, perturbed=0, t=0.)
direct.lu = lu; mot.six = six; sys.argv = ['run3.py', '0', str(c['L']), '--h', repr(float(c.get('h', 1))), '--m', '3', '--ecc', repr(c['ecc']), '--ref', '1', '--do', 'lu,bcg,cg' if a.ref else 'none', '--out', a.out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__'); S, Lf, M, F, G, D0, B, Bt, bcg, start, true_, scaled, E, pj, one, K, Dk, tree, treeT, orthK = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'bcg', 'start', 'true', 'scaled', 'E', 'pj', 'one', 'K', 'Dk', 'tree', 'treeT', 'orthK'))
os.remove(a.out.replace('.json', '_first.json')); n = Lf.n; nl = B.shape[0] // 4; lv = np.array([k for k, x in S.leaf]); rel = S.piv[:, 0] / (S.h0 / 2.**lv)**3
nnz = lambda Z: int(Z.nnz)
res.update(n=n, leaves=nl, least_piece=float(rel.min()), short=[[int(l.M.K), len(l.badT)] for l in M.lev if l.badT], tree_entries=int(sum(2 * nnz(l.Tt) + nnz(l.R) + nnz(l.G) + nnz(l.P) for l in M.lev[:-1]) + M.lev[-1].T0.size), restoring_entries=int(sum(nnz(l.Tt) for l in M.lev[:-1]) + M.lev[-1].T0.size), step_entries=int(8 * nnz(M.lev[0].D) + nnz(B) + sum((1 if i == len(M.lev) - 1 else 2) * 2 * (int(np.diff(l.D.indptr)[l.pack[1]].sum()) + int(l.pack[3].size)) + (0 if i == len(M.lev) - 1 else 2 * nnz(l.D) + 2 * nnz(l.P)) for i, l in enumerate(M.lev))), merge_norm=float(max(abs(l.Tt).max() for l in M.lev[:-1] if l.Tt.nnz)))
edge = X['edge'] if 'edge' in X else mg.wet(S); GR = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, edge); res['stage'] = 'graph'
res['graph'] = dict(sets=int(GR.nset), sizes=np.bincount(GR.lab).tolist()[:9], own_in_mean=GR.own_in_mean, fail=GR.fail, diag=[float(GR.dia.min()), float(GR.dia.max())], own_cond=float(GR.kc.max()), own_cond_where=float(rel[GR.kc.argmax()]), own_strength=float(GR.small.min()), anchor_size=float(rel[GR.anchor].min()), geometry=gs.geometry(S, Lf, fq, gauss))
if GR.F is not None: res['graph'].update(bad=GR.F.bad, symmetric_order=GR.F.same, least_pivot=GR.F.least, cond=GR.F.cond, bytes=GR.bytes())
save(); usable = GR.F is not None and not GR.F.bad
if usable and a.check:
    res['check'] = gs.checks(GR, Lf)
    # the error planted for real at a few leaves: carrier and scalar matrix made anew from the wrong row
    q = np.random.default_rng(3).choice(np.setdiff1d(np.arange(nl), GR.anchor), 5, replace=False); q = np.unique(np.append(q, rel.argmin())); z = []
    for i in q:
        P_ = gs.Graph.__new__(gs.Graph); P_.__dict__.update(GR.__dict__); e = np.ones(nl); e[i] += 1e-10; Ed = sp.diags(e); P_.C = (GR.C @ Ed).tocsr(); AA = (Ed @ B.tocsr()[::4] @ P_.C).tocsr(); AA = (AA + AA.T) / 2; P_.F = gs.Factor(AA[GR.keep][:, GR.keep]); d_ = np.zeros((4 * nl, 1)); d_[4 * i] = 1; d_ = GR.pj(d_) / nr(GR.pj(d_)); z.append([float(rel[i]), float(abs(B @ P_.T(d_) - d_).max()), float(abs(B @ GR.T(d_) - d_).max())])
    res['check']['planted_real'] = z
    for nm in ('first', 'least'):
        try: Z = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, edge, anchor=nm); w = GR.pj(np.random.default_rng(8).standard_normal((4 * nl, 2))); res['check']['anchor_' + nm] = [float(rel[Z.anchor].min()), Z.F.cond, Z.F.least, Z.left(Z.T(w), w), Z.left(Z.start(w), w)]
        except Exception as e: res['check']['anchor_' + nm] = str(e)[:80]
    save()
Us = X.get('Us'); Ds = X.get('Ds'); nG = nr(G, axis=0); uK = nr(Dk @ Us, axis=0) if Us is not None else None
def dist(U): return float((nr(Dk @ (U - Us), axis=0) / uK).max()) if Us is not None else None
res['starts'] = {}; cols = lambda U: (nr(pj(B @ U) - G, axis=0) / nG).tolist()
U0 = dict(tree=start(G)); T1 = tree(G); left = lambda U: float((nr(pj(B @ U) - G, axis=0) / nG).max()); res['starts']['tree'] = dict(rows1=left(T1), rows2=left(U0['tree']), dist=dist(U0['tree']), cols=cols(U0['tree']))
if usable:
    U0['gs'] = GR.start(G); res['starts']['gs'] = dict(rows1=GR.rows[0], rows2=left(U0['gs']), dist=dist(U0['gs']), lam=GR.lam, cols1=cols(GR.start(G, 1)), cols=cols(U0['gs']), cols3=cols(GR.start(G, 3)))
    try: Z = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, edge, mask=gs.middle(S, Lf, M)); u = Z.start(G); res['starts']['middle'] = dict(rows1=Z.rows[0], rows2=left(u), dist=dist(u), cond=Z.F.cond, bad=Z.F.bad); del Z, u
    except Exception as e: res['starts']['middle'] = str(e)[:120]
save()
def loop(F, U, steps, read, meet, cb, back=None):
    """the unchanged block loop with the read and, if meet is given, the rows met again after each step; back: each correction put back into the rows' kernel, z - T(B z), by the map whose transpose the read applies"""
    Q = None
    for k in range(steps + 1):
        rr = F - K(U); p = pj(read(rr)); rr = rr - Bt @ p
        if cb(k, U, p) or k == steps: break
        Z = mg.cyclec(M, rr)
        if back: Z = Z - back(pj(B @ Z))
        if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
        Q, _ = orthK(Z); U = U + Q @ (Q.T @ rr)
        if meet: U = meet(U, G)
def sym(read, back):
    g_ = np.random.default_rng(4).standard_normal((n, 2)) * np.sqrt(Lf.kdiag)[:, None]; H_ = []
    y = g_ - Bt @ pj(read(g_)); z = mg.cyclec(M, y); z = z - back(pj(B @ z)); q = g_.T @ z; return float(abs(q[0, 1] - q[1, 0]) / np.sqrt(q[0, 0] * q[1, 1])), float(np.linalg.eigvalsh((q + q.T) / 2)[0] / abs(q).max())
if a.loops == 'none': res['symmetry'] = dict(cycle=sym(GR.read, lambda r: 0.), graph=sym(GR.read, GR.T), tree=sym(treeT, tree), crossed=sym(GR.read, tree), planted=sym(GR.read, lambda r: (1 + 1e-3) * GR.T(r)), noread=sym(lambda f: np.zeros((4 * nl, 2)), GR.T))
elif 'z' in a.loops: res['symmetry'] = dict(tree=sym(treeT, tree), **(dict(graph=sym(GR.read, GR.T)) if usable else {}))
res['loops'] = {}; aB = abs(B)                                             # last number of a step: the rounding of the rows' own terms, |B| |U| 2^-53 over |G|
for w in a.loops.split(',') if a.loops != 'none' else ():
    if w not in ('tree', 'zt') and not usable: continue
    h = []; EE = []
    def cb(k, U, p):
        e = E(U); EE.append((e + e.T) / 2); h.append([float(np.max(true_(U, p, F, G))), float(np.max(scaled(U, p, F, G))), left(U), dist(U), GR.second if w[:2] in ('gs', 'zg') else None, float((nr(aB @ abs(U), axis=0) / nG).max() * 2.**-53)]); return h[-1][0] < 1e-10
    o = res['loops'][w] = {}
    try:
        if w == 'tree': bcg(F, U0['tree'], a.steps, 0., True, cb)
        elif w[0] == 'z': loop(F, U0['tree' if w == 'zt' else 'gs'], a.steps, GR.read if w == 'zg' else treeT, None, cb, GR.T if w == 'zg' else tree)       # zt: unchanged start and read, back by the tree; zg: start, read and back by the graph; zgt: graph start, read and back by the tree
        else: loop(F, U0['tree' if w == 'trr' else 'gs'], a.steps, treeT if w == 'trr' else GR.read, None if w == 'gs' else GR.meet, cb)
    except Exception as e: o['fail'] = [type(e).__name__, str(e)[:160]]
    H = np.array([x[:3] for x in h]); f = lambda j, t: next((int(i) for i in np.flatnonzero(H[:, j] < t)), None); k = f(0, 1e-8); o.update(count=k, count10=f(0, 1e-10), scaled=f(1, 1e-8), floor=float(H[:, 0].min()), rows_worst=float(H[:, 2].max()), rows_count=float(H[k, 2]) if k is not None else None, rows_last=float(H[-1, 2]), hist=h, D=EE[-1].tolist(), D_count=EE[k].tolist() if k is not None else None)
    if Ds is not None: s_ = nr(Ds); o['drag_err'] = [[float(x) for x in np.linalg.eigvalsh(e - (Ds + Ds.T) / 2)[[0, -1]] / s_] for e in EE]
    save()
if Ds is not None: res['Ds'] = Ds.tolist()
if a.loops == 'none': print(a.case, 'SYM', res['symmetry'])
res['stage'] = 'done'; save(); L_ = res['loops']; print(a.case, 'n', n, 'leaves', nl, 'piece %.0e' % res['least_piece'], 'cond %.1e' % res['graph'].get('cond', np.nan), {k: ('%.1e' % v['rows1'], '%.1e' % v['rows2'], v['dist']) if isinstance(v, dict) else v for k, v in res['starts'].items()}, {k: (v['count'], v['count10'], '%.1e' % v['floor'], '%.1e' % v['rows_worst']) for k, v in L_.items()}, res.get('check', {}), '%.0f s %.2f GiB' % (res['wall'], res['rss_gib']))

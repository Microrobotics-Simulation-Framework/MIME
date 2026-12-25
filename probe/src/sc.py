"""sc.py CASE [--loops tree,gsr,zg] [--first 1]: scoring runs. Assembly, cycle, tree, graph and loops are the first code's, unchanged (the loop is cut out of ags.py by its syntax tree); the cases (hcase.py), the truth (tru.py), the measures and the controls are the scorer's.
Loops: tree unchanged; gsr graph start and read, rows met again each step; zg graph start and read, each correction put back by the graph; gsr- and zg- : the same repairs with the sign turned (control; only where tree does not stop)."""
import sys, os, json, time, ast, runpy, resource, argparse, numpy as np, scipy.sparse as sp
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--loops', default='tree,gsr,zg'); A('--steps', type=int, default=45); A('--maps', type=int, default=1); A('--other', type=int, default=0); A('--own', type=int, default=0); A('--floor', type=int, default=0)
a = ap.parse_args(); os.makedirs('out', exist_ok=True); out = 'out/%s%s.json' % ('floor_' if a.floor else '', a.case); t0 = time.time(); nr = lambda v: np.linalg.norm(v, axis=0)
import poses, mg, bx, light, gcase, hcase, mot, direct, gs, tru, sysb, twist, corr  # the last three for run3.py
from core import gauss
if a.case[0] == 'T': import thr; fq, c = thr.patch('t' + a.case[1:]); c['note'] = ['throat']
elif a.case[0] == 'K': fq, c = bx.face_quad, gcase.case(a.case[1:]); c['note'] = ['known']
else: fq, c = bx.face_quad, hcase.case(a.case)
res = dict(case=a.case, note=c['note'], gap=4 - c['ecc'], L=c['L'], off=np.array(c['off']).tolist(), d=np.array(c['d']).tolist(), inside=bool((np.abs(c['off']) < 1).all()))
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(out, 'w'))
poses.poses = lambda n=16, seed=None: (np.tile(c['off'], (16, 1)), np.tile(c['d'], (16, 1))); X = {}; six_ = mot.six
def six(S, Lf): r = six_(S, Lf); X['D0'] = r[2]; X['edge'] = mg.wet(S); X['B'] = Lf.B.tocsr().copy(); X['G'] = r[1].copy(); return r     # rows and data kept as assembled, before any solver part is built
mot.six = six; sys.argv = ['run3.py', '0', str(c['L']), '--h', repr(float(c.get('h', 1))), '--m', '3', '--ecc', repr(c['ecc']), '--ref', '1', '--do', 'none', '--out', 'out/first.json']
g = runpy.run_path('run3.py', run_name='__main__'); S, Lf, M, F, G, B, Bt, bcg, start, E, pj, one, K, Dk, tree, treeT, orthK = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'B', 'Bt', 'bcg', 'start', 'E', 'pj', 'one', 'K', 'Dk', 'tree', 'treeT', 'orthK')); D0 = X['D0']
os.remove('out/first.json'); n = Lf.n; nl = B.shape[0] // 4; lv = np.array([k for k, x in S.leaf]); rel = S.piv[:, 0] / (S.h0 / 2.**lv)**3
GR = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, X['edge']); geo = gs.geometry(S, Lf, fq, gauss)
res.update(n=n, leaves=nl, least_piece=float(rel.min()), sets=int(GR.nset), geometry=geo, own_cond=float(GR.kc.max()), fail=GR.fail, restoring_entries=int(sum(int(l.Tt.nnz) for l in M.lev[:-1]) + M.lev[-1].T0.size), D_entries=int(M.lev[0].D.nnz), B_entries=int(B.nnz))
if GR.F is not None: res['factor'] = dict(GR.bytes(), bad=GR.F.bad, least_pivot=GR.F.least, cond=GR.F.cond)
save(); usable = GR.F is not None and not GR.F.bad; print(a.case, 'system', n, nl, '%.0f s' % (time.time() - t0), flush=True)
# ---- the truth
P_ = sp.csr_matrix((np.ones(n), (np.arange(n), M.perm)), (n, n)); D = (M.lev[0].D.tocsr() @ P_).tocsr(); z = np.random.default_rng(1).standard_normal((n, 1)); assert np.allclose(D @ z, Dk @ z, rtol=1e-12)
T = tru.Truth(D, B.tocsr(), F, G, D0, one); t1 = time.time()
def certify(tag, sol, **k):
    h, it = T.solve(sol, **k); res[tag] = dict(hist=h, best=it, t=time.time() - t1, ok=bool(max(h[it]['ru'], h[it]['rp']) < 1e-14 and h[it]['gap'] < 1e-12)); print(tag, h[it], it, '%.0f s' % (time.time() - t1), flush=True); save(); return res[tag]['ok']
T.rB = X['B'].astype(tru.X); T.rG = X['G'].astype(tru.X); bn = np.sqrt(np.asarray(X['B'].multiply(X['B']).sum(1)).ravel()); res['rows_kept'] = dict(short=[[int(l.M.K), len(l.badT), [int(b[1]) for b in l.badT]] for l in M.lev if l.badT], least_row=float(bn.min() / bn.max()), same=float(abs(X['B'] - B.tocsr()).max()))
ok = False
if a.own:
    try: T.factor((0., 1e-12)); res['aug'] = dict(nnz=T.nnz, pert=T.pert); ok = certify('truth', T.own)
    except Exception as e: res['truth'] = dict(fail=str(e)[:200], ok=False)
    try: T.free()
    except Exception: pass
if not ok or a.other:                                                      # other corrections (the second code's changed unknowns), the scorer's residuals and certificate; beside, as a check of the truth
    try:
        import corr; Us0 = getattr(T, 'E', None); cell = np.repeat(np.arange(D.shape[0] // 81), 81); C = corr.Corr(D, B.tocsr(), corr.level(D, cell, n), True, 1e-9); own = (T.U, T.P, T.E) if ok else None; ok2 = certify('truth2', C)
        if a.floor:                                                        # the same solve in double-double: its drag against the truth's; then the rows of ITS answer once rounded to doubles, which no solver in doubles can be asked to beat
            import ref; C.Z = []; Y = ref.System(D, B.tocsr(), F, G, D0, one); Ud, Pd, hd = Y.refine(C, 25, U=T.U.astype(float), P=T.P.astype(float)); Ed_ = Y.E(Ud); X['Ud'] = Ud.f(); res['dd'] = dict(ru=hd[-1]['ru'], rp=hd[-1]['rp'], against=float(np.linalg.norm(Ed_.f() - T.E.astype(float)) / np.linalg.norm(Ed_.f())))
        C.free()
        if own: res['truths_differ'] = float(np.sqrt(((T.E - own[2])**2).sum() / (T.E**2).sum())); T.U, T.P, T.E = own
        else: ok = ok2
    except Exception as e: res['truth2'] = dict(fail=str(e)[:200], ok=False)
res['truth_ok'] = bool(ok); Es = T.E; sE = float(np.sqrt((Es * Es).sum())) or 1.; Us = T.U.astype(float); uK = nr(Dk @ Us); nG = nr(G); res['Es'] = Es.astype(float).tolist(); save()
# ---- maps on unit data: right inverse, transpose pairing, planted errors
cl = GR.lab; an = GR.anchor[cl]; w0 = one[::4]
def unit(q): m = len(q); g = np.zeros((4 * nl, m)); g[4 * q, np.arange(m)] = 1.; g[4 * an[q], np.arange(m)] -= w0[q] / w0[an[q]]; return g
def mapcheck(Tm, Tt, q, f, tf):
    """for the mean rows of leaves q: rows left by one pass over the datum; the pairing of T and T' on that datum, over |T g|_K |f|_K* and over its own terms"""
    g = unit(q); u = Tm(g); r = np.abs(pj(B @ u) - g).max(0) / nr(g); x = u.T @ f; y = g.T @ tf; s = np.abs(u).T @ np.abs(f) + np.abs(g).T @ np.abs(tf); return r, (np.abs(x - y) / s).max(1)
if usable and a.maps:
    R = np.random.default_rng([hcase.SEED, 77, n]); f = R.standard_normal((n, 3)) * np.sqrt(Lf.kdiag)[:, None]; tf = pj(GR.Tt(f)); free = np.setdiff1d(np.arange(nl), GR.anchor); r1, p1 = np.zeros(nl), np.zeros(nl); r2 = np.zeros(nl); eps = 1e-10
    for q in np.array_split(free, max(1, len(free) // 128)):
        r1[q], p1[q] = mapcheck(GR.T, None, q, f, tf); gg = unit(q); g1 = gg.copy(); g1[4 * q, np.arange(len(q))] /= 1 + eps; r2[q] = np.abs(pj(B @ GR.T(g1)) - gg).max(0) / nr(gg)      # carrier and matrix of a leaf's mean row both times 1 + eps: T then sees the datum over 1 + eps
    BQ = (B.tocsr() @ GR.Q).tocsc(); own = np.setdiff1d(np.arange(4 * nl), 4 * np.arange(nl)); e = abs(BQ[:, own] - sp.identity(4 * nl, format='csc')[:, own]).max(0).toarray().ravel(); tq = np.abs((GR.Q.T @ f) - GR.Tt(f))[own].max(1) / (abs(GR.Q).T @ np.abs(f))[own].max(1)
    line = 1e-11; res['unit'] = dict(mean=float(r1.max()), rows123=float(e.max()), pair=float(p1.max()), pair123=float(tq.max()), planted_seen=[int((r2[free] > line).sum()), len(free)], planted_least=float(r2[free].min()), false_alarms=int((r1[free] > line).sum()))
    # made for real, one leaf at a time
    q = R.choice(free, 5, replace=False); q = np.unique(np.append(q, free[np.argsort(rel[free])[:2]])); real = []; B0 = B.tocsr()[::4]
    for i in q:
        W = gs.Graph.__new__(gs.Graph); W.__dict__.update(GR.__dict__); d_ = np.ones(nl); d_[i] += eps; W.C = (GR.C @ sp.diags(d_)).tocsr(); H = (sp.diags(d_) @ B0 @ W.C).tocsr(); W.F = gs.Factor(((H + H.T) / 2)[GR.keep][:, GR.keep].tocsc()); gg = unit(np.array([i])); real.append(float((np.abs(pj(B @ W.T(gg)) - gg)).max() / nr(gg)[0]))
    res['unit']['real'] = real
    # wrong maps, each wrong at eight random leaves (or everywhere); a map is caught when the rows or the pairing at the leaves it touches pass the line
    j = R.choice(free, 8, replace=False); bad = {}; mark = np.zeros(4 * nl); mark[4 * j] = 1; own_ = np.ones(4 * nl); own_[4 * j + 1] = 0; Qx = (GR.Q @ sp.diags(own_)).tocsr()
    def Ta(g): return GR.T(g * (1 + 1e-6 * mark[:, None]))                 # forward map wrong at eight leaves, transpose right
    def Tb(f): return GR.Tt(f) * (1 + 1e-6 * mark[:, None])                # transpose wrong there, forward right
    def Tc(g): v = GR.C @ GR.sinv(g[::4]); return v + Qx @ (g - B @ v)      # own functions of one row left out at eight leaves (pairing broken too)
    def Td(g): return GR.C @ GR.sinv(g[::4])                               # rows 1..3 never met
    for nm, Tm, Tt in (('right', GR.T, GR.Tt), ('scaled_1e-3', lambda g: (1 + 1e-3) * GR.T(g), lambda f: (1 + 1e-3) * GR.Tt(f)), ('scaled_1e-10', lambda g: (1 + eps) * GR.T(g), lambda f: (1 + eps) * GR.Tt(f)), ('forward_8', Ta, GR.Tt), ('transpose_8', GR.T, Tb), ('own_left_out_8', Tc, GR.Tt), ('no_own', Td, GR.Tt), ('crossed', GR.T, treeT), ('crossed_back', tree, GR.Tt), ('tree_pair', tree, treeT)):
        r, p = mapcheck(Tm, Tt, j, f, pj(Tt(f))); y = R.standard_normal((n, 2)) * np.sqrt(Lf.kdiag)[:, None]; q_ = y - Bt @ pj(Tt(y)); z = mg.cyclec(M, q_); z = z - Tm(pj(B @ z)); H = y.T @ z; bad[nm] = [float(r.max()), float(r.min()), float(p.max()), float(p.min()), float(abs(H[0, 1] - H[1, 0]) / np.sqrt(abs(H[0, 0] * H[1, 1])))]
    res['wrong_maps'] = bad; del f, tf, BQ
    save(); print(res['unit'], bad, flush=True)
# ---- starts
dist = lambda U: float((nr(Dk @ (U - Us)) / uK).max()); left = lambda U: float((nr(pj(B @ U) - G) / nG).max()); U0 = dict(tree=start(G)); res['starts'] = dict(tree=[left(U0['tree']), dist(U0['tree'])])
if usable:
    U0['gs'] = GR.start(G); res['starts']['gs'] = [left(U0['gs']), dist(U0['gs']), GR.rows]
    try: W = gs.Graph(Lf, S, M.lev[0].D, M.perm, M.rowd, X['edge'], mask=gs.middle(S, Lf, M)); u = W.start(G); res['starts']['middle'] = [left(u), dist(u), W.F.cond, bool(W.F.bad)]; del W, u
    except Exception as e: res['starts']['middle'] = str(e)[:120]
save()
# ---- loops
src = open('ags.py').read(); node = [x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == 'loop'][0]; exec(compile(ast.Module([node], []), 'ags.py', 'exec'))
f1 = F + 100. * (Bt @ G); den = np.sqrt((f1**2).sum(0) + (G**2).sum(0)); aB = abs(B)
def whole(U, p): r = B @ U; q = f1 - K(U) - 100. * (Bt @ r) - Bt @ pj(p); y = G - pj(r); return float((np.sqrt((q**2).sum(0) + (y**2).sum(0)) / den).max())
def exact(U):
    """a stopped iterate read in long doubles: rows, energy against the truth (least and largest), and the code's own drag against the truth"""
    V = U.astype(tru.X); r = T.pj(T.rB @ V - T.rG); i = int(np.abs(r / nG).max(1).argmax()); m = int(rel.argmin()); e = (T.energy(V) - Es).astype(float) / sE; w = E(U); w = ((w + w.T) / 2 - Es).astype(float) / sE; ev = lambda q: np.linalg.eigvalsh(q) if np.isfinite(q).all() and np.abs(q).max() < 1e100 else np.array([np.nan, np.nan])
    return dict(worst=[i // 4, i % 4, float(rel[i // 4]), float(np.abs(r[i] / nG).max())], smallest=float(np.abs(r[4 * m:4 * m + 4] / nG).max()), rows=float((np.sqrt((r * r).sum(0)).astype(float) / nG).max()), over=[float(x) for x in ev((e + e.T) / 2)[[0, -1]]], drag=float(np.linalg.norm(w)), drag_worst=float((np.abs(w) * sE / np.sqrt(np.outer(np.diag(Es), np.diag(Es)).astype(float))).max()), dist=dist(U), row_noise=float((nr(aB @ abs(U)) / nG).max() * 2.**-53))
if a.floor and 'Ud' in X: res['floor'] = exact(X['Ud']); save(); print('floor', res['dd'], res['floor'], flush=True)
res['loops'] = {}; todo = [w for w in a.loops.split(',') if w]; stall = False
for w in todo + (['gsr-', 'zg-'] if todo else []):
    if w != 'tree' and not usable or w[-1] == '-' and not (stall and w[:-1] in todo): continue
    h = []; keep = {}; o = res['loops'][w] = {}
    def cb(k, U, p):
        v = whole(U, p); h.append([v, left(U), dist(U)])
        if v < 1e-8 and 8 not in keep: keep[8] = (k, U.copy())
        if v < 1e-10 or k == a.steps: keep[10] = (k, U.copy())
        return v < 1e-10
    try:
        if w == 'tree': bcg(F, U0['tree'], a.steps, 0., True, cb)
        elif w[:2] == 'zg': loop(F, U0['gs'], a.steps, GR.read, None, cb, GR.T if w == 'zg' else lambda y: -GR.T(y))
        else: loop(F, U0['gs'], a.steps, GR.read, GR.meet if w == 'gsr' else lambda U, G_: U - GR.T(GR.pj(G_ - B @ U)), cb)
    except Exception as e: o['fail'] = [type(e).__name__, str(e)[:160]]
    H = np.array(h); first = lambda t: next((int(i) for i in np.flatnonzero(H[:, 0] < t)), None); o.update(count=first(1e-8), count10=first(1e-10), floor=float(H[:, 0].min()), rows_worst=float(H[:, 1].max()), hist=[[float('%.4g' % x) for x in y] for y in h]); o['stop'] = {str(k): dict(step=v[0], **exact(v[1])) for k, v in keep.items()}
    if w == 'tree': stall = o['count'] is None
    save(); print(w, {k: o[k] for k in ('count', 'count10', 'floor', 'rows_worst')}, o['stop'], flush=True)
res['stage'] = 'done'; save(); print(a.case, 'done %.0f s %.2f GiB' % (res['wall'], res['rss_gib']))

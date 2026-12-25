"""sc3.py hN: a finned helix in a closed tube (cells that hold fluid on both sides of a thin fin, merges that miss a row); offsets drawn from the scorer's seed. The second code's solver on that mesh. Loops also: treeb = the present start with corrections put back by the tree.
As sc2.py: scoring runs in the second code. Assembly, solver, graph map and loop are the second code's, unchanged (arm.cg is called as it is; the iterates are seen through its own residual call); cases, truth, measures and controls are the scorer's, as in sc.py of the first code.
Loops: tree unchanged; gsr = its graph+ (rows met again each step); zg = its graph:cg (corrections put back by the graph); gsr- zg-: sign turned, where tree does not stop."""
import sys, os, json, time, resource, argparse, numpy as np, scipy.sparse as sp
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--loops', default='tree,gsr,zg,gsrs,zgs'); A('--steps', type=int, default=45); A('--maps', type=int, default=1); A('--other', type=int, default=0); A('--own', type=int, default=0)
a = ap.parse_args(); os.makedirs('out', exist_ok=True); out = 'out/%s.json' % a.case; t0 = time.time(); nr = lambda v: np.linalg.norm(v, axis=0)
import ast, tru, types
from base import CASE, build
from geom import gauss01
from mesh import Disc
from more import make_graph, settle
SEED = 92686224479; src = open('armsrc.py').read(); ns = dict(np=np, nr=np.linalg.norm); exec(compile(ast.Module([x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == 'cg'], []), 'arm', 'exec'), ns); arm = types.SimpleNamespace(cg=ns['cg'])
from graph import Graph, Failed
from levels import Solver
from loop import Sys
k = int(a.case[1:]); q = np.random.default_rng([SEED, 5000 + k]); c = dict(CASE, kind='hel', rf=(.97, .9)[k % 2], tz=(.03, .1)[(k // 2) % 2], h0=.25, beta=1., seed=int(q.integers(1000, 2**31)), **(dict(L=1, sr=.125, sf=.25, sc=.25) if (k // 4) % 2 == 0 else dict(L=2, sr=.0625, sf=.125, sc=.125)))
res = dict(case=a.case, note=['helix', 'gap %.2f' % (1 - c['rf']), 'fin %.2f' % c['tz']], gap=1 - c['rf'], L=c['L'], seed=c['seed'], inside=True)
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(out, 'w'))
geo, mesh_ = build(c); geo.vr = (gauss01(c['nq'] + 2), gauss01(c['nq'])); dc = Disc(mesh_, True); dc.assemble(); sv = Solver(dc, lambda *z: None); S = Sys(sv); l = S.l; B, Bt = S.B.tocsr(), S.BT; n, nl = dc.n, len(dc.cells); rel = np.array([v / mesh_.hk(q[0])**3 for v, q in zip(dc.vol, dc.cells)]); F = dc.F; D0 = dc.D0
try: GR = make_graph(dc, S.B); fail = None
except Failed as x: GR, fail = None, str(x)
usable = GR is not None; pj = GR.pj if usable else S.pj; G = pj(dc.G); one = dc.one; w0 = (1 / dc.m00) if not usable else GR.one
# 'raw' weights: one constant of the scaled rows has the entries GR.one
by = sv.bytes(); res.update(n=int(n), leaves=nl, least_piece=float(rel.min()), sets=None if not usable else int(GR.nsets), geometry=dict(level_jump=int(max(abs(dc.cells[i][0] - dc.cells[j][0]) for i, j in dc.edges)), two_bits=int(dc.twobit), least_face=float(min(dc.area.values()))), fail=fail, bytes_total=int(by['total']), B_entries=int(B.nnz))
if usable: q_ = B[GR.r0]; res['geometry']['flux_sum'] = float((np.abs(q_.T @ GR.one) / np.maximum(abs(q_).T @ GR.one, 1e-300)).max()); res['geometry']['sums_over'] = int((np.abs(q_.T @ GR.one) / np.maximum(abs(q_).T @ GR.one, 1e-300) > 1e-11).sum())
if usable: res['factor'] = dict(GR.size(), least_pivot=float(GR.piv.min()), koo=GR.koo)
save(); print(a.case, 'system', n, nl, '%.0f s' % (time.time() - t0), flush=True)
i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]); D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros(); del i, j
z = np.random.default_rng(1).standard_normal((n, 1)); assert np.allclose(D @ z, l.Dx(z), rtol=1e-12)
T = tru.Truth(D, B, F, G, D0, one); t1 = time.time(); ok = False; T.rB = B.copy().astype(tru.X); T.rG = G.astype(tru.X); bn = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); mg = [x for x in sv.stats if 'short' in x]; res['rows_kept'] = dict(short=[int(x['short']) for x in mg], least_row=float(bn.min() / bn.max()))
def certify(tag, sol, **k):
    h, it = T.solve(sol, **k); res[tag] = dict(hist=h, best=it, t=time.time() - t1, ok=bool(max(h[it]['ru'], h[it]['rp']) < 1e-14 and h[it]['gap'] < 1e-12)); print(tag, h[it], it, '%.0f s' % (time.time() - t1), flush=True); save(); return res[tag]['ok']
if a.own:
    try: T.factor((0., 1e-12)); res['aug'] = dict(nnz=T.nnz, pert=T.pert); ok = certify('truth', T.own)
    except Exception as e: res['truth'] = dict(fail=str(e)[:200], ok=False)
    try: T.free()
    except Exception: pass
if not ok or a.other:
    try:
        import corr; own = (T.U, T.P, T.E) if ok else None; C = corr.Corr(D, S.B, l); ok2 = certify('truth2', C); C.free()
        if own: res['truths_differ'] = float(np.sqrt(((T.E - own[2])**2).sum() / (T.E**2).sum())); T.U, T.P, T.E = own
        else: ok = ok2
    except Exception as e: res['truth2'] = dict(fail=str(e)[:200], ok=False)
res['truth_ok'] = bool(ok); Es = T.E; sE = float(np.sqrt((Es * Es).sum())); Us = T.U.astype(float); uK = nr(l.Dx(Us)); nG = nr(G); res['Es'] = Es.astype(float).tolist(); save(); tree, treeT = sv.tree, sv.treeT
if usable and a.maps:
    an = np.array(GR.anchor)[GR.set]; free = np.setdiff1d(np.arange(nl), GR.anchor); eps = 1e-10; line = 1e-11
    def unit(q): m = len(q); g = np.zeros((4 * nl, m)); g[4 * q, np.arange(m)] = 1.; g[4 * an[q], np.arange(m)] -= w0[q] / w0[an[q]]; return g
    def mapcheck(Tm, q, f, tf): g = unit(q); u = Tm(g); r = np.abs(pj(B @ u) - g).max(0) / nr(g); x = u.T @ f; y = g.T @ tf; s = np.abs(u).T @ np.abs(f) + np.abs(g).T @ np.abs(tf); return r, (np.abs(x - y) / s).max(1)
    R = np.random.default_rng([SEED, 77, n]); f = R.standard_normal((n, 3)) * np.sqrt(dc.diag)[:, None]; tf = pj(GR.Tt(f)); r1, p1, r2 = np.zeros(nl), np.zeros(nl), np.zeros(nl)
    for q in np.array_split(free, max(1, len(free) // 128)): r1[q], p1[q] = mapcheck(GR.T, q, f, tf); gg = unit(q); g1 = gg.copy(); g1[4 * q, np.arange(len(q))] /= 1 + eps; r2[q] = np.abs(pj(B @ GR.T(g1)) - gg).max(0) / nr(gg)
    BQ = (GR.Bm @ GR.Q).tocsc(); e = abs(BQ - sp.identity(3 * nl, format='csc')).max(0).toarray().ravel(); tq = np.abs(GR.Q.T @ f - GR.Tt(f)[GR.rm]).max(1) / (abs(GR.Q).T @ np.abs(f)).max(1)
    res['unit'] = dict(mean=float(r1.max()), rows123=float(e.max()), pair=float(p1.max()), pair123=float(tq.max()), planted_seen=[int((r2[free] > line).sum()), len(free)], planted_least=float(r2[free].min()), false_alarms=int((r1[free] > line).sum()))
    q = R.choice(free, 5, replace=False); q = np.unique(np.append(q, free[np.argsort(rel[free])[:2]])); real = []
    for i in q: W = make_graph(dc, S.B, plant=(int(i), eps)); gg = unit(np.array([i])); real.append(float((np.abs(pj(B @ W.T(gg)) - gg)).max() / nr(gg)[0]))
    res['unit']['real'] = real; j = R.choice(free, 8, replace=False); bad = {}; mark = np.zeros(4 * nl); mark[4 * j] = 1; o_ = np.ones(3 * nl); o_[3 * j] = 0; Qx = (GR.Q @ sp.diags(o_)).tocsr(); v_ = lambda g: GR.w[:, None] * (GR.C0T @ GR.solve(g[GR.r0]))
    def Tc(g): v = v_(g); return v + Qx @ (g[GR.rm] - GR.Bm @ v)
    for nm, Tm, Tt in (('right', GR.T, GR.Tt), ('scaled_1e-3', lambda g: (1 + 1e-3) * GR.T(g), lambda f: (1 + 1e-3) * GR.Tt(f)), ('scaled_1e-10', lambda g: (1 + eps) * GR.T(g), lambda f: (1 + eps) * GR.Tt(f)), ('forward_8', lambda g: GR.T(g * (1 + 1e-6 * mark[:, None])), GR.Tt), ('transpose_8', GR.T, lambda f: GR.Tt(f) * (1 + 1e-6 * mark[:, None])), ('own_left_out_8', Tc, GR.Tt), ('no_own', v_, GR.Tt), ('crossed', GR.T, treeT), ('crossed_back', tree, GR.Tt), ('tree_pair', tree, treeT)):
        r, p = mapcheck(Tm, j, f, pj(Tt(f))); y = R.standard_normal((n, 2)) * np.sqrt(dc.diag)[:, None]; q_ = y - Bt @ pj(Tt(y)); z = sv.cycle(q_); z = z - Tm(pj(B @ z)); H = y.T @ z; bad[nm] = [float(r.max()), float(r.min()), float(p.max()), float(p.min()), float(abs(H[0, 1] - H[1, 0]) / np.sqrt(abs(H[0, 0] * H[1, 1])))]
    res['wrong_maps'] = bad; del f, tf, BQ; save(); print(res['unit'], bad, flush=True)
dist = lambda U: float((nr(l.Dx(U - Us)) / uK).max()); left = lambda U: float((nr(pj(B @ U) - G) / nG).max()); u = sv.start(G); res['starts'] = dict(tree=[left(u), dist(u)])
if usable:
    u = GR.start(G); res['starts']['gs'] = [left(u), dist(u)]
save(); f1 = F + 100. * (Bt @ G); den = np.sqrt((f1**2).sum(0) + (G**2).sum(0)); aB = abs(B)
def whole(U, p, KU): r = B @ U; q = f1 - KU - 100. * (Bt @ r) - Bt @ pj(p); y = G - pj(r); return float((np.sqrt((q**2).sum(0) + (y**2).sum(0)) / den).max())
def Ed(U): V = l.Dx(U); c = F.T @ U; return D0 - c - c.T + V.T @ V
def exact(U):
    V = U.astype(tru.X); r = T.pj(T.rB @ V - T.rG); i = int(np.abs(r / nG).max(1).argmax()); m = int(rel.argmin()); e = (T.energy(V) - Es).astype(float) / sE; w = Ed(U); w = ((w + w.T) / 2 - Es).astype(float) / sE; ev = lambda q: np.linalg.eigvalsh(q) if np.isfinite(q).all() and np.abs(q).max() < 1e100 else np.array([np.nan, np.nan])
    return dict(worst=[i // 4, i % 4, float(rel[i // 4]), float(np.abs(r[i] / nG).max())], smallest=float(np.abs(r[4 * m:4 * m + 4] / nG).max()), rows=float((np.sqrt((r * r).sum(0)).astype(float) / nG).max()), over=[float(x) for x in ev((e + e.T) / 2)[[0, -1]]], drag=float(np.linalg.norm(w)), drag_worst=float((np.abs(w) * sE / np.sqrt(np.outer(np.diag(Es), np.diag(Es)).astype(float))).max()), dist=dist(U), row_noise=float((nr(aB @ abs(U)) / nG).max() * 2.**-53))
def Ts(g): return settle(GR.T(g), lambda x: GR.T(g - pj(S.B @ x)), lambda d: abs(pj(S.B @ d)).max())[0]          # the map repeated on what it left until the additions stop halving (rounding)
def rds(f): return settle(pj(GR.Tt(f)), lambda p: pj(GR.Tt(f - Bt @ p)), lambda d: abs(d).max())[0]
if usable: u = Ts(G); res['starts']['gss'] = [left(u), dist(u)]
res['loops'] = {}; todo = a.loops.split(','); stall = False; resid = S.resid
for w in todo + ['gsr-', 'zg-']:
    if w[:4] != 'tree' and not usable or w[-1] == '-' and not (stall and w[:-1] in todo): continue
    h = []; keep = {}; o = res['loops'][w] = {}
    def see(U, p, KU):
        v = whole(U, p, KU); k = len(h); h.append([v, left(U), dist(U)])
        if v < 1e-8 and 8 not in keep: keep[8] = (k, U.copy())
        if v < 1e-10 or k == a.steps: keep[10] = (k, U.copy())
        return resid(U, p, KU)
    Tm, st, rd = (Ts, Ts, rds) if w[-1:] == 's' else (GR.T, GR.start, GR.read) if usable else (None,) * 3
    S.resid = see; s = -1 if w[-1] == '-' else 1
    try: arm.cg(S, F, G, sv.start if w[:4] == 'tree' else st, sv.treeT if w[:4] == 'tree' else rd, pj, (lambda y: s * Tm(y)) if w[:3] == 'gsr' else None, limit=a.steps, back=(lambda y: s * Tm(y)) if w[:2] == 'zg' else tree if w == 'treeb' else None)
    except Exception as e: o['fail'] = [type(e).__name__, str(e)[:160]]
    H = np.array(h); first = lambda t: next((int(i) for i in np.flatnonzero(H[:, 0] < t)), None); o.update(count=first(1e-8), count10=first(1e-10), floor=float(H[:, 0].min()), rows_worst=float(H[:, 1].max()), hist=[[float('%.4g' % x) for x in y] for y in h]); o['stop'] = {str(k): dict(step=v[0], **exact(v[1])) for k, v in keep.items()}
    if w == 'tree': stall = o['count'] is None
    save(); print(w, {k: o[k] for k in ('count', 'count10', 'floor', 'rows_worst')}, o['stop'], flush=True)
res['stage'] = 'done'; save(); print(a.case, 'done %.0f s %.2f GiB' % (res['wall'], res['rss_gib']))

"""dep.py CASE: steps, stored numbers and work against the number of levels. The solver's files run unchanged (run3.py through runpy); only the centre of the nest of regions is given from outside.
--drop: none | mid (the patches of level 1 left out) | one (the patches of every level but the finest and the last left out) ; controls. Numbers only."""
import sys, json, time, runpy, resource, argparse, numpy as np, scipy.sparse as sp
import poses, mg, light, cases3, sysb, twist, mot, direct
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--ng', default='4'); A('--nq', default='8'); A('--drop', default='none'); A('--steps', type=int, default=45); A('--ritz', type=int, default=35); A('--single', type=int, default=1); A('--out', default='out/x.json')
a = ap.parse_args(); c = cases3.case(a.case); L = c['L']; t0 = time.time(); nr = np.linalg.norm; res = dict(case=a.case, ng=a.ng, nq=a.nq, drop=a.drop, gap=c['gap'], L=L, off=c['off'].tolist(), d=c['d'].tolist(), stage='start'); fl = lambda x: np.asarray(x, float).tolist()
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
poses.poses = lambda n=16, seed=None: (np.tile(c['off'], (16, 1)), np.tile(c['d'], (16, 1)))
def build(pose, L_, m, r, h, ecc): return light.Light(3, 7, ecc, c['off'], c['d'], h, [(c['nest'], m * h / 2**k) for k in range(1, L_ + 1)], [h] * (L_ + 1), r), None, c['d']
light.build = build; MG0 = mg.MG
def MGw(*q, **kw):
    M = MG0(*q, **kw)
    for i, l in enumerate(M.lev[:-1]):
        if (a.drop == 'mid' and l.M.K == 1) or (a.drop == 'one' and i > 0): l.pack[3][:] = 0.
    return M
mg.MG = MGw; sys.argv = ['run3.py', '0', str(L), '--h', '1', '--m', '3', '--ecc', repr(c['ecc']), '--ng', a.ng, '--nq', a.nq, '--ref', '1', '--steps', str(a.ritz), '--do', 'ritz' if a.ritz else 'none', '--out', a.out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__'); S, Lf, M, F, G, D0, B, Bt, bcg, start, true_, scaled, E, pj, one, fr = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'bcg', 'start', 'true', 'scaled', 'E', 'pj', 'one', 'res')); n = Lf.n
lv = np.array([k for k, x in S.leaf]); rel = S.piv[:, 0] / (S.h0 / 2.**lv)**3
res.update(n=n, rows=B.shape[0], pieces=len(lv), pieces_by_level=[int((lv == k).sum()) for k in range(L + 1)], cut_by_level=[int(((lv == k) & (rel < 1 - 1e-12)).sum()) for k in range(L + 1)], least_piece_by_level=[float(rel[lv == k].min()) for k in range(L + 1)], n_side=[int(x) for x in S.n], splits=[[int(q) for q in s] for s in M.splits], short=[[int(l.M.K), len(l.badT)] for l in M.lev if l.badT], nlast=int(M.nlast), t_first=time.time() - t0, load_check=g['res']['load_check'])
if a.ritz: res['ritz'] = [dict(least=min(fr['ritz%d' % i]['ev']), top=max(fr['ritz%d' % i]['ev']), steps=fr['ritz%d' % i]['steps'], rz=fr['ritz%d' % i]['rz']) for i in (1, 2)]
# --- bytes: every array the solver object holds, walked (as the attacker's walk did); the finest level's energy rows are the system's and are listed apart
seen = {id(S), id(Lf), id(B), id(Bt), id(F), id(G)}
def nb(o, dep=0):
    if id(o) in seen or dep > 6: return 0
    seen.add(id(o))
    if isinstance(o, np.ndarray): return nb(o.base, dep) if isinstance(o.base, np.ndarray) else o.nbytes
    if sp.issparse(o): return sum(nb(getattr(o, q), dep) for q in ('data', 'indices', 'indptr', 'row', 'col') if hasattr(o, q))
    if isinstance(o, (list, tuple)): return sum(nb(x, dep + 1) for x in o)
    if isinstance(o, dict): return sum(nb(x, dep + 1) for x in o.values())
    if hasattr(o, '__dict__') and type(o).__module__ not in ('builtins', 'numpy'): return sum(nb(x, dep + 1) for x in vars(o).values())
    return 0
def nnz(X): return int(X.nnz)
lev = []; nD = nnz(M.lev[0].D); sysb = 0
for i, l in enumerate(M.lev):
    q = {}
    for k, v in vars(l).items():
        b = nb(v)
        if b: q[('system_' if i == 0 and k in ('D', 'Dt', 'ix') else '') + k] = int(b)
    pp, pi, yp, yv = l.pack[:4]; cl = np.diff(l.D.indptr); t = int(cl[pi].sum()); last = i == len(M.lev) - 1; info = lambda nm: M.info.get('%s%d' % (nm, l.M.K))
    # stored numbers read in one step (one vector): sweeps: both ways, D read twice a patch entry and Y twice; the last level is swept once
    sw = (1 if last else 2) * (2 * t + 2 * int(yv.size)); mesh = 0 if last else 2 * nnz(l.D) + 2 * nnz(l.P); tr = int(l.T0.size) if last else 2 * nnz(l.Tt) + nnz(l.R) + nnz(l.G) + nnz(l.P); T = info('T'); st = info('star')
    lev.append(dict(K=int(l.M.K), cells=int(l.M.nc), cells_here=int((l.M.k == l.M.K).sum()), n=int(l.n), rows=int(l.G.shape[0]), patches=len(l.pl), Y=int(yv.size), sweep=sw, mesh=mesh, tree=tr, nnzD=nnz(l.D), bytes=q, merge_least=float(T[:, 0].min()) if T is not None and len(T) else None, merge_five=np.sort(T[:, 0])[:5].tolist() if T is not None and len(T) else None, merge_least_kept_energy=float(T[:, 5].min()) if T is not None and len(T) else None, star_least_kept_energy=float(st[:, 5].min()) if st is not None else None, cut=int(st[:, 6].sum()) if st is not None else None, star_least_row=float(st[:, 0].min()) if st is not None else None))
top = {k: int(nb(v)) for k, v in vars(M).items()}; sy = sum(v for l in lev for k, v in l['bytes'].items() if k.startswith('system_')); al = sum(v for l in lev for v in l['bytes'].values()) + sum(top.values())
res['levels'] = lev; res['bytes'] = dict(method=int(al - sy), system=int(sy), top=top, loop_blocks=int(5 * 6 * n * 8), rows_of_system=int(nb([Lf.B, Lf.Bt])))
loop = 8 * nD + nnz(B)                                                          # K U (2), two passes against the last block (4), its normalisation (2), B'p; the drag read is left out
res['work'] = dict(loop=int(loop), sweep=sum(l['sweep'] for l in lev), mesh=sum(l['mesh'] for l in lev), tree=sum(l['tree'] for l in lev)); res['work']['step'] = sum(res['work'].values()); res['work']['per_unknown'] = res['work']['step'] / n; res['stage'] = 'built'; save()
# --- the loop as it is: block CG over the six motions, whole residual, no early end by fallen energy
Ug = start(G); nG = nr(G, axis=0); h = []; EE = []
def cb(k, U, p): V = pj(B @ U) - G; e = E(U); EE.append((e + e.T) / 2); h.append([k, float(np.max(true_(U, p, F, G))), float(np.max(scaled(U, p, F, G))), float((nr(V, axis=0) / nG).max())]); return h[-1][1] < 1e-10
try: bcg(F, Ug, a.steps, 0., True, cb)
except BaseException as e: res['fail'] = [type(e).__name__, str(e)[:160]]
cnt = lambda j: next((x[0] for x in h if x[j] < 1e-8), None); H = np.array(h); k = cnt(1); D = EE[-1]; no = nr(D)
res.update(hist=h, count=k, count_scaled=cnt(2), floor=float(H[:, 1].min()), start_res=h[0][1], rows_start=h[0][3], rows_worst=float(H[:, 3].max()), rows_at_stop=h[k][3] if k is not None else None, rate=float((h[k][1] / h[0][1])**(1 / k)) if k else None, D=fl(D), drag=float(c['d'] @ D[:3, :3] @ c['d']), over_by_step=[float(np.linalg.eigvalsh(x - D)[-1] / no) for x in EE], stage='block'); save()
if a.single:
    q = []
    def cb1(k, U, p): q.append(fl(true_(U, p, F, G))); return max(q[-1]) < 1e-10
    try: bcg(F, Ug, a.steps, 0., False, cb1)
    except BaseException as e: res['single_fail'] = [type(e).__name__, str(e)[:160]]
    Q = np.array(q); res['single'] = [int(np.flatnonzero(Q[:, i] < 1e-8)[0]) if (Q[:, i] < 1e-8).any() else None for i in range(6)]
res['stage'] = 'done'; save(); print(a.case, a.drop, 'n', n, 'count', res['count'], res['count_scaled'], 'floor %.1e' % res['floor'], 'rows %.1e %.1e' % (res['rows_start'], res['rows_worst']), 'work/n %.0f' % res['work']['per_unknown'], 'bytes %.2e' % res['bytes']['method'], 'ritz', res.get('ritz'), 'single', res.get('single'), 'rss %.2f' % res['rss_gib'], '%.0f s' % res['wall'])

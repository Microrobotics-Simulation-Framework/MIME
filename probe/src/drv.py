"""drv.py CASE --mode both|old|new: the unchanged solver and the slot form on one rig. both: maps, loops, bytes, work, controls. old, new: peak memory of the set-up and of the loop, one form alone. Numbers only."""
import sys, json, time, gc, resource, argparse, tracemalloc, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import poses, mg, light, casesl, sysb, mot, loc
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--mode', default='both'); A('--steps', type=int, default=45); A('--small', type=int, default=0); A('--ctl', type=int, default=1); A('--prod', type=int, default=0); A('--turn', default='qr'); A('--fresh', type=int, default=0); A('--out', default='out/x.json'); a = ap.parse_args()
c = casesl.case(a.case); L = c['L']; h0 = 2. if a.small else 1.; ecc = 3.9 if a.small else c['ecc']; t0 = time.time(); nr = np.linalg.norm; res = dict(case=a.case, mode=a.mode, L=L, stage='start')
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0)
light.build = lambda pose, L_, m, r, h, e: (light.Light(3, 7, ecc, c['off'], c['d'], h, [(c['nest'] + (ecc - c['ecc']) * c['d'], m * h / 2**k) for k in range(1, L_ + 1)], [h] * (L_ + 1), r), None, c['d'])
mg.KEEP = False; Y = sysb.Sys(0, L, 3. if not a.small else 2., h0, ecc, mgon=False); S, Lf = Y.S, Y.Lf; F, G, D0, net = mot.six(S, Lf); n = Lf.n; one = S.one; Y.aB = None; gc.collect()
seen = set()
def nb(o, dep=0):
    if id(o) in seen or dep > 7: return 0
    seen.add(id(o))
    if isinstance(o, np.ndarray): return nb(o.base, dep) if isinstance(o.base, np.ndarray) else o.nbytes
    if sp.issparse(o): return sum(nb(getattr(o, q), dep) for q in ('data', 'indices', 'indptr', 'row', 'col') if hasattr(o, q))
    if isinstance(o, (list, tuple)): return sum(nb(x, dep + 1) for x in o)
    if isinstance(o, dict): return sum(nb(x, dep + 1) for x in o.values())
    if hasattr(o, '__dict__') and type(o).__module__ not in ('builtins', 'numpy'): return sum(nb(x, dep + 1) for x in vars(o).values())
    return 0
if a.mode != 'both': tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]; tracemalloc.reset_peak()
loc.MGL.prod = bool(a.prod); loc.MGL.opt = dict(turn=a.turn, fresh=bool(a.fresh)); loc.MGL.make = a.mode != 'old'; loc.MGL.strip = a.mode == 'new'; M = loc.MGL(S, Lf, tol=1e-10, null='drop'); Q = getattr(M, 'loc', None)
if a.mode != 'new':
    for l in M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
if a.mode != 'both': x = tracemalloc.get_traced_memory(); res['setup_peak'] = x[1] - base; res['setup_left'] = x[0] - base
Lf.D = Lf.Dt = None; gc.collect(); B, Bt = Lf.B, Lf.Bt; pj = lambda p: p - np.outer(one, one @ p) if p.ndim == 2 else S.proj(p)
class Old:
    name = 'old'
    def D(s, x): return M.lev[0].D @ x[M.perm]
    def Dt(s, y): z = M.lev[0].D.T @ y; u = np.empty_like(z); u[M.perm] = z; return u
    def cycle(s, r): return mg.cyclec(M, r)
    def tree(s, g): return M.tree(g, y=False)[0]
    def treeT(s, f): return M.treeT(f)
if Q is not None: Q.name = 'new'
def start(o, g): u = o.tree(g); return u + o.tree(g - pj(B @ u))
def E(o, U): V = o.D(U); return D0 - F.T @ U - U.T @ F + V.T @ V
f_ = F + 100. * (Bt @ G); nf_ = np.sqrt((f_**2).sum(0) + (G**2).sum(0))
def true(o, U, P): q = f_ - o.Dt(o.D(U)) - 100. * (Bt @ (B @ U)) - Bt @ pj(P); g = G - pj(B @ U); return float((np.sqrt((q**2).sum(0) + (g**2).sum(0)) / nf_).max())
def run(o, steps, stop=1e-10):
    K = lambda x: o.Dt(o.D(x)); U = start(o, G); h = []; EE = []; q = None; fail = None
    for k in range(steps + 1):
        rr = F - K(U); p = pj(o.treeT(rr)); e = E(o, U); EE.append((e + e.T) / 2); h.append([true(o, U, p), float((nr(pj(B @ U) - G, axis=0) / nr(G, axis=0)).max())]); rr = rr - Bt @ p
        if h[-1][0] < stop or k == steps: break
        try:
            Z = o.cycle(rr)
            if q is not None: Z = Z - q @ (q.T @ K(Z)); Z = Z - q @ (q.T @ K(Z))
            Z = Z / nr(o.D(Z), axis=0); r = np.linalg.qr(o.D(Z), mode='r'); q = sla.solve_triangular(r, Z.T, trans='T').T; U = U + q @ (q.T @ rr)
        except Exception as x: fail = str(x)[:100]; break
    k = next((i for i, x in enumerate(h) if x[0] < 1e-8), None); return dict(count=k, count10=len(h) - 1 if h[-1][0] < 1e-10 else None, floor=min(x[0] for x in h), hist=h, fail=fail, D=[e.tolist() for e in EE]), U, EE
def kn(x): return nr(Q.D(x), axis=0)
res.update(n=n, leaves=len(S.leaf))
if a.mode == 'both':
    O = Old(); rng = np.random.default_rng(5); sc = 1 / np.sqrt(Lf.kdiag); R3 = rng.standard_normal((n, 3)) / sc[:, None]; res['splits'] = len(M.splits); w0 = R3 - Bt @ pj(O.treeT(R3)); res['maps'] = {}; ku = O.Dt(O.D(R3 * sc[:, None]**2)); ku = ku - Bt @ pj(O.treeT(ku)); tiny = lambda x: x * (1 + 2.2e-16 * rng.choice([-1., 1.], x.shape))
    # 1. one application on three random residuals: as drawn, and with the row part taken off as in the loop. In energy norm, in root-diagonal norm; floor: the unchanged code against itself with its root rows rotated cell by cell (same K)
    ds = 1 / sc[:, None]; cmp = lambda x, y: dict(energy=(kn(x - y) / kn(y)).tolist(), diag=(nr(ds * (x - y), axis=0) / nr(ds * y, axis=0)).tolist())
    for nm, r in (('raw', R3), ('loop', w0), ('energy', ku)): z0 = O.cycle(r); z1 = Q.cycle(r); res['maps'][nm] = cmp(z1, z0); res['maps'][nm]['sym_new'] = float(abs(r.T @ z1 - z1.T @ r).max() / abs(r.T @ z1).max())
    zref = O.cycle(w0); zk = O.cycle(ku); res['maps']['input_last_bit'] = dict(raw=cmp(O.cycle(tiny(R3)), O.cycle(R3)), energy=cmp(O.cycle(tiny(ku)), zk)); g3 = pj(rng.standard_normal((len(one), 3))); x0, x1 = O.tree(g3), Q.tree(g3); res['maps']['tree'] = cmp(x1, x0); y0, y1 = O.treeT(R3), Q.treeT(R3); res['maps']['treeT'] = (nr(y1 - y0, axis=0) / nr(y0, axis=0)).tolist()
    D3 = O.Dt(O.D(R3 * sc[:, None]**2)); res['maps']['K'] = float((nr(sc[:, None] * (Q.Dt(Q.D(R3 * sc[:, None]**2)) - D3), axis=0) / nr(sc[:, None] * D3, axis=0)).max())
    sv = [l.D for l in M.lev]; ix = [getattr(l, 'ix', None) for l in M.lev]; Dt_ = [getattr(l, 'Dt', None) for l in M.lev]; gg = np.random.default_rng(8)
    for l in M.lev:                                              # rotated roots
        X = l.D.tocsr(); lo = np.flatnonzero(np.r_[True, np.diff(l.drow) != 0, True]); q = [np.linalg.qr(gg.standard_normal((b - a_, b - a_)))[0] for a_, b in zip(lo[:-1], lo[1:])]; l.D = (sp.block_diag(q, format='csr') @ X).tocsc(); l.D.sort_indices(); del l.ix
    res['maps']['floor'] = cmp(O.cycle(w0), zref); res['maps']['floor_energy'] = cmp(O.cycle(ku), zk)
    for l, d, i, t in zip(M.lev, sv, ix, Dt_): l.D, l.ix, l.Dt = d, i, t
    del X, sv, ix, Dt_, q; gc.collect(); save(); print(a.case, 'n', n, json.dumps(res['maps']), flush=True)
    # 2. bytes, walked on the live objects after use; shared outside data (geometry, rows of the leaves) apart
    seen = {id(S), id(Lf), id(B), id(Bt), id(F), id(G), id(M.loc)}; by = {}; lv = []
    for l in M.lev: lv.append({k: nb(v) for k, v in vars(l).items()}); [by.__setitem__(k, by.get(k, 0) + v) for k, v in lv[-1].items()]
    by['other'] = nb(M); old = sum(by.values()); need = sum(by.get(k, 0) for k in ('D', 'Dt', 'ix', 'pack', 'P', 'Pt', 'Tt', 'R', 'G', 'T0'))
    seen = {id(S), id(Lf), id(M)}; nl = []; ny = {}
    for q in Q.lev: nl.append({k: nb(v) for k, v in vars(q).items()}); [ny.__setitem__(k, ny.get(k, 0) + v) for k, v in nl[-1].items()]
    for k, v in vars(Q).items(): ny[k] = ny.get(k, 0) + nb(v)
    new = sum(ny.values()); rows = nb([B, Bt]); res['bytes'] = dict(old=old, old_needed=need, new=new, rows_both=rows, ratio=old / new, ratio_with_rows=(old + rows) / (new + rows), ratio_needed=need / new, old_parts=by, new_parts=ny, old_lev=[sum(x.values()) for x in lv], new_lev=[sum(x.values()) for x in nl], loop_blocks=5 * 6 * n * 8, visit_new=dict(b_x_w=3 * Q.nf * 48, y=int(Q.yp[-1]) * 48), visit_old=dict(x_b=sum(2 * l.n for l in M.lev) * 48, y=sum(l.D.shape[0] for l in M.lev) * 48))
    res['store'] = dict(blocks=len(Q.br), versions=len(Q.vc), level_cells=sum(l.M.nc for l in M.lev), slots=Q.nf, level_functions=sum(l.n for l in M.lev), rows=Q.nr, Y=sum(int(l.pack[3].size) for l in M.lev), YY=sum(len(q.sv) for q in Q.lev), distinct_patches=len({(tuple(np.sort(q.pi[q.pp[i]:q.pp[i + 1]]))) for q in Q.lev for i in range(len(q.pp) - 1)}), patches=sum(len(q.pp) - 1 for q in Q.lev), least_kept=min(float(v[:, 5].min()) for v in M.info.values() if len(v)))
    # 3. numbers read in one step
    nz = lambda X: int(X.nnz); w, wl = Q.work(nz(B)); ol = []
    for i, l in enumerate(M.lev): cl = np.diff(l.D.indptr); last = i == len(M.lev) - 1; t = int(cl[l.pack[1]].sum()); ol.append(dict(K=int(l.M.K), n=int(l.n), cells=int(l.M.nc), sweep=(1 if last else 2) * (2 * t + 2 * int(l.pack[3].size)), mesh=0 if last else 2 * nz(l.D) + 2 * nz(l.P), tree=int(l.T0.size) if last else 2 * nz(l.Tt) + nz(l.R) + nz(l.G) + nz(l.P)))
    ow = dict(loop=8 * nz(M.lev[0].D) + nz(B), **{k: sum(l[k] for l in ol) for k in ('sweep', 'mesh', 'tree')}); ow['step'] = sum(ow.values()); res['work'] = dict(old=ow, new=w, old_lev=ol, new_lev=wl); res['stage'] = 'built'; save()
    print('bytes', '%.3e %.3e %.3e' % (old, need, new), 'ratio', res['bytes']['ratio'], 'work/n', ow['step'] / n, w['step'] / n, flush=True)
    # 4. the loop
    r0, U0, E0 = run(O, a.steps); r1, U1, E1 = run(Q, a.steps); m = min(len(E0), len(E1)); dn = [float(nr(x - y) / nr(E0[-1])) for x, y in zip(E0, E1)]; k = r0['count']; res['old'], res['new'] = r0, r1
    res['cmp'] = dict(count=[r0['count'], r1['count']], count10=[r0['count10'], r1['count10']], floor=[r0['floor'], r1['floor']], drag_by_step=dn, drag_end=float(nr(E0[-1] - E1[-1]) / nr(E0[-1])), drag_at_count=dn[k] if k is not None and k < m else None, U=(kn(U0 - U1) / kn(U0)).tolist()); res['stage'] = 'loop'; save(); print('cmp', json.dumps(res['cmp']), flush=True)
    # 5. controls
    if a.ctl:
        cc = []; g = np.random.default_rng(9); use = np.zeros(len(Q.br), int)
        for q in Q.lev: use[np.unique(Q.vc[q.ci])] += 1
        sh = np.flatnonzero(use > 1); z1 = Q.cycle(ku); res['ctl_base'] = float((kn(z1 - zk) / kn(zk)).max())
        for e in g.choice(sh, 10, replace=False): u = slice(Q.bp[e], Q.bp[e + 1]); keep = Q.bv[u].copy(); Q.bv[u] *= 1 + 1e-6; z = Q.cycle(ku); e3 = run(Q, 3)[2]; Q.bv[u] = keep; de = float(max(nr(x - y) / nr(E0[-1]) for x, y in zip(e3, E0))); cc.append([int(e), int(use[e]), float((nr(ds * (z - zk), axis=0) / nr(ds * zk, axis=0)).min()), float((kn(z - zk) / kn(zk)).min()), de])
        res['ctl_block'] = cc; res['ctl_base_drag'] = float(max(dn[:4])); res['shared_blocks'] = len(sh); res['ctl_level'] = {}
        for q in Q.lev[:-1]:
            if q.K in (L, 1, 0): keep = q.sv; q.sv = 0 * keep; r, _, _ = run(Q, a.steps); q.sv = keep; res['ctl_level'][q.K] = [r['count'], r['floor'], r['fail']]
        print('ctl', res['ctl_base'], cc, res['ctl_level'], flush=True)
else:
    o = Old() if a.mode == 'old' else Q; Lf.gather = None; tracemalloc.reset_peak(); r, U, EE = run(o, a.steps); x = tracemalloc.get_traced_memory(); res['loop_peak'] = x[1] - base; res['loop_left'] = x[0] - base; res['run'] = r; nm = 'M' if a.mode == 'old' else 'Q'
    seen = {id(S), id(Lf), id(B), id(Bt)}; res['walk'] = nb(M if a.mode == 'old' else Q)
res['stage'] = 'done'; save(); print(a.case, a.mode, {k: v for k, v in res.items() if k in ('setup_peak', 'setup_left', 'loop_peak', 'loop_left', 'walk', 'wall', 'rss_gib')})

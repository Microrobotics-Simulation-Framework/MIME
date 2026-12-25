"""fine1.py CFG POSE L OUT: what a stop sees of each level, first code (its files unchanged, run through runpy as its own driver does).
Per step of the block loop: whole and scaled residual, error of the drag matrix and of the field by leaf level against a converged iterate,
and reference-free measures by level; then the same with the patches of one level left out."""
import sys, json, time, runpy, resource, numpy as np, scipy.sparse as sp
import poses, mg, light, rigs1, sysb, twist, mot, direct
cfg, p, L, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
mode = sys.argv[5] if len(sys.argv) > 5 else ''
c = rigs1.case(cfg, p, L)
t0 = time.time()
nr = np.linalg.norm
poses.poses = lambda n=16, seed=None: (np.tile(c['off'], (16, 1)), np.tile(c['d'], (16, 1)))


def build(pose, L_, m, r, h, ecc):
    return light.Light(3, 7, ecc, c['off'], c['d'], h, [(c['nest'], w) for w in c['hws']], [h] * (L_ + 1), r), None, c['d']


light.build = build
sys.argv = ['run3.py', '0', str(L), '--h', repr(c['h']), '--m', repr(c['m']), '--ecc', repr(c['ecc']), '--ng', '4', '--nq', '8', '--ref', '1', '--steps', '1', '--do', 'none', '--out', out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__')
S, Lf, M, F, G, D0, B, Bt, start, true_, scaled, pj, K, Dk, treeT, orthK = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'start', 'true', 'scaled', 'pj', 'K', 'Dk', 'treeT', 'orthK'))
l0 = M.lev[0]
ck = np.asarray(l0.M.k)                                                     # level of each cell of the finest mesh, in the order of the energy rows (81 a cell)
lev = np.repeat(ck, 81)
levs = sorted(set(int(k) for k in ck))
Dc = l0.D.tocoo()
n = Dc.shape[1]
ul = np.full(n, -99)
np.maximum.at(ul, Dc.col, lev[Dc.row])
dg = np.zeros(n)
np.add.at(dg, Dc.col, Dc.data**2)
ulev, diag = np.empty(n, int), np.empty(n)
ulev[M.perm], diag[M.perm] = ul, dg                                          # Dk @ x = D @ x[perm]
del Dc
sym = lambda A: 0.5 * (A + A.T)
bylev = lambda V: np.array([nr(V[lev == k], axis=0) for k in levs])
drag = lambda U, DU: D0 + sym(-2 * F.T @ U + DU.T @ DU)
nG = nr(G, axis=0)


def run_loop(limit, stop, past, hook, drop=None):
    """the block branch of the code's own loop (run3.bcg), without its early ending; drop = a solver level whose patches are left out"""
    yv = M.lev[drop].pack[3] if drop is not None else None
    keep = yv.copy() if drop is not None else None

    def cyc(r, whole=False):
        if drop is not None:
            yv[:] = keep if whole else 0.
        try:
            return mg.cyclec(M, r)
        finally:
            if drop is not None:
                yv[:] = keep
    U = start(G)
    Q = None
    H, end = [], None
    for k in range(limit + 1):
        KU = K(U)
        rr = F - KU
        p_ = pj(treeT(rr))
        rr = rr - Bt @ p_
        w = float(np.max(true_(U, p_, F, G)))
        sc = float(np.max(scaled(U, p_, F, G)))
        rows = float((nr(pj(B @ U) - G, axis=0) / nG).max())
        Z = cyc(rr)
        H.append(hook(k, U, rr, w, sc, rows, Z, cyc if drop is not None else None))
        if w < stop and end is None:
            end = k
        if (end is not None and k >= end + past) or k == limit or not np.isfinite(w):
            break
        if Q is not None:
            Z = Z - Q @ (Q.T @ K(Z))
            Z = Z - Q @ (Q.T @ K(Z))
        Q, _ = orthK(Z)
        U = U + Q @ (Q.T @ rr)
    return H, end


def raw(k, U, rr, w, sc, rows, Z, cyc):
    DU = Dk @ U
    x = dict(whole=w, scaled=sc, rows=rows, DUn=nr(DU, axis=0), own=bylev(DU), jac=np.array([np.sqrt((rr[ulev == q]**2 / diag[ulev == q, None]).sum(0)) for q in levs]),
             mz=bylev(Dk @ Z), drag=drag(U, DU), rz=(rr * Z).sum(0), U=U.copy())
    if cyc is not None:
        x['mzf'] = bylev(Dk @ cyc(rr, True))
    return x


rec = dict(cfg=cfg, pose=p, L=L, gap=c['gap'], unknowns=int(n), levels=levs, solver_levels=[int(l.M.K) for l in M.lev], unknowns_by_level=[int((ulev == k).sum()) for k in levs])
H, end = run_loop(60, 1e-13, 6, raw)
ib = int(np.argmin([x['whole'] for x in H]))
Ur = H[ib]['U']
DUr = Dk @ Ur
ownr, Er, totr = bylev(DUr), drag(Ur, DUr), nr(DUr, axis=0)
En = nr(Er, 2)
rec['drag_axis'], rec['exact'], rec['pieces'] = float(c['d'] @ Er[:3, :3] @ c['d']), float(g['Y'].ref), len(ck)
rec['reference'] = dict(step=ib, whole=H[ib]['whole'], share=((ownr**2) / (totr**2)).max(1).tolist(), drag=Er.tolist(), stop13=end)


def digest(x):
    d = Dk @ (x['U'] - Ur)
    e = bylev(d)
    ev = np.linalg.eigvalsh(sym(x['drag'] - Er)) / En
    q = dict(whole=x['whole'], scaled=x['scaled'], rows=x['rows'], force=float(abs(ev).max()), force_under=float(-ev.min()), force_over=float(ev.max()),
             field=float((nr(d, axis=0) / totr).max()), field_own=(e / ownr).max(1).tolist(), field_of_whole=(e / totr).max(1).tolist(),
             jac_own=(x['jac'] / x['own']).max(1).tolist(), jac_whole=float((np.sqrt((x['jac']**2).sum(0)) / x['DUn']).max()),
             mz_own=(x['mz'] / x['own']).max(1).tolist(), mz_whole=float((np.sqrt((x['mz']**2).sum(0)) / x['DUn']).max()),
             rz=float(np.sqrt(np.abs(x['rz']).max()) / x['DUn'].min()))
    if 'mzf' in x:
        q['mzf_own'] = (x['mzf'] / x['own']).max(1).tolist()
    return q


rec['plain'] = [digest(x) for x in H]
last = H[-1]['U']
rec['reference'].update(last_against_best_own=(bylev(Dk @ (last - Ur)) / ownr).max(1).tolist(), last_against_best_force=float(nr(drag(last, Dk @ last) - Er, 2) / En))
del H
json.dump(rec, open(out, 'w'))
print('plain', end, ib, rec['reference']['whole'], round(time.time() - t0), flush=True)
rec['left_out'] = {}
for i in ([] if mode == 'plain' else [0] if L < 2 else [0, 1]):
    X, e2 = run_loop(45, 1e-10, 0, raw, drop=i)
    o = [digest(x) for x in X]
    del X
    rec['left_out'][str(int(M.lev[i].M.K))] = dict(steps=o, whole8=next((k for k, x in enumerate(o) if x['whole'] < 1e-8), None), end=e2)
    json.dump(rec, open(out, 'w'))
    print('left out', int(M.lev[i].M.K), rec['left_out'][str(int(M.lev[i].M.K))]['whole8'], round(time.time() - t0), flush=True)
rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
json.dump(rec, open(out, 'w'))
print('done', round(rec['seconds']), rec['peak_gib'], flush=True)

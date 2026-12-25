"""aug.py CASE: the unchanged in-rows block loop beside conjugate gradients on K + r B'B (whole patch solves, same cycle) inside a multiplier iteration, for several r.
One step = one cycle = one update, for both. Inner end: energy removed by the last step under eta^2 of that removed since the multiplier last moved. --rule each: this for every motion by itself; max: for the largest over the motions, each on its own drag scale. Both stop by the whole residual (same formula, same multiplier meaning). Numbers only."""
import sys, json, time, resource, argparse, gc, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import poses, mg, light, acases, sysb, mot, direct, whole
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--r', default='1e2,1e3,1e4,1e6'); A('--eta', default='1e-3'); A('--only', default='both'); A('--steps', type=int, default=45); A('--lim', type=int, default=135); A('--lu', type=int, default=1); A('--rule', default='each'); A('--kc', type=float, default=0.); A('--ctl', type=int, default=0); A('--out', default='')
a = ap.parse_args(); c = acases.case(a.case); a.out = a.out or 'out/%s.json' % a.case; t0 = time.time(); nr = np.linalg.norm; L = c['L']; h = c['h']; rs = [float(x) for x in a.r.split(',')]; etas = [float(x) for x in a.eta.split(',')]
res = dict(case=a.case, gap=c['gap'], L=L, h=h, hw=c['hw'], off=np.asarray(c['off']).tolist(), d=np.asarray(c['d']).tolist(), only=a.only, kc=a.kc, stage='start', runs={}); peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
def save(): res['wall'] = time.time() - t0; res['rss_gib'] = peak(); json.dump(res, open(a.out, 'w'), indent=0)
OFF = np.tile(np.asarray(c['off'], float), (16, 1)); DIR = np.tile(np.asarray(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR)
light.build = lambda pose, L_, m, r, h_, ecc: (light.Light(3, 7, ecc, c['off'], c['d'], h, [(c['nest'], w) for w in c['hw']], [h] * (L + 1), r), None, np.asarray(c['d']))
whole.KC = a.kc; mg.KEEP = False; mg.PARTS = True
Y = sysb.Sys(0, L, 3., h, c['ecc'], w='box:parts:block', mgon=False); S, Lf = Y.S, Y.Lf; F, G, D0, net = mot.six(S, Lf); one = S.one; pj = lambda p: p - np.multiply.outer(one, one @ p); Lf.r = 100.; lv = np.array([k for k, x in S.leaf])
res.update(n=Lf.n, rows=int(Lf.B.shape[0]), piece_min=float((S.piv[:, 0] / (S.h0 / 2.**lv)**3).min()), net_flux=float(nr(Lf.B.T @ one)), drag_series=float(Y.ref), rss_system=peak()); save(); print('system', res['n'], res['rows'], '%.0f s' % res['wall'], flush=True)
LU = None
if a.lu:
    try: LU, res['lu'] = direct.lu(S, Lf, F, G); LU = (LU[0].copy(), LU[1].copy())
    except BaseException as e: res['lu_fail'] = [type(e).__name__, str(e)[:160]]
    gc.collect(); save()
new = a.only != 'old'; M = whole.MGw(S, Lf, rs if new else [], old=a.only != 'new', tol=1e-10, patch='star', null='drop'); res['t_mg'] = M.t; res['rss_mg'] = peak()
for l in M.lev:
    l.E = []; l.Y = []
    if hasattr(l, 'pack'): l.pack = l.pack[:7] + (None, l.pack[8])
class Rows:
    def __init__(s, D, pm, tr=False): s.D, s.pm, s.tr = D, pm, tr
    def __matmul__(s, x):
        if not s.tr: return s.D @ x[s.pm]
        z = s.D.T @ x; u = np.empty_like(z); u[s.pm] = z; return u
D_ = M.lev[0].D; Lf.D = Lf.Dt = None; gc.collect(); Dk, Dkt = Rows(D_, M.perm), Rows(D_, M.perm, True); B, Bt = Lf.B, Lf.Bt; K = lambda x: Dkt @ (Dk @ x); nG = nr(G, axis=0); fl = lambda x: np.asarray(x, float).tolist()
def E(U): V = Dk @ U; e = D0 - F.T @ U - U.T @ F + V.T @ V; return (e + e.T) / 2
f_ = F + 100. * (Bt @ G); den = np.sqrt((f_**2).sum(0) + (G**2).sum(0))
def true(U, P):                                                              # the unchanged loop's own measure
    q = f_ - K(U) - 100. * (Bt @ (B @ U)) - Bt @ pj(P); g = G - pj(B @ U); return np.sqrt((q**2).sum(0) + (g**2).sum(0)) / den
Dlu = E(LU[0]) if LU else None
if LU: res['D_lu'] = fl(Dlu); res['lu_true'] = float(true(*LU).max()); res['lu_rows'] = float((nr(pj(B @ LU[0]) - G, axis=0) / nG).max())
def note(rec, U, p):
    V = pj(B @ U) - G; e = E(U); t = p.T @ V; q = [float(true(U, p).max()), float((nr(V, axis=0) / nG).max())]; rec['hist'].append(q); rec['E'].append(fl(e)); rec['Lg'].append(fl(e + t + t.T)); return q[0]
def finish(tag, rec, k):
    h_ = np.array(rec['hist']); j = next((i for i, x in enumerate(h_[:, 0]) if x < 1e-8), None); D = np.array(rec['E'][j if j is not None else -1]); Lg = np.array(rec['Lg'][j if j is not None else -1]); rec.update(count=j, floor=float(h_[:, 0].min()), rows_at=float(h_[j if j is not None else -1, 1]), rows_last=float(h_[-1, 1]), ran=k, D=fl(D), D_L=fl(Lg), D_last=rec['E'][-1])
    if LU: s = nr(Dlu); rec['err_by_step'] = [float(nr(np.array(x) - Dlu) / s) for x in rec['E']]; rec['errL_by_step'] = [float(nr(np.array(x) - Dlu) / s) for x in rec['Lg']]; rec['under_by_step'] = [[float(np.linalg.eigvalsh(np.array(x) - Dlu)[0] / s) if np.isfinite(x).all() and np.abs(x).max() < 1e100 else None for x in rec[q]] for q in ('E', 'Lg')]
    del rec['E'], rec['Lg']; res['runs'][tag] = rec; save(); print(a.case, tag, 'count', j, 'outer', rec.get('outer_at'), 'floor %.1e' % rec['floor'], 'rows %.1e' % rec['rows_at'], 'err %.1e %.1e' % (rec['err_by_step'][j if j is not None else -1], rec['errL_by_step'][j if j is not None else -1]) if LU else '', '%.0f s' % res['wall'], flush=True)
def keep_on(rec, k, lim): h_ = [x[0] for x in rec['hist']]; j = next((i for i, x in enumerate(h_) if x < 1e-8), None); return k < lim and h_[-1] > 1e-10 and np.isfinite(h_[-1]) and (j is None or k < j + 8)
nz = lambda X: int(X.nnz)
if a.only != 'new':                                                          # the unchanged loop: start by the tree, multiplier by its transpose
    tree = lambda g: M.tree(g, y=False)[0]; u = tree(G); U = u + tree(G - pj(B @ u)); Q = None; rec = dict(hist=[], E=[], Lg=[]); k = 0
    while True:
        rr = F - K(U); p = pj(M.treeT(rr)); rr = rr - Bt @ p; note(rec, U, p)
        if not keep_on(rec, k, a.steps): break
        Z = mg.cyclec(M, rr)
        if Q is not None:
            for _ in (0, 1): Z = Z - Q @ (Q.T @ K(Z))
        Z = Z / nr(Dk @ Z, axis=0); R = np.linalg.qr(Dk @ Z, mode='r'); Q = sla.solve_triangular(R, Z.T, trans='T').T; U = U + Q @ (Q.T @ rr); k += 1
    ct = dict(sweep=0, mesh=0, tree=0, solves=0, kept_patch=0, kept_mesh=0, kept_tree=0, trapezoid=0); nb = lambda X: X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
    for i, l in enumerate(M.lev):
        last = i == len(M.lev) - 1; pp, pi, yp, yv = l.pack[:4]; kk = l.pack[8]; t = int(np.diff(l.D.indptr)[pi].sum()); f = 1 if last else 2; nn = np.diff(pp); ct['sweep'] += f * (2 * t + 2 * yv.size); ct['solves'] += f * len(kk); ct['mesh'] += 0 if last else 2 * nz(l.D) + 2 * nz(l.P); ct['tree'] += int(l.T0.size) if last else 2 * nz(l.Tt) + nz(l.R) + nz(l.G) + nz(l.P)
        ct['kept_patch'] += yv.nbytes + pi.nbytes + pp.nbytes + yp.nbytes + kk.nbytes; ct['trapezoid'] += int((nn * kk - kk * (kk - 1) // 2).sum()) * 8; ct['kept_mesh'] += (nb(l.D) if i else 0) + (0 if last else nb(l.P)); ct['kept_tree'] += int(l.T0.nbytes) if last else nb(l.Tt) + nb(l.R) + (nb(l.G) if i else 0)
    ct['loop'] = 8 * nz(D_) + nz(B); rec['work'] = {q: int(v) for q, v in ct.items()}; 
    try: finish('old', rec, k)
    except BaseException as e: res['runs']['old'] = dict(fail=[type(e).__name__, str(e)[:160]], hist=rec['hist']); save(); print('fail old', e, rec['hist'][:3], flush=True)
def multi(tag, q, r, eta, drop=None, rule='each'):
    enough = lambda U: (e_ < eta**2 * got).all() if rule == 'each' else (e_ / np.diag(E(U))).max() < eta**2 * (got / np.diag(E(U))).max()
    C = whole.Cyc(M, q, r, drop); sr = np.sqrt(r); root = lambda X: np.vstack([Dk @ X, sr * pj(B @ X)]); Ar = lambda X: K(X) + r * (Bt @ pj(B @ X)); U = np.zeros_like(F); p = np.zeros_like(G); Q = None; rec = dict(r=r, eta=eta, drop=drop, hist=[], E=[], Lg=[], outer_at=[]); k = 0; got = 0.
    while True:
        P = p + r * (pj(B @ U) - G); rr = F - K(U) - Bt @ P; note(rec, U, P)
        if not keep_on(rec, k, a.lim): break
        if k and r and enough(U): p = P; rec['outer_at'].append(k); Q = None; got = 0.; rr = rr - r * (Bt @ (pj(B @ U) - G))        # the multiplier moves; the same U, the new system's residual
        Z = C(rr)
        if Q is not None:
            for _ in (0, 1): Z = Z - Q @ (Q.T @ Ar(Z))
        Z = Z / nr(root(Z), axis=0); R = np.linalg.qr(root(Z), mode='r'); Q = sla.solve_triangular(R, Z.T, trans='T').T; t = Q.T @ rr; U = U + Q @ t; e_ = (t**2).sum(0); got = got + e_; k += 1
    w = C.count(); w['loop'] = 8 * (w['fine']) ; rec['work'] = w; finish(tag, rec, k)
if new:
    res['least_row'] = [float(min(w['least'])) for w in M.W]
    for q, r in enumerate(rs):
        for eta in etas:
            for ru in a.rule.split(','):
                tag = 'r%g_%g' % (r, eta) + ('' if ru == 'each' else '_max')
                try: multi(tag, q, r, eta, rule=ru)
                except BaseException as e: res['runs'][tag] = dict(fail=[type(e).__name__, str(e)[:160]]); save(); print('fail', tag, e, flush=True)
    if a.ctl: multi('drop', rs.index(1e4), 1e4, 1e-3, drop=[l.M.K for l in M.lev].index(0))
res['stage'] = 'done'; save(); print('done', a.case, 'n', res['n'], 'rss %.2f' % res['rss_gib'], '%.0f s' % res['wall'])

"""run4.py OUT ARM[,ARM...]/CASE ...: conjugate gradients on the rooms of rooms.py, start and every correction by the graph map (gs.py), arms as in spec4.py.
Loads (columns): the body's motion where there is a body, a random force, random row data. One coefficient a column. Stop: whole residual (rows of the force scaled by the root of the diagonal, with the volume rows) under 1e-8 for every column.
Error: against the dense solve on the kernel if the case has at most NREF unknowns, else against the last iterate of the run that got furthest."""
import sys, json, time, resource, traceback, numpy as np
import mg, rooms, gs, spec4
from spec import kernel
NREF = 6000
nr = lambda x: np.linalg.norm(x, axis=0)
def solve(S, Lf, M, GR, F, G, steps=150, tol=1e-8, more=6):
    D = Lf.D.tocsr()[:Lf.nk]; Dt = D.T.tocsr(); B, Bt = Lf.B, Lf.Bt; K = lambda x: Dt @ (D @ x); sc = 1 / np.sqrt(Lf.kdiag)[:, None]; pj = GR.pj; fn = np.sqrt(nr(sc * F)**2 + nr(G)**2); m = F.shape[1]
    U = GR.start(G); q = None; hist = []; al = []; be = []; rz0 = None; left = more
    for k in range(steps + 1):
        rr = F - K(U); p = pj(GR.read(rr)); rr = rr - Bt @ p; w = np.sqrt(nr(sc * rr)**2 + nr(pj(B @ U) - G)**2) / fn; hist.append(w.tolist())
        if w.max() < tol:
            left -= 1
            if left < 0: break
        if k == steps: break
        z = mg.cyclec(M, rr); z = z - GR.T(pj(B @ z)); rz = (rr * z).sum(0)
        if (rz <= 0).any(): break
        b = np.zeros(m) if q is None else np.maximum(0, (z * (rr - r1)).sum(0)) / rz0; q = z if q is None else z + q * b; a = rz / (q * K(q)).sum(0); U = U + q * a; al.append(a); be.append(b); r1, rz0 = rr, rz
    ev = []
    for j in range(m):
        n = min(len(al), next((i for i, h in enumerate(hist) if h[j] < 1e-9), 10**9)); a = np.array(al)[:n, j]; b = np.array(be)[:n, j]
        if n: d = 1 / a; d[1:] += b[1:] / a[:-1]; e = np.sqrt(b[1:]) / a[:-1]; x = np.linalg.eigvalsh(np.diag(d) + np.diag(e, 1) + np.diag(e, -1)); ev.append([float(x[0]), float(x[-1])])
    f = lambda t: next((i for i, h in enumerate(hist) if max(h) < t), None); col = [next((i for i, h in enumerate(hist) if h[j] < tol), None) for j in range(m)]
    return U, dict(steps=f(tol), steps6=f(1e-6), col=col, last=max(hist[-1]), rows=float((nr(pj(B @ U) - G) / np.where(nr(G) > 0, nr(G), 1)).max()), ev=ev, hist=[max(h) for h in hist])
def work(M):
    """numbers touched in one cycle: leaf root, patches (twice, once on the last level), transfers"""
    o = 0
    for i, l in enumerate(M.lev): last = i == len(M.lev) - 1; t = 1 if last else 2; o += t * 2 * (int(np.diff(l.D.indptr)[l.pack[1]].sum()) + int(l.pack[3].size)) + (0 if last else 2 * l.D.nnz + 2 * l.P.nnz)
    return int(o)
def kept(M): return dict(patch=int(sum(l.pack[3].size for l in M.lev)), root=int(sum(l.D.nnz for l in M.lev)), P=int(sum(l.P.nnz for l in M.lev[:-1])), byl=[[int(l.n), int(l.pack[3].size), int(l.D.nnz), int(l.P.nnz) if hasattr(l, 'P') else 0] for l in M.lev])
def one(c, out):
    A, case = c.split('/'); t0 = time.time(); S = rooms.Room(**rooms.parse(case)); Lf = rooms.system(S); g = np.random.default_rng(11); D = Lf.D.tocsr()[:Lf.nk]; nl = len(S.leaf); h = S.h0 / 2.**np.array([k for k, _ in S.leaf]); rel = S.piv[:, 0] / h**3
    base = mg.MG(S, Lf, null='drop'); GR = gs.Graph(Lf, S, base.lev[0].D, base.perm, base.rowd, mg.wet(S)); F = [D.T @ g.standard_normal(D.shape[0]), np.zeros(Lf.n)]; G = [np.zeros(4 * nl), g.standard_normal(4 * nl)]
    if abs(Lf.f).max() > 0: F.insert(0, Lf.f); G.insert(0, S.ge)
    F, G = np.array(F).T, GR.pj(np.array(G).T); X = {}; ref = None
    if Lf.n <= NREF: Z, *_ = kernel(D.tocsc(), Lf.B); u = GR.start(G); ref = u + Z @ (Z.T @ (F - D.T @ (D @ u))); ref = ref + Z @ (Z.T @ (F - D.T @ (D @ ref)))
    for arm in A.split(','):
        r = dict(case=case, arm=arm, unknowns=int(Lf.n), leaves=nl, by=S.nleaf, cut=int((rel < 1 - 1e-12).sum()), piece=float(rel.min()), thin=int((rel < .02).sum()))
        try:
            M = base if arm == 'plain' else spec4.build(S, Lf, arm); U, o = solve(S, Lf, M, GR, F, G); X[arm] = U; r.update(o, kept=kept(M), work=work(M), nsel=[int(getattr(l, 'nsel', 0)) for l in M.lev[:-1]], sel=spec4.selinfo(M))
        except Exception: r['fail'] = traceback.format_exc()[-600:]
        r.update(sec=time.time() - t0, gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20); out.append(r)
    b = ref if ref is not None else X[min((r for r in out if r['case'] == case and 'last' in r), key=lambda r: r['last'])['arm']]
    for r in out:
        if r['case'] == case and r['arm'] in X:
            e = X[r['arm']] - b; r['err'] = [float(x) for x in nr(D @ e) / nr(D @ b)]; r['ref'] = 'dense' if ref is not None else 'best'
            if F.shape[1] == 3: d = lambda U: S.e0 - 2 * Lf.f @ U[:, 0] + float((D @ U[:, 0]) @ (D @ U[:, 0])); r['drag'] = d(X[r['arm']]); r['drag_err'] = abs(d(X[r['arm']]) / d(b) - 1)
        if r['case'] == case: print('%-26s %-6s' % (case, r['arm']), {k: (float('%.3g' % r[k]) if isinstance(r.get(k), float) else r.get(k)) for k in ('unknowns', 'cut', 'thin', 'steps', 'col', 'last', 'rows', 'ev', 'err', 'drag_err', 'nsel', 'work', 'fail', 'sec', 'gib') if k in r}, {k: v for k, v in r.get('kept', {}).items() if k != 'byl'}, flush=True)
if __name__ == '__main__':
    out = []
    for c in sys.argv[2:]: one(c, out); json.dump(out, open(sys.argv[1], 'w'))

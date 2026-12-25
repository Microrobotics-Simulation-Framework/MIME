"""walk.py CASE: counts what the solver stores, by level, by cell kind and by patch. Numbers only."""
import sys, json, time, runpy, resource, argparse, numpy as np, scipy.sparse as sp
import poses, mg, casetab, core, sysb, twist, mot, direct
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--lev', default='3'); A('--h', default='1'); A('--m', default='3'); A('--ecc', default=''); A('--out', default='out/x.json')
a = ap.parse_args(); c = casetab.CASES[a.case]; t0 = time.time(); res = dict(case=a.case, ecc=c['ecc'], lev=int(a.lev), stage='first')
def save(): res['wall'] = time.time() - t0; res['rss_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024; json.dump(res, open(a.out, 'w'))
OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR)
sys.argv = ['run3.py', '0', a.lev, '--h', a.h, '--m', a.m, '--ecc', a.ecc or str(c['ecc']), '--do', 'none', '--out', a.out.replace('.json', '_first.json')]
g = runpy.run_path('run3.py', run_name='__main__'); S, Lf, M = g['S'], g['Lf'], g['M']; save()
C = np.asarray(S.C, float); R = np.asarray(S.R, float); org = np.asarray(S.org, float); h0 = float(S.h0)
def full(k, I):
    """True where the cell (level k, index I) takes the plain tensor rule: its centre is farther than half a diagonal from both surfaces"""
    hh = h0 / 2.**np.asarray(k, float); ctr = org + hh[:, None] * (np.asarray(I, float) + 0.5); hd = hh * np.sqrt(3) / 2
    return (np.linalg.norm(ctr - C[0], axis=1) - R[0] > hd) & (R[1] - np.linalg.norm(ctr - C[1], axis=1) > hd)
def whole(k, I):
    """True where the cell holds fluid only: its nearest point to the body's centre is outside the body and its farthest corner from the cavity's centre is inside the cavity"""
    hh = h0 / 2.**np.asarray(k, float); lo = org + hh[:, None] * np.asarray(I, float); hi = lo + hh[:, None]
    near = np.linalg.norm(np.clip(C[0], lo, hi) - C[0], axis=1); far = np.linalg.norm(np.maximum(np.abs(lo - C[1]), np.abs(hi - C[1])), axis=1); return (near > R[0]) & (far < R[1])
def spb(m): return int(sum(getattr(m, q).nbytes for q in ('data', 'indices', 'indptr') if hasattr(m, q))) if sp.issparse(m) else 0
# --- leaves: kind, quadrature points
lk = np.array([k for k, x in S.leaf]); lI = np.array([x for k, x in S.leaf], np.int64); lf_full = full(lk, lI); lf_whole = whole(lk, lI); npts = []
try:
    gx, gw = core.gauss(4); fx, fw = core.gauss(4); P = np.empty((60000, 3)); W = np.empty(60000)
    for k, x in S.leaf:
        hh = h0 / 2.**k; npts.append(int(core.cell_quad(org + hh * np.array(x, float), hh, C, R, gx, gw, fx, fw, P, W)))
except Exception as e: res['npts_fail'] = str(e)[:200]
npts = np.array(npts); res['n'] = int(M.lev[0].n); res['leaves'] = len(lk); res['leaves_by_level'] = [int((lk == k).sum()) for k in range(S.L + 1)]; res['leaves_full_by_level'] = [int(((lk == k) & lf_full).sum()) for k in range(S.L + 1)]; res['leaves_whole_by_level'] = [int(((lk == k) & lf_whole).sum()) for k in range(S.L + 1)]
if len(npts) == len(lk):
    res['leaves_64pts'] = int((npts == 64).sum()); q = npts[~lf_whole]; res['whole_not64'] = int((lf_whole & (npts != 64)).sum()); res['cutpts'] = dict(count=len(q), sum=int(q.sum()), median=float(np.median(q)) if len(q) else 0, p90=float(np.percentile(q, 90)) if len(q) else 0, max=int(q.max()) if len(q) else 0, under64=int((q < 64).sum())); res['pts_all'] = int(npts.sum())
    res['leaves_full_not64'] = int((lf_full & (npts != 64)).sum()); res['leaves_cutclass_64'] = int((~lf_full & (npts == 64)).sum())
save()
# --- levels
levs = []; prev = None; rng = np.random.default_rng(5)
for li, l in enumerate(M.lev):
    Mm = l.M; k = np.asarray(Mm.k); I = np.asarray(Mm.I); tr = np.asarray(Mm.true, bool); fu = whole(k, I); D = l.D.tocsr(); nzrow = np.diff(D.indptr); drow = np.asarray(l.drow)
    nz_cell = np.bincount(drow, weights=nzrow, minlength=Mm.nc); rows_cell = np.bincount(drow, minlength=Mm.nc); ncol = np.zeros(Mm.nc, np.int64); order = np.argsort(drow, kind='stable'); st = np.concatenate([[0], np.cumsum(rows_cell)])
    blocks = {}
    for e in range(Mm.nc):
        rr = order[st[e]:st[e + 1]]
        if len(rr): ncol[e] = len(np.unique(D[rr].indices))
    d = dict(K=int(Mm.K), nc=int(Mm.nc), n=int(l.n), true=int(tr.sum()), true_full=int((tr & fu).sum()), true_cut=int((tr & ~fu).sum()), merged=int((~tr).sum()), merged_full=int((~tr & fu).sum()), D_rows=int(D.shape[0]), D_nnz=int(D.nnz), D_nnz_true=float(nz_cell[tr].sum()), D_nnz_merged=float(nz_cell[~tr].sum()),
             D_bytes=spb(l.D), ncol_sum=int(ncol.sum()), ncol_sq=int((ncol**2).sum()), ncol_tri=int((ncol * (ncol + 1) // 2).sum()), ncol_tri_true=int((ncol * (ncol + 1) // 2)[tr].sum()), ncol_tri_true_cut=int((ncol * (ncol + 1) // 2)[tr & ~fu].sum()), ncol_tri_merged=int((ncol * (ncol + 1) // 2)[~tr].sum()), ncol_max=int(ncol.max()),
             G_nnz=int(l.G.nnz), G_bytes=spb(l.G), Sp_bytes=spb(l.Sp) + spb(getattr(l, 'Sr', None)))
    for nm in ('P', 'Pt', 'Tt', 'R', 'TE', 'C', 'Ct', 'T0', 'TE0'):
        m = getattr(l, nm, None)
        if m is None: continue
        d[nm + '_bytes'] = spb(m) if sp.issparse(m) else int(np.asarray(m).nbytes); d[nm + '_nnz'] = int(m.nnz) if sp.issparse(m) else int(np.asarray(m).size)
    if hasattr(l, 'P'):
        Pm = l.P.tocsr(); one = np.flatnonzero(np.diff(Pm.indptr) == 1); d['P_rows'] = int(Pm.shape[0]); d['P_cols'] = int(Pm.shape[1]); d['P_unit_rows'] = int((Pm.data[Pm.indptr[one]] == 1.0).sum()); d['P_nnz_nonunit'] = int(Pm.nnz - d['P_unit_rows'])
    # the same cell on the level before: is its block the same up to a rotation of rows? (singular values)
    key = {(int(k[e]),) + tuple(int(v) for v in I[e]): e for e in range(Mm.nc)}
    if prev is not None:
        pk, pD, porder, pst, ptr = prev; both = [(key[q], e0) for q, e0 in pk.items() if q in key and tr[key[q]]]; d['true_also_finer'] = len(both); worst = 0.; samp = [both[i] for i in rng.choice(len(both), min(40, len(both)), replace=False)] if both else []; dn = 0
        for e, e0 in samp:
            X = D[order[st[e]:st[e + 1]]]; X = X[:, np.unique(X.indices)].toarray(); X0 = pD[porder[pst[e0]:pst[e0 + 1]]]; X0 = X0[:, np.unique(X0.indices)].toarray(); dn += X.shape[1] != X0.shape[1]
            s1 = np.linalg.svd(X, compute_uv=False); s0 = np.linalg.svd(X0, compute_uv=False); m_ = min(len(s1), len(s0)); worst = max(worst, float(np.abs(s1[:m_] - s0[:m_]).max() / s0[0]))
        d['same_block_worst'] = worst; d['same_block_sampled'] = len(samp); d['same_block_cols_differ'] = int(dn)
    prev = (key, D, order, st, tr)
    # patches
    pk_ = l.pack; pp, yp, qq = np.asarray(pk_[0]), np.asarray(pk_[2]), np.asarray(pk_[8]); npat = len(qq); pn = np.diff(pp); d['pack_bytes'] = int(sum(np.asarray(x).nbytes for x in pk_)); d['Y_numbers'] = int(np.asarray(pk_[3]).size); d['patches'] = int(npat)
    sc = getattr(l, 'starcells', None); pat = []
    if sc is not None and len(sc) == npat:
        for p in range(npat):
            t = np.asarray(sc[p]); pat.append([int(pn[p]), int(qq[p]), len(t), int((~fu[t]).sum()), int(tr[t].sum()), int(k[t].min()), int(k[t].max())])
    else: pat = [[int(pn[p]), int(qq[p]), -1, -1, -1, 0, 0] for p in range(npat)]
    d['pat'] = pat
    # are the patches of full, true cells copies of one another up to scale? spectrum of Y'Y (Y: energy-orthonormal kernel basis), scaled by its largest
    if sc is not None and len(sc) == npat:
        yv = np.asarray(pk_[3]); grp = {}
        for p in range(npat):
            t = np.asarray(sc[p])
            if fu[t].all() and tr[t].all(): grp.setdefault((int(pn[p]), int(qq[p]), len(t), int(k[t].min()), int(k[t].max())), []).append(p)
        cp = []
        for kk, ps in sorted(grp.items(), key=lambda x: -len(x[1]))[:3]:
            sps = []
            for p in ps[:150]:
                Y = yv[yp[p]:yp[p + 1]].reshape(pn[p], qq[p]); s_ = np.linalg.svd(Y, compute_uv=False); sps.append(s_ / s_[0])
            sps = np.array(sps); med = np.median(sps, 0); cp.append(dict(shape=list(kk), count=len(ps), used=len(sps), spread_max=float(np.abs(sps - med).max()), spread_median=float(np.median(np.abs(sps - med).max(1))), scale_ratio=float(np.max([yv[yp[p]:yp[p + 1]].std() for p in ps[:150]]) / np.min([yv[yp[p]:yp[p + 1]].std() for p in ps[:150]]))))
        d['copies'] = cp
    levs.append(d); res['levels'] = levs; res['stage'] = 'level %d' % li; save()
res['top'] = {k_: (spb(v) if sp.issparse(v) else int(v.nbytes)) for k_, v in vars(M).items() if sp.issparse(v) or isinstance(v, np.ndarray)}
res['stage'] = 'done'; save(); print('done %.0f s' % res['wall'], 'rss', res['rss_peak_bytes'])

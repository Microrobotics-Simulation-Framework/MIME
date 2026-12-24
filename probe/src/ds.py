import sys, json, time, argparse, resource, gc, numpy as np, scipy.sparse as sp, scipy.linalg as sla
import poses, mg, sysb, mot, direct, casetab
ap = argparse.ArgumentParser(); A = ap.add_argument; A('case'); A('--kcut', type=float, default=1e-10); A('--tol', type=float, default=1e-10); A('--steps', type=int, default=25); A('--cut', default=''); A('--near', type=float, default=0.); A('--small', type=int, default=0); A('--nolu', type=int, default=0); A('--out', default='out/d.json')
a = ap.parse_args(); mg.KCUT = a.kcut; mg.PARTS = True; mg.KEEP = False; res = dict(vars(a)); t0 = time.time(); nr = np.linalg.norm; EPS = 1.1e-16
def save(m=''): res['wall'] = time.time() - t0; res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open(a.out, 'w'), indent=0); print(m, '%.0f s' % res['wall'], flush=True)
if a.case[0] == 'o': pose = int(a.case[1:]); ecc = 3.97
else:
    c = casetab.CASES[a.case]; OFF = np.tile(np.array(c['off'], float), (16, 1)); DIR = np.tile(np.array(c['d'], float), (16, 1)); poses.poses = lambda n=16, seed=None: (OFF, DIR); pose = 0; ecc = c['ecc']
Y = sysb.Sys(pose, 1, 2., 2., 3.9, mgon=False) if a.small else sysb.Sys(pose, 3, 3., 1., ecc, mgon=False); S, Lf = Y.S, Y.Lf; F, G, D0, net = mot.six(S, Lf); lv_ = np.array([k for k, x in S.leaf]); sz = S.piv[:, 0] / (S.h0 / 2.**lv_)**3; res.update(n=int(Lf.n), pieces=len(sz), piece_min=float(sz.min()))
LU, res['lu'] = direct.lu(S, Lf, F, G); gc.collect()

# --- declared diagnostic arm: in the merges named in CUT the joins inside are ignored (every mean row is its own set and is handed up); patches are not changed
CUT = set(); RULE = [False]; STAT = [0, 0, 0]
def wetf(S):
    # the first code's own list of joined leaves (mg.wet, copied), with the face of each pair in units of half a finest cell
    from bx import face_quad
    from core import gauss
    gx, gw = gauss(8); P = np.empty((60000, 3)); W = np.empty(60000); at = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}; out = []
    for i, (k, x) in enumerate(S.leaf):
        hh = S.h0 / 2.**k
        for a_ in range(3):
            for sd in (0, 1):
                y = np.array(x, np.int64); y[a_] += 1 if sd else -1
                for q in range(k, -1, -1):
                    j = at.get((q,) + tuple((y >> (k - q)).tolist()))
                    if j is not None: break
                if j is None or (q == k and not sd): continue
                z = S.org + hh * np.array(x); pl = z[a_] + (hh if sd else 0.); n = face_quad(a_, pl, z[(a_ + 1) % 3], z[(a_ + 2) % 3], hh, S.C, S.R, 0, gx, gw, P, W)
                if n and W[:n].sum() > 0: u = 2 ** (S.L - k + 1); lo = np.array(x, np.int64) * u; hi = lo + u; lo[a_] = hi[a_] = (int(x[a_]) + sd) * u; out.append([i, j] + lo.tolist() + hi.tolist())
    return np.array(out, np.int64)
class MGc(mg.MG):
    def merge(s, l, tol):
        # declared diagnostic arm 'rule': inside a merge two pieces count as joined only if their common wet face holds a wet node of a function that lies inside the merge
        if RULE[0] and not hasattr(s, 'rm'): s.rm = 4 * l.M.of_leaf; s.wp = wetf(s.S); assert len(s.wp) == len(l.edge)
        mg.MG.merge(s, l, tol)
        if RULE[0]: R = l.R.tocsc(); assert (np.diff(R.indptr)[s.rm] == 1).all(); s.rm = R.indices[R.indptr[s.rm]]
    def cons(s, l, cells):
        if RULE[0] and len(cells) < l.M.nc:
            S_ = s.S; rows = np.concatenate([l.byc[e] for e in cells]); inrow = np.zeros(l.G.shape[0], bool); inrow[rows] = True; ra = s.rm[s.wp[:, 0]]; rb = s.rm[s.wp[:, 1]]; sel = np.flatnonzero(inrow[ra] & inrow[rb] & (ra != rb)); adjf = {}
            if len(sel):
                cols = s.inside(l, cells); key_ = l.M.pts[np.unique(l.act[cols] // 3)] if len(cols) else np.zeros(0, np.int64); Bc = np.column_stack([key_ // mg.NB**2, (key_ // mg.NB) % mg.NB, key_ % mg.NB]); x = S_.org + Bc * (S_.h0 / 2.**(S_.L + 1))
                Bw = Bc[(np.linalg.norm(x - S_.C[0], axis=1) > S_.R[0]) & (np.linalg.norm(x - S_.C[1], axis=1) < S_.R[1])]; hit = False
                for q in sel:
                    ok = bool(len(Bw)) and bool(((Bw >= s.wp[q, 2:5]) & (Bw <= s.wp[q, 5:8])).all(1).any()); STAT[0 if ok else 1] += 1; hit = hit or not ok
                    if ok: adjf.setdefault(int(ra[q]), []).append(int(rb[q])); adjf.setdefault(int(rb[q]), []).append(int(ra[q]))
                STAT[2] += int(hit)
            adj = l.adj; l.adj = [adjf.get(r, []) for r in range(l.G.shape[0])]
            try: t = s.means(l, rows)
            finally: l.adj = adj
            return rows, t, np.linalg.svd(t)[2][len(t):]
        key = (int(l.M.K), tuple(int(v) for v in cells))
        if key in CUT:
            rows = np.concatenate([l.byc[e] for e in cells]); adj = l.adj; l.adj = [[] for _ in range(l.G.shape[0])]
            try: t = s.means(l, rows)
            finally: l.adj = adj
            return rows, t, np.linalg.svd(t)[2][len(t):]
        return mg.MG.cons(s, l, cells)

def merges(M, vec=6):
    """one line a merge that restores rows: level, coarse cell, kids, mean rows, sets, functions, rows, rank, least row value, largest value left out, least kept energy value, smallest piece under it"""
    tab = []
    for i, l in enumerate(M.lev[:-1]):
        inf = M.info['T%d' % l.M.K]
        if not len(inf): continue
        inf = inf[inf[:, 2] > 0]; assert len(inf) == len(l.Tcells); Mc = M.lev[i + 1].M
        for j, e in enumerate(l.Tcells):
            kids = l.kids[e]; rows = np.concatenate([l.byc[k] for k in kids]); nm = int(l.gmean[rows].sum()); nt = len(M.cons(l, kids)[1]); ntj = len(mg.MG.means(M, l, rows)); q = np.flatnonzero(Mc.of_leaf == e)
            tab.append(dict(i=i, K=int(l.M.K), e=int(e), kids=len(kids), nm=nm, nt=nt, nt_joined=ntj, n=int(inf[j, 2]), rows=int(inf[j, 3]), rk=int(inf[j, 4]), val=float(inf[j, 0]), left=float(inf[j, 1]), kept=float(inf[j, 5]), pmin=float(sz[q].min()), leaves=len(q)))
    order = sorted(range(len(tab)), key=lambda t: tab[t]['val']); pick = set(order[:vec]) | {t for t in range(len(tab)) if tab[t]['nt_joined'] > 1}
    cache = {}
    for t in sorted(pick)[:40]:                                              # the weakest row of a merge: where it sits (mean rows or first moments; which kid)
        m = tab[t]; l = M.lev[m['i']]; kids = l.kids[m['e']]; rows = np.concatenate([l.byc[k] for k in kids])
        if m['i'] not in cache: cache[m['i']] = l.Tt.tocsc()
        X = (l.D @ cache[m['i']][:, rows]).tocsr(); X = X[np.flatnonzero(np.diff(X.indptr))].toarray()
        if X.size == 0: continue
        s_, Vt = np.linalg.svd(X, full_matrices=False)[1:]; v = Vt[0]**2; gm = l.gmean[rows]; kid = l.grow[rows]; byk = np.array([v[kid == k].sum() for k in kids]); ksz = []
        for k in kids: q = np.flatnonzero(l.M.of_leaf == k); ksz.append(float(sz[q].min()))
        m.update(amp=float(s_[0]), amp2=float(s_[1]) if len(s_) > 1 else 0., mean_share=float(v[gm].sum()), kid_shares=np.sort(byk)[::-1][:4].tolist(), kid_sizes=ksz[:8], kid_of_weak_size=ksz[int(np.argmax(byk))])
    return tab

def build(): mg.HITS.clear(); return MGc(S, Lf, tol=a.tol, patch='star', null='drop')
RULE[0] = a.cut == 'rule'; M = build(); tab = merges(M); res['rule'] = dict(joins_kept=STAT[0] // 2, joins_refused=STAT[1] // 2, merges_changed=STAT[2] // 2) if RULE[0] else None
if a.cut and not RULE[0]:
    kind, n_ = a.cut.split(':'); cand = [m for m in tab if m['nm'] > m['nt']]; cand.sort(key=lambda m: m['val']); pick = cand[:int(n_)] if kind == 'weak' else cand[::-1][:int(n_)]
    for m in pick: l = M.lev[m['i']]; CUT.add((m['K'], tuple(int(v) for v in l.kids[m['e']])))
    res['cut_merges'] = [dict(K=m['K'], e=m['e'], val=m['val'], nm=m['nm'], nt=m['nt']) for m in pick]; res['base_weakest'] = sorted(tab, key=lambda m: m['val'])[:3]; print('cut', res['cut_merges'], flush=True)
    del M; gc.collect(); M = build(); tab = merges(M)
res['merges_n'] = len(tab); res['merges_weak'] = sorted(tab, key=lambda m: m['val'])[:12]; res['merges_split'] = [m for m in tab if m['nt_joined'] > 1][:20]; res['merges_under'] = [int(sum(m['val'] < t for m in tab)) for t in (1e-8, 1e-6, 1e-4)]
res['badT'] = [[int(l.M.K), [list(map(int, b)) for b in l.badT]] for l in M.lev if l.badT]; res['splits'] = M.splits; res['levels'] = [(int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)) for l in M.lev]
st = {}
for k, v in M.info.items():
    if len(v): st[k] = dict(n=int(len(v)), row_min=float(v[:, 0].min()), left_max=float(v[:, 1].max()), kept_min=float(v[:, 5].min()), kept_under=[int((v[:, 5] < t).sum()) for t in (1e-9, 1e-8, 1e-6)], row_under=[int((v[:, 0] < t).sum()) for t in (1e-8, 1e-6, 1e-4)], cut=int(v[:, 6].sum()))
res['info'] = st; save('built')
for l in M.lev: l.E = []; l.Y = []; l.pack = l.pack[:7] + (None, l.pack[8])
class Rows:
    def __init__(s, D, pm, tr=False): s.D, s.pm, s.tr = D, pm, tr
    def __matmul__(s, x):
        if not s.tr: return s.D @ x[s.pm]
        z = s.D.T @ x; u = np.empty_like(z); u[s.pm] = z; return u
D_ = M.lev[0].D; Lf.D = Lf.Dt = None; Dk, Dkt = Rows(D_, M.perm), Rows(D_, M.perm, True); B, Bt = Lf.B, Lf.Bt; one = S.one; aB = abs(B)
pj = lambda p: p - np.outer(one, one @ p) if p.ndim == 2 else S.proj(p); K = lambda x: Dkt @ (Dk @ x); gn = nr(G, axis=0)
def tree(g): return M.tree(g, y=False)[0]
treeT = M.treeT
def start(g): u = tree(g); return u + tree(g - pj(B @ u))
def true(U, P, r=100.): f = F + r * (Bt @ G); q = f - K(U) - r * (Bt @ (B @ U)) - Bt @ pj(P); g = G - pj(B @ U); return np.sqrt((q**2).sum(0) + (g**2).sum(0)) / np.sqrt((f**2).sum(0) + (G**2).sum(0))
def orthK(P):
    s = nr(Dk @ P, axis=0); P = P / s; q, r = np.linalg.qr(Dk @ P); return sla.solve_triangular(r, P.T, trans='T').T, s
Us, Ps = LU; uK = nr(Dk @ Us, axis=0); Esol = float((uK**2).sum())
vol = lambda U: float((nr(pj(B @ U) - G, axis=0) / gn).max())
leak = lambda X: float((nr(pj(B @ X), axis=0) / gn).max())
canc = lambda X: float((nr(aB @ abs(X), axis=0) / gn).max())
l0 = M.lev[0]; nl = l0.M.nc; leaf_of = np.empty(nl, np.int64); leaf_of[l0.M.of_leaf] = np.arange(nl)
def leafinfo(i): return dict(leaf=int(i), level=int(lv_[i]), size=float(sz[i]), cell=[int(v) for v in S.leaf[i][1]])
def byleaf_rows(Rm):
    """rows left (rows x columns) -> where: share of the worst leaf, leaves for 90 %, share on the mean rows"""
    w = (Rm**2).sum(1); tot = w.sum(); pl = w.reshape(-1, 4).sum(1); o = np.argsort(-pl); cs = np.cumsum(pl[o]) / max(tot, 1e-300)
    return dict(top_share=float(pl[o[0]] / max(tot, 1e-300)), n90=int(np.searchsorted(cs, 0.9) + 1), mean_share=float(w[::4].sum() / max(tot, 1e-300)), top=[leafinfo(i) for i in o[:4]], top_shares=(pl[o[:4]] / max(tot, 1e-300)).tolist())
def byleaf_energy(X):
    y = Dk @ X; w = np.bincount(l0.drow, weights=(y**2).sum(1), minlength=nl); tot = w.sum(); o = np.argsort(-w); cs = np.cumsum(w[o]) / max(tot, 1e-300); sv = np.linalg.svd(y, compute_uv=False)
    return dict(top_share=float(w[o[0]] / max(tot, 1e-300)), n90=int(np.searchsorted(cs, 0.9) + 1), top=[leafinfo(leaf_of[c]) for c in o[:4]], top_shares=(w[o[:4]] / max(tot, 1e-300)).tolist(), directions=(sv / max(sv[0], 1e-300)).tolist())
def tree_parts(g):
    """the start, level by level and merge by merge: energy of the part made on each level, and the merge that makes most of it"""
    r = np.asarray(g, float)[M.rowb]; out = []; per = {}
    for i, l in enumerate(M.lev[:-1]):
        x = l.Tt @ r; y = l.D @ x; cell = np.bincount(l.drow, weights=(y**2).sum(1), minlength=l.M.nc); par = np.empty(l.M.nc, np.int64)
        for c_, k in enumerate(l.kids): par[k] = c_
        ce = np.bincount(par, weights=cell, minlength=len(l.kids)); e = int(np.argmax(ce)); out.append(dict(K=int(l.M.K), energy=float(ce.sum()), top_e=e, top_energy=float(ce[e])))
        for c_ in np.flatnonzero(ce > 0): per[(i, int(c_))] = float(ce[c_])
        r = l.R @ (r - l.G @ x)
    l = M.lev[-1]; y = l.D @ (l.T0 @ r); out.append(dict(K=int(l.M.K), energy=float((y**2).sum()), top_e=-1, top_energy=float((y**2).sum()))); return out, per
tp, per = tree_parts(G); Ne = []
for m in tab:
    en = per.get((m['i'], m['e']), 0.); Ne.append((EPS * np.sqrt(en / Esol) / m['val'], m['K'], m['e'], np.sqrt(en / Esol), m['val']))
Ne.sort(reverse=True); tot = sum(p['energy'] for p in tp)
Ug = start(G); errK = float((nr(Dk @ (Ug - Us), axis=0) / uK).max()); vmin = min(m['val'] for m in tab)
res['start'] = dict(rows=vol(Ug), errK=errK, energy=float((nr(Dk @ Ug, axis=0) / uK).max()), lu_rows=vol(Us), parts=tp, top_merge_share=float(max(p['top_energy'] for p in tp) / tot), N_global=float(EPS * errK / vmin), N_merge=[list(map(float, x)) for x in Ne[:5]], val_min=float(vmin)); print('start rows %.1e errK %.1e  N_global %.1e  N_merge %.1e at level %d (share %.3f)' % (res['start']['rows'], errK, res['start']['N_global'], Ne[0][0], Ne[0][1], res['start']['top_merge_share']), flush=True); save('start')

def up(i, x):
    for l in M.lev[:i][::-1]: x = l.P @ x
    return M.out(np.ascontiguousarray(x))
def parts(b):
    out = []
    def cc(i, b):
        l = M.lev[i]; x = np.zeros_like(b); y = np.zeros((l.D.shape[0], b.shape[1])); k = l.pack
        if not hasattr(l, 'ix'): l.D.sort_indices(); l.ix = (l.D.indptr.astype(np.int64), l.D.indices.astype(np.int64), l.D.data); l.Dt = l.D.T
        mg.sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, False); out.append(('down', i, x.copy()))
        if i == len(M.lev) - 1: return x
        x += l.P @ cc(i + 1, np.ascontiguousarray(l.Pt @ (b - l.Dt @ y))); y = np.ascontiguousarray(l.D @ x); x0 = x.copy(); mg.sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, True); out.append(('up', i, x - x0)); return x
    cc(0, np.ascontiguousarray(b[M.perm], float)); return out
# --- one cycle on the start's residual: rows it leaves, part by part
rr0 = F - K(Ug); p0 = pj(treeT(rr0)); rr0 = rr0 - Bt @ p0; Z0 = mg.cyclec(M, rr0); res['L0'] = dict(leak=leak(Z0), cancel=EPS * canc(Z0), energy=float((nr(Dk @ Z0, axis=0) / uK).max())); pl = []; worst = None
for way, i, x in parts(rr0):
    X = up(i, x); lk = leak(X); pl.append(dict(way=way, K=int(M.lev[i].M.K), leak=lk, cancel=EPS * canc(X), energy=float((nr(Dk @ X, axis=0) / uK).max())))
    if worst is None or lk > worst[0]: worst = (lk, way, int(M.lev[i].M.K), byleaf_rows(pj(B @ X)))
res['L0']['parts'] = pl; res['L0']['worst'] = dict(leak=worst[0], way=worst[1], K=worst[2], where=worst[3]); print('L0 %.1e cancel %.1e worst part' % (res['L0']['leak'], res['L0']['cancel']), worst[1], worst[2], '%.1e' % worst[0], 'top leaf share %.2f n90 %d mean share %.2f' % (worst[3]['top_share'], worst[3]['n90'], worst[3]['mean_share']), flush=True); save('L0')

def bcg(U, steps, tag):
    Q = None; h = []; U1 = None
    for k in range(steps + 1):
        rr = F - K(U); p = pj(treeT(rr)); rr = rr - Bt @ p; q = [k, float(true(U, p).max()), vol(U), float((nr(Dk @ (U - Us), axis=0) / uK).max())]; h.append(q)
        if k == 1: U1 = U.copy()
        if q[1] < 1e-10 or k == steps: break
        Z = mg.cyclec(M, rr)
        if Q is not None: Z = Z - Q @ (Q.T @ K(Z)); Z = Z - Q @ (Q.T @ K(Z))
        Q, _ = orthK(Z); U = U + Q @ (Q.T @ rr)
    c = next((x[0] for x in h if x[1] < 1e-8), None); res[tag] = dict(count=c, floor=min(x[1] for x in h), rows0=h[0][2], rows1=h[min(1, len(h) - 1)][2], rows_end=h[-1][2], first=h[0][1], err_end=h[-1][3], h=h); print(tag, 'count', c, 'first %.1e floor %.1e rows %.1e %.1e %.1e err end %.1e' % (h[0][1], res[tag]['floor'], h[0][2], h[min(1, len(h) - 1)][2], h[-1][2], h[-1][3]), flush=True); save(tag); return U, U1
if a.near > 0:
    Un = Us + Z0 * (a.near * uK / nr(Dk @ Z0, axis=0)); res['near_start'] = dict(rows=vol(Un), errK=float((nr(Dk @ (Un - Us), axis=0) / uK).max())); bcg(Un, a.steps, 'near')
U, U1 = bcg(Ug, a.steps, 'base')
if U1 is not None: res['drift1'] = byleaf_rows(pj(B @ U1) - G); res['drift1']['cancel'] = EPS * canc(U1 - Ug)
# --- what is left at the end: where, how many directions, rows part or kernel part
e = U - Us; ee = nr(Dk @ e, axis=0); v = start(G - pj(B @ U)); res['end'] = dict(err=float((ee / uK).max()), where=byleaf_energy(e), rows_part=float((nr(Dk @ v, axis=0) / np.where(ee > 0, ee, 1)).max()), after_restoring=float((nr(Dk @ (e + v), axis=0) / np.where(ee > 0, ee, 1)).max()), rows_where=byleaf_rows(pj(B @ U) - G), restoring_parts=tree_parts(G - pj(B @ U))[0])
w = res['end']; print('end err %.1e top leaf share %.2f n90 %d directions' % (w['err'], w['where']['top_share'], w['where']['n90']), ['%.0e' % x for x in w['where']['directions']], 'rows part %.2f after restoring %.2f' % (w['rows_part'], w['after_restoring']), flush=True); save('done')

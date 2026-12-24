import sys, json, time, runpy, resource, zlib, argparse, numpy as np, scipy.sparse as sp
import poses, mg, casetab, sysb, twist, mot, direct
ap = argparse.ArgumentParser()
A = ap.add_argument
A('case')
A('--lev', default='3')
A('--h', default='1')
A('--m', default='3')
A('--steps', type=int, default=25)
A('--cap', type=int, default=45)
A('--lz', type=int, default=30)
A('--rho', type=float, default=10000.0)
A('--kcut', default='1e-10')
A('--out', default='out/x.json')
a = ap.parse_args()
c = casetab.CASES[a.case]
t0 = time.time()
nr = np.linalg.norm
res = dict(case=a.case, off=c['off'], d=c['d'], ecc=c['ecc'], note=c.get('note'), stage='first')
T = {}

def save():
    res['wall'] = time.time() - t0
    res['rss_peak_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    res['t'] = T
    json.dump(res, open(a.out, 'w'), indent=0)

def fl(x):
    return np.asarray(x, float).tolist()
OFF = np.tile(np.array(c['off'], float), (16, 1))
DIR = np.tile(np.array(c['d'], float), (16, 1))
poses.poses = lambda n=16, seed=None: (OFF, DIR)
cap = {}
_MG = mg.MG

def MGw(S, Lf, **kw):
    D = Lf.D.tocsr()[:Lf.nk]
    cap['K'] = (D.T @ D).tocsr()
    cap['kd'] = np.asarray(Lf.kdiag, float).copy()
    del D
    return _MG(S, Lf, **kw)
mg.MG = MGw
g = None
for do in ('lu', 'none'):
    sys.argv = ['run3.py', '0', a.lev, '--h', a.h, '--m', a.m, '--ecc', str(c['ecc']), '--kcut', a.kcut, '--do', do, '--out', a.out.replace('.json', '_first.json')]
    try:
        g = runpy.run_path('run3.py', run_name='__main__')
        res['first_do'] = do
        break
    except BaseException as e:
        res['first_fail_' + do] = [type(e).__name__, str(e)[:160]]
        mg.HITS.clear()
        save()
if g is None:
    res['stage'] = 'first code did not run'
    save()
    print('NO RUN', res)
    sys.exit(0)
T['first'] = time.time() - t0
res['rss_after_first_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
S, Lf, M, F, G, D0, B, Bt, bcg, start, true_, treeT, one, fr = (g[k] for k in ('S', 'Lf', 'M', 'F', 'G', 'D0', 'B', 'Bt', 'bcg', 'start', 'true', 'treeT', 'one', 'res'))
K = cap['K']
kd = cap['kd']
n = K.shape[0]
m = B.shape[0]
r = 100.0
B = B.tocsr()
Bt = Bt.tocsr()
aB = abs(B).tocsr()
cyc = lambda x: mg.cyclec(M, x)

def pjm(X):
    return X - np.outer(one, one @ X) if X.ndim == 2 else X - one * (one @ X)

def Em(U, F_, D0_):
    return D0_ - F_.T @ U - U.T @ F_ + U.T @ (K @ U)

def meas(U, P, F_, G_):
    BU = B @ U
    KU = K @ U
    BtP = Bt @ pjm(P)
    rp = G_ - pjm(BU)
    ru = F_ - KU - BtP
    fa = F_ + r * (Bt @ G_)
    qa = fa - KU - r * (Bt @ BU) - BtP
    gn = nr(G_, axis=0)
    den = aB @ abs(U) + abs(G_)
    plain = np.sqrt((ru ** 2).sum(0) + (rp ** 2).sum(0)) / np.sqrt((F_ ** 2).sum(0) + (G_ ** 2).sum(0))
    aug = np.sqrt((qa ** 2).sum(0) + (rp ** 2).sum(0)) / np.sqrt((fa ** 2).sum(0) + (G_ ** 2).sum(0))
    return (plain, aug, nr(rp, axis=0) / np.where(gn > 0, gn, 1.0), (np.abs(rp) / np.where(den > 0, den, 1.0)).max(0), rp)
lv = np.array([k for k, x in S.leaf])
rel = S.piv[:, 0] / (S.h0 / 2.0 ** lv) ** 3
ism = int(np.argmin(rel))
lvl = [[int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)] for l in M.lev]
res.update(n=n, rows=m, pieces=len(S.leaf), pieces_by_level=[int((lv == k).sum()) for k in range(S.L + 1)], piece_min=float(rel.min()), pieces_under=[int((rel < t).sum()) for t in (0.001, 1e-06, 1e-09, 1e-12)], levels=lvl, splits=[[int(q) for q in s] for s in M.splits], one_B=float(np.abs(one @ B).max() / np.abs(B.data).max()), cut_under=int(sum((h[0] for h in mg.HITS))), cut_counted=int(sum((h[1] for h in mg.HITS))), cut_patches_differ=int(sum((h[0] != h[1] for h in mg.HITS))), kcut=float(a.kcut), cut_least_kept=sorted((float(h[2]) for h in mg.HITS))[:6], cut_largest_left=sorted((float(h[3]) for h in mg.HITS), reverse=True)[:6], first_lu=fr.get('lu'), first_peak_gib=fr.get('peak_gib'), first_stored=fr.get('stored'))
seen = {id(S), id(Lf), id(K), id(B), id(Bt), id(F), id(G)}
by = {}

def nb(o, dep=0):
    if id(o) in seen or dep > 6:
        return 0
    seen.add(id(o))
    if isinstance(o, np.ndarray):
        return nb(o.base, dep) if isinstance(o.base, np.ndarray) else o.nbytes
    if sp.issparse(o):
        return sum((nb(getattr(o, q), dep) for q in ('data', 'indices', 'indptr', 'row', 'col') if hasattr(o, q)))
    if isinstance(o, (list, tuple)):
        return sum((nb(x, dep + 1) for x in o))
    if isinstance(o, dict):
        return sum((nb(x, dep + 1) for x in o.values()))
    if hasattr(o, '__dict__') and type(o).__module__ not in ('builtins', 'numpy'):
        return sum((nb(x, dep + 1) for x in vars(o).values()))
    return 0
for li, l in enumerate(M.lev):
    for k, v in vars(l).items():
        q = nb(v)
        key = ('system_' if li == 0 and k in ('D', 'Dt', 'ix') else '') + k
        if q:
            by[key] = by.get(key, 0) + q
for k, v in vars(M).items():
    q = nb(v)
    if q:
        by['top_' + k] = by.get('top_' + k, 0) + q
sysb_ = sum((v for k, v in by.items() if k.startswith('system_')))
res['bytes'] = dict(method=int(sum(by.values()) - sysb_), system_rows=int(sysb_), loop_blocks=int(5 * 6 * n * 8), vector=int(8 * n), largest=sorted(([k, int(v)] for k, v in by.items()), key=lambda x: -x[1])[:10])
save()
res['stage'] = 'direct'
from pypardiso import PyPardisoSolver
sc = 1 / np.sqrt(K.diagonal())
Sd = sp.diags(sc)
Ks = (Sd @ K @ Sd).tocsr()
Bc = (B @ Sd).tocsr()
rn = np.sqrt(np.asarray(Bc.multiply(Bc).sum(1)).ravel())
live = rn > 0
ri = np.where(live, 1 / np.where(live, rn, 1), 0.0)
Bs = (sp.diags(ri) @ Bc).tocsr()
BsT = Bs.T.tocsr()
o_ = np.where(live, one * rn, 0.0)
o_ /= nr(o_)
Po = lambda v: v - np.outer(o_, o_ @ v)
H = (Ks + a.rho * (BsT @ Bs)).tocsr()
H.sort_indices()
ps = PyPardisoSolver(mtype=11)
ps.factorize(H)
Hs = lambda x: ps.solve(H, np.asfortranarray(x))
res['dead_rows'] = int((~live).sum())
T['factor'] = time.time() - t0

def dual(fs, gs, its=60):
    y = Hs(fs + a.rho * (BsT @ gs))
    b = Po(Bs @ y - gs)
    lam = np.zeros_like(b)
    rr_ = b.copy()
    p = rr_.copy()
    r2 = (rr_ ** 2).sum(0)
    b2 = r2.copy()
    k = 0
    for k in range(its):
        if (r2 <= 1e-30 * b2).all():
            break
        Sp = Po(Bs @ Hs(BsT @ p))
        den = (p * Sp).sum(0)
        al = np.where(den > 0, r2 / np.where(den > 0, den, 1), 0.0)
        lam += al * p
        rr_ -= al * Sp
        rn2 = (rr_ ** 2).sum(0)
        p = rr_ + np.where(r2 > 0, rn2 / np.where(r2 > 0, r2, 1), 0.0) * p
        r2 = rn2
    return (Hs(fs + a.rho * (BsT @ gs) - BsT @ lam), lam, k)

def mysolve(F_, G_, rounds=5):
    U = np.zeros_like(F_)
    P = np.zeros_like(G_)
    h = []
    ks = []
    best = None
    for it in range(rounds + 1):
        ru = F_ - K @ U - Bt @ pjm(P)
        rp = G_ - pjm(B @ U)
        h.append(float((np.sqrt((ru ** 2).sum(0) + (rp ** 2).sum(0)) / np.sqrt((F_ ** 2).sum(0) + (G_ ** 2).sum(0))).max()))
        if best is None or h[-1] < best[0]:
            best = (h[-1], U.copy(), P.copy())
        if it == rounds or h[-1] < 1e-15 or (it > 1 and h[-1] > 0.5 * h[-2]):
            break
        us, lam, k = dual(sc[:, None] * ru, Po(ri[:, None] * rp))
        U = U + sc[:, None] * us
        P = pjm(P + ri[:, None] * lam)
        ks.append(k)
    return (best[1], best[2], h + ks)
res['stage'] = 'loads'
rg = np.random.default_rng(zlib.crc32(a.case.encode()) + 5)

def Aop(v):
    q = K @ v
    return q - Bt @ pjm(treeT(q))

def kern(z):
    return z - start(pjm(B @ z[:, None]))[:, 0]
z1 = rg.standard_normal(n)
p1 = pjm(rg.standard_normal(m))
z2 = rg.standard_normal(n) / np.sqrt(kd)
wk = kern(rg.standard_normal(n) / np.sqrt(kd))
wk /= np.sqrt(wk @ (K @ wk))
res['kernel_field_rows'] = float(nr(B @ wk) / nr(aB @ abs(wk)))
res['drift_free'] = float(nr(B @ cyc(Aop(cyc(Aop(cyc(Aop(wk))))))) / nr(aB @ abs(cyc(Aop(wk)))))
x = wk.copy()
rq = []
ks_ = []
for j in range(a.lz):
    Kx = K @ x
    t = cyc(Kx - Bt @ pjm(treeT(Kx)))
    rq.append(float(t @ Kx) / float(x @ Kx))
    x = x - t
    xc = kern(x)
    ks_.append(float(np.sqrt((xc - x) @ (K @ (xc - x)) / (x @ (K @ x)))))
    x = xc / np.sqrt(xc @ (K @ xc))
vmin = x
Kx = K @ x
t = cyc(Kx - Bt @ pjm(treeT(Kx)))
y = wk.copy()
tq = []
for j in range(12):
    Ky = K @ y
    t2 = cyc(Ky - Bt @ pjm(treeT(Ky)))
    tq.append(float(t2 @ Ky) / float(y @ Ky))
    y = t2 / np.sqrt(t2 @ (K @ t2))
res['slow'] = dict(putback=max(ks_), least=float(t @ Kx), rq=rq[::3], top=tq[-1], tq=tq[::3], rows=float(nr(B @ vmin) / nr(aB @ abs(vmin))), ritz_res=float(np.sqrt(max((t - t @ Kx * x) @ (K @ (t - t @ Kx * x)), 0.0))))
T['slow'] = time.time() - t0
save()
j1 = 4 * ism
e1 = np.zeros(m)
e1[j1] = 1.0
row = B[j1 + 0].toarray().ravel()
jd = int(np.argmax(np.abs(row)))
e2 = np.zeros(n)
e2[jd] = 1.0
FL = np.column_stack([K @ z1 + Bt @ p1, K @ z2, K @ vmin, K @ (vmin + wk), np.zeros(n), e2])
GL = np.column_stack([pjm(B @ z1), pjm(B @ z2), np.zeros(m), np.zeros(m), pjm(e1), np.zeros(m)])
XL = np.column_stack([z1, z2, vmin, vmin + wk])
LN = ['white1', 'white2', 'slow_pure', 'slow_mixed', 'unit_source_smallest', 'unit_force_smallest']
Ud, Pd, hd = mysolve(np.column_stack([F, FL[:, [0, 1, 4, 5]]]), np.column_stack([G, GL[:, [0, 1, 4, 5]]]))
T['direct'] = time.time() - t0
pl, au, rg_, ro, _ = meas(Ud, Pd, np.column_stack([F, FL[:, [0, 1, 4, 5]]]), np.column_stack([G, GL[:, [0, 1, 4, 5]]]))
Dm = Em(Ud[:, :6], F, D0)
Rm = D0 - F.T @ Ud[:, :6] - G.T @ Pd[:, :6]
nD = nr((Dm + Dm.T) / 2)
Dm_asym = float(nr(Dm - Dm.T) / 2 / nD)
Dm = (Dm + Dm.T) / 2
Pd6 = Pd[:, :6]
De_ = Dm
Vd = pjm(B @ Ud[:, :6]) - G
rtd = Pd6.T @ Vd
Dm = De_ + rtd + rtd.T
Dm = (Dm + Dm.T) / 2

def cmpD(X):
    X = (X + X.T) / 2
    e = np.linalg.eigvalsh(X - Dm) / nD
    return [float(nr(X - Dm) / nD), float(e[0]), float(e[-1])]
res['mine'] = dict(hist=hd, plain=fl(pl), aug=fl(au), rows=fl(rg_), rows_own=fl(ro), D=fl(Dm), asym=Dm_asym, react_minus_energy=float(nr((Rm + Rm.T) / 2 - Dm) / nD), least_eig=float(np.linalg.eigvalsh(Dm)[0] / nD), white_err=[float(np.sqrt((Ud[:, 6 + i] - XL[:, i]) @ (K @ (Ud[:, 6 + i] - XL[:, i])) / (XL[:, i] @ (K @ XL[:, i])))) for i in (0, 1)])
res['mine'].update(energy_read_vs_ref=cmpD(De_), D_energy=fl(De_))
if res['first_do'] == 'lu':
    Ut, Pt_ = (g['Us'], g['Ps'])
    Vt = pjm(B @ Ut) - G
    q_ = Pt_.T @ Vt
    res['first_direct_L_vs_mine'] = cmpD(Em(Ut, F, D0) + q_ + q_.T)
    res['first_direct_rows'] = float((nr(Vt, axis=0) / nr(G, axis=0)).max())
res['first_direct_vs_mine'] = cmpD(np.array(g['Ds'])) if res['first_do'] == 'lu' else None
res['first_refloop_vs_mine'] = cmpD(np.array(g['Dloop']))
XL = np.column_stack([XL, Ud[:, 8:10]])
XK = np.sqrt(np.einsum('ij,ij->j', XL, K @ XL))
save()
print('direct', hd, 'theirs-mine', res['first_direct_vs_mine'], 'loop-mine', res['first_refloop_vs_mine'], flush=True)
res['stage'] = 'block'
Ug = start(G)
hb = []
last = {}
EE = []
LL = []

def cbb(k, U, p):
    pl, au, rg_, ro, rp = meas(U, p, F, G)
    E = Em(U, F, D0)
    Es = (E + E.T) / 2
    Rr = D0 - F.T @ U - G.T @ p
    rt = Pd6.T @ rp
    rt = rt + rt.T
    e1_ = np.linalg.eigvalsh(Es - Dm) / nD
    e2_ = np.linalg.eigvalsh(Es - Dm - rt) / nD
    th = true_(U, p, F, G)
    hb.append(dict(k=k, plain=float(pl.max()), aug=float(au.max()), aug_cols=fl(au), rows=float(rg_.max()), rows_own=float(ro.max()), under=float(e1_[0]), over=float(e1_[-1]), under_less_rowterm=float(e2_[0]), E_asym=float(nr(E - E.T) / 2 / nD), R_asym=float(nr(Rr - Rr.T) / 2 / nD), R_err=float(nr((Rr + Rr.T) / 2 - Dm) / nD), E_least=float(np.linalg.eigvalsh(Es)[0] / nD), drag_err=float(nr(Es - Dm) / nD), first_true=float(np.max(th)), errK=float((np.sqrt(np.einsum('ij,ij->j', U - Ud[:, :6], K @ (U - Ud[:, :6]))) / np.sqrt(np.einsum('ij,ij->j', Ud[:, :6], K @ Ud[:, :6]))).max())))
    Vk = -rp
    pk = pjm(p)
    lk = pk.T @ Vk
    EE.append(Es)
    LL.append(Es + lk + lk.T)
    last['U'] = U
    last['p'] = p
    return hb[-1]['aug'] < 1e-10
try:
    bcg(F, Ug, a.steps, 1e-12, True, cbb)
except BaseException as e:
    res['block_fail'] = [type(e).__name__, str(e)[:160]]
cnt = next((x['k'] for x in hb if x['aug'] < 1e-08), None)
cntp = next((x['k'] for x in hb if x['plain'] < 1e-08), None)
cntf = next((x['k'] for x in hb if x['first_true'] < 1e-08), None)
res['block'] = dict(hist=hb, count=cnt, count_plain=cntp, count_first_measure=cntf, floor=min((x['aug'] for x in hb)), grew=float(max((hb[i + 1]['aug'] / hb[i]['aug'] for i in range(len(hb) - 1)))) if len(hb) > 1 else None, rows_start=hb[0]['rows'], rows_worst=max((x['rows'] for x in hb)), rows_own_worst=max((x['rows_own'] for x in hb)), under_rows_met=min([x['under'] for x in hb if x['rows'] <= 1e-10] or [0.0]), under_any=min((x['under'] for x in hb)), under_less_rowterm=min((x['under_less_rowterm'] for x in hb)), drag_err_at_stop=hb[cnt]['drag_err'] if cnt is not None else None, quarters=[[hb[min(len(hb) - 1, int(np.ceil(s * (cnt if cnt is not None else hb[-1]['k']))))][q] for q in ('under', 'over', 'E_asym', 'R_asym', 'rows')] for s in (0.25, 0.5, 0.75, 1.0)])
mono = lambda X, i, j: float(np.linalg.eigvalsh((X[i] + X[i].T) / 2 - (X[j] + X[j].T) / 2)[0] / nD)
res['own'] = dict(E_vs_last=[mono(EE, i, -1) for i in range(len(EE))], L_vs_last=[mono(LL, i, -1) for i in range(len(LL))], E_vs_next=[mono(EE, i, i + 1) for i in range(len(EE) - 1)], L_minus_E_last=float(nr(LL[-1] - EE[-1]) / nD), E=[fl(x) for x in EE[-4:]])
T['block'] = time.time() - t0
save()
print('block count', cnt, cntp, cntf, 'floor', res['block']['floor'], 'rows', res['block']['rows_start'], res['block']['rows_worst'], 'under', res['block']['under_rows_met'], res['block']['under_any'], res['block']['under_less_rowterm'], 'drag at stop', res['block']['drag_err_at_stop'], flush=True)
res['stage'] = 'controls'
Ue = last['U']
pe = last['p']
U1 = Ue.copy()
U1[:, 0] += np.sqrt(1e-06 * nD) * wk
base = float(nr((lambda E: (E + E.T) / 2)(Em(Ue, F, D0)) - Dm) / nD)
c1 = float(nr((lambda E: (E + E.T) / 2)(Em(U1, F, D0)) - Dm) / nD)
irow = int(rg.choice(np.flatnonzero(live)))
rw_ = B[irow].toarray().ravel()
jj = int(np.argmax(np.abs(rw_)))
U2 = Ue.copy()
U2[jj, 0] += 1e-08 * nr(G[:, 0]) / rw_[jj]
m0 = meas(Ue, pe, F, G)
m2 = meas(U2, pe, F, G)
i3 = j1 + 1
rw3 = B[i3].toarray().ravel()
j3 = int(np.argmax(np.abs(rw3)))
U3 = Ue.copy()
U3[j3, 0] += 1e-06 * float((aB[i3] @ abs(Ue[:, 0]))[0] + abs(G[i3, 0])) / rw3[j3]
m3 = meas(U3, pe, F, G)
res['controls'] = dict(drag_base=base, drag_planted=c1, drag_caught=bool(9e-07 < c1 < 1.1e-06 and base < 1e-07), row_base=float(m0[2][0]), row_planted=float(m2[2][0]), row_caught=bool(m2[2][0] > 9e-09 and m0[2][0] < 1e-09), tiny_row_base_own=float(m0[3][0]), tiny_row_planted_global=float(m3[2][0]), tiny_row_planted_own=float(m3[3][0]), tiny_row_caught_global=bool(m3[2][0] > 1e-10 and m0[2][0] < 1e-10), tiny_row_caught_own=bool(m3[3][0] > 3e-07 and m0[3][0] < 3e-07))
save()
print('controls', res['controls'], flush=True)

def single(F_, G_, X, tag, names):
    U0 = start(G_)
    h = []
    xk = np.sqrt(np.einsum('ij,ij->j', X, K @ X))

    def cb(k, U, p):
        pl, au, rg_, ro, rp = meas(U, p, F_, G_)
        h.append([fl(au), fl(pl), fl(ro), fl(np.sqrt(np.einsum('ij,ij->j', U - X, K @ (U - X))) / np.where(xk > 0, xk, 1.0))])
        return bool((au < 1e-10).all())
    try:
        bcg(F_, U0, a.cap, 1e-14, False, cb)
    except BaseException as e:
        res[tag + '_fail'] = [type(e).__name__, str(e)[:160]]
    H = np.array(h)
    o = {}
    for i, nm in enumerate(names):
        q = np.flatnonzero(H[:, 0, i] < 1e-08)
        o[nm] = dict(count=int(q[0]) if len(q) else None, floor=float(H[:, 0, i].min()), aug=fl(H[:, 0, i]), rows_own_worst=float(H[:, 2, i].max()), err_end=float(H[-1, 3, i]), err_at_count=float(H[q[0], 3, i]) if len(q) else None)
    res[tag] = o
    save()
    print(tag, {k: (v['count'], '%.1e' % v['floor']) for k, v in o.items()}, flush=True)
res['stage'] = 'singles'
single(F, G, Ud[:, :6], 'six_single', ['m%d' % i for i in range(6)])
T['six'] = time.time() - t0
single(FL, GL, XL, 'loads', LN)
T['loads'] = time.time() - t0
res['stage'] = 'done'
save()
print('done %.0f s' % res['wall'], 'rss', res['rss_peak_bytes'])

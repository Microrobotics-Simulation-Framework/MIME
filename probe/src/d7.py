import numpy as np, scipy.linalg as sla, scipy.sparse as sp, argparse, json, time, resource, gc, mg, sysb, mot, direct
ap = argparse.ArgumentParser()
A = ap.add_argument
A('pose', type=int)
A('--ecc', type=float, default=3.97)
A('--kcut', type=float, default=1e-10)
A('--tol', type=float, default=1e-10)
A('--do', default='dis,base')
A('--steps', type=int, default=22)
A('--far', type=float, default=37000.0)
A('--near', type=float, default=2.6)
A('--small', type=int, default=0)
A('--noown', type=int, default=0)
A('--out', default='out/d.json')
a = ap.parse_args()
mg.KCUT = a.kcut
mg.NOOWN = a.noown
mg.WANTV = 'vec' in a.do.split(',')
mg.PARTS = True
mg.KEEP = False
res = dict(vars(a))
t0 = time.time()
nr = np.linalg.norm
do = a.do.split(',')

def save(m=''):
    res['wall'] = time.time() - t0
    res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    json.dump(res, open(a.out, 'w'), indent=0)
    print(m, '%.0f s' % res['wall'], flush=True)
Y = sysb.Sys(a.pose, 1, 2.0, 2.0, 3.9, mgon=False) if a.small else sysb.Sys(a.pose, 3, 3.0, 1.0, a.ecc, mgon=False)
S, Lf = (Y.S, Y.Lf)
F, G, D0, net = mot.six(S, Lf)
lv_ = np.array([k for k, x in S.leaf])
sz = S.piv[:, 0] / (S.h0 / 2.0 ** lv_) ** 3
res.update(n=int(Lf.n), piece_min=float(sz.min()))
LU, res['lu'] = direct.lu(S, Lf, F, G)
gc.collect()
M = mg.MG(S, Lf, tol=a.tol, patch='star', null='drop')
for l in M.lev:
    l.E = []
    l.Y = []
    l.pack = l.pack[:7] + (None, l.pack[8])

class Rows:

    def __init__(s, D, pm, tr=False):
        s.D, s.pm, s.tr = (D, pm, tr)

    def __matmul__(s, x):
        if not s.tr:
            return s.D @ x[s.pm]
        z = s.D.T @ x
        u = np.empty_like(z)
        u[s.pm] = z
        return u
D_ = M.lev[0].D
Lf.D = Lf.Dt = None
Dk, Dkt = (Rows(D_, M.perm), Rows(D_, M.perm, True))
B, Bt = (Lf.B, Lf.Bt)
one = S.one
aB = abs(B)
pj = lambda p: p - np.outer(one, one @ p) if p.ndim == 2 else S.proj(p)
K = lambda x: Dkt @ (Dk @ x)
gn = nr(G, axis=0)

def tree(g):
    return M.tree(g, y=False)[0]
treeT = M.treeT

def start(g):
    u = tree(g)
    return u + tree(g - pj(B @ u))

def E(U):
    V = Dk @ U
    return D0 - F.T @ U - U.T @ F + V.T @ V

def true(U, P, r=100.0):
    f = F + r * (Bt @ G)
    q = f - K(U) - r * (Bt @ (B @ U)) - Bt @ pj(P)
    g = G - pj(B @ U)
    return np.sqrt((q ** 2).sum(0) + (g ** 2).sum(0)) / np.sqrt((f ** 2).sum(0) + (G ** 2).sum(0))

def orthK(P):
    s = nr(Dk @ P, axis=0)
    P = P / s
    q, r = np.linalg.qr(Dk @ P)
    return (sla.solve_triangular(r, P.T, trans='T').T, s)
Us, Ps = LU
Ds = E(Us)
Ds = (Ds + Ds.T) / 2
uK = nr(Dk @ Us, axis=0)
nD = nr(Ds)
vol = lambda U: float((nr(pj(B @ U) - G, axis=0) / gn).max())
leak = lambda X: float((nr(pj(B @ X), axis=0) / gn).max())

def bcg(U, steps, block=True, fix=None, tag=''):
    Q = None
    h = []
    for k in range(steps + 1):
        rr = F - K(U)
        p = pj(treeT(rr))
        rr = rr - Bt @ p
        De = E(U)
        q = [k, float(true(U, p).max()), vol(U), float((nr(Dk @ (U - Us), axis=0) / uK).max()), float(nr((De + De.T) / 2 - Ds) / nD)]
        h.append(q)
        if q[1] < 1e-10 or k == steps:
            break
        Z = mg.cyclec(M, rr)
        if block:
            if Q is not None:
                Z = Z - Q @ (Q.T @ K(Z))
                Z = Z - Q @ (Q.T @ K(Z))
            Q, _ = orthK(Z)
            U = U + Q @ (Q.T @ rr)
        else:
            if Q is not None:
                Z = Z - Q * np.einsum('ij,ij->j', Q, K(Z))
            Q = Z / nr(Dk @ Z, axis=0)
            U = U + Q * np.einsum('ij,ij->j', Q, rr)
        if fix:
            U = fix(U)
    c = next((x[0] for x in h if x[1] < 1e-08), None)
    res[tag] = dict(count=c, h=h)
    print(tag, 'count', c, 'true', '%.1e' % h[-1][1], 'rows first, second, last', '%.1e %.1e %.1e' % (h[0][2], h[min(1, len(h) - 1)][2], h[-1][2]), 'err0 %.1e' % h[0][3], 'drag %.1e' % h[-1][4], flush=True)
    save(tag)
    return U
Ug = start(G)
res['start'] = dict(rows=vol(Ug), errK=float((nr(Dk @ (Ug - Us), axis=0) / uK).max()), energy=float((nr(Dk @ Ug, axis=0) / uK).max()), cancel=float((nr(aB @ abs(Ug) + abs(G), axis=0) / gn).max()), lu_rows=vol(Us))
print('start', res['start'], flush=True)
res['dropped'] = getattr(M, 'dropped', None)
res['kept1'] = getattr(M, 'kept1', None)
res['levels'] = [(int(l.M.K), int(l.M.nc), int(l.n), len(l.pl)) for l in M.lev]
res['stored'] = M.stored()
res['stored_bytes'] = 8 * int(sum(res['stored'].values()))
res['info'] = {k: [int(v.shape[0]), float(v[:, 0].min()), float(v[:, 5].min()), float(v[:, 7].min()), int(v[:, 6].sum())] for k, v in M.info.items()}
H_ = mg.HITS
res['cuts'] = dict(patches=len(H_), under=sum((h[0] for h in H_)), counted=sum((h[1] for h in H_)), differ=sum((h[0] != h[1] for h in H_)))
l0 = M.lev[0]
dif = []

def leaves(K, cells):
    l = next((x for x in M.lev if x.M.K == K))
    q = np.flatnonzero(np.isin(l.M.of_leaf, cells))
    return q
for h in H_:
    if h[0] != h[1] or (h[5] and len(h[5]) > 4 and (h[5][-(max(h[0], h[1]) + 1)] < 1e-06)):
        q = leaves(h[4][1], h[4][2]) if h[4][0] != 'last' else np.arange(len(sz))
        dif.append(dict(kind=h[4][0], K=h[4][1], cells=len(h[4][2]), under=h[0], counted=h[1], n=h[6], rows=h[7], tail=h[5], leaves=len(q), levels=sorted(set(lv_[q].tolist())), sizes=np.sort(sz[q])[:4].tolist()))
vt = []
for ctx, cols, w2, sv in mg.VECS[:400]:
    if ctx[0] == 'last':
        continue
    l = next((x for x in M.lev if x.M.K == ctx[1]))
    cls = np.zeros(l.n, np.int64)
    szc = {}
    for e, c, j in l.sets or []:
        q = np.flatnonzero(l.M.of_leaf == e)
        szc[e] = float(sz[q].min()) if len(q) else 1.0
        cls[j] = 1 + e
    pc = cls[cols]
    cells = [e for e in np.unique(pc) if e > 0]
    tiny = min(cells, key=lambda e: szc[e - 1]) if cells else None
    for i in range(len(sv)):
        if sv[i] < 1e-06:
            vt.append(dict(kind=ctx[0], K=ctx[1], value=float(sv[i]), shared=float(w2[i][pc == 0].sum()), own_smallest=float(w2[i][pc == tiny].sum()) if tiny else 0.0, own_other=float(w2[i][(pc > 0) & (pc != (tiny or -1))].sum()), smallest=szc[tiny - 1] if tiny else None, n_own_smallest=int((pc == tiny).sum()) if tiny else 0, ncols=len(cols)))
res['vecs'] = vt
res['cut_patches'] = dif
print('cuts', res['cuts'], 'patches kept in the record', len(dif), flush=True)
save('cuts')

def up(i, x):
    for l in M.lev[:i][::-1]:
        x = l.P @ x
    return M.out(np.ascontiguousarray(x))

def parts(b):
    out = []

    def cc(i, b):
        l = M.lev[i]
        x = np.zeros_like(b)
        y = np.zeros((l.D.shape[0], b.shape[1]))
        k = l.pack
        if not hasattr(l, 'ix'):
            l.D.sort_indices()
            l.ix = (l.D.indptr.astype(np.int64), l.D.indices.astype(np.int64), l.D.data)
            l.Dt = l.D.T
        mg.sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, False)
        out.append(('down', i, x.copy()))
        if i == len(M.lev) - 1:
            return x
        x += l.P @ cc(i + 1, np.ascontiguousarray(l.Pt @ (b - l.Dt @ y)))
        y = np.ascontiguousarray(l.D @ x)
        x0 = x.copy()
        mg.sweepc(*l.ix, k[0], k[1], k[2], k[3], k[8], b, x, y, True)
        out.append(('up', i, x - x0))
        return x
    x = cc(0, np.ascontiguousarray(b[M.perm], float))
    return (M.out(x), out)
if 'dis' in do:
    best = None
    for i, (l, n) in enumerate(zip(M.lev[:-1], M.lev[1:])):
        for v, e in zip(l.svT, l.Tcells):
            w = v[v > a.tol]
            if len(w) and (best is None or w[-1] < best[0]):
                best = (float(w[-1]), i, int(e), v.tolist())
    sm, bi, be, bv = best
    under = np.flatnonzero(M.lev[bi + 1].M.of_leaf == be)
    res['least_row'] = dict(value=sm, K=int(M.lev[bi].M.K), leaves=len(under), sizes=np.sort(sz[under])[:4].tolist(), levels=sorted(set(lv_[under].tolist())), values=bv[-6:])
    print('least kept row', res['least_row'], flush=True)
    rr = F - K(Ug)
    p = pj(treeT(rr))
    r1 = rr - Bt @ p
    Z, ps = parts(r1)
    Z2 = mg.cyclec(M, r1)
    tab = []
    res['dis_sum'] = float(nr(Z - Z2) / nr(Z2))
    Zs = 0
    for tag, i, x in ps:
        xl = up(i, x)
        Zs = Zs + xl
        l = M.lev[i]
        en = nr(Dk @ xl, axis=0) / uK
        lk = nr(pj(B @ xl), axis=0) / gn
        own = nr(l.G @ x, axis=0) / gn
        c = int(np.argmax(lk))
        r = np.abs(pj(B @ xl))[:, c].reshape(-1, 4)
        w = (r ** 2).sum(1)
        top = np.argsort(-w)[:3]
        tab.append(dict(part=tag, K=int(l.M.K), energy=float(en.max()), leak=float(lk.max()), leak_per_energy=float((lk / np.where(en > 0, en, 1)).max()), own_level_rows=float(own.max()), nat=float((nr(pj(B @ xl), axis=0) / np.where(nr(aB @ abs(xl), axis=0) > 0, nr(aB @ abs(xl), axis=0), 1)).max()), top_leaves=[[int(t), float(sz[t]), int(lv_[t]), float(w[t] / max(w.sum(), 1e-300)), bool(t in under)] for t in top], under_share=float(w[under].sum() / max(w.sum(), 1e-300))))
        print({k: '%.2e' % v if isinstance(v, float) else v for k, v in tab[-1].items()}, flush=True)
    res['dis'] = tab
    res['dis_sum2'] = float(nr(Zs - Z2) / nr(Z2))
    Q, _ = orthK(Z2)
    c = Q.T @ rr
    U1 = Ug + Q @ c
    r = np.abs(pj(B @ U1) - G)
    w = (r ** 2).sum(1).reshape(-1, 4)
    ws = w.sum(1)
    top = np.argsort(-ws)[:5]
    ee = ((Dk @ (Ug - Us)) ** 2).sum(1).reshape(-1, 81).sum(1)
    cellof = M.lev[0].M.of_leaf
    el = ee[cellof]
    te = np.argsort(-el)[:5]
    res['step1'] = dict(rows_before=vol(Ug), rows_after=vol(U1), coef=float(nr(c)), leak_Z=leak(Z2), leak_Q=leak(Q), leak_Qc=leak(Q @ c), drift_top=[[int(t), float(sz[t]), int(lv_[t]), float(ws[t] / ws.sum()), (w[t] / ws[t]).tolist(), bool(t in under)] for t in top], drift_under_share=float(ws[under].sum() / ws.sum()), err_top=[[int(t), float(sz[t]), int(lv_[t]), float(el[t] / el.sum()), bool(t in under)] for t in te], err_under_share=float(el[under].sum() / el.sum()))
    print('step1', res['step1'], 'sum check', res['dis_sum'], res['dis_sum2'], flush=True)
    save('dis')
    Zk = Z2 / (nr(Dk @ Z2, axis=0) / uK)
    if 'near' in do:
        bcg(Us + a.near * Zk, a.steps, tag='near')
    if 'far' in do:
        bcg(Ug + a.far * Zk, a.steps, tag='far')
if 'base' in do:
    bcg(Ug, a.steps, tag='base')
if 'cg' in do:
    bcg(Ug, a.steps, block=False, tag='cg')
if 'fix' in do:
    bcg(Ug, a.steps, fix=lambda U: U + start(G - pj(B @ U)), tag='fix')
if 'fix1' in do:
    bcg(Ug, a.steps, fix=lambda U: U + tree(G - pj(B @ U)), tag='fix1')
save('done')

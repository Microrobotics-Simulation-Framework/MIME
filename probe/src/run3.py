import numpy as np, scipy.linalg as sla, argparse, json, time, resource, gc, mg, sysb, twist, mot, direct
ap = argparse.ArgumentParser()
A = ap.add_argument
A('pose', type=int)
A('lev', type=int)
A('--h', type=float, default=2.0)
A('--m', type=float, default=2.0)
A('--ecc', type=float, default=3.9)
A('--patch', default='star')
A('--kcut', type=float, default=1e-10)
A('--w', default='box:parts:block')
A('--tol', type=float, default=1e-10)
A('--ng', type=int, default=4)
A('--nq', type=int, default=8)
A('--do', default='bcg,cg,sweep')
A('--parts', type=int, default=1)
A('--steps', type=int, default=40)
A('--ref', type=int, default=30)
A('--r', default='100')
A('--out', default='out/p2.json')
a = ap.parse_args()
mg.KCUT = a.kcut
mg.PARTS = bool(a.parts)
mg.KEEP = False
box = ':' in a.w
res = dict(vars(a))
t0 = time.time()
nr = np.linalg.norm
do = a.do.split(',')

def save(m=''):
    res['wall'] = time.time() - t0
    res['peak_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    json.dump(res, open(a.out, 'w'), indent=0)
    print(m, '%.0f s' % res['wall'], flush=True)
Y = sysb.Sys(a.pose, a.lev, a.m, a.h, a.ecc, w=a.w, mgon=False, ng=a.ng, nq=a.nq)
S, Lf = (Y.S, Y.Lf)
F, G, D0, net = mot.six(S, Lf) if box else twist.six(S, Lf) + (np.zeros(1),)
res.update(n=Lf.n, net_load=np.abs(net).max().item(), piece_min=Y.pmin)

def rowsum(B):
    r1 = B.tocsr()[::4].tocsc()
    t = S.one[::4]
    r1 = sp.diags(t) @ r1
    x = np.abs(np.asarray(r1.sum(0)).ravel())
    y = abs(r1).max(0).toarray().ravel()
    q = x[y > 0] / y[y > 0]
    return [float(q.max()), float(np.median(q))]
import scipy.sparse as sp
res['net_row'] = rowsum(Lf.B)
LU = None
if 'lu' in do:
    LU, res['lu'] = direct.lu(S, Lf, F, G)
    print('direct', res['lu'], flush=True)
gc.collect()
save('system')
Y.M = M = mg.MG(S, Lf, tol=a.tol, patch=a.patch, null='keep' if a.w == 'raw' else 'drop')
res['t_mg'] = M.t
if 'nopatch' in do:
    l = M.lev[0]
    lv_ = np.array([k for k, x in S.leaf])
    e = l.M.of_leaf[np.argmin(S.piv[:, 0] / (S.h0 / 2.0 ** lv_) ** 3)]
    c = [q for q in range(len(l.pl)) if e in l.starcells[q]] or list(range(len(l.pl)))
    q = max(c, key=lambda t: len(l.pl[t]))
    k = l.pack
    n_, r_ = (k[0][q + 1] - k[0][q], k[8][q])
    yv = k[3].copy()
    yv[k[2][q]:k[2][q + 1]] = 0
    l.pack = k[:3] + (yv,) + k[4:]
    res['left_out'] = [int(q), int(n_), int(r_), len(l.pl)]
    print('left out', res['left_out'])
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
A_ = sp.csc_matrix((abs(D_.data), D_.indices, D_.indptr), D_.shape)
aD, aDt = (Rows(A_, M.perm), Rows(A_, M.perm, True))
aBt = abs(Lf.Bt)
B, Bt = (Lf.B, Lf.Bt)
one = S.one
pj = lambda p: p - np.outer(one, one @ p) if p.ndim == 2 else S.proj(p)
K = lambda x: Dkt @ (Dk @ x)
d = Y.d
e1 = nr(F[:, :3] @ d - Lf.f) / nr(Lf.f)
e2 = nr(G[:, :3] @ d - S.ge) / nr(S.ge)
res['load_check'] = [float(e1), float(e2), float(d @ D0[:3, :3] @ d / S.e0 - 1)]

def tree(g):
    return M.tree(g, y=False)[0]
treeT = M.treeT

def start(g):
    if 'notree' in do:
        return 0 * tree(g)
    if 'onecell' in do:
        return M.tree(g, skip=(0, 0), y=False)[0]
    u = tree(g)
    return u + tree(g - pj(B @ u))

def E(U):
    V = Dk @ U
    return D0 - F.T @ U - U.T @ F + V.T @ V

def R(U, P):
    return D0 - F.T @ U - G.T @ P

def true(U, P, F, G, r=100.0):
    f = F + r * (Bt @ G)
    q = f - K(U) - r * (Bt @ (B @ U)) - Bt @ pj(P)
    g = G - pj(B @ U)
    return np.sqrt((q ** 2).sum(0) + (g ** 2).sum(0)) / np.sqrt((f ** 2).sum(0) + (G ** 2).sum(0))

def scaled(U, P, F, G):
    q = F - K(U) - Bt @ pj(P)
    return nr(q, axis=0) / nr(aDt @ (aD @ abs(U)) + aBt @ abs(P) + abs(F), axis=0)

def pres(U, F):
    return pj(treeT(F - K(U)))

def orthK(P):
    s = nr(Dk @ P, axis=0)
    P = P / s
    q, r = np.linalg.qr(Dk @ P)
    return (sla.solve_triangular(r, P.T, trans='T').T, s)

def bcg(F, U, steps, tol=1e-10, block=True, cb=None):
    f0 = None
    Q = QZ = None
    hist = []
    for k in range(steps + 1):
        rr = F - K(U)
        p = pj(treeT(rr))
        rr = rr - Bt @ p
        if cb and cb(k, U, p):
            break
        if k == steps:
            break
        Z = mg.cyclec(M, rr)
        t = np.einsum('ij,ij->j', rr, Z)
        f0 = t if f0 is None else f0
        hist.append((t / f0).tolist())
        if (t < tol ** 2 * f0).all():
            break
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
    return (U, p, hist)
Ug = start(G)
Us, Ps, h = bcg(F, Ug, a.ref, 1e-12)
Ds = E(Us)
Ds = (Ds + Ds.T) / 2
Dloop = Ds
res['loop_rz'] = [max(x) for x in h][-1]
if LU is not None:
    Us, Ps = LU
    Ds = E(Us)
    Dr = R(Us, Ps)
    res['lu'].update(rows=float((nr(pj(B @ Us) - G, axis=0) / nr(G, axis=0)).max()), true=true(Us, Ps, F, G).tolist(), asym=float(nr(Ds - Ds.T) / nr(Ds)), react=float(nr(Dr - Ds) / nr(Ds)), loop_minus_direct=float(nr(Dloop - Ds) / nr(Ds)), loop_minus_direct_worst=float(np.abs((Dloop - Ds) / np.sqrt(np.outer(np.diag(Ds), np.diag(Ds)))).max()))
    Ds = (Ds + Ds.T) / 2
    print('direct against the loop', res['lu'], flush=True)
if 1:
    c = B @ Us
    res.update(n=Lf.n, D=Ds.tolist(), d=d.tolist(), ref=Y.ref, drag_rig=float(d @ Ds[:3, :3] @ d), eps0=Y.eps0, err_pct=float(100 * (d @ Ds[:3, :3] @ d / Y.ref - 1)), start=dict(rows=(nr(pj(B @ Ug) - G, axis=0) / nr(G, axis=0)).tolist(), errK=(nr(Dk @ (Ug - Us), axis=0) / nr(Dk @ Us, axis=0)).tolist()), ref_true=true(Us, Ps, F, G).tolist(), ref_steps=len(h), rz=[max(x) for x in h], ref_react=float(nr(R(Us, Ps) - Ds) / nr(Ds)))
print('load check', res['load_check'], 'ref true', res['ref_true'], 'steps', len(h), 'rows start', res['start'], 'reaction = energy', res['ref_react'], 'drag', res['drag_rig'], Y.ref)
save('reference')
res['info'] = {k: [int(v.shape[0]), float(v[:, 0].min()), float(v[:, 5].min()), float(v[:, 7].min()), int(v[:, 6].sum())] for k, v in M.info.items()}
res['stored'] = M.stored()
H_ = mg.HITS
res['cuts'] = dict(patches=len(H_), under=sum((h[0] for h in H_)), counted=sum((h[1] for h in H_)), differ=sum((h[0] != h[1] for h in H_)), least_kept_by_count=min((h[2] for h in H_)), largest_left_by_count=max((h[3] for h in H_)))
print('cuts', res['cuts'])
res['badT'] = [[int(l.M.K), [list(map(int, b)) for b in l.badT]] for l in M.lev if l.badT]
res['splits'] = M.splits
res['nlast'] = M.nlast
print('splits', M.splits, 'last', M.nlast, 'short', res['badT'])
res['levels'] = [(l.M.K, l.M.nc, l.n, len(l.pl)) for l in M.lev]
lv_ = np.array([k for k, x in S.leaf])
res['piece_min'] = float((S.piv[:, 0] / (S.h0 / 2.0 ** lv_) ** 3).min())
uK = nr(Dk @ Us, axis=0)
nD = nr(Ds)
rot = np.linalg.qr(np.random.default_rng(7).standard_normal((6, 6)))[0]

def rec(tag, U, P, k, work):
    De = E(U)
    dd = (De + De.T) / 2 - Ds
    Rr = R(U, P)
    q = dict(k=k, work=work, true=float(true(U, P, F, G).max()), scaled=float(scaled(U, P, F, G).max()), errK=float((nr(Dk @ (U - Us), axis=0) / uK).max()), vol=float((nr(pj(B @ U) - G, axis=0) / nr(G, axis=0)).max()), vol_nat=float((nr(pj(B @ U) - G, axis=0) / nr(Y.aB @ abs(U) + abs(G), axis=0)).max()), E_asym=float(nr(De - De.T) / 2 / nD), E_least=float(np.linalg.eigvalsh((De + De.T) / 2)[0] / nD), E_over=[float(v) for v in np.linalg.eigvalsh(dd)[[0, -1]] / nD], R_asym=float(nr(Rr - Rr.T) / 2 / nD), R_least=float(np.linalg.eigvalsh((Rr + Rr.T) / 2)[0] / nD), R_over=[float(v) for v in np.linalg.eigvalsh((Rr + Rr.T) / 2 - Ds)[[0, -1]] / nD], R_err=float(nr(Rr - Ds) / nD))
    res.setdefault(tag, []).append(q)
    return q

def putback(tag, U, k):
    V = U + start(G - pj(B @ U))
    q = rec(tag + '_rows_restored', V, pres(V, F), k, k)
    print(tag, 'rows restored', {x: '%.1e' % q[x] for x in ('true', 'scaled', 'errK', 'vol')}, 'energy', q['E_over'])

def show(tag):
    h = res[tag]
    q = next((x['k'] for x in h if x['true'] < 1e-08), None)
    res[tag + '_count'] = q
    n = q or h[-1]['k']
    print(tag, 'count', q, 'last true', h[-1]['true'])
    for s in (0.25, 0.5, 0.75, 1.0):
        x = h[min(len(h) - 1, int(np.ceil(s * n)))]
        print('   %3d%%' % (100 * s), {k: '%.1e' % v if not isinstance(v, (list, int)) else ['%.1e' % w for w in v] if isinstance(v, list) else v for k, v in x.items()})
    save(tag)

def cbk(tag):

    def cb(k, U, p):
        q = rec(tag, U, p, k, k)
        return q['true'] < 1e-10
    return cb

def pieces(tag, U):
    lv_ = np.array([k for k, x in S.leaf])
    sz = S.piv[:, 0] / (S.h0 / 2.0 ** lv_) ** 3
    r = np.abs(pj(B @ U) - G)
    g = nr(G, axis=0)
    own = Y.aB @ abs(U) + abs(G)
    q = (r / np.where(own > 0, own, 1)).max(1).reshape(-1, 4)
    a_ = (r / g).max(1).reshape(-1, 4).max(1)
    aB_ = Y.aB.tocsr()
    big = aB_.max(1).toarray().ravel()
    e_ = r[::4].max(1) / big[::4]
    t_ = np.abs(one[::4])
    R1 = sp.diags(t_) @ B.tocsr()[::4]
    net = np.abs(np.asarray(R1.sum(0)).ravel())
    nt_ = np.array([net[R1.indices[R1.indptr[i]:R1.indptr[i + 1]]].max(initial=0) for i in range(len(sz))]) / (t_ * big[::4])
    o = np.argsort(sz)[:6]
    w = np.argsort(-q.max(1))[:4]
    v = np.argsort(-a_)[:4]
    f = lambda i: dict(leaf=int(i), size=float(sz[i]), over_load=float(a_[i]), own_terms_row1=float(q[i, 0]), own_terms_all=float(q[i].max()), row1_over_entry=float(e_[i]), net_over_entry=float(nt_[i]))
    res['pieces_' + tag] = dict(smallest=[f(i) for i in o], worst_own=[f(i) for i in w], worst_load=[f(i) for i in v], total=float((nr(r, axis=0) / g).max()), median_own=float(np.median(q.max(1))))
    print(tag, json.dumps(res['pieces_' + tag]))
if 'pieces' in do:
    pieces('start', Ug)
    pieces('one_pass', tree(G))
    pieces('end', Us)
    save('pieces')
if 'bcg' in do:
    U_, _, _ = bcg(F, Ug, a.steps, 1e-12, True, cbk('bcg'))
    show('bcg')
    putback('bcg', U_, len(res['bcg']) - 1) if 'back' in do else None
if 'cg' in do:
    bcg(F, Ug, a.steps, 1e-12, False, cbk('cg'))
    show('cg')
if 'frame' in do:
    res['frame'] = []
    for bl in (True, False):
        for k in (3, 6):
            U, _, _ = bcg(F, Ug, k, 0, bl)
            V, _, _ = bcg(F @ rot, Ug @ rot, k, 0, bl)
            D1 = E(U)
            V = V @ rot.T
            res['frame'].append(dict(block=bl, k=k, diff_over_err=float(nr(E(V) - D1) / nr(D1 - Ds))))
            print('frame', res['frame'][-1])
if 'sweep' in do:
    U = Ug
    for k in range(a.steps + 1):
        rr = F - K(U)
        p = pj(treeT(rr))
        q = rec('sweep', U, p, k, k)
        if q['true'] < 1e-10 or k == a.steps:
            break
        U = U + mg.cyclec(M, rr - Bt @ p)
    show('sweep')
if 'white' in do:
    for sd in (1, 2):
        g_ = np.random.default_rng(sd)
        zu = g_.standard_normal(Lf.n)
        zp = S.proj(g_.standard_normal(len(one)))
        Fw = (K(zu) + Bt @ zp)[:, None]
        Gw = S.proj(B @ zu)[:, None]
        U0 = start(Gw)
        h = []
        ek = nr(Dk @ zu)

        def cb(k, U, p):
            h.append([k, float(true(U, p, Fw, Gw)[0]), float(scaled(U, p, Fw, Gw)[0]), float(nr(Dk @ (U[:, 0] - zu)) / ek), float(nr(pj(B @ U) - Gw) / nr(Gw))])
            return h[-1][1] < 1e-09
        bcg(Fw, U0, a.steps, 1e-14, False, cb)
        res['white%d' % sd] = h
        print('white', sd, 'count', next((x[0] for x in h if x[1] < 1e-08), None), h[::6], h[-1], flush=True)
        save()
if 'ritz' in do:
    for sd in (1, 2):
        zu = np.random.default_rng(10 + sd).standard_normal(Lf.n) / np.sqrt(Lf.kdiag)
        f = K(zu)
        x = 0 * zu
        al, be = ([], [])
        q = None
        rz0 = None
        for k in range(a.steps + 10):
            r_ = f - K(x)
            r_ = r_ - Bt @ pj(treeT(r_))
            z = mg.cyclec(M, r_)
            rz = r_ @ z
            rz0 = rz0 or rz
            if rz < 1e-14 * rz0:
                break
            if q is None:
                q = z
            else:
                be.append(rz / old)
                q = z + be[-1] * q
            al.append(rz / nr(Dk @ q) ** 2)
            x = x + al[-1] * q
            old = rz
        n = len(al)
        J = np.diag([1 / al[i] + (be[i - 1] / al[i - 1] if i else 0) for i in range(n)]) + sum((np.diag([np.sqrt(be[i]) / al[i] for i in range(n - 1)], j) for j in (1, -1)))
        ev, V = np.linalg.eigh(J)
        w = V[0] ** 2
        res['ritz%d' % sd] = dict(ev=ev.tolist(), weight=w.tolist(), al=[float(v) for v in al], be=[float(v) for v in be], rz=float(rz / rz0), steps=n)
        print('ritz', sd, 'low', ev[:4], 'weights', w[:4], 'top', ev[-1], 'steps', n, 'count', rz / rz0, flush=True)
        save()
save('done')

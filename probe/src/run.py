"""static solves with film functions beside the unchanged solver, all variants from one factorisation.

variants (velocity | rows):  a  unchanged;  ar  a + film rows;  b  film lift, flux free, film rows;  c  b without film rows;
d  a + the free functions (film lift - old lift) and the flux function + film rows;  dn  d without film rows;
x, xd  b and d with a planted wrong blend (quintic);  m, md  b and d with the film pressures moved along the body by OFF.
la  the film lift alone with its best flux (no lattice)."""
import sys, json, time, traceback, numpy as np, scipy.sparse as sp
import model as M, space as SP, geo as G, pbox, filmlift as FL
from solve import System, rowdiag
from front import cell_elements, cell_centres

OPT = {**M.OPT, 'K_max': 0, 'rho': 6.4, 'pad': 1, 'off': .05, 'quint': 1, 'check': 0, 'inner': 0, 'see': 6.}


def solve(case, pose, **kw):
    opt = {**OPT, **kw}; t0 = time.time(); SP.WAY, SP.ARM, SP.ZERO, SP.FILMQ, SP.HOOK = (4, 3, 1), 'B0', 1, 1, None
    s = M.Scene(case, pose, opt); g = s.geom(); n = opt['pad']; C = s.cells(ext=(s.lo - n, s.hi + n)); tr = SP.Tree(C, opt['h'])
    films = FL.Films(s, g); SP.SEE = [np.concatenate([q.Me for q in films.ring]), opt['see'] * np.concatenate([np.r_[l, l[-1]] for l in (np.diff(q.s) for q in films.ring)])]
    X, W, leaf, mat, F = SP.quadrature(tr, g, opt['qtol'], int(opt['ng'])); o = s.ops(tr, g, X, W, leaf, mat, F); X, W = o.X, o.W
    B, m, pb = M.o_rows(s, tr, g, o, np.zeros(len(W), int)); n2 = 2 * tr.n; B = B.tocsr()
    nr, n0 = s.nr, o.nU; B0, BU = B[:, :n2], B[:, n2:].toarray(); t1 = time.time(); rec = {}
    U, D = films.lift(X); T, dT = [o.T, U], [o.dT, D]
    if opt['quint']: U, D = films.lift(X, 'quintic'); T.append(U); dT.append(D)
    o.T, o.dT = np.concatenate(T, 2), np.concatenate(dT, 3); nU = o.nU = o.T.shape[2]
    B = sp.hstack([B0, sp.csr_matrix(np.c_[BU, np.zeros((len(BU), nU - n0))])], format='csr')
    for j0 in range(n0, nU, 4 * nr):                                     # flux constants set by the lift's own energy (same span, less rounding)
        w_ = np.sqrt(W)[:, None]; sy = np.array([[1., 0, 0, 0], [0, .5, .5, 0], [0, .5, .5, 0], [0, 0, 0, 1.]]); q = np.einsum('ab,qbl->qal', sy, o.dT[:, :, :, j0:j0 + 4 * nr].reshape(len(W), 4, -1)); q = (q * w_[:, None]).reshape(-1, 4 * nr)
        fx_ = [4 * i + 3 for i in range(nr)]; mo_ = [i for i in range(4 * nr) if i % 4 < 3]; al = -np.linalg.lstsq(q[:, fx_] / (z := np.sqrt((q[:, fx_] ** 2).sum(0))), q[:, mo_], rcond=None)[0] / z[:, None]
        for a_ in (o.T, o.dT): a_[..., [j0 + i for i in mo_]] += a_[..., [j0 + i for i in fx_]] @ al
        rec.setdefault('const', []).append(float(abs(al).max()))
    mu = np.full(len(W), opt['mu']); raw = np.einsum('q,qak,qal->kl', W, o.dT.reshape(len(W), 4, nU), np.einsum('ab,qbl->qal', M.FL, o.dT.reshape(len(W), 4, nU)))
    # film pressures without their part in the rows 1, x, y of each piece, orthonormal body by body
    qi, ri, bas, nrow = o.r; P = [films.pressure(X)] + ([films.pressure(X, opt['off'])] if opt['off'] else []); P = np.concatenate(P, 1)
    P = P[qi]; w = W[qi]; b_ = bas / np.sqrt(np.stack([np.bincount(ri, w * b * b, nrow) for b in bas]))[:, ri]
    b_ = np.nan_to_num(b_); Gm = np.stack([[np.bincount(ri, w * b * c, nrow) for c in b_] for b in b_]).transpose(2, 0, 1); iG = np.linalg.pinv(Gm, rcond=1e-13, hermitian=True)
    size = np.sqrt((w[:, None] * P * P).sum(0))
    for _ in range(2):
        q = np.stack([[np.bincount(ri, w * b * P[:, k], nrow) for k in range(P.shape[1])] for b in b_]); q = np.einsum('rab,bkr->akr', iG, q); P = P - sum(b_[a][:, None] * q[a].T[ri] for a in range(3))
    left = np.sqrt((w[:, None] * P * P).sum(0)); rec['film_row_left'] = (left / np.maximum(size, 1e-300)).tolist(); diag = []
    for j in range(0, P.shape[1], 4 * nr):
        Q, R = np.linalg.qr(np.sqrt(w)[:, None] * P[:, j:j + 4 * nr] / np.maximum(left[j:j + 4 * nr], 1e-300)); P[:, j:j + 4 * nr] = Q / np.sqrt(np.where(w > 0, w, 1))[:, None]; diag += abs(np.diag(R)).tolist()
    rec['film_row_pivot'] = diag; k = P.shape[1]; full = np.zeros((len(W), k)); full[qi] = P
    Cr = np.stack([o.tgrad(full[:, j, None, None] * np.eye(2)[None]) for j in range(k)], 1)      # (n2 + nU, k)
    Cr[n2 + n0:] = 0.                                                                            # film functions are free of divergence by construction
    el = cell_elements(o, 0 * W, M.dev(mu)); fr = np.ones(n2 + nU, bool); fr[n2:] = False
    Tm, m, rl = M.o_metric(B, m, rowdiag(el[0], n2 + nU), fr); B = Tm @ B
    S = System(None, B, m, free=fr, rows=el); S.xr = cell_centres(tr, leaf_of(o)); a0 = np.zeros((n2 + nU, nU)); a0[n2:] = np.eye(nU)
    o.V = None; t2 = time.time()
    al, pl = S.spd(np.zeros((B.shape[0], n0 - 1)), a0[:, :n0 - 1], None, r=opt['r'], stop=opt['stop'], rows=el); rec.update(steps_a=int(S.iters), stop_a=bool(S.ok), pivot=float(S.least))
    f = np.zeros((n2 + nU, nU + k)); f[:n2, nU:] = Cr[:n2]
    a, p = S.spd(np.zeros((B.shape[0], nU + k)), np.c_[a0, np.zeros((n2 + nU, k))], f, r=opt['r'], stop=opt['stop'], rows=el, unit=np.r_[np.zeros(nU), np.ones(k)])    # a film row has unit size, its multipliers are judged on that size
    rec.update(steps_all=int(S.iters), stop_all=bool(S.ok))
    K = -S.react[n2:, :nU]; K = .5 * (K + K.T); V, Z = Cr.T @ a[:, :nU], Cr.T @ a[:, nU:]; Z = .5 * (Z + Z.T)
    rec['row_schur'] = [float(z) for z in np.linalg.eigvalsh(Z[:4 * nr, :4 * nr])[[0, -1]]]
    e = np.eye(nU); old = e[:, :3 * nr]; mo = [4 * i + j for i in range(nr) for j in range(3)]; fx = [4 * i + 3 for i in range(nr)]; new, sf = e[:, n0:n0 + 4 * nr][:, mo], e[:, n0:n0 + 4 * nr][:, fx]
    rw, ro = np.arange(4 * nr), np.arange(4 * nr, k)
    def arm(fix, free, rows, K=K):
        Kt = K + V[rows].T @ np.linalg.solve(Z[np.ix_(rows, rows)], V[rows]) if len(rows) else K
        A = fix.T @ Kt @ fix
        if free is None: return A, None, None
        Fr = free.T @ Kt @ free; sc = 1 / np.sqrt(np.diag(free.T @ raw @ free)); q = np.linalg.solve(Fr * sc[:, None] * sc, sc[:, None] * (free.T @ Kt @ fix))
        return A - (sc[:, None] * (free.T @ Kt @ fix)).T @ q, sc[:, None] * q, float(np.linalg.eigvalsh((free.T @ K @ free) * sc[:, None] * sc)[0])
    df = lambda n, s_: np.c_[n - old, s_]; no = np.zeros(0, int); out = dict(a=arm(old, None, no), ar=arm(old, None, rw), b=arm(new, sf, rw), c=arm(new, sf, no), d=arm(old, df(new, sf), rw), dn=arm(old, df(new, sf), no), la=arm(new, sf, no, raw))
    if len(ro): out.update(m=arm(new, sf, ro), md=arm(old, df(new, sf), ro))
    if opt['quint']: h = e[:, n0 + 4 * nr:]; out.update(x=arm(h[:, mo], h[:, fx], rw), xd=arm(old, df(h[:, mo], h[:, fx]), rw), xl=arm(h[:, mo], h[:, fx], no, raw))
    Q = np.kron(np.eye(nr), np.block([[s.f.Q, np.zeros((2, 1))], [np.zeros((1, 2)), 1]])); R = {q: (Q @ v[0] @ Q.T) for q, v in out.items()}
    rec.update(R={q: v.tolist() for q, v in R.items()}, least_new={q: v[2] for q, v in out.items() if v[2] is not None}, mix=(-Q @ out['d'][1][:3 * nr] @ Q.T).tolist(), unknowns=int(len(S.i)), rows=int(len(S.k)), points=len(W), levels=int(tr.K), cells=len(tr.lev), ring_gap=[r.gmin for r in films.ring], ring_n=[len(r.s) for r in films.ring], seconds=[round(t1 - t0, 1), round(t2 - t1, 1), round(time.time() - t2, 1)])
    if opt['inner']:                                                     # d again, its free functions eliminated inside the factorisation (from square roots), not from the small matrix
        S.free(); o.V = np.zeros_like(o.Gx); c = df(new, sf); o.T, o.dT = np.concatenate([o.T[:, :, :n0], o.T @ c], 2), np.concatenate([o.dT[:, :, :, :n0], o.dT @ c], 3); nI = o.nU = o.T.shape[2]; Bi = sp.hstack([B[:, :n2 + n0], sp.csr_matrix(B[:, n2:] @ c)], format='csr')
        el = cell_elements(o, 0 * W, M.dev(mu)); fr = np.ones(n2 + nI, bool); fr[n2:n2 + n0] = False; S = System(None, Bi, m, free=fr, rows=el); S.xr = cell_centres(tr, leaf_of(o)); a0 = np.zeros((n2 + nI, n0 - 1)); a0[n2:n2 + n0 - 1] = np.eye(n0 - 1); q = n0 - 1; Ci = np.r_[Cr[:n2 + n0, rw], c.T @ Cr[n2:, rw]]
        f = np.zeros((n2 + nI, q + len(rw))); f[:, q:] = Ci; f[n2:n2 + n0] = 0; a, p = S.spd(np.zeros((B.shape[0], q + len(rw))), np.c_[a0, np.zeros((n2 + nI, len(rw)))], f, r=opt['r'], stop=opt['stop'], rows=el, unit=np.r_[np.zeros(q), np.ones(len(rw))])
        Ki = -S.react[n2:n2 + q, :q]; V_, Z_ = Ci.T @ a[:, :q], Ci.T @ a[:, q:]; Ki = .5 * (Ki + Ki.T) + V_.T @ np.linalg.solve(.5 * (Z_ + Z_.T), V_); rec['R']['di'] = (Q @ Ki @ Q.T).tolist(); R['di'] = np.array(rec['R']['di']); rec['inner'] = dict(steps=int(S.iters), stop=bool(S.ok), pivot=float(S.least))
    if opt['check']: rec['check'] = check(o, B, Cr, n2, nU, e, old, new, sf, df, rw, Q, S, opt)
    S.free(); import resource; rec['peak_GB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
    return R, rec


def leaf_of(o):
    lf = np.repeat(o.gl, np.diff(o.gp)); return lf[o.r[0]][np.unique(o.r[1], return_index=True)[1]]


def check(o, B, Cr, n2, nU, e, old, new, sf, df, rw, Q, S, opt):
    """variant b and d by one pivoted solve of the whole system, film rows included (nothing relaxed), one step of refinement"""
    import scipy.sparse.linalg as spl
    o.V = np.zeros_like(o.Gx); A = o.matrix(0 * o.W, M.dev(np.full(len(o.W), opt['mu']))).tocsr(); out = {}
    for name, fix, free in (('b', new, sf), ('d', old, df(new, sf))):
        E = sp.bmat([[sp.eye(n2), None], [None, sp.csr_matrix(free)]]).tocsr()[:, np.r_[S.i, n2 + np.arange(free.shape[1])]]; Fx = np.r_[np.zeros((n2, fix.shape[1])), fix]
        Ka, G_ = (E.T @ A @ E).tocsr(), sp.vstack([B, sp.csr_matrix(Cr[:, rw].T)]).tocsr(); Gf = (G_ @ E).tocsr(); d = 1 / np.sqrt(Ka.diagonal()); Gs = Gf @ sp.diags(d); gn = np.sqrt(np.asarray(Gs.multiply(Gs).sum(1)).ravel()); kp = gn > 1e-14; Gs = sp.diags(1 / gn[kp]) @ Gs[kp]
        Kk = sp.bmat([[sp.diags(d) @ Ka @ sp.diags(d), Gs.T], [Gs, None]]).tocsc(); rh = np.r_[-(d[:, None] * (E.T @ (A @ Fx))), -(G_ @ Fx)[kp] / gn[kp, None]]; lu = spl.splu(Kk); z = lu.solve(rh)
        for _ in range(3): z = z + lu.solve(rh - Kk @ z)
        u = Fx + E @ (d[:, None] * z[:len(d)]); R = u.T @ (A @ u); out[name] = (Q @ R @ Q.T).tolist(); out[name + '_res'] = float(abs(rh - Kk @ z).max() / abs(rh).max())
    return out


if __name__ == '__main__':
    import cases
    out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in cases.SETS[name]()[i::n]:
        t = time.time(); r = dict(j)
        try: r.update(solve(cases.build(j), tuple(j['pose']), **j['kw'])[1])
        except Exception as e_: r.update(error=repr(e_)[:200], tb=traceback.format_exc(limit=-3)[-500:])
        r['wall'] = round(time.time() - t, 1); open(out, 'a').write(json.dumps(r) + '\n')
        z = r.get('R', {}); print(j['tag'], j['kind'], j['gap'], j['kw'], {q: ['%.6g' % v[a][a] for a in (0, 1)] for q, v in z.items()}, *[r.get(q) for q in ('steps_a', 'steps_all', 'peak_GB', 'wall', 'error', 'tb')], flush=True)

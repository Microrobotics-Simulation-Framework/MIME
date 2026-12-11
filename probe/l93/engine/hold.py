"""hold: the nodal hold N (st81; cc81's THEORY_W81_CC section 6), one held set and its rows for every weight (N, the build; the
controls PIN and 'one'). E_hold = sigma sum_i w_i D_i |m_i - ubar(x_i)|^2, D = each role's own uncut M diagonal (K: DK, Mass:
DM; Stokes' storage is convex, so its convex part is all of it)."""
import time, sys  # noqa: F401
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree
from .core import *   # noqa: F401,F403
from .adjoint import *   # noqa: F401,F403
from .rt import JOB, put, EXACT, BCO   # noqa: F401
from .declared import S1381, BODY_R, BODY_RULES   # noqa: F401
from . import locate as L


STEP = 1.5 * S1381


def newton_q2(Xs, X, it=30):
    """lead84's Newton on the Q2 map from xi = 0, unclipped, with its verdict (engine.locate.newton): xi, res, conv, nit, dead,
    floor. ht85: the iterate clip at +-1.5 and nan_to_num are gone; a non-finite iterate or a singular J freezes the point."""
    return L.newton(m.shape27, Xs, X, np.zeros((len(X), 3)), it)


def rbox(G):
    """each R cell's box (lo, hi): its Bernstein net's (the cell lies in the net's convex hull), inflated by locate.pad. A folded
    outer cell's map is the Q2 map plus zeta (T - Q), zeta in [0, 1]: its box is widened by T - Q's range (T in the hull of the
    nine top nodes, Q in the hull of the Q2 top face's net)"""
    Xs = G.XR[G.vnR]; B = L.bern27(Xs); lo = B.min(1); hi = B.max(1)
    if getattr(G, 'rim', 'q2') == 'fold':
        fw = getattr(G, 'foldw', None)
        oc = np.nonzero(G.cl == G.Kf - 1)[0] if fw is None else np.nonzero(G.folded)[0]; top = np.array([9 * i + 3 * j + 2 for i in range(3) for j in range(3)])
        lo_t, hi_t = _fold_tq(Xs[oc][:, top].reshape(-1, 3, 3, 3), B[oc][:, top].reshape(-1, 3, 3, 3))
        if fw is None:
            lo[oc] += np.minimum(0.0, lo_t); hi[oc] += np.maximum(0.0, hi_t)
        else:                                       # seam3d-h2: + c_b (T - Q)_bottom + c_t (T - Q)_top, c's range by fold.coef_range
            from . import fold as _fold
            bot = top - 2; clo, chi = _fold.coef_range(fw[0][oc], fw[1][oc])
            lo_b, hi_b = _fold_tq(Xs[oc][:, bot].reshape(-1, 3, 3, 3), B[oc][:, bot].reshape(-1, 3, 3, 3))
            for i_, (l_, h_) in ((0, (lo_b, hi_b)), (1, (lo_t, hi_t))):
                pr = [s_[:, i_, None] * v for s_ in (clo, chi) for v in (l_, h_)]; lo[oc] += np.min(pr, 0); hi[oc] += np.max(pr, 0)
    p = L.pad(lo, hi)
    return lo - p, hi + p


def _half(b, ax):
    """de Casteljau at 1/2 of a quadratic Bernstein net along axis ax: (left, right)"""
    b0, b1, b2 = (np.take(b, i, axis=ax) for i in range(3)); m_ = (b0 + 2 * b1 + b2) / 4
    return np.stack([b0, (b0 + b1) / 2, m_], ax), np.stack([m_, (b1 + b2) / 2, b2], ax)


def _fold_tq(Xt, Qb):
    """bounds (lo, hi) of T - Q over the top of each folded cell: Xt (n, 3, 3, 3) the nine top nodes (i, j, xyz), Qb the Q2 top
    face's Bernstein net. On each quarter of the top lattice, T - Q = -(Q - B) - (B - T), B the corners' bilinear: Q - B by its
    Bernstein net (B degree-elevated), |B - T| <= |twist| / 4 (T is B's two-triangle split)"""
    lo = np.full((len(Xt), 3), np.inf); hi = np.full((len(Xt), 3), -np.inf)
    for qa, Qa in enumerate(_half(Qb, 1)):
        for qb, Qq in enumerate(_half(Qa, 2)):
            c00, c10, c01, c11 = Xt[:, qa, qb], Xt[:, qa + 1, qb], Xt[:, qa, qb + 1], Xt[:, qa + 1, qb + 1]
            Bq = np.stack([np.stack([c00, (c00 + c01) / 2, c01], 1), np.stack([(c00 + c10) / 2, (c00 + c10 + c01 + c11) / 4, (c01 + c11) / 2], 1),
                           np.stack([c10, (c10 + c11) / 2, c11], 1)], 1)
            d = (Qq - Bq).reshape(-1, 9, 3); tw = np.abs(c00 - c10 - c01 + c11) / 4
            lo = np.minimum(lo, -d.max(1) - tw); hi = np.maximum(hi, -d.min(1) + tw)
    return lo, hi


def rlocate(G, P, k=48, noverdict=None):
    """R's locate (ht85): the R cell holding each point, its reference coordinates and a verdict (engine.locate). Candidates are
    the cells whose box holds the point: the k nearest by centre first, in lead84's order, then every other such cell, nearest
    first (no cap). A candidate takes the point if its Newton converged with |xi|inf <= 1 + TIE; one that did not (no
    convergence, or a root outside the cell) gets the exclusion, then restarts (engine.locate.rescue). noverdict: cells whose Newton
    still runs (lead84's first-taken order) but whose verdict does not count (the fold's outer cells: Q2 is not their map).
    Returns cell, xi, res and V: verdict (in / out / open), the first open cell and its residual, the best cell, counts"""
    n = len(P); cell = -np.ones(n, int); xi = np.zeros((n, 3)); res = np.full(n, np.inf); T = L.Tally(n)
    if not n:
        return cell, xi, res, vrec(T, cell)
    lo, hi = rbox(G); cen = G.XR[G.vnR[:, 13]]; nc = len(G.fc); skip = np.zeros(nc, bool) if noverdict is None else noverdict
    _, nb = cKDTree(cen).query(P, k=min(k, nc)); nb = np.asarray(nb).reshape(n, -1)
    okb = ((P[:, None, :] >= lo[nb]) & (P[:, None, :] <= hi[nb])).all(2)

    def run(idx, cc):
        x_, rs, cv, nit, dead, fl = newton_q2(G.XR[G.vnR[cc]], P[idx])
        tk = cv & (np.abs(x_).max(1) <= 1 + L.TIE)
        for j in np.nonzero(~tk & ~skip[cc])[0]:                      # a box that holds the point but did not take it: Newton from
            Xs = G.XR[G.vnR[cc[j]]]                                   # xi = 0 failed or found another root: the exclusion, then restarts
            st, x1, r1, n1, f1 = L.rescue(m.shape27, Xs, P[idx[j]], L.bern27(Xs[None])[0].reshape(3, 3, 3, 3),
                                          lambda z: np.abs(z).max() <= 1 + L.TIE)
            T.rescued[st] += 1; T.rescued['out_root'] += int(st == L.OUT and np.isfinite(r1))
            if st == L.IN:
                tk[j] = True; x_[j] = x1; cv[j] = True; rs[j] = r1; nit[j] = n1; fl[j] = f1
            elif st == L.OUT and not cv[j]:
                cv[j] = True; rs[j] = r1; nit[j] = n1; fl[j] = f1          # (a pair converged outside from xi = 0 stays out when restarts fail)
        cell[idx[tk]] = cc[tk]; xi[idx[tk]] = x_[tk]; res[idx[tk]] = rs[tk]
        v = ~skip[cc]; T.add(idx[v], cc[v], rs[v], cv[v], nit[v], fl[v], tk[v])
    for r in range(nb.shape[1]):
        todo = np.nonzero((cell < 0) & okb[:, r])[0]
        if len(todo):
            run(todo, nb[todo, r])
    left = np.nonzero(cell < 0)[0]
    if len(left):                                                   # beyond the k nearest: every other box that holds the point
        ib = L.in_box(lo, hi, P[left]); ib[np.arange(len(left))[:, None], nb[left]] = False
        ext = [np.nonzero(b)[0] for b in ib]
        ext = [e[np.argsort(np.linalg.norm(cen[e] - P[i], axis=1), kind='stable')] for e, i in zip(ext, left)]
        T.beyond = int(sum(len(e) for e in ext))
        for r in range(max((len(e) for e in ext), default=0)):
            sel = np.array([j for j, e in enumerate(ext) if len(e) > r and cell[left[j]] < 0], int)
            if len(sel):
                run(left[sel], np.array([ext[j][r] for j in sel], int))
    return cell, xi, res, vrec(T, cell)


def _vsum(V):
    """a verdict record's counts and costs (no per-point arrays), for a hold's info"""
    return None if V is None else {k_: v for k_, v in V.items() if not isinstance(v, (np.ndarray, list))}


def vrec(T, cell):
    """a locate's verdict record: per point (verdict, first open cell and residual, best cell and residual, candidates tried)
    and the counts"""
    v = T.verdict(cell)
    return dict(verdict=v, cell=np.asarray(cell), ocell=T.ocell, ores=T.ores, bcell=T.bcell, bres=T.bres, tried=T.tried, nopen=T.nopen,
                counts={c: int((v == c).sum()) for c in (L.IN, L.OUT, L.OPEN)}, beyond=getattr(T, 'beyond', 0), rescued=dict(T.rescued), **T.stats())


def mtheta(G):
    """theta_i: read volume of node i's support over the support's whole volume (cut: vout; whole outside: the cell; hidden: 0)"""
    M = G.M; vol = M.vol if getattr(M, 'kind', 'hex') == 'tet' else np.prod(M.hi - M.lo, axis=1); rv = np.where(G.status == 0, vol, 0.0)   # r2t: tet volumes
    for e in G.mu:
        rv[e] = G.vout[e]
    num = np.zeros(M.nn); den = np.zeros(M.nn)
    np.add.at(num, M.vn, np.broadcast_to(rv[:, None], M.vn.shape)); np.add.at(den, M.vn, np.broadcast_to(vol[:, None], M.vn.shape))
    return num / den


_DT = {}


def dtab(M, b, mco, form=None):
    """D: the diagonals of K and Mass assembled on M alone with every cell whole; per dof (3 node + component); K's in the viscous form"""
    cL, cT, cD = viscous(b, form); key = (id(M), (cL, cT, cD), float(mco))       # eng83: was keyed by nothing (one mesh a process)
    if key not in _DT:
        dP = np.zeros((3, M.nn)); dm = np.zeros(M.nn)
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: the whole tetrahedra's diagonals (m84's tables)
            WT = M.whole_tabs()
            for k in range(3):
                np.add.at(dP[k], M.vn, np.diagonal(WT['I'][k][k], axis1=1, axis2=2))
            np.add.at(dm, M.vn, np.diagonal(WT['Mm'], axis1=1, axis2=2) * mco)
        for e in range(M.ne if getattr(M, 'kind', 'hex') != 'tet' else 0):
            I, Mm, _, _ = mcell_tab_whole(M.hi[e] - M.lo[e])
            for k in range(3):
                np.add.at(dP[k], M.vn[e], np.diag(I[k][k]))
            np.add.at(dm, M.vn[e], np.diag(Mm) * mco)
        _DT[key] = (M, (np.stack([cL * dP.sum(0) + (cT + cD) * dP[k] for k in range(3)], 1).ravel(), np.repeat(dm, 3)))
    return _DT[key][1]


def hold_rows(G, b, mco, pin=False, form=None):
    """the build's held set: w = (1 - 2 theta)_+^2 (N, clip 0.5), off the walls; pin: st81's PIN control (row e_i, target 0)"""
    th = mtheta(G); w = np.clip(1 - 2 * th, 0, None) ** 2
    return _hold_w(G, b, mco, w, th, pin=pin, form=form)


def hmat(h, wv, sig):
    return (h['C3'].T @ sp.diags(sig * wv) @ h['C3']).tocsr()


def hrhs(h, wv, sig, ufun):
    """the hold's data term C3^T (sigma w D u_b): body rows carry u_b(x_i); rows targeting R, and PIN, carry 0"""
    if h['pin'] or ufun is None or not h['body'].any():
        return np.zeros(h['C3'].shape[1])
    ub = np.zeros((len(h['hn']), 3)); ub[h['body']] = ufun(h['X'][h['body']]); return h['C3'].T @ (sig * wv * ub.ravel())


def uex_h(X, c0, k=0.5):
    """grad phi, phi = sinh(k x) cos(k y) + sinh(k z) cos(k x): harmonic, divergence-free, an exact solution of K's operator"""
    x, y, z = (X - c0).T
    return np.stack([k * np.cosh(k * x) * np.cos(k * y) - k * np.sinh(k * z) * np.sin(k * x), -k * np.sinh(k * x) * np.sin(k * y),
                     k * np.cosh(k * z) * np.cos(k * x)], 1)


def sym(A, f):
    A = A[f][:, f].tocsr(); return ((A + A.T) * 0.5).tocsr()


def spec2(Af, cl=None, jacobi=True, sa=True, nvec=12):
    """tl81's spectrum, with the 12 lowest eigenvectors' shares by class kept"""
    r = {}; t1 = time.time(); ps, Ku, fi = m.factor_pardiso(Af, True)
    r.update(n=int(Af.shape[0]), npos=fi['npos'], nneg=fi['nneg'], perturbed=fi['perturbed'])
    if fi['perturbed'] == 0:
        op = spl.LinearOperator(Af.shape, matvec=lambda v: ps.solve(Ku, v))
        w, V = spl.eigsh(Af, k=20, sigma=0.0, which='LM', OPinv=op, tol=1e-10); o = np.argsort(w); w, V = w[o], V[:, o]
        r['near0'] = [float(x) for x in w]
        if cl is not None:
            r['shares'] = [{k: round(float((V[ix, i] ** 2).sum()), 4) for k, ix in cl.items()} for i in range(nvec)]
    ps.free_memory(everything=True); del Ku
    r['lmax'] = lmax = float(spl.eigsh(Af, k=1, which='LA', tol=1e-6, return_eigenvectors=False)[0])
    if sa:
        try:
            t2 = time.time(); wl = spl.eigsh(Af, k=1, which='SA', tol=1e-8, maxiter=int(JOB.get('sa_maxiter', 150)), ncv=40, return_eigenvectors=False)
            r['least'] = float(wl[0]); r['least_conv'] = True; r['t_sa'] = round(time.time() - t2, 1)
        except spl.ArpackNoConvergence as e:
            r['least_conv'] = False; r['least_partial'] = [float(x) for x in e.eigenvalues]
    cand = ([r['least']] if r.get('least_conv') else []) + r.get('near0', [])[:1]
    r['min_rel'] = float(min(cand) / lmax) if cand else None
    r['kill'] = bool((r['min_rel'] is not None and r['min_rel'] < -1e-10) or (fi['nneg'] > 0 and fi['perturbed'] == 0))
    if jacobi:
        dj = 1 / np.sqrt(np.abs(Af.diagonal())); Aj = (sp.diags(dj) @ Af @ sp.diags(dj)).tocsr(); Aj = ((Aj + Aj.T) * 0.5).tocsr()
        ps, Ku, fi2 = m.factor_pardiso(Aj, True)
        if fi2['perturbed'] == 0:
            op = spl.LinearOperator(Aj.shape, matvec=lambda v: ps.solve(Ku, v))
            wj = np.sort(spl.eigsh(Aj, k=20, sigma=0.0, which='LM', OPinv=op, tol=1e-10, return_eigenvectors=False))
            r['jac_near0'] = [float(x) for x in wj[:6]]; r['jac_n_below_1e-6'] = int((wj < 1e-6).sum())
        r['jac_nneg'] = fi2['nneg']; r['jac_perturbed'] = fi2['perturbed']; ps.free_memory(everything=True)
        r['jac_lmax'] = float(spl.eigsh(Aj, k=1, which='LA', tol=1e-6, return_eigenvectors=False)[0])
        if r.get('jac_near0'):
            r['cond_jac'] = r['jac_lmax'] / r['jac_near0'][0]
    if r.get('near0'):
        r['cond'] = lmax / r['near0'][0]
    r['t'] = round(time.time() - t1, 1)
    return r


def share_cls(G, h, f):
    M = G.M; nM = M.nn; held = np.zeros(G.nsc, bool); held[h['hn']] = True; dead = np.r_[h['th'] == 0, np.zeros(G.nR, bool)]
    isM = np.r_[np.ones(nM, bool), np.zeros(G.nR, bool)]
    c = dict(M_dead=held & dead, M_heldread=held & ~dead, M_other=isM & ~held, R_rimlayer=~isM & np.r_[np.zeros(nM, bool), G.layR >= G.nl - 2],
             R_other=~isM & np.r_[np.zeros(nM, bool), G.layR < G.nl - 2])
    return {k: np.repeat(v, 3)[f] for k, v in c.items()}


def would_drop(G):
    M = G.M; vb = (lambda e: M.vol[e]) if getattr(M, 'kind', 'hex') == 'tet' else (lambda e: np.prod(M.hi[e] - M.lo[e]))   # r2t
    return int(sum(1 for e in G.mu if G.vout[e] <= 1e-14 * vb(e) or G.vout[e] >= (1 - 1e-13) * vb(e)))


def k3_hold(G, A, h, sig, cls):
    K = A['K']; H = hmat(h, h['wK'], sig); Kt = (K + H).tocsr(); fr = ~A['dir']; out = {}
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, 'HY', kind); f = hrhs(h, h['wK'], sig, lambda X: fld(kind, X, G.c))
        rh = H @ z - f; s = abs(Kt) @ np.abs(z) + np.abs(f); q = fr & (s > 0)
        out[kind] = dict(hold_own=float((np.abs(rh[q]) / s[q]).max()), total=cstat(K @ z + rh, s, fr, cls))
    put(stage='K3_hold', pin=h['pin'], sigma=sig, rows=out, ok=True)


def k4_hold(G, A, h, sig, Bm, mco, bco):
    """(P*) with Mass's hold: the hold's own residual H_M e_x - f on the input scale (Mass, the hold, f and c B^T p)"""
    Rq, rq, o1, o2, o3, nr = layout(G); px = np.zeros(nr); px[:o1] = G.M.X[G.M.qn][:, 0] - G.c[0]; px[o2:o3] = G.XR[Rq][:, 0] - G.c[0]
    one = np.tile([1.0, 0, 0], G.nsc); Hm = hmat(h, h['wM'], sig); f = hrhs(h, h['wM'], sig, lambda X: np.tile([1.0, 0, 0], (len(X), 1)))
    rh = Hm @ one - f; s = abs(A['Mass'] + Hm) @ one + np.abs(f) + (mco / bco) * (abs(Bm).T @ np.abs(px))
    sel = ~A['dir'] & (np.arange(3 * G.nsc) % 3 == 0) & (s > 0)
    put(stage='K4_hold', pin=h['pin'], sigma=sig, hold_own=float((np.abs(rh[sel]) / s[sel]).max()), ok=True)


def hold2(G, b, mco, mode='N', clip=0.5, form=None):
    """hold_rows with the weight as a parameter: N: w = (1 - theta/clip)_+^2 (clip 0.5 is the build); one: w = 1 on every M node
    in H or the body (the SG gauge, P2's control). Rows, targets and the no-target check are hold_rows' own."""
    M = G.M; th = mtheta(G)
    if mode == 'N':
        w = np.clip(1 - th / clip, 0, None) ** 2
    else:
        w = inside_H(G, M.X).astype(float)                                # onebody: inside_H holds c; the body lies in H
    h = _hold_w(G, b, mco, w, th, form=form)
    h['info'].update(mode=mode, clip=clip)
    return h


def body_rule(G):
    """the build's body rule (onebody): 'skin' (R's skin, the one description; the default) or the named control 'sphere'
    (declared.check_body raises Breach on an unnamed departure)"""
    from .declared import check_body
    check_body(G); return getattr(G, 'body_rule', 'skin')


def body_targets(G, X, cell, inH, rule='skin', arm='newton'):
    """onebody (wave 84): which held nodes R's locate put in no cell target the body's data.
    'skin' (the build): the node is in H and inside R's Q2 skin, the body's one description (the map R's cells use): seam.inside_skin
    on the 'newton' locate (the node's ray from c against the skin face it crosses), locx.inside_skin_exact on 'exact' (winding).
    'sphere' (the control CTL_two_descriptions: v0.6's rule): r < BODY_R, the exact sphere, beside R's skin as R's cells mesh it; a
    node between the two surfaces then has no target (r2t's N1: 164 in 17,500 poses).
    Returns body (bool a node), SV (the skin test's verdict record; None for 'sphere') and u (the nodes the skin test read)"""
    body = np.zeros(len(X), bool); SV = None; u = np.zeros(0, int)
    if rule == 'sphere':
        body = (cell < 0) & (np.linalg.norm(X - G.c, axis=1) < BODY_R)
    elif rule == 'skin':
        u = np.nonzero((cell < 0) & inH)[0]
        if len(u):
            if arm == 'exact':
                from .locx import inside_skin_exact as _skin
            else:
                from .seam import inside_skin as _skin
            body[u], SV = _skin(G, X[u])
    else:
        raise ValueError('body rule %r: one of %r' % (rule, BODY_RULES))
    return body, SV, u


def _hold_w(G, b, mco, w, th, pin=False, form=None):
    """the held set (w > 0, off the walls) and its rows: C3 (3 nh x 3 nsc), row e_i - r_i per component (pin: e_i, target 0);
    wK, wM = w D per row, each role's own uncut diagonal. Targets: R's field at x_i (x_i in H, located in R), the body's data (in H,
    not in R, inside R's skin: body_targets, the one description); else an error. One body for st81's hold_rows and r1c's hold2
    (their bodies were the same; info is the union)."""
    M = G.M; nM = M.nn
    hn = np.nonzero((w > 0) & ~M.wall)[0]; X = M.X[hn]; nh = len(hn)
    rr = np.linalg.norm(X - G.c, axis=1); rule = body_rule(G)
    inH = inside_H(G, X) if nh else np.zeros(0, bool)                 # onebody: inside_H holds c (r = 0); the body lies in H
    cell = -np.ones(nh, int); xi = np.zeros((nh, 3)); res = np.full(nh, np.inf); q = np.nonzero(inH)[0]
    fold = getattr(G, 'rim', 'q2') == 'fold'
    if fold:
        from . import fold as _fold
    arm = getattr(G, 'locate', 'newton')                              # ht85: 'exact' is the arm (engine.locx: the face test)
    if arm == 'exact':
        from . import locx as _lx
    LV = SV = None
    if len(q):
        cell[q], xi[q], res[q], LV = (_lx.rlocate_exact if arm == 'exact' else _fold.rlocate_fold if fold else rlocate)(G, X[q])
    body, SV, u = body_targets(G, X, cell, inH, rule, arm)
    err = (cell < 0) & ~body
    vR = np.full(nh, 'notH'); oc_ = -np.ones(nh, int); or_ = np.full(nh, np.nan); bc_ = -np.ones(nh, int); br_ = np.full(nh, np.inf)
    if LV is not None:
        vR[q] = LV['verdict']; oc_[q] = LV['ocell']; or_[q] = LV['ores']; bc_[q] = LV['bcell']; br_[q] = LV['bres']
    vS = np.full(nh, '', dtype='<U4'); vS[u] = SV['verdict'] if SV is not None else ''
    undec = body & (vR == L.OPEN)                                      # ht85: the body rule takes it, but an R cell's Newton is open
    if not pin and (err | undec).any():                                # ht85: the hold's verdict: a target for every node, or a loud stop
        rows = [dict(node=int(hn[i]), X=[float(v) for v in X[i]], r=float(rr[i]), verdict_R=str(vR[i]), verdict_skin=str(vS[i]),
                     cell=int(oc_[i] if oc_[i] >= 0 else bc_[i]), res=float(or_[i] if oc_[i] >= 0 else br_[i]),
                     why='R open, the body rule takes it' if undec[i] else 'not in R, not the body') for i in np.nonzero(err | undec)[0]]
        raise L.LocateStop('hold (%s locate, body %s): %d held node(s) without a target: %s' % (arm, rule, len(rows), '; '.join(
            'node %(node)d X %(X)s r %(r).6f R %(verdict_R)s skin %(verdict_skin)s cell %(cell)d res %(res).3e (%(why)s)' % w for w in rows)), rows)
    R_, C_, V_ = [], [], []; loc = np.nonzero(cell >= 0)[0]
    N = ((_fold.rhats(G, cell[loc], xi[loc]) if fold else m.shape27(xi[loc])[0]) if len(loc) else None)
    for k in range(3):
        R_.append(3 * np.arange(nh) + k); C_.append(3 * hn + k); V_.append(np.ones(nh))
        if not pin and len(loc):
            R_.append(np.repeat(3 * loc + k, 27)); C_.append((3 * (nM + G.ridx[G.vnR[cell[loc]]]) + k).ravel()); V_.append(-N.ravel())
    C3 = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(3 * nh, 3 * G.nsc))
    DK, DM = dtab(M, b, mco, form); i3 = (3 * hn[:, None] + np.arange(3)).ravel(); wr = np.repeat(w[hn], 3)
    rsk = np.linalg.norm(G.XR[G.rn][G.layR == 0] - G.c, axis=1)
    info = dict(pin=pin, n_held=nh, n_dead=int((th[hn] == 0).sum()), n_read=int((th[hn] > 0).sum()), n_th_ge_half=int((th[hn] >= 0.5).sum()),
                n_inH=int(inH.sum()), n_located=int(len(loc)), n_body=int(body.sum()), n_err=int(err.sum()), n_w_outside_H=int((~inH).sum()),
                loc_res_max=float(res[loc].max()) if len(loc) else None, body_r_max=float(rr[body].max()) if body.any() else None,
                body_rule=rule, n_body_r_ge_1=int((body & (rr >= BODY_R)).sum()), n_located_r_lt_1=int(((cell >= 0) & (rr < BODY_R)).sum()),
                skin_r=[float(rsk.min()), float(rsk.max())], theta_max_held=float(th[hn].max()) if nh else None,
                w_min_held=float(w[hn].min()) if nh else None, err_X=[[float(v) for v in x] for x in X[err][:5]],
                locate=dict(arm=arm, R=_vsum(LV), skin=_vsum(SV)))
    return dict(C3=C3, wK=wr * DK[i3], wM=wr * DM[i3], hn=hn, X=X, body=body, pin=pin, th=th, w=w, info=info)

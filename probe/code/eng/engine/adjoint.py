"""adjoint: the adjoint constraint form (pa81): Q1 rows -Q_s[grad q . u] + boundary terms, P0 rows copied from the divergence
form; K4 (P) and (P*) by class; the pressure mass; the dense Schur complement; pa81's beta route (eigh of G: β_ref and the
harness control); beta_ref (M alone, R alone)."""
import time  # noqa: F401
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla
from scipy.spatial import cKDTree  # noqa: F401
import numpy.polynomial.legendre as npl_
from .core import *   # noqa: F401,F403
from .core import _CT   # noqa: F401
from .rt import JOB, put, EXACT, BCO   # noqa: F401


DL1 = np.array([[-0.5, 0, 0], [0.5, 0, 0]], float)


def gpts(n):
    gx, _ = npl_.leggauss(n); return np.array([[x, y, z] for x in gx for y in gx for z in gx])


def dQ1(xi):
    l = lambda t: np.stack([(1 - t) / 2, (1 + t) / 2], -1); dl = np.array([-0.5, 0.5]); n = len(xi)
    lx, ly, lz = l(xi[:, 0]), l(xi[:, 1]), l(xi[:, 2])
    return np.stack([np.einsum('a,pb,pc->pabc', dl, ly, lz).reshape(n, 8), np.einsum('pa,b,pc->pabc', lx, dl, lz).reshape(n, 8),
                     np.einsum('pa,pb,c->pabc', lx, ly, dl).reshape(n, 8)], -1)


def mmu(G, e, whole=False):
    h = G.M.hi[e] - G.M.lo[e]
    return (g.box_moments(h) if (whole or G.status[e] == 0) else G.mu[e]), h


def coo(nr, nc, R_, C_, V_):
    return sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(nr, nc)) if R_ else sp.csr_matrix((nr, nc))


def layout(G):
    M = G.M; Rq = np.unique(G.vnR[:, m.CORN]); rq = -np.ones(G.B.nn, int); rq[Rq] = np.arange(len(Rq))
    o1 = M.npv; o2 = o1 + getattr(M, 'np0', M.ne); o3 = o2 + len(Rq); return Rq, rq, o1, o2, o3, o3 + len(G.fc)   # r2t: tet M has no P0 rows


def invR(G, cells, X, it=25):
    """reference coordinates of points X in R cells (index into G.fc) by Newton on the Q2 map"""
    Xs = G.XR[G.vnR[cells]]; xi = np.zeros((len(X), 3))
    for _ in range(it):
        N, dN = m.shape27(xi); x = np.einsum('pn,pnk->pk', N, Xs); J = np.einsum('pnd,pnk->pkd', dN, Xs)
        xi = xi - np.linalg.solve(J, (x - X)[:, :, None])[:, :, 0]
    N, _ = m.shape27(xi); res = np.abs(np.einsum('pn,pnk->pk', N, Xs) - X).max() if len(X) else 0.0
    return xi, float(res)


def build_Badj(G, A, arm, bco, mco, Bdiv, ng=5, drop_mrim=False, p=None):
    """adjoint form, full row layout of build_B. P0 rows copied from the divergence form. If p (full pressure vector) is given,
    also returns rep: the (P*) residual part due to grad p_h != e_x at the storage points and p_R,h != x on the rim pieces"""
    M = G.M; nsc = G.nsc; nM = M.nn; nl = G.nl; Rq, rq, o1, o2, o3, nr = layout(G); nz = 3 * nsc
    R_, C_, V_ = [], [], []; rep = np.zeros(nz) if p is not None else None; diag = {}
    ar3 = np.arange(3); tet = getattr(M, 'kind', 'hex') == 'tet'
    if tet:                                                              # r2t: M's P1 rows on P2 tetrahedra (engine.mtet)
        from . import mtet as _mt
        for e in np.nonzero((G.status == 0) | (G.status == 1))[0]:        # M volume: -int_out d lambda_j . phi_a
            GQ = _mt.tab_cell(M, G, e)['GQ']; cols = (3 * M.vn[e][:, None] + ar3).ravel()
            R_.append(np.repeat(M.pn[e], 30)); C_.append(np.tile(cols, 4)); V_.append(-GQ.reshape(4, 30).ravel())
        for e, f in zip(*np.nonzero(M.wallface & ((G.status == 0) | (G.status == 1))[:, None])):   # M walls: int lambda_j phi_a n
            nA = -3 * M.vol[e] * M.gl[e, f]                                # outward normal x area of face f (m84's)
            F = _mt.FFAC[f][:, :, None] * nA[None, None, :]
            R_.append(np.repeat(M.pn[e], 30)); C_.append(np.tile((3 * M.vn[e][:, None] + ar3).ravel(), 4)); V_.append(F.ravel())
    for e in np.nonzero(((G.status == 0) | (G.status == 1)) & (not tet))[0]:   # M volume: -int_out dL_j . N_a
        mu, h = mmu(G, e); s_ = 2.0 / h
        GQ = np.stack([g.tens([g.ptab(DL1 if ax == k else g.L1, g.V1) for ax in range(3)], None, mu) * s_[k] for k in range(3)], 2)
        cols = (3 * M.vn[e][:, None] + ar3).ravel()
        R_.append(np.repeat(M.pn[e], 81)); C_.append(np.tile(cols, 8)); V_.append(-GQ.reshape(8, 81).ravel())
    w2 = np.outer(g.GL3w, g.GL3w).ravel() / 4; bd = [(M.xe[0], M.xe[-1]), (M.ye[0], M.ye[-1]), (M.ze[0], M.ze[-1])]
    skipw = getattr(G, 'seam_wall', False) & (G.status == 2)              # seam84: with the data face, dead wall cells read nothing
    for e in np.nonzero(M.wall[M.vn].any(1) & ~skipw & (not tet))[0]:     # M walls: int L_j N_a n (r2t: hex only)
        lo, hi = M.lo[e], M.hi[e]; h = hi - lo
        for d in range(3):
            for side in (0, 1):
                v = hi[d] if side else lo[d]
                if v != bd[d][side]:
                    continue
                d1, d2 = (d + 1) % 3, (d + 2) % 3; P = np.zeros((9, 3)); P[:, d] = 1.0 if side else -1.0
                t1, t2 = np.meshgrid(g.GL3x, g.GL3x, indexing='ij'); P[:, d1] = t1.ravel(); P[:, d2] = t2.ravel()
                F = m.shapeP(P)[:, :8].T @ ((w2 * h[d1] * h[d2])[:, None] * m.shape27(P)[0]); n_ = np.zeros(3); n_[d] = 1.0 if side else -1.0
                R_.append(np.repeat(M.pn[e], 81)); C_.append(np.tile((3 * M.vn[e][:, None] + ar3).ravel(), 8)); V_.append((F[:, :, None] * n_).ravel())
    BmR = coo(nr, nz, R_, C_, V_); R_, C_, V_ = [], [], []
    # rim pieces: M side (normal -n_tri) and R side (+n_tri), both reading m
    pts, cR, pw, pt, pe = [], [], [], [], []
    for (t, e, X, w) in G.pieces:
        pts.append(X); pw.append(w); cR.append(np.full(len(w), G.tri_own[t][0])); pt.append(np.full(len(w), t)); pe.append(np.full(len(w), e))
    X = np.vstack(pts); w = np.concatenate(pw); cR = np.concatenate(cR); pt = np.concatenate(pt); pe = np.concatenate(pe)
    xiR, nres = invR(G, cR, X); LR = m.shapeP(xiR)[:, :8]
    if tet:                                                              # r2t: P1 and P2 hats of the pieces' tetrahedra
        NM, LM = M.hats(pe, X); nt = G.tri_n[pt]
    else:
        xiM = 2 * (X - M.lo[pe]) / (M.hi[pe] - M.lo[pe]) - 1; LM = m.shapeP(xiM)[:, :8]; NM = m.shape27(xiM)[0]; nt = G.tri_n[pt]
    nq, nv_ = LM.shape[1], NM.shape[1]
    rrow_all = o2 + rq[G.vnR[cR][:, m.CORN]]
    mside = np.where(getattr(G, 'seam_wall', False) & (G.status[pe] == 2), 0.0, 1.0)   # seam84: a data piece in a dead cell has no M side
    for c0 in range(0, len(w), 8000):
        cs = slice(c0, min(c0 + 8000, len(w))); nP = cs.stop - cs.start
        colsM = 3 * M.vn[pe[cs]][:, :, None] + ar3; val = w[cs, None, None, None] * NM[cs, None, :, None] * nt[cs, None, None, :]
        if not drop_mrim:
            R_.append(np.broadcast_to(M.pn[pe[cs]][:, :, None, None], (nP, nq, nv_, 3)).ravel()); C_.append(np.broadcast_to(colsM[:, None], (nP, nq, nv_, 3)).ravel())
            V_.append((-(LM[cs] * mside[cs, None])[:, :, None, None] * val).ravel())
        R_.append(np.broadcast_to(rrow_all[cs][:, :, None, None], (nP, 8, nv_, 3)).ravel()); C_.append(np.broadcast_to(colsM[:, None], (nP, 8, nv_, 3)).ravel())
        V_.append((LR[cs, :, None, None] * val).ravel())
        BmR = BmR + coo(nr, nz, R_, C_, V_); R_, C_, V_ = [], [], []
    rrow = rrow_all; colsM = 3 * M.vn[pe][:, :, None] + ar3
    diag.update(rim_newton_res=nres, rim_zeta_dev=float(np.abs(xiR[:, 2] - 1).max()))
    if p is not None:
        dev = np.einsum('pj,pj->p', LR, p[rrow]) - (X[:, 0] - G.c[0]); diag['rim_p_dev'] = float(np.abs(dev).max())
        np.add.at(rep, colsM.ravel(), (mco * dev[:, None, None] * w[:, None, None] * NM[:, :, None] * nt[:, None, :]).ravel())
    # skin: R's lay-0 face (zeta = -1 of cl == 0 cells), Gauss 5 x 5, normal into the body, R's skin nodes (data)
    gx, gw = npl_.leggauss(5); a_, b_ = np.meshgrid(gx, gx, indexing='ij'); Pf = np.c_[a_.ravel(), b_.ravel(), -np.ones(25)]
    wf = np.outer(gw, gw).ravel(); Nf, dNf = m.shape27(Pf); Lf = m.shapeP(Pf)[:, :8]
    sk = np.nonzero(G.cl == 0)[0]; Xs = G.XR[G.vnR[sk]]
    xq = np.einsum('qn,enk->eqk', Nf, Xs); t1 = np.einsum('qn,enk->eqk', dNf[:, :, 0], Xs); t2 = np.einsum('qn,enk->eqk', dNf[:, :, 1], Xs)
    nv = np.cross(t1, t2); nv *= -np.sign(np.einsum('eqk,eqk->eq', nv, xq - G.c))[:, :, None]
    Fs = np.einsum('q,qj,qa,eqk->ejak', wf, Lf, Nf, nv)
    rows = o2 + rq[G.vnR[sk][:, m.CORN]]; cols = 3 * (nM + G.ridx[G.vnR[sk]])[:, :, None] + ar3
    R_.append(np.broadcast_to(rows[:, :, None, None], Fs.shape).ravel()); C_.append(np.broadcast_to(cols[:, None], Fs.shape).ravel()); V_.append(Fs.ravel())
    Bm = coo(nr, nz, R_, C_, V_) + BmR; R_, C_, V_ = [], [], []
    # R volume: -sum_q w0 grad L_j . u(x_q) on the storage rule (HY: u_R)
    Rr = m.rule(ng); TN, TD, TW = Rr['N'], Rr['D'], Rr['W']; dQr = dQ1(gpts(ng)); gmax = 0.0; ex = np.array([1.0, 0, 0])
    for i0 in range(0, len(G.fc), 32):
        ce = np.arange(i0, min(i0 + 32, len(G.fc))); Xc = G.XR[G.vnR[ce]]; det, Ji = jac(Xc, TD); w0 = TW[None] * np.abs(det)
        gL = np.einsum('qjd,eqdk->eqjk', dQr, Ji); rows = o2 + rq[G.vnR[ce][:, m.CORN]]; nodes = nM + G.ridx[G.vnR[ce]]
        Nd = TN[None] * 1.0
        Nd = np.broadcast_to(Nd, (len(ce),) + TN.shape)
        Fd = -np.einsum('eq,eqjk,eqa->ejak', w0, gL, Nd); cols = 3 * nodes[:, :, None] + ar3
        R_.append(np.broadcast_to(rows[:, :, None, None], Fd.shape).ravel()); C_.append(np.broadcast_to(cols[:, None], Fd.shape).ravel()); V_.append(Fd.ravel())
        if p is not None:
            gp = np.einsum('eqjk,ej->eqk', gL, p[rows]) - ex; gmax = max(gmax, float(np.abs(gp).max()))
            np.add.at(rep, cols.ravel(), (-mco * np.einsum('eq,eqk,eqa->eak', w0, gp, Nd)).ravel())
        Bm = Bm + coo(nr, nz, R_, C_, V_); R_, C_, V_ = [], [], []
    diag['grad_p_dev_max'] = gmax
    Bm = (Bm * bco).tocsr()
    p0 = np.zeros(nr, bool); p0[o1:o2] = True; p0[o3:] = True
    Bm = (sp.diags((~p0).astype(float)) @ Bm + sp.diags(p0.astype(float)) @ Bdiv).tocsr()
    live = np.asarray(abs(Bm).sum(1)).ravel() > 0
    return Bm, live, rep, diag


def pclasses(G):
    M = G.M; Rq, rq, o1, o2, o3, nr = layout(G); cut = np.zeros(M.npv, bool); cut[M.pn[G.status == 1].ravel()] = True
    lq = G.B.lay[Rq] >= G.nl - 2; c = {}
    c['Mq1_cut'] = np.r_[cut, np.zeros(nr - o1, bool)]; c['Mq1_out'] = np.r_[~cut, np.zeros(nr - o1, bool)]
    z = np.zeros(nr, bool); c['Mp0'] = z.copy(); c['Mp0'][o1:o2] = True
    c['Rq1_rimlayer'] = z.copy(); c['Rq1_rimlayer'][o2:o3] = lq; c['Rq1_inner'] = z.copy(); c['Rq1_inner'][o2:o3] = ~lq
    c['Rp0'] = z.copy(); c['Rp0'][o3:] = True; return c


def k4(G, A, arm, form, Bm, live, rep, mco, bco, tag=''):
    nsc = G.nsc; pc = pclasses(G); Rq, rq, o1, o2, o3, nr = layout(G); out = {}
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, arm, kind); r = Bm @ z; s_ = abs(Bm) @ np.abs(z); q = live & (s_ > 1e-12 * s_.max())
        out[kind] = {k: (float((np.abs(r[q & v]) / s_[q & v]).max()) if (q & v).any() else None) for k, v in pc.items()}
    put(stage='K4_lin', arm=arm, form=form + tag, rows=out, ok=True)
    px = np.zeros(nr); px[:o1] = G.M.X[G.M.qn][:, 0] - G.c[0]; px[o2:o3] = G.XR[Rq][:, 0] - G.c[0]
    one = np.tile([1.0, 0, 0], nsc)
    load = A['Mass'] @ one; gp_ = Bm.T @ px; cth = mco / bco
    Xn = np.r_[G.M.X, G.XR[G.rn]]; rz = np.repeat(np.linalg.norm(Xn - G.c, axis=1), 3)
    sel = ~A['dir'] & (np.arange(3 * nsc) % 3 == 0); far = sel & (rz > G.rout + 1.5) & (np.arange(3 * nsc) < 3 * G.M.nn)
    cf = float(-(gp_[far] @ load[far]) / (gp_[far] @ gp_[far])); r = load + cth * gp_; s_ = np.abs(load) + np.abs(cth * gp_)
    cls = {k: np.repeat(v, 3) for k, v in node_classes(G, arm, A).items()}
    put(stage='K4_Pstar', arm=arm, form=form + tag, cfit=cf, cth=cth, raw=cstat(r, s_, sel, cls), net=cstat(r - rep, s_, sel, cls), ok=True)
    zr = np.random.default_rng(7).standard_normal(3 * nsc); zr[A['dir']] = 0.0; rr = Bm @ zr; q1 = np.zeros(nr, bool); q1[:o1] = True; q1[o2:o3] = True
    put(stage='K5', arm=arm, form=form + tag, rel_q1=float(abs(rr[q1].sum()) / np.abs(rr[q1]).sum()), nlive=int(live.sum()), ok=True)


def Gp(G, whole=False):
    """pressure mass, full row layout: M on its outside parts (exact moments; whole cells if whole), R by Gauss 5"""
    M = G.M; Rq, rq, o1, o2, o3, nr = layout(G); R_, C_, V_ = [], [], []; tet = getattr(M, 'kind', 'hex') == 'tet'
    if tet:                                                              # r2t: M's P1 mass on the outside parts (no P0)
        from . import mtet as _mt
        for e in np.nonzero((G.status == 0) | (G.status == 1))[0]:
            Gqq = _mt.tab_cell(M, G, e, whole)['Gqq']; r4 = M.pn[e]; R_ += [np.repeat(r4, 4)]; C_ += [np.tile(r4, 4)]; V_ += [Gqq.ravel()]
    for e in np.nonzero(((G.status == 0) | (G.status == 1)) & (not tet))[0]:
        mu, h = mmu(G, e, whole); Gqq = g.tens([g.ptab(g.L1, g.L1)] * 3, None, mu); Gq1 = g.tens([g.ptab(g.L1, g.ONE)] * 3, None, mu)[:, 0]
        r8 = M.pn[e]; R_ += [np.repeat(r8, 8), r8, np.full(8, o1 + e), [o1 + e]]; C_ += [np.tile(r8, 8), np.full(8, o1 + e), r8, [o1 + e]]
        V_ += [Gqq.ravel(), Gq1, Gq1, [mu[0, 0, 0]]]
    Rr = m.rule(5); TD, TW, TP = Rr['D'], Rr['W'], Rr['P']; det, _ = jac(G.XR[G.vnR], TD); w0 = TW[None] * np.abs(det)
    rows = o2 + rq[G.vnR[:, m.CORN]]; Gqq = np.einsum('eq,qi,qj->eij', w0, TP, TP); Gq1 = np.einsum('eq,qi->ei', w0, TP); ce = o3 + np.arange(len(G.fc))
    R_ += [np.repeat(rows, 8, 1).ravel(), rows.ravel(), np.repeat(ce, 8), ce]; C_ += [np.tile(rows, (1, 8)).ravel(), np.repeat(ce, 8), rows.ravel(), ce]
    V_ += [Gqq.ravel(), Gq1.ravel(), Gq1.ravel(), w0.sum(1)]
    return coo(nr, nr, [np.asarray(x).ravel() for x in R_], [np.asarray(x).ravel() for x in C_], [np.asarray(x, float).ravel() for x in V_])


def schur(Kf, Bf):
    t1 = time.time(); ps, Ku, fi = m.factor_pardiso(Kf, True); S = np.zeros((Bf.shape[0], Bf.shape[0])); BT = Bf.T.tocsc()
    for i0 in range(0, Bf.shape[0], 256):
        i1 = min(i0 + 256, Bf.shape[0]); X = ps.solve(Ku, np.asarray(BT[:, i0:i1].todense())); S[:, i0:i1] = Bf @ X
    ps.free_memory(everything=True); S = 0.5 * (S + S.T)
    return S, dict(kpos=fi['npos'], kneg=fi['nneg'], kpert=fi['perturbed'], t_schur=round(time.time() - t1, 1))


def infsup(S, Gd, Bf, label, extra=None):
    """PS-1 raw (eigenvectors of S with residual |B^T v| / (|B|_2 |v|)), G's null space, beta in the G norm"""
    n_ = S.shape[0]; lS, VS = sla.eigh(S, subset_by_index=[0, 7]); lmax = float(sla.eigvalsh(S, subset_by_index=[n_ - 1, n_ - 1])[0])
    nB = float(np.sqrt(spl.eigsh((Bf @ Bf.T).tocsc(), k=1, which='LA', return_eigenvectors=False)[0]))
    res = []
    for i in range(8):
        v = VS[:, i]; rr = Bf.T @ v[:Bf.shape[0]] if extra is None else Bf.T @ v[:Bf.shape[0]] + extra * v[-1]
        res.append(float(np.linalg.norm(rr) / nB))
    lG, VG = sla.eigh(Gd); nullG = lG < 1e-12 * lG[-1]; Z = VG[:, ~nullG] / np.sqrt(lG[~nullG])
    SZ = Z.T @ S @ Z; k_ = SZ.shape[0]; lam = sla.eigvalsh(SZ, subset_by_index=[0, 9]); lam_top = float(sla.eigvalsh(SZ, subset_by_index=[k_ - 1, k_ - 1])[0])
    lam_rel = lam / lam_top; nnull = int((lam_rel < 1e-10).sum()); beta = np.sqrt(np.clip(lam, 0, None))
    put(stage='PS', label=label, np_=int(S.shape[0]), S_least_rel=[float(x / lmax) for x in lS[:8]], S_res=res, n_raw_null=int(sum(r_ < 1e-12 for r_ in res)),
        n_G_null=int(nullG.sum()), G_least_rel=[float(x / lG[-1]) for x in lG[:4]], n_fun_null=nnull, beta_least=[float(x) for x in beta[:8]],
        beta_sum=float(beta[nnull]) if nnull < len(beta) else None, beta_max=float(np.sqrt(lam_top)), Bnorm=nB, ok=True)
    return float(beta[nnull])


def ref_run(G, b, mco, bco):
    """beta_ref: M alone (the whole duct, walls held) and R alone (R's free cells pointwise, skin and rim held)"""
    M = G.M; nM = M.nn; Pr = [[[] for _ in range(3)] for _ in range(3)]; R_, C_, V_ = [], [], []; Gr_, Gc_, Gv_ = [], [], []
    for e in range(M.ne):
        h = M.hi[e] - M.lo[e]; I, Mm, gg, BQ = mcell_tab_whole(h); vn = M.vn[e]; r_, c_ = np.repeat(vn, 27), np.tile(vn, 27)
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((I[k][l].ravel(), r_, c_))
        cols = (3 * vn[:, None] + np.arange(3)).ravel(); R_ += [np.repeat(M.pn[e], 81), np.full(81, M.npv + e)]; C_ += [np.tile(cols, 8), cols]
        V_ += [BQ.reshape(8, 81).ravel(), gg.ravel()]
        mu = g.box_moments(h); Gqq = g.tens([g.ptab(g.L1, g.L1)] * 3, None, mu); Gq1 = g.tens([g.ptab(g.L1, g.ONE)] * 3, None, mu)[:, 0]
        r8 = M.pn[e]; Gr_ += [np.repeat(r8, 8), r8, np.full(8, M.npv + e), [M.npv + e]]; Gc_ += [np.tile(r8, 8), np.full(8, M.npv + e), r8, [M.npv + e]]
        Gv_ += [Gqq.ravel(), Gq1, Gq1, [mu[0, 0, 0]]]
    nn = nM; npr = M.npv + M.ne
    K = kmat(Pr, nn, b); B = coo(npr, 3 * nn, R_, C_, V_) * bco
    Gm = coo(npr, npr, [np.asarray(x).ravel() for x in Gr_], [np.asarray(x).ravel() for x in Gc_], [np.asarray(x, float).ravel() for x in Gv_])
    fr = ~np.repeat(M.wall, 3); Kf = K[fr][:, fr].tocsr(); Bf = B[:, fr].tocsr(); S, inf = schur(Kf, Bf); put(stage='PS_K', arm='M_alone', **inf, ok=True)
    bM = infsup(S, Gm.toarray(), Bf, 'M_alone')
    # R alone
    nR = G.nR; Rq, rq, o1, o2, o3, nr = layout(G); Rr = m.rule(5); TN, TD, TW, TP = Rr['N'], Rr['D'], Rr['W'], Rr['P']
    Pr = [[[] for _ in range(3)] for _ in range(3)]; R_, C_, V_ = [], [], []
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); nd = G.ridx[G.vnR[ce]]
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((np.einsum('eq,eqa,eqb->eab', w0, dN[..., k], dN[..., l]).ravel(), np.repeat(nd, 27, axis=1).ravel(), np.tile(nd, (1, 27)).ravel()))
        Bq = np.einsum('eq,qj,eqak->ejak', w0, TP, dN).reshape(len(ce), 8, 81); Bp = np.einsum('eq,eqak->eak', w0, dN).reshape(len(ce), 81)
        cols = (3 * nd[:, :, None] + np.arange(3)).reshape(len(ce), 81); rows = rq[G.vnR[ce][:, m.CORN]]
        R_ += [np.repeat(rows, 81, axis=1).ravel(), np.repeat(len(Rq) + ce, 81)]; C_ += [np.tile(cols, (1, 8)).ravel(), cols.ravel()]; V_ += [Bq.ravel(), Bp.ravel()]
    K = kmat(Pr, nR, b); B = coo(len(Rq) + len(G.fc), 3 * nR, R_, C_, V_) * bco
    Gf = Gp(G); Gr = Gf[o2:, o2:].toarray(); fr = ~np.repeat((G.layR == 0) | (G.layR == G.nl), 3)
    Kf = K[fr][:, fr].tocsr(); Bf = B[:, fr].tocsr(); S, inf = schur(Kf, Bf); put(stage='PS_K', arm='R_alone', **inf, ok=True)
    bR = infsup(S, Gr, Bf, 'R_alone'); put(stage='beta_ref', beta_M=bM, beta_R=bR, beta_ref=min(bM, bR), ok=True)


def mcell_tab_whole(h):
    key = tuple(np.round(h, 12))
    if key not in _CT:
        _CT[key] = g.cell_tables(g.box_moments(h), h)
    return _CT[key]


def kmat(Pr, nn, b, form=None):
    """K from the gradient products Pr, with core.viscous(b, form)'s coefficients (form None: set_form's)"""
    def tosp(lst):
        return sp.csr_matrix((np.concatenate([x[0] for x in lst]), (np.concatenate([x[1] for x in lst]), np.concatenate([x[2] for x in lst]))), shape=(nn, nn))
    P = [[tosp(Pr[k][l]) for l in range(3)] for k in range(3)]
    E = lambda i, j: sp.csr_matrix(([1.0], ([i], [j])), shape=(3, 3))
    cL, cT, cD = viscous(b, form); K = sp.kron(P[0][0] + P[1][1] + P[2][2], cL * sp.eye(3))
    for i in range(3):
        for j in range(3):
            K = K + cT * sp.kron(P[j][i], E(i, j)) + (cD * sp.kron(P[i][j], E(i, j)) if cD != 0 else 0)
    K = K.tocsr(); return ((K + K.T) * 0.5).tocsr()

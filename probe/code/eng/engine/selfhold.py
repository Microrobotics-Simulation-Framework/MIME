"""selfhold (hold84, wave 84): d1's self-hold S (THEORY_W83_D1 sections 2 and 4) on the duct's M, for velocity rows and for
M's constraint rows (Q1 + P0). Each held dof of M is held to the value a fixed least-squares polynomial fit through its own mesh
neighbours predicts. T is built once per mesh and field space from node coordinates alone; nothing is read from R (no locate, no
target, no status). Weight w = (1 - theta / clip)_+^2 on the dof's read fraction theta.
- velocity: H = (I - T)^T diag(w D) (I - T), D each role's own uncut diagonal (dtab); `shold_u` returns hold_rows' dict layout,
  so hmat / hrhs apply unchanged (no data term: hrhs gives zero);
- constraint: H_p = (I - T_q)^T diag(w_q G_q) (I - T_q) on M's Q1 rows, diag(w_0 G_0) on M's P0 rows (target zero), nothing on
  R's rows; it enters the (2,2) block as -sigma_p H_p, so the Schur complement is B K^-1 B^T + sigma_p H_p. G is the uncut Jacobi
  Schur diagonal (B0 diag(A0)^-1 B0^T)_ii plus the uncut storage diagonal C0_ii (a nearly incompressible solid: store = G/K).
Arms (keywords; the defaults are F0's 10 Dec lead): deg (velocity fit degree; 2 is the one-ring control), pin (target zero,
the patch control), clip_q / clip_0 (Q1 / P0 clips), p0 (False: the pair without P0, TH)."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla
from .core import *   # noqa: F401,F403
from .core import m, g   # noqa: F401
from .adjoint import layout, Gp, mcell_tab_whole   # noqa: F401
from .hold import mtheta, dtab
from .dg import prow_read

CLIP_U, CLIP_Q, CLIP_0 = 0.5, 0.02, 0.5      # declared: velocity (N's own), Q1 rows (toy2's thc_p), P0 rows (F0, 10 Dec)
_TT = {}


def _basis(d, deg):
    c = [np.ones(len(d)), d[:, 0], d[:, 1], d[:, 2]]
    if deg >= 2:
        c += [d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, d[:, 0] * d[:, 1], d[:, 1] * d[:, 2], d[:, 0] * d[:, 2]]
    return np.stack(c, 1)


def patch_T(X, cells, deg, skip):
    """T (n x n csr): row i = the first row of pinv of the degree-deg basis on the other nodes of the cells holding i, in
    coordinates relative to x_i (scaled by the patch's extent). Rows of skipped nodes are empty. Also: width, least weight,
    rank deficit per row."""
    n = len(X); ne, k = cells.shape
    inc = sp.csr_matrix((np.ones(ne * k), (np.repeat(np.arange(ne), k), cells.ravel())), shape=(ne, n))
    adj = (inc.T @ inc).tocsr(); adj.sort_indices(); R_, C_, V_ = [], [], []
    width = np.zeros(n, int); wmin = np.full(n, np.nan); rdef = np.zeros(n, bool)
    for i in np.nonzero(~skip)[0]:
        nb = adj.indices[adj.indptr[i]:adj.indptr[i + 1]]; nb = nb[nb != i]
        d = X[nb] - X[i]; d = d / np.abs(d).max(); V = _basis(d, deg)
        rdef[i] = np.linalg.matrix_rank(V) < V.shape[1]; r = np.linalg.pinv(V)[0]
        R_.append(np.full(len(nb), i)); C_.append(nb); V_.append(r); width[i] = len(nb); wmin[i] = r.min()
    T = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(n, n))
    return dict(T=T, width=width, wmin=wmin, rdef=rdef, deg=deg)


def ttab(M, kind, deg=1):
    """kind 'u': M's velocity nodes (walls skipped: data); 'q': M's Q1 pressure nodes (none skipped). Cached per mesh."""
    key = (id(M), kind, deg)
    if key not in _TT:
        if kind == 'u':
            _TT[key] = (M, patch_T(M.X, M.vn, deg, M.wall))
        else:
            _TT[key] = (M, patch_T(M.X[M.qn], M.pn, deg, np.zeros(M.npv, bool)))
    return _TT[key][1]


def wclip(th, clip):
    return np.clip(1 - th / clip, 0, None) ** 2


def shold_u(G, b, mco, deg=1, clip=CLIP_U, pin=False):
    """the velocity self-hold in hold_rows' layout: C3 rows (I - T)_i per component for held nodes (w > 0, off the walls)"""
    M = G.M; th = mtheta(G); w = wclip(th, clip); hn = np.nonzero((w > 0) & ~M.wall)[0]; nh = len(hn)
    Tt = ttab(M, 'u', deg); Ir = sp.eye(M.nn, format='csr')[hn]
    Rs = (Ir if pin else (Ir - Tt['T'][hn])).tocoo()
    C3 = sp.csr_matrix((np.tile(Rs.data, 3), (np.concatenate([3 * Rs.row + k for k in range(3)]),
                                              np.concatenate([3 * Rs.col + k for k in range(3)]))), shape=(3 * nh, 3 * G.nsc))
    DK, DM = dtab(M, b, mco); i3 = (3 * hn[:, None] + np.arange(3)).ravel(); wr = np.repeat(w[hn], 3)
    info = dict(arm='S%d' % deg + ('_PIN' if pin else ''), n_held=nh, n_dead=int((th[hn] == 0).sum()), n_read=int((th[hn] > 0).sum()),
                width_max=int(Tt['width'][hn].max()) if nh else 0, wmin_held=float(np.nanmin(Tt['wmin'][hn])) if nh else None,
                n_neg_rows_held=int((Tt['wmin'][hn] < 0).sum()) if nh else 0, n_rankdef_held=int(Tt['rdef'][hn].sum()) if nh else 0)
    return dict(C3=C3, wK=wr * DK[i3], wM=wr * DM[i3], hn=hn, X=M.X[hn], body=np.zeros(nh, bool), pin=pin, th=th, w=w, info=info)


_GT = {}


def gtab(M, b, mco, bco, store=0.0):
    """G for M's rows (Q1 npv | P0 ne) on the uncut mesh: (B0 diag(A0)^-1 B0^T)_ii over free (non-wall) velocity dofs, B0 the
    whole-cell constraint (divergence form = adjoint form on free columns), A0 = K0 (dtab's DK); plus store x the uncut pressure
    mass diagonal (C0 of a storage law). Also returns the uncut pressure-mass diagonal Mp0 (for the mass-scaled hold)."""
    key = (id(M), tuple(b), float(mco), float(bco))
    if key not in _GT:
        R_, C_, V_ = [], [], []; mq = np.zeros(M.npv); m0 = np.zeros(getattr(M, 'np0', M.ne))
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: Taylor-Hood on the tetrahedral M (P1 rows only)
            WT = M.whole_tabs(); cols = (3 * M.vn[:, :, None] + np.arange(3)).reshape(M.ne, 30)
            R_ += [np.repeat(M.pn, 30, axis=1).ravel()]; C_ += [np.tile(cols, (1, 4)).ravel()]; V_ += [WT['BQ'].reshape(M.ne, 120).ravel()]
            np.add.at(mq, M.pn, np.diagonal(WT['Gqq'], axis1=1, axis2=2))
        for e in range(M.ne if getattr(M, 'kind', 'hex') != 'tet' else 0):
            h = M.hi[e] - M.lo[e]; I, Mm, gg, BQ = mcell_tab_whole(h); cols = (3 * M.vn[e][:, None] + np.arange(3)).ravel()
            R_ += [np.repeat(M.pn[e], 81), np.full(81, M.npv + e)]; C_ += [np.tile(cols, 8), cols]; V_ += [BQ.reshape(8, 81).ravel(), gg.ravel()]
            mu = g.box_moments(h); np.add.at(mq, M.pn[e], np.diag(g.tens([g.ptab(g.L1, g.L1)] * 3, None, mu))); m0[e] = mu[0, 0, 0]
        B0 = sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(M.npv + len(m0), 3 * M.nn)) * bco
        DK, _ = dtab(M, b, mco); fr = ~np.repeat(M.wall, 3)
        G0 = np.asarray(B0.multiply(B0) @ np.where(fr, 1.0 / DK, 0.0)).ravel()
        _GT[key] = (M, G0, np.r_[mq, m0])
    _, G0, Mp0 = _GT[key]
    return G0 + store * Mp0, Mp0


def shold_p(G, Q, scale, clip_q=CLIP_Q, clip_0=CLIP_0, p0=True, pin=False):
    """H_p (n_p x n_p, the DG layout o2 + 4 nRc), sigma-free: Q1 rows (I - T_q)^T diag(w_q scale_q) (I - T_q) (pin: I), P0 rows
    diag(w_0 scale_0) (p0=False: none), R rows none. scale: per M row (npv + ne): gtab's G, or Mp0 for the norm."""
    M = G.M; o1 = M.npv; o2 = o1 + getattr(M, 'np0', M.ne); n = Q['B'].shape[0]; th, _ = prow_read(G, Q)   # r2t: tet M has no P0
    wq = wclip(th[:o1], clip_q); w0 = wclip(th[o1:o2], clip_0) if p0 else np.zeros(o2 - o1)
    hq = np.nonzero(wq > 0)[0]; Tq = ttab(M, 'q', 1)['T']
    Iq = sp.eye(o1, format='csr')[hq]; Rq = Iq if pin else (Iq - Tq[hq])
    Hq = (Rq.T @ sp.diags(wq[hq] * scale[:o1][hq]) @ Rq).tocsr()
    H = sp.block_diag([Hq] + ([sp.diags(w0 * scale[o1:o2])] if o2 > o1 else []) + [sp.csr_matrix((n - o2, n - o2))]).tocsr()
    info = dict(n_held_q1=int(len(hq)), n_held_p0=int((w0 > 0).sum()), n_dead_q1=int((th[:o1] == 0).sum()), n_dead_p0=int((th[o1:o2] == 0).sum()),
                clip_q=clip_q, clip_0=clip_0 if p0 else None, pin=pin, wmin_Tq_held=float(Tq[hq].data.min()) if len(hq) else None)
    return H, info


def hidden_rank(Tm, held, hidden):
    """the hidden block's rank: (I - T)[held rows, hidden columns]; its kernel is the step's kernel on the hidden dofs (K is zero
    there). Returns n_hidden, the singular values' least / largest, and the null count (s / s_max < 1e-10)."""
    n = Tm.shape[0]; A = (sp.eye(n, format='csr') - Tm)[held][:, hidden].toarray()
    if A.shape[1] == 0:
        return dict(n_hidden=0, n_held=int(len(held)), n_null=0, s_rel=[])
    s = np.linalg.svd(A, compute_uv=False); s = np.sort(np.r_[s, np.zeros(max(0, A.shape[1] - len(s)))])
    return dict(n_hidden=int(A.shape[1]), n_held=int(A.shape[0]), n_null=int((s < 1e-10 * s[-1]).sum()), s_rel=[float(x / s[-1]) for x in s[:4]])


def dlowest(A, k, delta, vecs=False):
    """the k lowest eigenvalues of a dense symmetric A by shift-invert Lanczos about -delta (Cholesky of A + delta I). The values
    are A's own (unshifted); the Cholesky's success certifies no eigenvalue below -delta. Falls back to a dense eigh subset."""
    n = A.shape[0]; B = A.copy(); B[np.diag_indices(n)] += delta
    try:
        c = sla.cho_factor(B, overwrite_a=True, check_finite=False); ok = True
    except np.linalg.LinAlgError:
        ok = False
    if ok:
        op = spl.LinearOperator((n, n), matvec=lambda v: sla.cho_solve(c, v, check_finite=False), dtype=float)
        w, V = spl.eigsh(A, k=k, sigma=-delta, which='LM', OPinv=op, tol=1e-12); o = np.argsort(w); w, V = w[o], V[:, o]
    else:
        del B; w, V = sla.eigh(A, subset_by_index=[0, k - 1], check_finite=False)
    return (w, V, ok) if vecs else (w, None, ok)


def dlmax(A, M=None, Minv=None):
    return float(spl.eigsh(A, k=1, M=M, Minv=Minv, which='LA', tol=1e-9, return_eigenvectors=False)[0])


def gapnull(w):
    """r1b / run83's null count: the largest ratio |w[i+1]| / |w[i]| among the first 6, if >= 1e3"""
    a = np.abs(w); rat = a[1:7] / np.maximum(a[:6], 1e-300); k_ = int(np.argmax(rat)); return (k_ + 1 if rat[k_] >= 1e3 else 0), float(rat[k_])


def constraint_hold(G, Q, b, mco, bco, sigma_p, clip_q=CLIP_Q, clip_0=CLIP_0, p0=True, pin=False, orth=True):
    """lead84: the constraint self-hold as the contract's hold (engine.contract.held_solve's hold=): H = sigma_p H_p (shold_p on
    gtab's uncut Jacobi Schur diagonal, hold84's lead, fold88's held solve), entering the (2,2) block as -H. pin: the rows that hold
    a value to zero, by structure (they act on any constant in their space): M's P0 rows with w_0 > 0, and M's Q1 rows with w_q > 0
    only in the pin control; M's Q1 rows otherwise hold to their neighbours' degree-1 fit, which reproduces constants. Arms as
    shold_p's (p0=False: no P0 hold, the gauge stays a null).
    lead85, orth (the build): a hold never acts on a declared null; the contract makes the pinning rows orthogonal to the nulls they
    act on (engine.contract.orth_hold), so the gauge s_M stays declared and deflated. orth=False is lead84's hold, which lifts it
    (the control; its tag is lead84's)."""
    M = G.M; o1 = M.npv; o2 = o1 + getattr(M, 'np0', M.ne); n = Q['B'].shape[0]   # r2t: tet M has no P0
    H, info = shold_p(G, Q, gtab(M, b, mco, bco)[0], clip_q=clip_q, clip_0=clip_0, p0=p0, pin=pin)
    th, _ = prow_read(G, Q); pinr = np.zeros(n, bool)
    if p0:
        pinr[o1:o2] = wclip(th[o1:o2], clip_0) > 0
    if pin:
        pinr[:o1] = wclip(th[:o1], clip_q) > 0
    tag = 'self(q%g,p0=%s%s,sp=%g%s)' % (clip_q, ('%g' % clip_0) if p0 else 'off', ',pin' if pin else '', sigma_p, ',orth' if orth else '')
    return dict(tag=tag, H=(float(sigma_p) * H).tocsr(), pin=pinr, sigma_p=float(sigma_p), reason=None, orth=bool(orth),
                info=dict(info, n_pin_rows=int(pinr.sum()), sigma_p=float(sigma_p), orth=bool(orth)))

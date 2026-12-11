"""dg: R's pressure discontinuous linear in physical coordinates (r1b, the build): 4 rows a cell, the adjoint form on each cell's
own boundary (spec gap 1), basis = centroid + the cell's second-moment whitening (gap 2); L4's checks; Z1's reclass (a control);
P1's Haynsworth instrument; the row-death probes. The tie-break guard (r1b) is an arm: tiebreak_guard()."""
import copy, hashlib, sys  # noqa: F401
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from .core import *   # noqa: F401,F403
from .adjoint import *   # noqa: F401,F403
from .adjoint import npl_   # noqa: F401
from .hold import *   # noqa: F401,F403
from .rt import JOB, put, EXACT, BCO   # noqa: F401
from .declared import sigma   # noqa: F401
from . import core as _core


def _no_tiebreak(*a, **k):
    raise RuntimeError('tie-break route called: m_surface_check is deleted in r1b builds')


def dg_basis(G, ng=5):
    """storage-rule moments of each R cell: V, centroid c, centred second moment C, W = C^-1/2, Ch = C^1/2 (gap 2)"""
    Rr = m.rule(ng); TN, TD, TW = Rr['N'], Rr['D'], Rr['W']; Xs = G.XR[G.vnR]; det, _ = jac(Xs, TD); w0 = TW[None] * np.abs(det)
    xq = np.einsum('qn,enk->eqk', TN, Xs); V = w0.sum(1); c = np.einsum('eq,eqk->ek', w0, xq) / V[:, None]; d = xq - c[:, None]
    C = np.einsum('eq,eqi,eqj->eij', w0, d, d) / V[:, None, None]; lam, U = np.linalg.eigh(C)
    W = np.einsum('eik,ek,ejk->eij', U, lam ** -0.5, U); Ch = np.einsum('eik,ek,ejk->eij', U, lam ** 0.5, U)
    return dict(V=V, c=c, C=C, W=W, Ch=Ch, w0=w0, xq=xq, aspect=np.sqrt(lam[:, 2] / lam[:, 0]), X0=Xs[:, 0])


def phi_at(D, e, X):
    sv = 1.0 / np.sqrt(D['V'][e]); return np.c_[sv, np.einsum('pij,pj->pi', D['W'][e], X - D['c'][e]) * sv[:, None]]


def face_tabs(ng=5):
    gx, gw = npl_.leggauss(ng); a_, b_ = np.meshgrid(gx, gx, indexing='ij'); wf = np.outer(gw, gw).ravel(); out = []
    for d in range(3):
        o = [k for k in range(3) if k != d]
        for s in (-1.0, 1.0):
            P = np.zeros((ng * ng, 3)); P[:, o[0]] = a_.ravel(); P[:, o[1]] = b_.ravel(); P[:, d] = s
            N, dN = m.shape27(P); out.append((d, s, wf, N, dN[:, :, o[0]], dN[:, :, o[1]]))
    return out


def rdg_parts(G, D):
    """build_Rdg's contributions in its own order: R_, C_, V_ (one array a block), faces {(d, s): (block, sel)}, nface"""
    M = G.M; nM = M.nn; nRc = len(G.fc); nz = 3 * G.nsc; ar3 = np.arange(3); R_, C_, V_ = [], [], []; faces = {}
    sv = 1.0 / np.sqrt(D['V']); gphi = np.zeros((nRc, 4, 3)); gphi[:, 1:, :] = D['W'] * sv[:, None, None]
    Na = np.einsum('eq,qa->ea', D['w0'], m.rule(5)['N'])
    cols = 3 * (nM + G.ridx[G.vnR])[:, :, None] + ar3; rows = 4 * np.arange(nRc)[:, None] + np.arange(4)

    def add(rw, cl, F):
        R_.append(np.broadcast_to(rw[:, :, None, None], F.shape).ravel()); C_.append(np.broadcast_to(cl[:, None], F.shape).ravel()); V_.append(F.ravel())
    add(rows, cols, -np.einsum('ejk,ea->ejak', gphi, Na)); nface = 0
    for (d, s, wf, N, d1, d2) in face_tabs():
        sel = np.arange(nRc)
        if d == 2 and s > 0:
            sel = sel[G.cl != G.Kf - 1]
        Xs = G.XR[G.vnR[sel]]; xq = np.einsum('qn,enk->eqk', N, Xs)
        nv = np.cross(np.einsum('qn,enk->eqk', d1, Xs), np.einsum('qn,enk->eqk', d2, Xs))
        sg = s * (-1.0 if d == 1 else 1.0) * G.osg[sel]; nv *= sg[:, None, None]     # outward by the reference orientation
        ph = np.concatenate([np.broadcast_to(sv[sel][:, None, None], (len(sel), len(wf), 1)),
                             np.einsum('eij,eqj->eqi', D['W'][sel], xq - D['c'][sel][:, None]) * sv[sel][:, None, None]], 2)
        F = np.einsum('q,eqj,qa,eqk->ejak', wf, ph, N, nv)
        faces[(d, s)] = (len(R_), sel); add(rows[sel], cols[sel], F); nface += len(sel)
    for (t, e, X, w) in G.pieces:
        cR = np.full(len(w), G.tri_own[t][0]); ph = phi_at(D, cR, X)
        if getattr(M, 'kind', 'hex') == 'tet':                           # r2t: M's P2 hats on the piece
            NM = M.hats(e, X)[0]
        else:
            xiM = 2 * (X - M.lo[e]) / (M.hi[e] - M.lo[e]) - 1; NM = m.shape27(xiM)[0]
        F = np.einsum('p,pj,pa,k->jak', w, ph, NM, G.tri_n[t])[None]
        add(rows[G.tri_own[t][0]][None], (3 * M.vn[e][:, None] + ar3)[None], F)
    return R_, C_, V_, faces, nface


def build_Rdg(G, D, bco, skip=None):
    """R's DG P1 rows (4 a cell, rows 4 e + j): -Q_s[grad phi . u_R] + each face of e (Gauss 5x5, outward, u_R; the skin reads
    R's skin nodes = data) + the rim pieces of e's triangles (+n_tri, reading m). The Q2 rim face is not integrated.
    skip = (cell, d, s): that face left out of that cell's rows (the plant: its entries kept, set to 0.0). fold84: Geo's rim 'fold'
    takes engine.fold's arm."""
    if getattr(G, 'rim', 'q2') == 'fold':
        from . import fold as _fold
        return _fold.build_Rdg_fold(G, D, bco, skip=skip)
    R_, C_, V_, faces, nface = rdg_parts(G, D)
    if skip is not None:
        k, sel = faces[(skip[1], skip[2])]; F = V_[k].reshape(len(sel), -1).copy(); F[sel == skip[0]] = 0.0; V_[k] = F.ravel()
    return coo(4 * len(G.fc), 3 * G.nsc, R_, C_, V_) * bco, nface


def rdg_planter(G, D, bco):
    """the face plant without a full rebuild (eng84, the fast tier): build_Rdg's contributions kept once; a plant (cell, d, s)
    rebuilds only the cell's four rows from the same entries in the same order (so the same sums, bit for bit) and splices them
    into the unplanted rows. Returns (the unplanted rows, plant(cell, d, s) -> the planted rows). v0.4: on Geo's rim 'fold' the
    plant was the fold's own full rebuild (build_Rdg(skip)). fro: the fold splices too, from engine.fold.rdg_parts_fold (the
    fold's contributions in build_Rdg_fold's order; a face may span two blocks, every one zeroed for the planted cell)."""
    if getattr(G, 'rim', 'q2') == 'fold':
        from . import fold as _fold
        R_, C_, V_, fl, nface = _fold.rdg_parts_fold(G, D); faces = {k: [b for b, _ in v] for k, v in fl.items()}
    else:
        R_, C_, V_, f1, nface = rdg_parts(G, D); faces = {k: [v[0]] for k, v in f1.items()}
    nRc = len(G.fc); nz = 3 * G.nsc
    Rc, Cc, Vc = (np.concatenate([np.asarray(x).ravel() for x in L]) for L in (R_, C_, V_))
    bid = np.repeat(np.arange(len(R_)), [np.asarray(x).size for x in R_]); R0 = coo(4 * nRc, nz, [Rc], [Cc], [Vc]) * bco
    order = np.argsort(Rc // 4, kind='stable'); ptr = np.searchsorted(Rc[order] // 4, np.arange(nRc + 1))

    def plant(e, d, s):
        idx = order[ptr[e]:ptr[e + 1]]; v = Vc[idx].copy(); v[np.isin(bid[idx], faces.get((d, s), []))] = 0.0
        Rs = coo(4, nz, [Rc[idx] - 4 * e], [Cc[idx]], [v]) * bco
        return sp.vstack([R0[:4 * e], Rs, R0[4 * e + 4:]]).tocsr()
    return R0, plant


def build_dg(G, A, bco, mco, skip=None):
    """full B with R in DG P1: rows M q1 | M p0 (as pa81's adjoint form) | R DG; also the Q1 + P0 build (the control)"""
    Bd, lived = build_B(G, A, 'HY', bco, full=True); Rq, rq, o1, o2, o3, nr = layout(G)
    px = np.zeros(nr); px[:o1] = G.M.X[G.M.qn][:, 0] - G.c[0]; px[o2:o3] = G.XR[Rq][:, 0] - G.c[0]
    Ba, livea, rep, dg = build_Badj(G, A, 'HY', bco, mco, Bd, p=px)
    D = dg_basis(G)
    if getattr(G, 'rim', 'q2') == 'fold':
        from . import fold as _fold
        _fold.dg_basis_fold(G, D)
    Rdg, nface = build_Rdg(G, D, bco, skip=skip); B = sp.vstack([Ba[:o2], Rdg]).tocsr()
    return dict(B=B, Ba=Ba, Bd=Bd, livea=livea, rep=rep, D=D, o1=o1, o2=o2, nface=nface, dgdiag=dg)


def dg_vectors(G, Q):
    """p = x - c_x (the (P*) field), the hydrostatic constant cv and M's split s_M, in the DG layout"""
    D = Q['D']; o1, o2 = Q['o1'], Q['o2']; n = o2 + 4 * len(G.fc); sq = np.sqrt(D['V'])
    px = np.zeros(n); px[:o1] = G.M.X[G.M.qn][:, 0] - G.c[0]
    a = np.zeros((len(G.fc), 4)); a[:, 0] = (D['c'][:, 0] - G.c[0]) * sq; a[:, 1:] = D['Ch'][:, :, 0] * sq[:, None]; px[o2:] = a.ravel()
    cv = np.zeros(n); cv[:o1] = 1.0; cv[o2::4] = sq; sM = np.zeros(n); sM[:o1] = 1.0; sM[o1:o2] = -1.0
    if o2 == o1:                                                         # r2t: Taylor-Hood on M has no split constant (no P0)
        sM = None
    return px, cv, sM


def pcls_dg(G, Q):
    M = G.M; o1, o2 = Q['o1'], Q['o2']; n = o2 + 4 * len(G.fc); cut = np.zeros(M.npv, bool); cut[M.pn[G.status == 1].ravel()] = True
    z = np.zeros(n, bool); c = {k: z.copy() for k in ('Mq1_cut', 'Mq1_out', 'Mp0', 'R_rimlayer', 'R_inner', 'R_skin')}
    c['Mq1_cut'][:o1] = cut; c['Mq1_out'][:o1] = ~cut; c['Mp0'][o1:o2] = True; rl = np.repeat(G.cl == G.Kf - 1, 4); sk = np.repeat(G.cl == 0, 4)
    c['R_rimlayer'][o2:] = rl; c['R_inner'][o2:] = ~rl & ~sk; c['R_skin'][o2:] = sk; return c


def k4dg(G, A, Q, B, mco, bco, label):
    """L4: the linear-field constraint by class (L3's, reported), raw (P*) by velocity class, the mass identity, the nulls"""
    px, cv, sM = dg_vectors(G, Q); pc = pcls_dg(G, Q); out = {}
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, 'HY', kind); r = B @ z; s_ = abs(B) @ np.abs(z); q = s_ > 1e-12 * s_.max()
        out[kind] = {k: (float((np.abs(r[q & v]) / s_[q & v]).max()) if (q & v).any() else None) for k, v in pc.items()}
    put(stage='L4_lin', label=label, rows=out, ok=True)
    one = np.tile([1.0, 0, 0], G.nsc); load = A['Mass'] @ one; gp_ = B.T @ px; cth = mco / bco; r = load + cth * gp_
    s_ = np.abs(load) + np.abs(cth) * (abs(B).T @ np.abs(px)); sel = ~A['dir'] & (np.arange(3 * G.nsc) % 3 == 0)
    cls = {k: np.repeat(v, 3) for k, v in node_classes(G, 'HY', A).items()}
    put(stage='L4_Pstar', label=label, raw=cstat(r, s_, sel, cls), raw_max=float((np.abs(r[sel]) / np.maximum(s_[sel], 1e-300)).max()), ok=True)
    zr = np.random.default_rng(7).standard_normal(3 * G.nsc); zr[A['dir']] = 0.0; rr = B @ zr
    fr = ~A['dir']; nb = abs(B).T
    put(stage='L4_mass', label=label, rel=float(abs(cv @ rr) / np.abs(cv * rr).sum()),
        null_const=float(np.abs((B.T @ cv)[fr]).max() / (nb @ np.abs(cv))[fr].max()),
        null_sM=float(np.abs((B.T @ sM)[fr]).max() / (nb @ np.abs(sM))[fr].max()), ok=True)


def gap2(G, D):
    """cond of the 4 x 4 local pressure mass under four bases, by the storage rule; and a sheared column at aspect 1e3"""
    def conds(w0, xq, V, c, W, X0):
        out = {}
        for nm in ('vtx', 'raw', 'iso', 'orth'):
            if nm == 'vtx':
                ph = np.concatenate([np.ones(xq.shape[:2] + (1,)), xq - X0[:, None]], 2)
            elif nm == 'raw':
                ph = np.concatenate([np.ones(xq.shape[:2] + (1,)), xq - c[:, None]], 2)
            elif nm == 'iso':
                ph = np.concatenate([np.ones(xq.shape[:2] + (1,)), (xq - c[:, None]) / np.cbrt(V)[:, None, None]], 2)
            else:
                ph = np.concatenate([np.ones(xq.shape[:2] + (1,)), np.einsum('eij,eqj->eqi', W, xq - c[:, None])], 2) / np.sqrt(V)[:, None, None]
            Gl = np.einsum('eq,eqi,eqj->eij', w0, ph, ph); out[nm] = float(np.linalg.cond(Gl).max())
        return out
    rl = G.cl == G.Kf - 1
    put(stage='gap2', aspect_max=float(D['aspect'].max()), aspect_rim_max=float(D['aspect'][rl].max()),
        cond_all=conds(D['w0'], D['xq'], D['V'], D['c'], D['W'], D['X0']),
        cond_rim=conds(D['w0'][rl], D['xq'][rl], D['V'][rl], D['c'][rl], D['W'][rl], D['X0'][rl]), ok=True)
    gx, gw = npl_.leggauss(3); xi = np.array([[a, b, c] for a in gx for b in gx for c in gx]); wq = np.array([a * b * c for a in gw for b in gw for c in gw])
    th = 0.7; Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, np.cos(1.1), -np.sin(1.1)], [0, np.sin(1.1), np.cos(1.1)]])
    for asp in (1e1, 1e2, 1e3):
        Aff = Rz @ Rx @ np.array([[0.5, 0, 0.25], [0, 0.5, 0], [0, 0, 0.5 / asp]]); X = (xi @ Aff.T + np.array([3.0, -2.0, 1.0]))[None]
        w0 = (wq * abs(np.linalg.det(Aff)))[None]; V = w0.sum(1); c = (w0[0] @ X[0])[None] / V; d = X - c[:, None]
        C = np.einsum('eq,eqi,eqj->eij', w0, d, d) / V[:, None, None]; lam, U = np.linalg.eigh(C); W = np.einsum('eik,ek,ejk->eij', U, lam ** -0.5, U)
        put(stage='gap2_synth', aspect=asp, cond=conds(w0, X, V, c, W, (Aff @ -np.ones(3) + np.array([3.0, -2.0, 1.0]))[None]), ok=True)


def gnull(Gd, label):
    lG = sla.eigvalsh(Gd); put(stage='Gnull', label=label, n=int(Gd.shape[0]), n_null=int((lG < 1e-12 * lG[-1]).sum()), least_rel=[float(x / lG[-1]) for x in lG[:4]], ok=True)


def Gp_dg(G, Q, live, dense=True):
    Gm = Gp(G)[:Q['o2']][:, :Q['o2']]; D = Q['D']; o2 = Q['o2']
    ph = np.concatenate([np.ones(D['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D['W'], D['xq'] - D['c'][:, None])], 2) / np.sqrt(D['V'])[:, None, None]
    Gl = np.einsum('eq,eqi,eqj->eij', D['w0'], ph, ph); n = len(G.fc)
    put(stage='G_R_local', max_dev_from_I=float(np.abs(Gl - np.eye(4)[None]).max()), ok=True)
    Gr = sp.block_diag(list(Gl)).tocsr(); Gf = sp.block_diag([Gm, Gr]).tocsr(); Gl_ = Gf[live][:, live]
    return Gl_.toarray() if dense else Gl_.tocsr()


def reclass(G, lo=1e-14, hi=1 - 1e-13):
    """the drop as Geo's non-EXACT path sets it, applied to an EXACT geometry (same moments, same pieces order)"""
    H = copy.copy(G); M = G.M; H.status = G.status.copy(); H.mu = {}; H.vout = {}
    for e in G.mu:
        Vb = float(M.vol[e] if getattr(M, 'kind', 'hex') == 'tet' else np.prod(M.hi[e] - M.lo[e])); V = G.vout[e]
        if V <= lo * Vb:
            H.status[e] = 2
        elif V >= hi * Vb:
            H.status[e] = 0
        else:
            H.mu[e] = G.mu[e]; H.vout[e] = V
    H.pieces = [p for p in G.pieces if H.status[p[1]] == 1]; return H


def prow_read(G, Q):
    """read fraction of every M pressure row: Q1 (support volume read over the support), P0 (V_out / V_cell)"""
    M = G.M; tet = getattr(M, 'kind', 'hex') == 'tet'; vol = M.vol if tet else np.prod(M.hi - M.lo, axis=1); rv = np.where(G.status == 0, vol, 0.0)
    for e in G.mu:
        rv[e] = G.vout[e]
    num = np.zeros(M.npv); den = np.zeros(M.npv); np.add.at(num, M.pn, np.broadcast_to(rv[:, None], M.pn.shape)); np.add.at(den, M.pn, np.broadcast_to(vol[:, None], M.pn.shape))
    if tet:                                                              # r2t: no P0 rows on the tetrahedral M
        return np.r_[num / den, np.ones(4 * len(G.fc))], np.r_[num, np.zeros(4 * len(G.fc))]
    return np.r_[num / den, rv / vol, np.ones(4 * len(G.fc))], np.r_[num, rv, np.zeros(4 * len(G.fc))]


def sspec(S, nlow=40):
    n = S.shape[0]; lmax = float(sla.eigvalsh(S, subset_by_index=[n - 1, n - 1])[0]); lo = sla.eigvalsh(S, subset_by_index=[0, nlow - 1])
    return lmax, lo


def p1_pt(G, A, Q, Kh, label, idx_dying, ctl=False, keep=False):
    """the saddle's inertia by Haynsworth and the Schur spectra, all rows kept (statuses off) or live rows only (on)"""
    fr = ~A['dir']; B = Q['B']; Bf = B[:, fr].tocsr(); px, cv, sM = dg_vectors(G, Q)
    nzr = np.asarray(abs(Bf).sum(1)).ravel() > 0; rows = np.arange(B.shape[0]) if label != 'Z_on' else np.nonzero(nzr)[0]
    Bf = Bf[rows].tocsr(); Kf = sym(Kh, fr); S, inf = schur(Kf, Bf); n_p = S.shape[0]; n_u = int(fr.sum())
    lmax, lo = sspec(S); tol = 1e-12 * lmax; nneg = int((lo < -tol).sum()); nzero = int((np.abs(lo) <= tol).sum())
    th, rv = prow_read(G, Q); thr = th[rows]
    v1, v2 = cv[rows], sM[rows]; rq = lambda v: float(v @ S @ v / (v @ v) / lmax)
    dS = np.diag(S).copy(); pos = dS > 0; Dh = 1.0 / np.sqrt(dS[pos]); Sj = S[np.ix_(pos, pos)]; Sj *= Dh[:, None]; Sj *= Dh[None, :]
    nj = Sj.shape[0]; jmax = float(sla.eigvalsh(Sj, subset_by_index=[nj - 1, nj - 1])[0]); jlo, jv = sla.eigh(Sj, subset_by_index=[0, 11])
    sh = []
    for k in range(6):
        v2_ = jv[:, k] ** 2; sh.append({c: float(v2_[cls[rows][pos]].sum()) for c, cls in pcls_dg(G, Q).items()})
    rec = dict(label=label, n_u=n_u, n_p=int(n_p), kpos=inf['kpos'], kneg=inf['kneg'], kpert=inf['kpert'], S_lmax=lmax, S_low_rel=[float(x / lmax) for x in lo],
               S_nneg=nneg, S_nzero=nzero, n_zero_rows=int((~nzr[rows]).sum()), rq_const=rq(v1), rq_sM=rq(v2),
               inertia_saddle=[int(inf['kpos'] + nneg), int(inf['kneg'] + (n_p - nneg - nzero)), nzero],
               J_n=int(pos.sum()), J_lmax=jmax, J_low=[float(x) for x in jlo], J_low_shares=sh,
               theta_p_min_live=float(thr[thr > 0].min()), t_schur=inf['t_schur'])
    if idx_dying is not None and idx_dying in set(rows.tolist()):
        i = int(np.nonzero(rows == idx_dying)[0][0]); rec.update(dying_row=int(idx_dying), dying_theta=float(th[idx_dying]), dying_vout=float(rv[idx_dying]),
                                                                  dying_rownorm=float(np.abs(Bf[i].toarray()).max()), dying_Sii=float(S[i, i]))
    put(stage='P1', **rec, ok=True)
    out = dict(lo=lo, lmax=lmax, jlo=jlo, n_u=n_u, n_p=n_p, nzero=nzero) if keep else None
    del S, Sj; return out


def pose_build(b, mco, bco, a, B_, M, cen, geo=None):
    EXACT[0] = True; G = geo if geo is not None else Geo(a, B_, M, cen); A = assemble(G, 'HY', b, mco); h = hold_rows(G, b, mco)
    put(stage='hold', **h['info'], ok=bool(h['info']['n_err'] == 0))
    if h['info']['n_err']:
        put(stage='fatal', error='held node without target', ok=False); sys.exit(2)
    Kh = (A['K'] + hmat(h, h['wK'], sigma())).tocsr(); Q = build_dg(G, A, bco, mco); return G, A, h, Kh, Q


def mhash(*Ms):
    hh = hashlib.sha256()
    for X in Ms:
        X = X.tocsr(); X.sort_indices(); hh.update(X.indptr.tobytes()); hh.update(X.indices.tobytes()); hh.update(X.data.tobytes())
    return hh.hexdigest()[:16]


def probe_q1(a, B_, M, c0, x0, x1, dx):
    """geometry only: where along +x each M Q1 row's star is wholly inside H (all star corners inside_H)"""
    corners = np.stack([np.where(np.array([(bb >> d) & 1 for d in range(3)])[None, :] == 1, M.hi, M.lo) for bb in range(8)], 1)
    near = np.nonzero(np.linalg.norm(0.5 * (M.lo + M.hi) - c0, axis=1) < 3.0)[0]; xs = np.arange(x0, x1 + 1e-12, dx); dead = []
    for x in xs:
        G = Geo(a, B_, M, c0 + np.array([x, 0, 0]), mcells=np.array([], int)); ins = np.zeros(M.ne, bool)
        ins[near] = inside_H(G, corners[near].reshape(-1, 3)).reshape(-1, 8).all(1)
        d = np.ones(M.npv, bool); np.logical_and.at(d, M.pn.ravel(), np.repeat(ins, 8)); dead.append(d)
    dead = np.array(dead); ch = np.nonzero((dead[1:] != dead[:-1]).any(0))[0]
    ev = [dict(q1=int(q), X=[float(v) for v in M.X[M.qn][q]], dead_at=[float(xs[i]) for i in range(len(xs)) if dead[i, q]][:1] + [float(xs[i]) for i in range(len(xs)) if dead[i, q]][-1:]) for q in ch]
    put(stage='probe_q1', n_dead_start=int(dead[0].sum()), events=ev, ok=True)


def bisect_q1(a, B_, M, c0, q, x0, x1):
    """exact death of M Q1 row q along +x: the read volume of its star (clipped, EXACT) reaches 0; bisection to 1e-13"""
    EXACT[0] = True; star = np.nonzero((M.pn == q).any(1))[0]
    f = lambda x: vout_supp(Geo(a, B_, M, c0 + np.array([x, 0, 0]), mcells=star), star)
    f0, f1 = f(x0), f(x1); lo, hi = x0, x1; it = 0
    while hi - lo > 1e-13 and it < 60:
        mid = 0.5 * (lo + hi); fm = f(mid); it += 1
        if (fm > 0) == (f0 > 0):
            lo = mid
        else:
            hi = mid
    put(stage='bisect_q1', q1=int(q), star=[int(e) for e in star], f_x0=f0, f_x1=f1, x_death=hi, x_lo=lo, iters=it,
        f_m4=f(hi - 1e-4), f_m3=f(hi - 1e-3), f_m2=f(hi - 1e-2), ok=bool(f0 > 0 and f1 == 0))


def tiebreak_guard(on=True):
    """r1b's arm: the coplanar tie-break (TS1) lives only in core.m_surface_check (K0's surface route), off the operator's path.
    With the guard on, any call raises, which proves a build never reaches it."""
    _core.m_surface_check = _no_tiebreak if on else _M_SURFACE_CHECK


_M_SURFACE_CHECK = _core.m_surface_check


def constraint_spaces(G, Q, terms=None):
    """v05, the contract's declaration for this law's constraint role (engine.contract): the multiplier spaces in B's row order,
    each with its region, its rows, the coefficients of the constant psi = 1 in it, and its rows' integrals over the fluid (the
    constant's mass representation, G_p times the constant's coefficients). M holds the constant twice (Q1 hats sum to 1, P0
    cells sum to 1), so its first space (Q1) is the region's primary and P0 gives the gauge; R's DG P1 holds it once
    (1 = sqrt(V) phi_0 on each cell). The volume is the conserved quantity. Cached on Q."""
    if 'spaces' in Q:
        return Q['spaces']
    D = Q['D']; o1, o2 = Q['o1'], Q['o2']; nR = len(G.fc)
    cM = np.zeros(o2); cM[:o1] = 1.0; mM = np.asarray(Gp(G)[:o2][:, :o2] @ cM).ravel()       # int L_j (Q1), V_out (P0)
    ph = np.concatenate([np.ones(D['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D['W'], D['xq'] - D['c'][:, None])], 2) / np.sqrt(D['V'])[:, None, None]
    mR = np.einsum('eq,eqi->ei', D['w0'], ph).ravel()                                           # int phi_{e,j}: (sqrt V, ~0, ~0, ~0)
    cR = np.zeros((nR, 4)); cR[:, 0] = np.sqrt(D['V'])
    sp_ = [dict(name='M_q1', region='M', rows=np.arange(o1), const=np.ones(o1), mass=mM[:o1]),
           dict(name='M_p0', region='M', rows=np.arange(o1, o2), const=np.ones(o2 - o1), mass=mM[o1:o2]),
           dict(name='R_dg', region='R', rows=np.arange(o2, o2 + 4 * nR), const=cR.ravel(), mass=mR)]
    if o2 == o1:                                                         # r2t: Taylor-Hood on M holds the constant once (no P0, no gauge)
        sp_ = [s_ for s_ in sp_ if s_['name'] != 'M_p0']
    Q['spaces'] = sp_
    return sp_

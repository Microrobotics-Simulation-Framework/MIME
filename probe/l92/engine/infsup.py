"""infsup: r1c's beta route (one P0 row pinned per mesh, the generalised eigenproblem), the duplicate-row control, N's cost on
the Schur complement (P2), sigma's window read-outs (flatness, the float32 storage proxy, the low modes)."""
import time  # noqa: F401
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
import scipy.linalg as sla
from .core import *   # noqa: F401,F403
from .adjoint import *   # noqa: F401,F403
from .hold import *   # noqa: F401,F403
from .rt import JOB, put, EXACT, BCO   # noqa: F401


EPS32 = 2.0 ** -24


def pcl_live(G, live):
    """pressure classes on the live rows: M Q1 cut / out, M P0 cut / out, R Q1 rim layer / inner, R P0 rim layer / inner"""
    Rq, rq, o1, o2, o3, nr = layout(G); c = pclasses(G); z = np.zeros(nr, bool)
    c['Mp0_cut'] = z.copy(); c['Mp0_cut'][o1:o2] = G.status == 1; c['Mp0_out'] = c['Mp0'] & ~c['Mp0_cut']; del c['Mp0']
    c['Rp0_rim'] = z.copy(); c['Rp0_rim'][o3:] = G.cl == G.Kf - 1; c['Rp0_in'] = c['Rp0'] & ~c['Rp0_rim']; del c['Rp0']
    return {k: v[live] for k, v in c.items()}


def pins(G, live):
    """one live M P0 row of a whole outside cell and one live R P0 row (inner layer): removes G's two zero functions"""
    Rq, rq, o1, o2, o3, nr = layout(G); idx = np.nonzero(live)[0]
    a = [k for k, i in enumerate(idx) if o1 <= i < o2 and G.status[i - o1] == 0][0]
    bb = [k for k, i in enumerate(idx) if i >= o3 and G.cl[i - o3] == 0][0]
    return [a, bb]


def shares(v, cls):
    v2 = v ** 2; t = v2.sum(); return {k: round(float(v2[ix].sum() / t), 4) for k, ix in cls.items()}


def eig2(S, Gs, Bf, pn, pcl, label, dup=None):
    """raw: 12 lowest of S (eigh subset), lambda_max, residual |B^T v|/(|B|_2 |v|), nulls by the largest gap; function space: S, G
    with the two pinned rows removed (G SPD), generalised eigh lowest 10, lambda_top by eigsh with M = G. dup: index j of a
    planted duplicate of row j (pa81's control)."""
    t1 = time.time(); n = S.shape[0]; Bx = Bf
    if dup is not None:
        j = dup; Sd = np.empty((n + 1, n + 1)); Sd[:n, :n] = S; Sd[:n, n] = S[:, j]; Sd[n, :n] = S[j]; Sd[n, n] = S[j, j]; S = Sd
        Gs = sp.bmat([[Gs, None], [None, sp.csr_matrix([[Gs[j, j]]])]]).tocsr(); Bx = sp.vstack([Bf, Bf[j]]).tocsr(); n += 1
    nB = float(np.sqrt(spl.eigsh((Bx @ Bx.T).tocsc(), k=1, which='LA', return_eigenvectors=False)[0]))
    lmax = float(spl.eigsh(S, k=1, which='LA', tol=1e-8, return_eigenvectors=False)[0])
    w, V = sla.eigh(S, subset_by_index=[0, 11], check_finite=False)
    res = [float(np.linalg.norm(Bx.T @ V[:, i]) / nB) for i in range(12)]
    rat = w[1:7] / np.maximum(np.abs(w[:6]), 1e-300); k = int(np.argmax(rat)); nnull = k + 1 if rat[k] >= 1e3 else 0
    r = dict(label=label, n_p=n, lmax=lmax, S_rel=[float(x / lmax) for x in w], S_res=res, n_null_gap=nnull, gap=float(rat[k]),
             S_ln=float(w[nnull]), S_ln_rel=float(w[nnull] / lmax), S_next_rel=[float(x / lmax) for x in w[nnull + 1:nnull + 5]])
    if dup is None:
        r['ln_pshares'] = shares(V[:, nnull], pcl)
    vln = V[:, nnull].copy(); del V
    keep = np.setdiff1d(np.arange(n), pn); Gr = Gs[keep][:, keep].tocsc(); lu = spl.splu(Gr)
    Sr = np.ascontiguousarray(S[np.ix_(keep, keep)]); del S
    Mi = spl.LinearOperator(Gr.shape, matvec=lu.solve)
    ltop = float(spl.eigsh(Sr, k=1, M=Gr, Minv=Mi, which='LA', tol=1e-6, return_eigenvectors=False)[0])
    lam = sla.eigh(Sr, Gr.toarray(), subset_by_index=[0, 9], eigvals_only=True, overwrite_a=True, overwrite_b=True, check_finite=False)
    del Sr
    nf = int((lam / ltop < 1e-10).sum()); beta = np.sqrt(np.clip(lam, 0, None))
    r.update(n_fun_null=nf, beta_least=[float(x) for x in beta], beta_sum=float(beta[nf]) if nf < len(beta) else None,
             beta_top=float(np.sqrt(ltop)), t_eig=round(time.time() - t1, 1))
    return r, vln


def p2_point(G, A, h, sig, Bm, live, Gs, pn, pcl, label, old=False, dup=False, vshares=True):
    """one sigma: S of the held K (sigma 0: base, zero-diagonal rows removed), eig2, the least non-null mode's velocity response"""
    K = A['K'] if sig == 0 else (A['K'] + hmat(h, h['wK'], sig)).tocsr()
    fr = ~A['dir'] & (np.abs(K.diagonal()) > 0); Kf = sym(K, fr); Bf = Bm[live][:, fr].tocsr()
    t1 = time.time(); ps, Ku, fi = m.factor_pardiso(Kf, True); S = np.zeros((Bf.shape[0],) * 2); BT = Bf.T.tocsc()
    for i0 in range(0, Bf.shape[0], 256):
        i1 = min(i0 + 256, Bf.shape[0]); S[:, i0:i1] = Bf @ ps.solve(Ku, np.asarray(BT[:, i0:i1].todense()))
    S = 0.5 * (S + S.T); ts = round(time.time() - t1, 1)
    if old:
        b_old = infsup(S.copy(), Gs.toarray(), Bf, label + '_oldroute')
    jd = None
    if dup:
        Rq, rq, o1, o2, o3, nr = layout(G); idx = np.nonzero(live)[0]; cand = np.nonzero((idx >= o2) & (idx < o3))[0]
        jd = int(cand[np.argmax(G.B.lay[Rq[idx[cand] - o2]])])
        rd, _ = eig2(S.copy(), Gs, Bf, pn, pcl, label + '_CTL_dup', dup=jd)
        put(stage='P2pt', sigma=sig, kpos=fi['npos'], kneg=fi['nneg'], kpert=fi['perturbed'], n_u=int(fr.sum()), **rd, ok=True)
    r, v = eig2(S, Gs, Bf, pn, pcl, label)
    if vshares:
        u = ps.solve(Ku, Bf.T @ v); cl = share_cls(G, h, fr); r['ln_vshares'] = shares(u, cl)
    ps.free_memory(everything=True); del Ku
    put(stage='P2pt', sigma=sig, kpos=fi['npos'], kneg=fi['nneg'], kpert=fi['perturbed'], n_u=int(fr.sum()), t_schur=ts, **r,
        **({'beta_sum_oldroute': b_old} if old else {}), ok=bool(fi['perturbed'] == 0 and fi['nneg'] == 0))
    return r


def flat2(G, A, h, sigs, noisy, seeds, ctl_noise):
    """flatness (sigma's upper end) and a float32 storage proxy (lower end): st81's harmonic field, clean and with every stored entry
    of the factored matrix rounded by a relative 2^-24 (3 seeds); control noise ctl_noise must move it"""
    M = G.M; nM = M.nn; uf = lambda X: uex_h(X, G.c); XRn = G.XR[G.rn]
    z0 = np.zeros((G.nsc, 3)); z0[:nM][M.wall] = uf(M.X[M.wall]); sk = G.layR == 0; z0[nM:][sk] = uf(XRn[sk]); z0 = z0.ravel()
    outM = np.zeros(nM, bool); outM[M.vn[G.status == 0].ravel()] = True; outM &= ~inside_H(G, M.X) & ~M.wall; rfree = G.layR > 0
    ex = np.r_[uf(M.X[outM]), uf(XRn[rfree])]; sc = float(np.abs(ex).max()); K = A['K']
    cutM = np.zeros(nM, bool); cutM[M.vn[G.status == 1].ravel()] = True; cutM &= ~outM & ~M.wall   # M nodes on cut cells only (held ones included)
    LASTCUT = {}

    def solve(Kt, f, fr, noise=None):
        Kf = sym(Kt, fr); ps, Ku, fi = m.factor_pardiso(Kf, True, noise=noise); z = z0.copy(); z[fr] = ps.solve(Ku, f[fr] - Kt[fr] @ z0)
        ps.free_memory(everything=True); zz = z.reshape(-1, 3); LASTCUT['v'] = zz[:nM][cutM]; return np.r_[zz[:nM][outM], zz[nM:][rfree]], fi
    sol = {}; eb = None
    for sg in [0.0] + list(sigs):
        if sg == 0:
            Kt = K; f = np.zeros(3 * G.nsc); fr = ~A['dir'] & (np.abs(K.diagonal()) > 0)
        else:
            Kt = (K + hmat(h, h['wK'], sg)).tocsr(); f = hrhs(h, h['wK'], sg, uf); fr = ~A['dir']
        fz, fi = solve(Kt, f, fr); sol[sg] = fz; cz_ = LASTCUT['v']
        if sg == 0:
            eb = float(np.abs(fz - ex).max())
        smin = min(s_ for s_ in sol if s_ > 0) if any(s_ > 0 for s_ in sol) else None
        put(stage='flat', sigma=sg, noise=0.0, err_rel=float(np.abs(fz - ex).max()) / sc, move_vs_base=float(np.abs(fz - sol[0.0]).max()) / eb,
            move_vs_smin=(float(np.abs(fz - sol[smin]).max()) / eb) if smin is not None and sg > 0 else None, base_err=eb / sc,
            kneg=fi['nneg'], kpert=fi['perturbed'], ok=True)
        if sg in noisy:
            for nz, sd in [(EPS32, s_) for s_ in seeds] + ([(ctl_noise, 1)] if sg in (0.0, 1e-2) else []):
                fn, fi = solve(Kt, f, fr, noise=(nz, sd))
                put(stage='flat_noise', sigma=sg, noise=nz, seed=sd, move_vs_clean=float(np.abs(fn - fz).max()) / eb, n_cutonly=int(cutM.sum()),
                    cutonly_move=float(np.abs(LASTCUT['v'] - cz_).max()) / eb, cutonly_scale=float(np.abs(cz_).max()) / sc,
                    move_rms=float(np.sqrt(((fn - fz) ** 2).mean())) / eb, kneg=fi['nneg'], kpert=fi['perturbed'], ok=True)


def lowmodes(G, A, h, sig, k=12):
    """sigma's lower end in float64: the k lowest modes of K + H, unscaled and Jacobi-scaled, with their shares by class"""
    Kt = (A['K'] + hmat(h, h['wK'], sig)).tocsr(); fr = ~A['dir']; Af = sym(Kt, fr); cl = share_cls(G, h, fr); r = dict(sigma=sig)
    for sc_ in ('raw', 'jac'):
        if sc_ == 'jac':
            dj = 1 / np.sqrt(np.abs(Af.diagonal())); Af = (sp.diags(dj) @ Af @ sp.diags(dj)).tocsr(); Af = ((Af + Af.T) * 0.5).tocsr()
        ps, Ku, fi = m.factor_pardiso(Af, True)
        op = spl.LinearOperator(Af.shape, matvec=lambda v: ps.solve(Ku, v))
        w, V = spl.eigsh(Af, k=k, sigma=0.0, which='LM', OPinv=op, tol=1e-10); o = np.argsort(w); w, V = w[o], V[:, o]
        ps.free_memory(everything=True)
        lmax = float(spl.eigsh(Af, k=1, which='LA', tol=1e-6, return_eigenvectors=False)[0])
        sh = [shares(V[:, i], cl) for i in range(k)]
        r[sc_] = dict(nneg=fi['nneg'], kpert=fi['perturbed'], lmax=lmax, low=[float(x) for x in w], low_rel=[float(x / lmax) for x in w],
                      held_share=[round(s_['M_dead'] + s_['M_heldread'], 4) for s_ in sh], rim_share=[s_['R_rimlayer'] for s_ in sh],
                      n_on_held=int(sum(1 for s_ in sh if s_['M_dead'] + s_['M_heldread'] >= 0.5)))
        held = [i for i, s_ in enumerate(sh) if s_['M_dead'] + s_['M_heldread'] >= 0.5]
        r[sc_]['least_held'] = float(w[held[0]]) if held else None
    put(stage='lowmodes', **r, ok=True)

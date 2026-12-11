"""readout (eng84, wave 84): the body's force and torque from a converged saddle solve, and the checks that need no closed form.

The lead (F0's decision 1) is the variational read-out: the assembled momentum residual r = (K + H) z + B^T p - C3^T W t of the
converged held saddle, tested with the body's six rigid modes on the skin's data dofs, with the hold's body-targeted rows'
reactions included: R_var[i, j] = E_i . r_j - T_i . W (C3 z_j - t_j). E puts mode i on R's skin (lay 0; M's walls stay 0); T puts
it at the hold rows whose target is the body's data. The control is the traction integral over R's skin face.

F0's correction and option (a) (10 Dec): the build is 'grad_dd' (core.viscous; grad u : grad v + div u div v), whose variational
T-W is the Newtonian one less 2 mu V_h (the corrected read-out adds it back); 'strain' (2 mu eps:eps) is the target operator, held
back by the join's soft rotation (d11: R's free end nodes). The exact check is cavity(): R alone, a sphere in a spherical cavity.

Units and signs: B = bco int q div u (the adjoint form), so K u + B^T p = 0 is a(u, v) - int p_phys div v = 0 with
p_phys = -bco p. The read-out is the force (torque) that drives the body: F . U is the power it puts into the fluid, so the
resistance matrix is symmetric positive definite (decision 2). traction() takes the coefficients c = core.viscous(b, form) of
c0 grad u : grad v + c1 grad u^T : grad v + c2 div u div v ('strain': c = (1, 1, 0); 'grad_dd': (1, 0, 1)); grad_dd's natural traction differs from the Newtonian one, (grad u + grad u^T) n,
by a term in tangential derivatives only, which on a rigid skin adds 2 b0 V_body I to the torque-spin block and nothing to the
other blocks (derived; the traction control's two forms check it on every run).

Arms: the build reads the variational residual; CTL_traction_form (K's own stress) and CTL_traction_sym (Newtonian) are the
controls. Plants: plant_flip (one skin row's sign in the read-out), plant_nohold (the body-targeted hold reactions left out)."""
import time
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from .core import jac, m, viscous
from .adjoint import layout  # noqa: F401
from .hold import hmat, sym
from .core import jac as _jac  # noqa: F401
from .dg import phi_at
from .rt import put  # noqa: F401

U_RND = np.finfo(float).eps / 2          # unit roundoff, 2^-53
BLOCKS = dict(FU=(slice(0, 3), slice(0, 3)), TW=(slice(3, 6), slice(3, 6)), FW=(slice(0, 3), slice(3, 6)))


def rigid(X, c):
    """the six rigid modes at points X, (6, n, 3): translations e_k, rotations e_k x (x - c)"""
    d = np.asarray(X, float) - c; P = np.zeros((6, len(d), 3))
    for k in range(3):
        e = np.zeros(3); e[k] = 1.0; P[k, :, k] = 1.0; P[3 + k] = np.cross(e, d)
    return P


def body_maps(G, h):
    """E (3 nsc x 6): the rigid modes on the skin's data dofs (R's lay-0 nodes); M's walls stay 0. T (3 nh x 6): the modes at
    the hold rows whose target is the body's data (rows targeting R, and PIN, carry 0). sk: the skin dofs."""
    nM = G.M.nn; sk = np.nonzero(G.layR == 0)[0]; P = rigid(G.XR[G.rn[sk]], G.c)
    E = np.zeros((3 * G.nsc, 6)); idx = (3 * (nM + sk)[:, None] + np.arange(3)).ravel(); E[idx] = P.reshape(6, -1).T
    T = np.zeros((3 * len(h['hn']), 6)); bi = np.nonzero(h['body'])[0]
    if len(bi) and not h['pin']:
        T[(3 * bi[:, None] + np.arange(3)).ravel()] = rigid(h['X'][bi], G.c).reshape(6, -1).T
    return E, T, idx


def schur_dense(ps, Ku, Bl):
    """S = Bl K^-1 Bl^T (dense) from an existing factor"""
    S = np.zeros((Bl.shape[0],) * 2); BT = Bl.T.tocsc()
    for i0 in range(0, Bl.shape[0], 256):
        i1 = min(i0 + 256, Bl.shape[0]); S[:, i0:i1] = Bl @ ps.solve(Ku, np.asarray(BT[:, i0:i1].todense()))
    return 0.5 * (S + S.T)


def saddle(G, A, h, Q, sig, E, T, nref=2, S=None, keep_S=False, dtype=None, yarm='mass', drop=(), hold='self', cal=None, force=(),
           rig=None, S_plain=None, S_tag=None, b=None, form=None, ports=None, route=None):
    """the held saddle [K + H, B^T; B, -H_c] for the six rigid motions at once: data z_d = E (skin), hold targets t = T; free
    velocity and every kept pressure row solved by the dense Schur complement, then nref steps of refinement on the whole
    saddle. v05: the solve is the feasibility contract's (engine.contract.held_solve): the law's declared nulls (dg.constraint_spaces),
    verified at a computed floor; the data checked against them (a loud stop if incompatible); the Schur complement deflated in the
    Jacobi frame along the declared vectors, factored by an unpivoted Cholesky, and its definiteness judged at a computed floor (a
    loud stop naming the rows of an undeclared null). No row is dropped and no rank is decided.
    lead84: the operator is the held one by default. Velocity: K + sigma H_u (h, the caller's velocity hold). Constraint:
    hold='self' builds fold88's constraint self-hold (engine.selfhold.constraint_hold, sigma_p = sigma; needs cal=(b, mco, bco)),
    so the declared nulls are those no hold acts on (lead85: the hold is made orthogonal to the nulls its P0 rows act on, so cv and
    M's gauge s_M are both declared and deflated; lead84's lifting hold is constraint_hold(orth=False)); a contract hold dict is used as
    given; contract.no_hold(reason) is the only way to the unheld operator. rig: the rig's name for its declared precision guard
    (engine.declared.read_dtype: the duct's read-out runs in float64, and says why). Returns z (3 nsc x 6), p (n_p x 6), t, W, the
    contract's record (rec['operator']: what the solve saw; rec['dtype_guard']) and the hold's tag.
    lead85: rec['ledger'], the steady power ledger of every held read-out (ledger(): F.U against the viscous dissipation of both
    descriptions, the build form's excess, the rim, the two holds and the closure), booked in the run's dtype (dt) with its floor;
    the viscous coefficients come from cal (or b=).
    hrd: ports (name -> engine.ports port dict, or a bare mask) go to the contract's step, which makes each port's data compatible
    by its declared rule and records the correction (rec['port_data']); by default M's walls are one port (ports.box_walls, rule
    'least_norm'), which with the walls at rest moves nothing.
    fro: route 'sparse' (the build) or 'dense' (lead85's path, the control): contract.held_solve's route; with 'sparse', S and
    keep_S carry the step's Schur diagonal (dict route=sparse), not a dense S. route None (the default): 'dense' when the caller
    keeps S (keep_S) or hands in a dense S or S_plain (its drivers read S densely), 'sparse' otherwise."""
    from . import contract as ct
    from .dg import constraint_spaces
    from .declared import read_dtype, check_ends
    if hasattr(G, 'registry'):                                          # int6 (lead92): the end-node rule on every read-out (registry
        check_ends(G, A)                                                # 'end_nodes': free ends stop unless the build names them)
    if isinstance(hold, str):
        if hold != 'self':
            raise ValueError('hold: \'self\', a contract hold dict, or contract.no_hold(reason); not %r' % (hold,))
        if cal is None:
            raise ValueError("the read-out holds M's constraint rows by default: pass cal=(b, mco, bco), or hold=contract.no_hold(reason)")
        from .selfhold import constraint_hold
        hold = constraint_hold(G, Q, *cal, sigma_p=sig)
    dt, guard = read_dtype(rig, dtype)
    if route is None:
        route = 'dense' if (keep_S or isinstance(S, np.ndarray) or (S_plain is not None and np.ndim(S_plain[0]) == 2)) else 'sparse'
    Kh = (A['K'] + hmat(h, h['wK'], sig)).tocsr(); fr = ~A['dir']; W = sig * h['wK']; C3 = h['C3']; B = Q['B'].tocsr()
    zd = E.copy(); t = T.copy(); fx = C3.T @ (W[:, None] * t)
    if ports is None:
        from .ports import box_walls
        ports = dict(M_walls=box_walls(G))
    sol = ct.held_solve(Kh, B, fr, zd, fx, constraint_spaces(G, Q), nref=nref, S=S, S_tag=S_tag, yarm=yarm, dtype=dt, drop=drop, keep=True,
                        hold=hold, force=force, S_plain=S_plain, ports=ports, route=route)
    rec = sol['rec']; rec['dtype_guard'] = guard
    if rec.get('route') == 'sparse':                                          # fro: the bordered factor is done with (S keeps d alone)
        sol['defl'].free()
    z, p = sol['z'], sol['p']; r_h = (Kh @ z + B.T @ p - fx)[fr]; r_0 = (A['K'] @ z + B.T @ p - fx)[fr]; sc = np.abs(fx[fr]).max()
    rec['operator'].update(velocity_hold=dict(n_held=int(len(h['hn'])), sigma=float(sig)), mom_res_held=float(np.abs(r_h).max() / sc),
                           mom_res_unheld_K=float(np.abs(r_0).max() / sc))
    out = dict(z=z, p=p, t=t, W=W, Kh=Kh, fr=fr, lv=sol['lv'], B=B, rec=rec, hold=hold['tag'], Hl=sol['Hl'])
    bv = b if b is not None else (cal[0] if cal is not None else None)          # lead85: the ledger of every held read-out
    if hold.get('H') is None:
        rec['ledger'] = dict(booked=False, reason='unheld: ' + str(hold.get('reason')))
    elif bv is None:
        rec['ledger'] = dict(booked=False, reason='no viscous coefficients: pass cal=(b, mco, bco) or b=')
    else:
        t_l = time.time(); rec['ledger'] = dict(ledger(G, A, h, E, T, out, bv, form=form, dtype=dt), booked=True)
        rec['ledger']['t'] = round(time.time() - t_l, 2)
    if keep_S:
        out['S'] = sol['S']; out['S_tag'] = sol['S_tag']
    return out


def var_readout(A, h, E, T, sol, flip=None, nohold=False):
    """R_var = E^T r - T^T W (C3 z - t), r = (K + H) z + B^T p - C3^T W t (whole); with its rounding scale per entry.
    flip: a dof index whose sign the read-out takes reversed (plant); nohold: the body-targeted hold reactions left out (plant)."""
    z, p, t, W, Kh, B = sol['z'], sol['p'], sol['t'], sol['W'], sol['Kh'], sol['B']; C3 = h['C3']
    Wt = W[:, None] * t; r = Kh @ z + B.T @ p - C3.T @ Wt; hb = W[:, None] * (C3 @ z - t)
    rs = abs(Kh) @ np.abs(z) + abs(B).T @ np.abs(p) + abs(C3).T @ np.abs(Wt); hs = W[:, None] * (abs(C3) @ np.abs(z) + np.abs(t))
    Ee = E.copy()
    if flip is not None:
        Ee[flip] = -Ee[flip]
    R = Ee.T @ r - (0.0 if nohold else T.T @ hb); scale = np.abs(E).T @ rs + np.abs(T).T @ hs
    return R, scale, dict(r=r, hb=hb)


def energy(A, h, sol):
    """the discrete dissipation of each solve: D_K = z^T K z (the fluid's), D_H = |C3 z - t|^2_W (the hold's), and their rounding
    scales"""
    z, t, W = sol['z'], sol['t'], sol['W']; C3 = h['C3']; K = A['K']; e = C3 @ z - t
    DK = np.einsum('ij,ij->j', z, K @ z); DH = np.einsum('ij,ij->j', e, W[:, None] * e)
    sK = np.einsum('ij,ij->j', np.abs(z), abs(K) @ np.abs(z)); sH = np.einsum('ij,ij->j', np.abs(e), W[:, None] * (abs(C3) @ np.abs(z) + np.abs(t)))
    return DK, DH, sK + sH


def checks(R, scale, r, sol, A, h):
    """decision 2: per block the reciprocity asymmetry, the least eigenvalue, the energy identity; each against its floor.
    Floor of entry (i, j): unit roundoff x the read-out's input scale (|E|^T |r terms| + |T|^T |hold terms|), plus the solve's
    measured residuals' bound on that entry (|B z_i| . |p_j| + |u_f,i| . |r_f,j|; the read-out's algebra, docstring of
    readout). The energy identity's floor adds the dissipation's own rounding scale."""
    z, p, B, fr, lv = sol['z'], sol['p'], sol['B'], sol['fr'], sol['lv']
    Bz = np.abs(B @ z); Bz[~lv] = 0.0; uf = np.abs(z[fr]); rf = np.abs(r[fr])
    res = Bz.T @ np.abs(p) + uf.T @ rf                        # (6, 6): entry (i, j) bounds the residuals' share of R_ij
    fl = U_RND * scale + res
    DK, DH, sD = energy(A, h, sol); D = DK + DH
    out = {}
    for nm, (a, b) in BLOCKS.items():
        X = R[a, b]; Y = R[b, a].T; F = np.maximum(fl[a, b], fl[b, a].T)
        if nm == 'FW':
            asym = np.abs(X - Y); m_ = asym / F
        else:
            iu = np.triu_indices(3, 1); asym = np.abs(X - Y)[iu]; m_ = asym / F[iu]
        nrm = float(np.abs(np.r_[X.ravel(), Y.ravel()]).max())
        out[nm] = dict(asym_max=float(asym.max()), asym_rel=float(asym.max() / max(nrm, 1e-300)), asym_mult=float(m_.max()),
                       floor_max=float(F.max()), norm=nrm)
    ee = np.diag(R) - D; efl = U_RND * (np.diag(scale) + sD) + np.diag(res)
    Rs = 0.5 * (R + R.T); lam = np.linalg.eigvalsh(Rs); fnorm = float(np.abs(fl).max() * 6)
    out['energy'] = dict(res=[float(x) for x in ee], rel=[float(x) for x in ee / D], mult=[float(x) for x in np.abs(ee) / efl],
                         mult_max=float((np.abs(ee) / efl).max()), D=[float(x) for x in D], DH_share=[float(x) for x in DH / D])
    out['eig'] = dict(lam=[float(x) for x in lam], least_rel=float(lam[0] / lam[-1]), least_over_floor=float(lam[0] / fnorm))
    out['worst_mult'] = float(max([out[k]['asym_mult'] for k in BLOCKS] + [out['energy']['mult_max']]))
    return out


def skin_volume(G, ng=5):
    """int7 (lead93): the volume R's skin encloses, V_h = (1/3) int (x - c) . n_b dA on the lay-0 Q2 face (Gauss ng x ng), the
    arithmetic of traction()'s V_h (the torque's form term reads it: TORQUE_FORM_TERM)"""
    import numpy.polynomial.legendre as npl_
    gx, gw = npl_.leggauss(ng); a_, c_ = np.meshgrid(gx, gx, indexing='ij'); Pf = np.c_[a_.ravel(), c_.ravel(), -np.ones(ng * ng)]
    wf = np.outer(gw, gw).ravel(); N, dN = m.shape27(Pf); sk = np.nonzero(G.cl == 0)[0]; Xs = G.XR[G.vnR[sk]]
    xq = np.einsum('qn,enk->eqk', N, Xs); t1 = np.einsum('qn,enk->eqk', dN[:, :, 0], Xs); t2 = np.einsum('qn,enk->eqk', dN[:, :, 1], Xs)
    nv = np.cross(t1, t2); nv *= np.sign(np.einsum('eqk,eqk->eq', nv, xq - G.c))[:, :, None]; nv *= wf[None, :, None]
    return float(np.einsum('eqk,eqk->', xq - G.c, nv) / 3.0)


def traction(G, A, Q, z, p, b, bco, ng=5):
    """the control: drive force and torque = -int_skin sigma n_b dA over R's lay-0 face (Gauss ng x ng on the Q2 face), n_b out
    of the body, p_phys = -bco p (R's DG P1 at the face points). Returns R_form (sigma = -p_phys I + b0 grad u + b1 grad u^T +
    b2 div u I, K's own form), R_sym (-p_phys I + b0 (grad u + grad u^T)) and the skin's enclosed volume V_h."""
    import numpy.polynomial.legendre as npl_
    nM = G.M.nn; gx, gw = npl_.leggauss(ng); a_, c_ = np.meshgrid(gx, gx, indexing='ij'); Pf = np.c_[a_.ravel(), c_.ravel(), -np.ones(ng * ng)]
    wf = np.outer(gw, gw).ravel(); N, dN = m.shape27(Pf); sk = np.nonzero(G.cl == 0)[0]; Xs = G.XR[G.vnR[sk]]
    xq = np.einsum('qn,enk->eqk', N, Xs); t1 = np.einsum('qn,enk->eqk', dN[:, :, 0], Xs); t2 = np.einsum('qn,enk->eqk', dN[:, :, 1], Xs)
    nv = np.cross(t1, t2); nv *= np.sign(np.einsum('eqk,eqk->eq', nv, xq - G.c))[:, :, None]; nv *= wf[None, :, None]   # n_b dA
    _, Ji = jac(Xs, dN); dNx = np.einsum('qnd,eqdk->eqnk', dN, Ji)
    zr = z.reshape(-1, 3, z.shape[1])[nM + G.ridx[G.vnR[sk]]]                       # (e, 27, 3, modes)
    Gu = np.einsum('eqnk,enim->eqikm', dNx, zr)                                    # d_k u_i
    D = Q['D']; o2 = Q['o2']; ph = phi_at(D, np.repeat(sk, ng * ng), xq.reshape(-1, 3)).reshape(len(sk), ng * ng, 4)
    pc = p[o2 + 4 * sk[:, None] + np.arange(4)]                                    # (e, 4, modes)
    pp = -bco * np.einsum('eqj,ejm->eqm', ph, pc)                                  # p_phys
    dv = np.einsum('eqiim->eqm', Gu); I3 = np.eye(3)
    sig_f = (-pp + b[2] * dv)[:, :, None, None, :] * I3[None, None, :, :, None] + b[0] * Gu + b[1] * np.swapaxes(Gu, 2, 3)
    sig_s = (-pp)[:, :, None, None, :] * I3[None, None, :, :, None] + b[0] * (Gu + np.swapaxes(Gu, 2, 3))
    d = xq - G.c; out = {}
    for nm, sg in (('form', sig_f), ('sym', sig_s)):
        tr = np.einsum('eqikm,eqk->eqim', sg, nv); F = -tr.sum((0, 1))
        Tq = np.stack([-np.cross(d, tr[..., mi]).sum((0, 1)) for mi in range(tr.shape[-1])], 1)
        out[nm] = np.r_[F, Tq]
    Vh = float(np.einsum('eqk,eqk->', d, nv) / 3.0)
    return out['form'], out['sym'], Vh


def compare(Ra, Rb):
    """per block: max |Ra - Rb| over the block's own norm (D9's measure: each block against its own norm)"""
    out = {}
    for nm, (a, b) in BLOCKS.items():
        X, Y = Ra[a, b], Rb[a, b]; nrm = max(float(np.abs(X).max()), float(np.abs(Y).max()), 1e-300)
        out[nm] = dict(diff=float(np.abs(X - Y).max()), rel=float(np.abs(X - Y).max() / nrm), norm=nrm)
    X, Y = Ra[3:6, 0:3], Rb[3:6, 0:3]; nrm = max(float(np.abs(X).max()), float(np.abs(Y).max()), 1e-300)
    out['WF'] = dict(diff=float(np.abs(X - Y).max()), rel=float(np.abs(X - Y).max() / nrm), norm=nrm)
    return out


def cavity(G, b, bco, form, ng=5):
    """the exact check (F0, 10 Dec): R alone on H80's own block coordinates (B.X: spherical layers, before the rim's reshape),
    skin moved rigidly, the outer free layer held at rest: a sphere (radius a, the skin) in a concentric spherical cavity (radius
    the rim's). Stokes with R's DG P1 rows (build_Rdg on R alone: the rim face carries u = 0, so its missing term is 0) and the
    named viscous form; the six motions; the variational read-out and the Newtonian traction. Exact: T = 8 pi mu a^3 b^3 /
    (b^3 - a^3); the drag 6 pi mu a U (1 - l^5) / (1 - 9 l / 4 + 5 l^3 / 2 - 9 l^5 / 4 + l^6), l = a / b [from memory: the
    sphere in a spherical container, Happel and Brenner; a secondary check]."""
    import copy
    from .adjoint import kmat
    from .dg import dg_basis, build_Rdg
    G2 = copy.copy(G); G2.XR = G.B.X; G2.pieces = []; nM = G.M.nn; nR = G.nR; nl = G.nl
    Rr = m.rule(ng); TD, TW = Rr['D'], Rr['W']; Pr = [[[] for _ in range(3)] for _ in range(3)]
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G2.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); nd = G.ridx[G.vnR[ce]]
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((np.einsum('eq,eqa,eqb->eab', w0, dN[..., k], dN[..., l]).ravel(), np.repeat(nd, 27, axis=1).ravel(), np.tile(nd, (1, 27)).ravel()))
    K = kmat(Pr, nR, b, form=form); D2 = dg_basis(G2); Bd, _ = build_Rdg(G2, D2, bco); B = Bd[:, 3 * nM:].tocsr()
    skin = G.layR == 0; rim = G.layR == nl; dd = np.repeat(skin | rim, 3); fr = ~dd
    c = G.c; Xs = G2.XR[G.rn]; rs = np.linalg.norm(Xs[skin] - c, axis=1); ro = np.linalg.norm(Xs[rim] - c, axis=1)
    E = np.zeros((3 * nR, 6)); si = (3 * np.nonzero(skin)[0][:, None] + np.arange(3)).ravel(); E[si] = rigid(Xs[skin], c).reshape(6, -1).T
    from . import contract as ct
    sq = np.sqrt(D2['V']); ph = np.concatenate([np.ones(D2['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D2['W'], D2['xq'] - D2['c'][:, None])], 2) / sq[:, None, None]
    cR = np.zeros((len(sq), 4)); cR[:, 0] = sq                          # v05: R alone declares one space; sealed (skin and rim data): cv_R
    spaces = [dict(name='R_dg', region='R', rows=np.arange(B.shape[0]), const=cR.ravel(), mass=np.einsum('eq,eqi->ei', D2['w0'], ph).ravel())]
    sol = ct.held_solve(K, B, fr, E, np.zeros_like(E), spaces, nref=2, hold=ct.no_hold('R alone in a spherical cavity: no M rows, nothing to hold'))
    z, p, lv = sol['z'], sol['p'], sol['lv']; r = K @ z + B.T @ p; R = E.T @ r
    zf = np.zeros((3 * G.nsc, 6)); zf[3 * nM:] = z
    _, Rs, Vh = traction(G2, None, dict(D=D2, o2=0), zf, p, list(viscous(b, form)), bco, ng)
    a_, b_ = float(rs.mean()), float(ro.mean()); lam = a_ / b_; mu = b[0]
    T_ex = 8 * np.pi * mu * a_ ** 3 * b_ ** 3 / (b_ ** 3 - a_ ** 3)
    F_ex = 6 * np.pi * mu * a_ * (1 - lam ** 5) / (1 - 9 * lam / 4 + 2.5 * lam ** 3 - 9 * lam ** 5 / 4 + lam ** 6)
    return dict(form=form, a=[float(rs.min()), float(rs.max())], b=[float(ro.min()), float(ro.max())], n_p=int(B.shape[0]), contract=dict(nulls=sol['rec']['nulls'], lam_over_floor=sol['rec']['factor']['lam_over_floor'], gamma_over_floor=[max(f['over_floor']) for f in sol['rec']['check']['functionals']]),
                kneg=sol['rec']['kneg'], T_exact=T_ex, F_exact=F_ex, R_var=[[float(x) for x in row] for row in R], R_sym=[[float(x) for x in row] for row in Rs],
                T_var_rel=[float(x) for x in (np.diag(R)[3:] - T_ex) / T_ex], T_sym_rel=[float(x) for x in (np.diag(Rs)[3:] - T_ex) / T_ex],
                F_var_rel=[float(x) for x in (np.diag(R)[:3] - F_ex) / F_ex], F_sym_rel=[float(x) for x in (np.diag(Rs)[:3] - F_ex) / F_ex],
                V_h=Vh, twoV_over_T=float(2 * mu * Vh / T_ex))


def kform(P3, c):
    """K from assemble's gradient blocks P (A['P']) with the coefficients c = core.viscous(b, form): assemble's own last step"""
    cL, cT, cD = c; E_ = lambda i, j: sp.csr_matrix(([1.0], ([i], [j])), shape=(3, 3))
    K = sp.kron(P3[0][0] + P3[1][1] + P3[2][2], cL * sp.eye(3))
    for i in range(3):
        for j in range(3):
            K = K + cT * sp.kron(P3[j][i], E_(i, j)) + (cD * sp.kron(P3[i][j], E_(i, j)) if cD != 0 else 0)
    return K.tocsr()


def korn(G, A, b, Z=None, k=3):
    """d11's reference-free Korn test (THEORY_W84_D11 section 3.2): the k least lambda of K_strain x = lambda K_grad x on the free
    dofs, data on every boundary (M's walls and box faces, R's skin; under Z, d11's arm S, R's end nodes too), the hold left out of
    both. >= 1 on a conforming, exactly integrated mesh. The eigenvectors' subspace (orthonormalised, a projector) by its share on
    R's end nodes, R's next layer in, the rest of R, and M. Also kform on grad_dd's coefficients against A['K'] (rebuild_vs_A)."""
    from scipy.sparse.linalg import eigsh, LinearOperator
    from .core import viscous
    nM = G.M.nn; X = G.M.X; lo, hi = X.min(0), X.max(0); n3 = 3 * G.nsc
    Kb = kform(A['P'], viscous(b, 'grad_dd'))
    if Z is not None:                                                          # int6: A['K'] is arm S's (Z^T K Z) on a slaved build
        Kb = (Z.T @ Kb @ Z).tocsr()
    rebuild = float(abs(Kb - A['K']).max() / abs(A['K']).max())
    Ks = kform(A['P'], viscous(b, 'strain')); Kg = kform(A['P'], viscous(b, 'grad'))
    box = np.any((np.abs(X - lo) < 1e-12) | (np.abs(X - hi) < 1e-12), axis=1); data = A['dir'].copy(); data[:3 * nM] |= np.repeat(box, 3)
    grp = np.zeros(n3, int)                                                    # 0 M, 1 R inner, 2 R's layer nl - 1, 3 R's end nodes
    lay3 = np.repeat(G.layR, 3); grp[3 * nM:] = np.where(lay3 == G.nl, 3, np.where(lay3 == G.nl - 1, 2, 1))
    if Z is not None:
        Ks = (Z.T @ Ks @ Z).tocsr(); Kg = (Z.T @ Kg @ Z).tocsr(); data = data | (grp == 3)
    live = np.asarray(abs(Kg).sum(1)).ravel() > 0; fr = ~data & live
    Ksf = sym(Ks, fr); Kgf = sym(Kg, fr); ps, Ku, fi = m.factor_pardiso(Ksf, True); n = Ksf.shape[0]
    op = LinearOperator((n, n), matvec=lambda x: ps.solve(Ku, np.asarray(x, float).ravel()), dtype=float)
    lam, V = eigsh(Ksf, k=k, M=Kgf, sigma=0.0, OPinv=op, which='LM'); o = np.argsort(lam); lam, V = lam[o], V[:, o]
    ps.free_memory(everything=True); Vq, _ = np.linalg.qr(V); g = grp[fr]
    share = {nm: float((Vq[g == i] ** 2).sum() / k) for i, nm in enumerate(('M', 'R_inner', 'R_layer_nl-1', 'R_end_nodes'))}
    return dict(lam=[float(x) for x in lam], lam_min=float(lam[0]), subspace_share=share, n_free=int(n), K_neg_strain=int(fi['nneg']),
                n_box_nodes=int(box.sum()), rebuild_vs_A=rebuild, arm='S' if Z is not None else 'built')


# ------------------------------------------------------------------ lead85: the steady power ledger of a held read-out
# F.U (the variational read-out's power, column j: R_jj) = zK z + |C3 z - t|^2_W + p^T H p + (B z - H p)^T p - z_f^T r_f. The books
# split z^T K z by where K comes from, each recomputed from the field (not from K): M's cells (exact outside moments) and R's cells
# integrated pointwise (R's inner cells; and its folded outer cells when the fold integrates them pointwise) in three gradient
# families, L = int |grad u|^2, T = int grad u : grad u^T, D = int (div u)^2. The viscous dissipation is the strain form's
# 2 mu int eps:eps = s_L L + s_T T + s_D D (s = core.viscous(b, 'strain')); the build form's excess over it (grad_dd: a
# null Lagrangian, a boundary term on the skin and the rim) is its own line; the rim is the term K holds there that is no pointwise
# integral of the field (the Gram sub-cells' closure, or the rim tie's blocks and penalty); the holds are the velocity hold's
# sigma sum D w r^2 and the constraint hold's p^T H p. The closure is F.U less every line. Its floor: each line's a-priori
# rounding bound in the run's dtype, gamma_m u-multiples of the line's absolute scale (m stated per line), plus the solve's own
# residual bound |B z - H p|.|p| + |z_f|.|r_f| (the solve is not booked: it is the floor's share).
LEDGER_M = dict(grad=27, cell=27 * 27, fu=375, pair=8)    # terms summed: 27 hats a gradient, a 27 x 27 table a cell, a sparse row of
                                                         # K (125 nodes x 3), and numpy's pairwise sums (+ log2 N)


def _psum(X):
    """sum over the leading axis by numpy's pairwise summation (it applies along a contiguous last axis): X (N, ...) -> (...)"""
    return np.ascontiguousarray(np.moveaxis(X, 0, -1)).sum(-1)


def _fam_quad(dN, w, nodes, U3, dt):
    """L, T, D (3, ncol) in dt, their absolute scales (float64), the summed count, from a pointwise rule: dN (e, q, 27, 3), w (e, q),
    nodes (e, 27), U3 (nsc, 3, ncol). Every sum over points is pairwise"""
    Ue = U3[nodes]; nc = U3.shape[2]; Gr = np.einsum('eqak,eaic->eqikc', dN.astype(dt), Ue.astype(dt))
    Ga = np.einsum('eqak,eaic->eqikc', np.abs(dN), np.abs(Ue)); wd = w.astype(dt)[..., None]; wa = np.abs(w)[..., None]
    tr = np.einsum('eqiic->eqc', Gr); tra = np.einsum('eqiic->eqc', Ga)
    v = [_psum((wd * np.einsum('eqikc,eqikc->eqc', Gr, Gr)).reshape(-1, nc)), _psum((wd * np.einsum('eqikc,eqkic->eqc', Gr, Gr)).reshape(-1, nc)),
         _psum((wd * tr * tr).reshape(-1, nc))]
    a = [(wa * np.einsum('eqikc,eqikc->eqc', Ga, Ga)).reshape(-1, nc).sum(0), (wa * np.einsum('eqikc,eqkic->eqc', Ga, Ga)).reshape(-1, nc).sum(0),
         (wa * tra * tra).reshape(-1, nc).sum(0)]
    return np.array(v), np.array(a), int(Gr.shape[0] * Gr.shape[1])


def _fam_blocks(P, U3, dt):
    """L, T, D from gradient blocks P[k][l] (sparse, nodes): L = sum_k,i u_i P_kk u_i, T = sum_ij u_i P_ji u_j, D = sum_ij u_i P_ij u_j;
    each product summed pairwise over the nodes"""
    nc = U3.shape[2]; out = np.zeros((3, nc), dt); ab = np.zeros((3, nc)); Ud = U3.astype(dt); Ua = np.abs(U3)
    for i in range(3):
        for j in range(3):
            for fam, (k, l) in ((1, (j, i)), (2, (i, j))):
                out[fam] += _psum(Ud[:, i, :] * (P[k][l].astype(dt) @ Ud[:, j, :])); ab[fam] += (Ua[:, i, :] * (abs(P[k][l]) @ Ua[:, j, :])).sum(0)
            if i == j:
                for k in range(3):
                    out[0] += _psum(Ud[:, i, :] * (P[k][k].astype(dt) @ Ud[:, i, :])); ab[0] += (Ua[:, i, :] * (abs(P[k][k]) @ Ua[:, i, :])).sum(0)
    return out, ab


def ledger_books(G, A, z, dtype=np.float64):
    """the books' gradient families per place, recomputed from the field z (3 nsc x ncol; under arm S, z is mapped by A['Z']):
    'M' (M's cells, outside parts, exact moments), 'R' (R's cells integrated pointwise), 'rim' (the Gram sub-cells, or the rim tie's
    blocks), 'rim_KP' (Nitsche's penalty, one number a column). Each: values in dtype, absolute scales (float64), and the
    a-priori count of terms in one value's longest chain (inner sums + the pairwise depth), for the floor's gamma_m"""
    from .core import mcell_tab
    dt = np.dtype(dtype); M = G.M; nsc = G.nsc; nM = M.nn; lg2 = lambda n_: int(np.ceil(np.log2(max(n_, 2)))) + LEDGER_M['pair']   # noqa: E731
    zf = A['Z'] @ z if A.get('Z') is not None else z
    U3 = np.asarray(zf, float).reshape(nsc, 3, -1); nc = U3.shape[2]; out = {}
    # M: per table (whole cells share one per size), each cell's 27 x 27 contraction, then a pairwise sum over the cells
    grp = {}
    for e in np.nonzero((G.status == 0) | (G.status == 1))[0]:
        I = mcell_tab(G, e)[0]; grp.setdefault(id(I), (I, []))[1].append(e)
    v = np.zeros((3, nc), dt); ab = np.zeros((3, nc)); ncell = 0
    for I, es in grp.values():
        U = U3[M.vn[np.array(es)]]; Ud = U.astype(dt); Ua = np.abs(U); ncell += len(es)
        for i in range(3):
            for j in range(3):
                for fam, (k, l) in ((1, (j, i)), (2, (i, j))):
                    Ik = np.asarray(I[k][l]); v[fam] += _psum(np.einsum('eac,eac->ec', Ud[:, :, i], np.einsum('ab,ebc->eac', Ik.astype(dt), Ud[:, :, j])))
                    ab[fam] += np.einsum('ab,eac,ebc->c', np.abs(Ik), Ua[:, :, i], Ua[:, :, j])
                if i == j:
                    for k in range(3):
                        Ik = np.asarray(I[k][k]); v[0] += _psum(np.einsum('eac,eac->ec', Ud[:, :, i], np.einsum('ab,ebc->eac', Ik.astype(dt), Ud[:, :, i])))
                        ab[0] += np.einsum('ab,eac,ebc->c', np.abs(Ik), Ua[:, :, i], Ua[:, :, i])
    out['M'] = (v, ab, 2 * 27 + 9 + lg2(ncell) + len(grp))
    # R: the inner cells on Gauss 5 (assemble's rule), and the folded outer cells on the fold's storage rule when K integrates them
    point = getattr(G, 'rim', 'q2') == 'fold' and getattr(G, 'kout', 'gram') == 'point'
    fd = getattr(G, 'folded', G.cl == G.Kf - 1) if getattr(G, 'rim', 'q2') == 'fold' else (G.cl == G.Kf - 1)   # seam3d-h2: G.folded
    Rr = m.rule(5); TD, TW = Rr['D'], Rr['W']; pc = np.nonzero(~fd)[0]; v = np.zeros((3, nc), dt); ab = np.zeros((3, nc)); nmax = 0; nb = 0
    for i0 in range(0, len(pc), 128):
        ce = pc[i0:i0 + 128]; X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); a_, b_, n_ = _fam_quad(dN, w0, nM + G.ridx[G.vnR[ce]], U3, dt); v += a_; ab += b_; nmax = max(nmax, n_); nb += 1
    if point:
        from . import fold as _fold
        oc = _fold.folded_cells(G)
        for i0 in range(0, len(oc), 16):
            cc = oc[i0:i0 + 16]; S = _fold.storage(G, cc); dN = _fold._gx(S)
            a_, b_, n_ = _fam_quad(dN, S['W'], nM + G.ridx[G.vnR[cc]], U3, dt); v += a_; ab += b_; nmax = max(nmax, n_); nb += 1
    out['R'] = (v, ab, 27 + 9 + 2 + lg2(nmax) + nb)
    # the rim: the Gram sub-cells' closure (K's Sig_k^T W Sig_l), or the tie's gradient blocks and penalty
    zero = (np.zeros(nc, dt), np.zeros(nc), 0)
    if not point:
        gr = A['gr']; Wv = 1.0 / gr['V']; nsub = len(Wv)
        s = [np.stack([gr['Sig'][k].astype(dt) @ U3[:, i, :].astype(dt) for i in range(3)], 1) for k in range(3)]   # (nsub, 3, nc)
        sa = [np.stack([abs(gr['Sig'][k]) @ np.abs(U3[:, i, :]) for i in range(3)], 1) for k in range(3)]
        Gr = np.stack(s, 2); Ga = np.stack(sa, 2); wd = Wv.astype(dt)[:, None]; wa = np.abs(Wv)[:, None]   # (nsub, i, k, nc)
        v = np.array([_psum(wd * np.einsum('sikc,sikc->sc', Gr, Gr)), _psum(wd * np.einsum('sikc,skic->sc', Gr, Gr)),
                      _psum(wd * np.einsum('siic->sc', Gr) ** 2)])
        ab = np.array([(wa * np.einsum('sikc,sikc->sc', Ga, Ga)).sum(0), (wa * np.einsum('sikc,skic->sc', Ga, Ga)).sum(0),
                       (wa * np.einsum('siic->sc', Ga) ** 2).sum(0)])
        nrow = int(np.diff(gr['Sig'][0].tocsr().indptr).max())
        out['rim'] = (v, ab, nrow + 9 + 2 + lg2(nsub)); out['rim_KP'] = zero
    else:
        tie = A.get('tie')
        if tie is None:
            out['rim'] = (np.zeros((3, nc), dt), np.zeros((3, nc)), 0); out['rim_KP'] = zero
        else:
            v, ab = _fam_blocks(tie['P'], U3, dt); nrow = max(int(np.diff(tie['P'][k][l].tocsr().indptr).max()) for k in range(3) for l in range(3))
            out['rim'] = (v, ab, nrow + 1 + 18 + lg2(nsc))
            if tie.get('KP') is not None:
                KP = tie['KP'].astype(dt)
                kv = sum(_psum(U3[:, i, :].astype(dt) * (KP @ U3[:, i, :].astype(dt))) for i in range(3))
                ka = sum((np.abs(U3[:, i, :]) * (abs(tie['KP']) @ np.abs(U3[:, i, :]))).sum(0) for i in range(3))
                out['rim_KP'] = (kv, ka, int(np.diff(tie['KP'].tocsr().indptr).max()) + 3 + lg2(nsc))
            else:
                out['rim_KP'] = zero
    return out


def ledger(G, A, h, E, T, sol, b, form=None, dtype=np.float64, plant_rel=0.01):
    """the steady power ledger of a held read-out, per column (the six rigid motions), booked in dtype: F.U; viscous (2 mu eps:eps,
    M and R); form (the build form's excess over the strain form, M and R); rim; hold_u (sigma sum D w r^2); hold_p (p^T H p);
    closure = F.U + wall - every line; floor (a-priori rounding of each line in dtype, plus the solve's residual bound). hrd: 'wall',
    the walls' power z_d . r on every data dof the body does not own (exactly 0 where the walls are at rest; with moving walls the
    ledger missed 36-38 % of F.U without it, g1rs); CTL_without_wall, the same closure with that line removed (the control). Plants: one
    description's viscous line booked x (1 + plant_rel), M and R in turn; detected where |closure| > floor. Also the books' sum
    against z^T K z (float64), which says whether the books partition K."""
    from .core import viscous
    from .contract import gam, unit
    dt = np.dtype(dtype); u = unit(dt); z, p, t, W, Kh, B, fr, lv = sol['z'], sol['p'], sol['t'], sol['W'], sol['Kh'], sol['B'], sol['fr'], sol['lv']
    C3 = h['C3']; Hl = sol.get('Hl'); nc = z.shape[1]; n_tot = z.shape[0]
    bk = ledger_books(G, A, z, dt); cB = np.array(viscous(b, form), float); cS = np.array(viscous(b, 'strain'), float)
    lines, scales, mlen = {}, {}, {}
    for reg in ('M', 'R'):
        v, ab, n_ = bk[reg]
        lines['viscous_' + reg] = (cS.astype(dt)[:, None] * v).sum(0); scales['viscous_' + reg] = (np.abs(cS)[:, None] * ab).sum(0)
        lines['form_' + reg] = ((cB - cS).astype(dt)[:, None] * v).sum(0); scales['form_' + reg] = (np.abs(cB - cS)[:, None] * ab).sum(0)
        mlen['viscous_' + reg] = mlen['form_' + reg] = n_
    v, ab, n_ = bk['rim']; kv, ka, nk = bk['rim_KP']
    lines['rim'] = (cB.astype(dt)[:, None] * v).sum(0) + kv; scales['rim'] = (np.abs(cB)[:, None] * ab).sum(0) + ka; mlen['rim'] = max(n_, nk)
    zd = z.astype(dt); td = t.astype(dt); Wd = W.astype(dt); C3d = C3.astype(dt)
    rmax = lambda X: int(np.diff(X.tocsr().indptr).max()) if X.nnz else 0   # noqa: E731
    lg2 = lambda n_: int(np.ceil(np.log2(max(n_, 2)))) + LEDGER_M['pair']   # noqa: E731
    e = C3d @ zd - td; lines['hold_u'] = _psum(Wd[:, None] * e * e)
    ea = abs(C3) @ np.abs(z) + np.abs(t); scales['hold_u'] = (np.abs(W)[:, None] * ea * ea).sum(0); mlen['hold_u'] = 2 * (rmax(C3) + 1) + 2 + lg2(C3.shape[0])
    if Hl is not None:
        pl = p[lv].astype(dt); lines['hold_p'] = _psum(pl * (Hl.astype(dt) @ pl))
        scales['hold_p'] = (np.abs(p[lv]) * (abs(Hl) @ np.abs(p[lv]))).sum(0); mlen['hold_p'] = rmax(Hl) + 1 + lg2(int(lv.sum()))
    else:
        lines['hold_p'] = np.zeros(nc, dt); scales['hold_p'] = np.zeros(nc); mlen['hold_p'] = 0
    Wt = Wd[:, None] * td; r = Kh.astype(dt) @ zd + B.T.astype(dt) @ p.astype(dt) - C3d.T @ Wt; hb = Wd[:, None] * e
    # int6 (lead92, F0's brief W84_INT6 item 6): every data dof is booked at the value the step delivered (z), not the value given (E):
    # a port makes the given data compatible (contract.receive), so on a moving wall z differs from E, and booking E there left
    # -sum (z - E) r in the closure (wt1's 1.3e-7 / 1.4e-6 F.U at its near-wall poses; int6 probe C). The given-value booking is kept as
    # the control (CTL_given_data); D_port is the difference. Where the step changes no datum the two are equal, bit for bit
    sup = np.abs(E).sum(1) > 0; frb = np.asarray(fr, bool); Ez = np.where((sup & ~frb)[:, None], z, E)
    FU = _psum(Ez.astype(dt) * r) - _psum(T.astype(dt) * hb); FU_given = _psum(E.astype(dt) * r) - _psum(T.astype(dt) * hb)
    rs = abs(Kh) @ np.abs(z) + abs(B).T @ np.abs(p) + abs(C3).T @ (np.abs(W)[:, None] * np.abs(t))
    hs = np.abs(W)[:, None] * (abs(C3) @ np.abs(z) + np.abs(t)); FUa = np.einsum('ij,ij->j', np.abs(Ez), rs) + np.einsum('ij,ij->j', np.abs(T), hs)
    # hrd: the walls' power, on every data dof the body does not own (M's walls; zero, bit for bit, where the walls are at rest)
    wd = ~np.asarray(fr, bool) & ~(np.abs(E).sum(1) > 0); P_wall = _psum(zd[wd] * r[wd]); Pa_wall = np.einsum('ij,ij->j', np.abs(z[wd]), rs[wd])
    order = ('viscous_M', 'viscous_R', 'form_M', 'form_R', 'rim', 'hold_u', 'hold_p')
    total = sum(lines[k].astype(dt) for k in order); closure = FU + P_wall - total; closure_nw = FU - total; closure_given = FU_given + P_wall - total
    fl_books = sum(float(gam(mlen[k] + 3, dt)) * scales[k] for k in order) + float(gam(len(order) + 1, dt)) * sum(scales[k] for k in order)
    m_fu = rmax(Kh) + rmax(B.T) + rmax(C3.T) + 3 + lg2(n_tot) + 1; fl_fu = float(gam(m_fu, dt)) * FUa; fl_wall = float(gam(m_fu, dt)) * Pa_wall
    Bz = B @ z; Hp = np.zeros_like(Bz)
    if Hl is not None:
        Hp[lv] = Hl @ p[lv]
    rBz = np.abs(Bz - Hp); rBz[~lv] = 0.0; rf = np.abs((Kh @ z + B.T @ p - C3.T @ (W[:, None] * t))[fr])
    res = np.einsum('ij,ij->j', rBz, np.abs(p)) + np.einsum('ij,ij->j', np.abs(z[fr]), rf)
    floor = fl_books + fl_fu + fl_wall + res; floor_nw = fl_books + fl_fu + res
    DK = np.einsum('ij,ij->j', z, A['K'] @ z); books_K = sum(lines[k].astype(float) for k in order if k not in ('hold_u', 'hold_p'))
    rec = dict(dtype=dt.name, form=form or 'build', coeffs_build=[float(x) for x in cB], coeffs_strain=[float(x) for x in cS],
               FU=[float(x) for x in FU], closure=[float(x) for x in closure], floor=[float(x) for x in floor],
               closure_over_floor=[float(abs(c_) / f_) for c_, f_ in zip(closure, floor)],
               closure_rel_FU=[float(abs(c_) / abs(f_)) for c_, f_ in zip(closure, FU)],
               floor_parts=dict(books=[float(x) for x in fl_books], FU=[float(x) for x in fl_fu], wall=[float(x) for x in fl_wall],
                                solve_residual=[float(x) for x in res]),
               CTL_given_data=dict(FU=[float(x) for x in FU_given], closure=[float(x) for x in closure_given],
                                   closure_over_floor=[float(abs(c_) / f_) for c_, f_ in zip(closure_given, floor)],
                                   closes=bool(all(abs(c_) <= f_ for c_, f_ in zip(closure_given, floor))),
                                   note='every data dof booked at the given value E (the ledger through lead91): the control'),
               D_port=[float(x) for x in (FU - FU_given)], n_data_delivered_differs=int(((Ez != E) & (sup & ~frb)[:, None]).any(1).sum()),
               wall=[float(x) for x in P_wall], share_wall=[float(a_ / f_) for a_, f_ in zip(P_wall, FU)], n_wall_dofs=int(wd.sum()),
               wall_moves=bool(np.any(z[wd] != 0)),
               CTL_without_wall=dict(closure=[float(x) for x in closure_nw], floor=[float(x) for x in floor_nw],
                                     closure_over_floor=[float(abs(c_) / f_) for c_, f_ in zip(closure_nw, floor_nw)],
                                     closure_rel_FU=[float(abs(c_) / abs(f_)) for c_, f_ in zip(closure_nw, FU)],
                                     closes=bool(all(abs(c_) <= f_ for c_, f_ in zip(closure_nw, floor_nw)))),
               books_vs_zKz_rel=[float(abs(a_ - b2) / max(abs(b2), 1e-300)) for a_, b2 in zip(books_K, DK)],
               place=dict(M_status=[int((G.status == 0).sum()), int((G.status == 1).sum())], R_pointwise_outer=bool(getattr(G, 'rim', 'q2') == 'fold'
                          and getattr(G, 'kout', 'gram') == 'point'), rim=('tie:' + getattr(G, 'rimtie', 'none')) if (getattr(G, 'rim', 'q2') == 'fold'
                          and getattr(G, 'kout', 'gram') == 'point') else 'gram', slave=A.get('Z') is not None))
    for k in order:
        rec[k] = [float(x) for x in lines[k]]
        rec['share_' + k] = [float(a_ / f_) for a_, f_ in zip(lines[k], FU)]
    rec['viscous'] = [float(a_ + b2) for a_, b2 in zip(lines['viscous_M'], lines['viscous_R'])]
    plants = {}
    for reg in ('M', 'R'):
        cp = closure - dt.type(plant_rel) * lines['viscous_' + reg]; plants[reg] = dict(over_floor=[float(abs(c_) / f_) for c_, f_ in zip(cp, floor)],
                                                                                      detected=[bool(abs(c_) > f_) for c_, f_ in zip(cp, floor)])
    rec['plant_viscous_x1.01'] = plants; rec['closes'] = bool(all(abs(c_) <= f_ for c_, f_ in zip(closure, floor)))
    # beside the a-priori floor (the verdict, never a false open), MIME's own convention (mime.core.ledger; SPIKE_W84_LT): 16 eps of
    # the step's scale (|F.U| + every line's magnitude), plus the solve's residual bound; a resolution line, not a bound
    f16 = 16 * float(np.finfo(dt).eps) * (np.abs(FU).astype(float) + np.abs(P_wall).astype(float) + sum(np.abs(lines[k]).astype(float) for k in order)) + res
    rec['floor_16eps'] = [float(x) for x in f16]; rec['closure_over_floor_16eps'] = [float(abs(c_) / f_) for c_, f_ in zip(closure, f16)]
    rec['resolves'] = bool(all(x <= 1 for x in rec['closure_over_floor_16eps']))
    rec['plant_viscous_x1.01_16eps'] = {reg: [bool(abs(c_ - plant_rel * l_) > f_) for c_, l_, f_ in zip(closure.astype(float), lines['viscous_' + reg].astype(float), f16)]
                                         for reg in ('M', 'R')}
    return rec

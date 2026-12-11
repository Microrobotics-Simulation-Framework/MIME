#!/usr/bin/env python3
"""wt2 (wave 84): SYN90's T2, the film with no seam. A sphere (R's skin, radius a = 1) centred in a spherical cavity of radius (1 + g) a:
every column wall-ended (engine.fold.wall_hit's cavity arm, M.cavity), M carrying nothing, so the block is R alone (no M, no join, no
hold, no cut, no rim pieces): R's Q2 cells on every layer, R's DG P1 rows (build_Rdg on R alone; the wall face is not integrated and
its data are 0), K on 'grad_dd' (Gauss 5), the skin moved rigidly (six modes), the contract's held_solve with no hold.
usage: WT2_ENG=<engine tree> python -I -B an/wt2.py <job.json> <out.jsonl>
Job keys: tag, n, hM (1.0), ny (8), gaps [...], arms [...], dtypes [...], h80 (H80 keys, e.g. {"Kf": 3, "declares": ["Kf"]}), beta (bool).
Arms:
  S      : the build. v0.8's column layout (bowH skin, outer cell th = 0.2 hR, every fraction scaled by (r_e - 1)/(F - 1) at a
           wall-ended column), R's end nodes data at the wall's value 0: what arm S (end nodes slaved to M's trace) gives when M
           carries nothing (its trace is 0). v0.8's checks run as built; a refusal on fold_floor or skin is named (a departure in
           every record), never detJ_cells.
  U<k>   : the resolution sweep (named arm): k uniform Q2 cells across the gap (H80 rebuilt with Kf = k declared), end nodes data.
  deg1   : the control that must fail: one layer through the gap of degree 1 across it (Kf 1, the mid layer slaved to the mean of
           its column's two ends). Both ends are data, so no velocity unknown remains: the read is the interpolated field's E^T K z.
Records: one JSON line each (engine.rt.put)."""
import os, sys, json, time, hashlib, traceback
ENG = os.environ['WT2_ENG']; sys.path.insert(0, ENG)
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
from engine import rt, fold, declared, contract as ct, readout as ro   # noqa: E402
from engine.rt import put, JOB, EXACT, BCO   # noqa: E402
from engine.core import setup, calibrate, skin_gap, m, jac, viscous   # noqa: E402
from engine.adjoint import kmat   # noqa: E402
from engine.dg import dg_basis, build_Rdg   # noqa: E402
from engine.declared import Breach   # noqa: E402

FORM = 'grad_dd'; F_COL = 1.6
job = json.load(open(sys.argv[1])); rt.start(job, sys.argv[2])
SHAS = {f: hashlib.sha256(open(os.path.join(ENG, f), 'rb').read()).hexdigest() for f in
        ['engine/' + x for x in sorted(os.listdir(ENG + '/engine')) if x.endswith('.py')]}
TREE = open(os.path.join(ENG, 'TREE')).read().strip() if os.path.exists(os.path.join(ENG, 'TREE')) else None
put(stage='provenance', driver_sha=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(), engine_tree=TREE, engine_sha=SHAS,
    engine_sha_all=hashlib.sha256(''.join(SHAS[k] for k in sorted(SHAS)).encode()).hexdigest(), job=job, ok=True)
POSE = {'xbs': [0.0], 'cy': 0.0, 'cz': 0.0}


def exact(g, mu):
    """Happel and Brenner (1965), the sphere in a concentric spherical container (Williams 1915 for translation; rotation by Lamb):
    F = 6 pi mu a U (1 - l^5) / (1 - 9 l / 4 + 5 l^3 / 2 - 9 l^5 / 4 + l^6), T = 8 pi mu a^3 Om b^3 / (b^3 - a^3), l = a / b"""
    a, b = 1.0, 1.0 + g; l_ = a / b
    F = 6 * np.pi * mu * a * (1 - l_ ** 5) / (1 - 9 * l_ / 4 + 2.5 * l_ ** 3 - 9 * l_ ** 5 / 4 + l_ ** 6)
    T = 8 * np.pi * mu * a ** 3 * b ** 3 / (b ** 3 - a ** 3)
    return F, T


class Blk:
    """R alone as a Geo-shaped object (the attributes engine.declared's checks, dg_basis, build_Rdg and readout.traction read)"""


def build_block(g, arm, ov):
    """fresh setup (so a Kf rebuild starts from the rung's keys), the cavity, the layout; v0.8's checks; returns (G, cal, recs)"""
    tag = JOB.get('tag'); JOB.clear(); JOB.update(dict(hM=float(job.get('hM', 1.0)), ny=int(job.get('ny', 8)), n=int(job['n']), tag=tag))
    if arm.startswith('U') or arm == 'deg1':
        k = 1 if arm == 'deg1' else int(arm[1:]); JOB['h80'] = dict(job.get('h80', {}), Kf=k, declares=['Kf'])
    elif job.get('h80'):
        JOB['h80'] = dict(job['h80'])
    a, T, B, sp3, M = setup(POSE); b, mco, bco = calibrate(sp3); BCO[0] = bco; EXACT[0] = True
    M.cavity = 1.0 + g; cen = (a['xbs'][0], a['cy'], a['cz'])
    G = Blk(); G.override = declared.set_override(ov); G.layout = 'column'; G.skin_build = None
    if arm == 'S':
        G.skin_build = fold.skin_construct(a, B, M, cen, F_COL, None, None, declared.OUTER_C)
    B.place(cen); G.B, G.M = B, M; G.c = c = np.asarray(B.cen, float); G.Kf = Kf = int(B.Kf); G.nl = nl = 2 * Kf
    if arm == 'S':
        G.XR, G.rim_dev, G.colinfo = fold.column_layout(B, Kf, c, M, F_COL, None, None, declared.OUTER_C)
    else:                                                                 # uniform fractions of the gap, no outer-cell rule
        B.ff = np.linspace(0.0, 1.0, nl + 1); G.XR, G.rim_dev, G.colinfo = fold.column_layout(B, Kf, c, M, F_COL, None, None, None)
    G.colwall = G.colinfo.pop('wall'); G.colfree = G.colinfo.pop('free', None); G.colinfo['skin'] = G.skin_build   # int7: lead93's free-rim mask
    G.fc = np.nonzero(B.free_c)[0]; G.vnR = B.vn[G.fc]; G.cl = B.cell_l[G.fc]
    G.hR = float(np.median(fold.rim_cell_size(G.XR, G.vnR[G.cl == Kf - 1]))); G.fh_max = fold.fold_height_max(B, Kf, G.XR)
    G.rn = np.unique(G.vnR); G.ridx = -np.ones(B.nn, int); G.ridx[G.rn] = np.arange(len(G.rn))
    G.layR = B.lay[G.rn]; G.nR = len(G.rn); G.nsc = M.nn + G.nR; G.pieces = []; G.body_rule = 'skin'
    _, dN0 = m.shape27(np.zeros((1, 3)))
    G.osg = np.sign(np.linalg.det(np.einsum('enk,nd->ekd', G.XR[G.vnR], dN0[0])))
    Xref = B.X.copy()
    for l_ in range(nl + 1):
        Xref[B.gb[:, l_]] = c[None] + (1.0 + (l_ / nl) * (F_COL - 1.0)) * B.bn
    G.osg_ref = np.sign(np.linalg.det(np.einsum('enk,nd->ekd', Xref[G.vnR], dN0[0])))
    return G, (b, mco, bco)


def checks(G, arm):
    """v0.8's checks as built: check_lengths on the column layout (rim 'fold': the default build's rule, so the fold floor and sigma's
    window are judged as v0.8 judges them), then check_cells on T2's block (rim 'q2': every cell a Q2 cell, det J on all; the skin
    lines). Raises Breach as v0.8 does. Also measures what v0.8's default rim (the fold) would hold here: its outer cells' det J."""
    G.rim = 'fold'; G.kout = 'point'; G.rimtie = 'lift'
    rl = declared.check_lengths(G) if arm == 'S' else {'outer_cell': dict(value='n/a (arm %s: uniform)' % arm, ok=None)}
    G.rim = 'q2'
    rc = declared.check_cells(G)
    oc = fold.outer_cells(G); S = fold.storage(G, oc); do = S['det'] * (G.osg[oc] * G.osg_ref[oc])[:, None]
    cg = fold.cell_geom(G)
    fold_info = dict(n_outer=int(len(oc)), n_folded_inverted=int((do <= 0).any(1).sum()), det_ratio_min_folded=float((do.min(1) / np.abs(do).mean(1)).min()),
                     th_min=float(cg['th'].min()), th_max=float(cg['th'].max()), fh_max=float(cg['fh'].max()), kinds={k: int((cg['kind'] == k).sum()) for k in set(cg['kind'])})
    return rl, rc, fold_info


def wall_geometry(G, g, ng=33):
    """the represented film: on every skin cell, the local gap |top(xi)| - |skin(xi)| (the same xi on the cell's two Q2 faces of its
    column, the top read from the outer cell) against g; and the skin's and the wall's radial deviations"""
    sk = np.nonzero(G.cl == 0)[0]; gx = np.linspace(-1.0, 1.0, ng); a_, b_ = np.meshgrid(gx, gx, indexing='ij')
    Ns = m.shape27(np.c_[a_.ravel(), b_.ravel(), -np.ones(ng * ng)])[0]; Nt = m.shape27(np.c_[a_.ravel(), b_.ravel(), np.ones(ng * ng)])[0]
    ocs = np.nonzero(G.cl == G.Kf - 1)[0]; nper = len(sk)
    # each skin cell's column: the outer cell whose top-face centre (node 14) lies on the ray of the skin face's centre (node 12)
    cs = G.XR[G.vnR[sk][:, 12]] - G.c; ct_ = G.XR[G.vnR[ocs][:, 14]] - G.c
    cs /= np.linalg.norm(cs, axis=1)[:, None]; ct_ /= np.linalg.norm(ct_, axis=1)[:, None]
    match = np.argmax(cs @ ct_.T, 1); cosm = float((cs * ct_[match]).sum(1).min())
    out = {}
    xs = np.einsum('qn,enk->eqk', Ns, G.XR[G.vnR[sk]]) - G.c; xt = np.einsum('qn,enk->eqk', Nt, G.XR[G.vnR[ocs[match]]]) - G.c
    rs = np.linalg.norm(xs, axis=2); rt_ = np.linalg.norm(xt, axis=2); gl = (rt_ - rs) / g
    out.update(gap_rel_min=float(gl.min()), gap_rel_max=float(gl.max()), wall_dev_min=float((rt_ - 1 - g).min()), wall_dev_max=float((rt_ - 1 - g).max()),
               skin_dev_min=float((rs - 1).min()), skin_dev_max=float((rs - 1).max()), ray_cos_min=cosm, n_cols=int(nper),
               ratio_dev=float(np.abs(rs / rt_ - 1 / (1 + g)).max()))
    # the squeeze source: each rigid mode's velocity normal to R's Q2 skin, (Om e_k x x) . n and (e_k . n) - (e_k . x / |x|), area-weighted
    gq, wq = np.polynomial.legendre.leggauss(6); A_, B_ = np.meshgrid(gq, gq, indexing='ij'); W2 = np.outer(wq, wq).ravel()
    N6, dN6 = m.shape27(np.c_[A_.ravel(), B_.ravel(), -np.ones(36)]); Xk = G.XR[G.vnR[sk]]
    xq = np.einsum('qn,enk->eqk', N6, Xk) - G.c; nv = np.cross(np.einsum('qn,enk->eqk', dN6[:, :, 0], Xk), np.einsum('qn,enk->eqk', dN6[:, :, 1], Xk))
    dA = np.linalg.norm(nv, axis=2) * W2[None]; nu = nv / np.linalg.norm(nv, axis=2)[..., None]; nu *= np.sign(np.einsum('eqk,eqk->eq', nu, xq))[..., None]; At = dA.sum(); ee = np.eye(3)
    rot = [np.einsum('eqk,eqk->eq', np.cross(ee[k][None, None], xq), nu) for k in range(3)]
    tra = [nu[..., k] - xq[..., k] / np.linalg.norm(xq, axis=2) for k in range(3)]
    out.update(rot_normal_rms=[float(np.sqrt((dA * v_ ** 2).sum() / At)) for v_ in rot], rot_normal_max=[float(np.abs(v_).max()) for v_ in rot],
               tra_normal_dev_rms=[float(np.sqrt((dA * v_ ** 2).sum() / At)) for v_ in tra], skin_area=float(At))
    return out


def operators(G, b, bco):
    """K (R alone, Gauss 5, the form), B (R's DG P1 rows on R alone), the DG basis"""
    nM = G.M.nn; nR = G.nR; Rr = m.rule(int(job.get('ngK', 5))); TD, TW = Rr['D'], Rr['W']; Pr = [[[] for _ in range(3)] for _ in range(3)]   # ngK: K's Gauss rule (5: assemble's)
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); nd = G.ridx[G.vnR[ce]]
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((np.einsum('eq,eqa,eqb->eab', w0, dN[..., k], dN[..., l]).ravel(), np.repeat(nd, 27, axis=1).ravel(), np.tile(nd, (1, 27)).ravel()))
    K = kmat(Pr, nR, b, form=FORM); D2 = dg_basis(G); Bd, nface = build_Rdg(G, D2, bco); B = Bd[:, 3 * nM:].tocsr()
    return K, B, D2


def spaces_of(D2, nrows):
    sq = np.sqrt(D2['V']); ph = np.concatenate([np.ones(D2['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D2['W'], D2['xq'] - D2['c'][:, None])], 2) / sq[:, None, None]
    cR = np.zeros((len(sq), 4)); cR[:, 0] = sq
    return [dict(name='R_dg', region='R', rows=np.arange(nrows), const=cR.ravel(), mass=np.einsum('eq,eqi->ei', D2['w0'], ph).ravel())]


def ledger_R(G, K, B, z, p, E, fr, lv, b, dt):
    """readout.ledger's arithmetic on R alone (no M, no rim, no hold): F.U = E . r, r = K z + B^T p; viscous_R and form_R from the field
    on every R cell (Gauss 5, assemble's rule, readout._fam_quad); wall = z_d . r on the data the body does not own (the end nodes);
    closure = F.U + wall - viscous_R - form_R; floor_16eps (MIME's resolution line) and the books against z^T K z"""
    dt = np.dtype(dt); nc = z.shape[1]; U3 = np.asarray(z, float).reshape(G.nR, 3, nc)
    Rr = m.rule(int(job.get('ngK', 5))); TD, TW = Rr['D'], Rr['W']; v = np.zeros((3, nc), dt); ab = np.zeros((3, nc)); nmax = 0; nb = 0
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); a_, b_, n_ = ro._fam_quad(dN, w0, G.ridx[G.vnR[ce]], U3, dt); v += a_; ab += b_; nmax = max(nmax, n_); nb += 1
    cB = np.array(viscous(b, FORM), float); cS = np.array(viscous(b, 'strain'), float)
    vis = (cS.astype(dt)[:, None] * v).sum(0); frm = ((cB - cS).astype(dt)[:, None] * v).sum(0)
    r = (K.astype(dt) @ z.astype(dt) + B.T.astype(dt) @ p.astype(dt)); FU = ro._psum(E.astype(dt) * r)
    wd = ~np.asarray(fr, bool) & ~(np.abs(E).sum(1) > 0); P_wall = ro._psum(z.astype(dt)[wd] * r[wd]) if wd.any() else np.zeros(nc, dt)
    closure = FU + P_wall - vis - frm
    Bz = B @ z; rBz = np.abs(Bz); rBz[~lv] = 0.0; rf = np.abs((K @ z + B.T @ p)[fr])
    res = np.einsum('ij,ij->j', rBz, np.abs(p)) + np.einsum('ij,ij->j', np.abs(z[fr]), rf)
    f16 = 16 * float(np.finfo(dt).eps) * (np.abs(FU).astype(float) + np.abs(P_wall).astype(float) + np.abs(vis).astype(float) + np.abs(frm).astype(float)) + res
    DK = np.einsum('ij,ij->j', z, K @ z)
    return dict(dtype=dt.name, FU=[float(x) for x in FU], closure=[float(x) for x in closure], closure_rel_FU=[float(abs(c_) / abs(f_)) for c_, f_ in zip(closure, FU)],
                wall=[float(x) for x in P_wall], n_wall_dofs=int(wd.sum()), viscous_R=[float(x) for x in vis], form_R=[float(x) for x in frm],
                share_form=[float(a_ / f_) for a_, f_ in zip(frm, FU)], solve_residual=[float(x) for x in res], floor_16eps=[float(x) for x in f16],
                resolves=bool(all(abs(c_) <= f_ for c_, f_ in zip(closure.astype(float), f16))),
                plant_viscous_x1_01_detected=[bool(abs(c_ - 0.01 * l_) > f_) for c_, l_, f_ in zip(closure.astype(float), vis.astype(float), f16)],
                books_vs_zKz_rel=[float(abs(a_ + b2 - c2) / max(abs(c2), 1e-300)) for a_, b2, c2 in zip(vis.astype(float), frm.astype(float), DK)])


def reads(G, b, bco, D2, K, B, z, p, E, g):
    """the variational read (the build), the torque's form correction (+ 2 mu V_h on 'grad_dd', F0 10 Dec) and the Newtonian traction
    (the control), against the closed form"""
    mu = float(b[0]); F_ex, T_ex = exact(g, mu); r = K @ z + B.T @ p; R = E.T @ r
    zf = np.zeros((3 * G.nsc, z.shape[1])); zf[3 * G.M.nn:] = z
    Rf, Rs, Vh = ro.traction(G, None, dict(D=D2, o2=0), zf, p, list(viscous(b, FORM)), bco, 5)
    ex = np.r_[[F_ex] * 3, [T_ex] * 3]; corr = np.r_[[0.0] * 3, [2 * mu * Vh] * 3]
    dg = np.diag(R); err = (dg + corr) / ex - 1; err_raw = dg / ex - 1; err_sym = np.diag(Rs) / ex - 1
    off = [float(np.abs(np.delete(R[:, k], k)).max() / ex[k]) for k in range(6)]
    pl = (dg + corr) / (1.01 * ex) - 1; pl_dev = np.abs((pl - err) + (1 + err) / 101.0)
    return dict(mu=mu, F_exact=F_ex, T_exact=T_ex, V_h=Vh, R=[[float(x) for x in row] for row in R], err=[float(x) for x in err], err_raw_var=[float(x) for x in err_raw],
                err_traction_sym=[float(x) for x in err_sym], offdiag_rel=off, worst_F=float(np.abs(err[:3]).max()), worst_T=float(np.abs(err[3:]).max()),
                plant_1pc=dict(err=[float(x) for x in pl], moved_minus_expected=[float(x) for x in pl_dev], ok=bool(pl_dev.max() <= 1e-12)))


def solve_arm(G, cal, g, arm, dtypes):
    b, mco, bco = cal; t0 = time.time(); K, B, D2 = operators(G, b, bco); t_op = time.time() - t0
    skin = G.layR == 0; rim = G.layR == G.nl; Xs = G.XR[G.rn]
    E = np.zeros((3 * G.nR, 6)); si = (3 * np.nonzero(skin)[0][:, None] + np.arange(3)).ravel(); E[si] = ro.rigid(Xs[skin], G.c).reshape(6, -1).T
    dd = np.repeat(skin | rim, 3)
    if arm == 'deg1':                                                     # the control: the mid layer = the mean of its column's ends
        mid = np.nonzero(G.layR == 1)[0]; col = G.B.gb; pos = -np.ones(G.B.nn, int); pos[G.rn] = np.arange(G.nR)
        z = E.copy(); s0 = pos[col[:, 0]]; s1 = pos[col[:, 1]]; s2 = pos[col[:, 2]]; ok = (s0 >= 0) & (s1 >= 0) & (s2 >= 0)
        for k in range(3):
            z[3 * s1[ok] + k] = 0.5 * (z[3 * s0[ok] + k] + z[3 * s2[ok] + k])
        n_left = int((~np.repeat(skin | rim, 3) & ~np.isin(np.arange(3 * G.nR), (3 * s1[ok][:, None] + np.arange(3)).ravel())).sum())
        p = np.zeros((B.shape[0], 6)); rd = reads(G, b, bco, D2, K, B, z, p, E, g)
        put(stage='solve', gap=g, arm=arm, dtype='float64', n_mid=int(ok.sum()), n_free_left=n_left, div_res_rel=float(np.abs(B @ z).max() / (abs(B) @ np.abs(z)).max()),
            **rd, t_op=round(t_op, 1), ok=bool(rd['worst_F'] > 0.05))
        return
    fr = ~dd; spaces = spaces_of(D2, B.shape[0])
    for dt in dtypes:
        t1 = time.time(); keep = bool(job.get('beta')) and dt == job.get('beta_from', 'float64')   # the kept S is float64 either way
        try:
            sol = ct.held_solve(K, B, fr, E, np.zeros_like(E), spaces, nref=2, hold=ct.no_hold('T2: R alone in a spherical cavity, M carries nothing: no hold'),
                                dtype=np.dtype(dt).type, keep=keep)
        except Exception as ex:
            put(stage='solve', gap=g, arm=arm, dtype=dt, stopped=type(ex).__name__, msg=str(ex)[:600], record=getattr(ex, 'record', None),
                tb=traceback.format_exc()[-1200:], ok=False)
            continue
        rec = sol['rec']; fa = rec['factor']; z, p, lv = sol['z'], sol['p'], sol['lv']
        rd = reads(G, b, bco, D2, K, B, z, p, E, g); lg = ledger_R(G, K, B, z, p, E, fr, lv, b, 'float64')
        lg32 = ledger_R(G, K, B, z, p, E, fr, lv, b, 'float32') if dt == 'float32' else None
        inertia_ok = not rec['lifted'] and bool(fa['definite']) and rec['kneg'] == 0 and rec['kpert'] == 0
        beta = None
        if keep:
            S = sol['S']; k = len(rec['nulls']); S += S.T; S *= 0.5
            if S.shape[0] <= 9000:
                w = np.linalg.eigvalsh(S)
            else:
                import scipy.linalg as sla
                w = sla.eigh(S, eigvals_only=True, subset_by_index=[0, k + 4], driver='evr', overwrite_a=True, check_finite=False)
            beta = dict(from_run=dt, eig_low=[float(x) for x in w[:k + 4]], n_nulls=k, beta2=float(w[k]), beta=float(np.sqrt(max(w[k], 0.0))),
                        beta_over_bco=float(np.sqrt(max(w[k], 0.0)) / bco), null_eig_over_beta2=float(abs(w[k - 1]) / w[k]) if k else None, n=int(len(w)))
            del S
        put(stage='solve', gap=g, arm=arm, dtype=dt, stopped=None, **rd, ledger=lg, ledger_f32books=lg32, beta=beta,
            nulls=rec['nulls'], lifted=rec['lifted'], kneg=rec['kneg'], kpert=rec['kpert'], definite=fa['definite'], lam_min=fa.get('lam_min'),
            floor=fa.get('floor'), lam_over_floor=fa.get('lam_over_floor'), route=rec.get('route'), route_reason=rec.get('route_reason'),
            n_u=rec['n_u'], n_p=rec['n_p'], n_live=rec['n_live'], n_dead=rec['n_dead'], sealed=rec.get('sealed'),
            rows_rank={k_: v_ for k_, v_ in (rec.get('rows_rank') or {}).items() if k_ in ('rank', 'n_live', 'ok', 'least_over_tol')},
            refine=rec.get('refine'), con_res_max=rec.get('con_res_max'), t_solve=round(time.time() - t1, 1), t_op=round(t_op, 1),
            inertia_ok=bool(inertia_ok), ok=bool(inertia_ok))
        del sol


def main():
    for arm in job['arms']:
        for g in job['gaps']:
            t0 = time.time(); named = []; G = None
            ov = {'seam_rule': "int7: R alone in the film (wt2's T2 block, no fold to carry H2q): column_layout's seam 'I'"} \
                if getattr(declared, 'SEAM_DEFAULT', 'I') != 'I' else {}
            for attempt in range(4):
                try:
                    G, cal = build_block(g, arm, ov); rl, rc, finfo = checks(G, arm); break
                except Breach as ex:
                    put(stage='refused', gap=g, arm=arm, attempt=attempt, entry=ex.entry, measured=ex.measured, line=ex.line, msg=str(ex)[:500], named_so_far=named, ok=True)
                    if ex.entry in ('fold_floor', 'skin') and ex.entry not in ov:
                        ov[ex.entry] = ('T2 (SYN90): v0.8 refuses the concentric film on %s (measured %r, line %r); named so the film can be read'
                                        % (ex.entry, ex.measured, ex.line))
                        named.append(ex.entry); G = None; continue
                    G = None; break
            if G is None:
                put(stage='gap_done', gap=g, arm=arm, built=False, t=round(time.time() - t0, 1), ok=False); continue
            gm = skin_gap(G); wg = wall_geometry(G, g)
            put(stage='layout', gap=g, arm=arm, n=int(job['n']), Kf=int(G.Kf), nR=int(G.nR), n_cells=int(len(G.fc)), n_skin_cells=int((G.cl == 0).sum()),
                hR=G.hR, fh_max=G.fh_max, colinfo={k: v for k, v in G.colinfo.items() if k != 'skin'}, skin_build=G.skin_build,
                build='strict' if not named else 'named:' + ','.join(named), checks_lengths=rl, checks_cells=rc, fold_would_hold=finfo,
                body_geometry=gm, film=wg, ok=True)
            if not job.get('build_only'):
                solve_arm(G, cal, g, arm, job.get('dtypes', ['float64']) if arm == 'S' else job.get('dtypes_sweep', ['float64']))
            put(stage='gap_done', gap=g, arm=arm, built=True, t=round(time.time() - t0, 1), ok=True)
            del G
    put(stage='done', ok=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        put(stage='fatal', error=repr(e), tb=traceback.format_exc()[-2500:], ok=False); sys.exit(1)

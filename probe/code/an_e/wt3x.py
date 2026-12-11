#!/usr/bin/env python3
"""filmx copy of wt3/an/wt3.py (only change: the job key 'dump' saves the mesh, data and solution per solve).
wt3 (wave 84): SYN90's T3, the film with a footprint. A sphere (R's skin, a = 1, centre 0) translating normal to the plane wall
x = -(1 + eps) (engine.fold.wall_hit's plane arm, M.plane), staged by columns per footprint n_f = l / w, l = sqrt(2 a eps) (b3's
footprint length), w the skin cells' width at the footprint (the -x cap: a node at the pole, four near-square cells around it).
The block is R alone (no M, no join, no hold, no cut, no rim pieces), as wt2's T2: R's Q2 cells on every layer, R's DG P1 rows
(build_Rdg on R alone), K on 'grad_dd' (Gauss 5). Arm S of the brief (R's end nodes slaved to M's trace) with M's trace the exact
field (an oracle M): the end nodes of free columns (r = F = 1.6) are data from Brenner's field (an/brenner.py: my own
Stimson-Jeffery solution, checked against Brenner's series as printed), the wall-ended end nodes are data 0, the skin moves at
U e_x (away from the wall); the outer data are made compatible by a port ('least_norm', engine.ports). The contract's held_solve
with no hold. The read: drag = E_x^T (K z + B^T p) (the variational read; for translation 'grad_dd' needs no correction).
The reference on the declared skin: Brenner's lam (6 pi mu a U lam) + the skin's shape correction to first order,
mu / U int delta |d_n u'|^2 dS (delta = the skin's radial departure from the sphere, Gauss 12 x 12 on every skin face).
usage: WT3_ENG=<engine tree> python -I -B an/wt3.py <job.json> <out.jsonl>
Job keys: tag, n, hM (1.0), ny (8), nfs [0.7, 1.5, 2.3, 3.5] (or eps [...]), arms [U1, U2, S, ...], free (bool: the no-wall control,
the unbounded Stokes field on the free ends), h80 (H80 keys for arm S). Arms: S = v0.8's bowH layout (v0.8's checks; a refusal on
fold_floor or skin is named, never detJ_cells); U<k> = k uniform Q2 cells across every column (H80 rebuilt with Kf = k declared)."""
import os, sys, json, time, hashlib, traceback
ENG = os.environ['WT3_ENG']; sys.path.insert(0, ENG); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np   # noqa: E402
from engine import rt, fold, declared, contract as ct, readout as ro   # noqa: E402
from engine.rt import put, JOB, EXACT, BCO   # noqa: E402
from engine.core import setup, calibrate, skin_gap, m, jac, viscous   # noqa: E402
from engine.adjoint import kmat   # noqa: E402
from engine.dg import dg_basis, build_Rdg   # noqa: E402
from engine.declared import Breach   # noqa: E402
import brenner as brn   # noqa: E402

FORM = 'grad_dd'; NOWALL = -1.0e6
job = json.load(open(sys.argv[1])); rt.start(job, sys.argv[2])
F_COL = float(job.get('F', 1.6))   # R's free column end radius (1.6, v0.8's); 'F' a named arm of the instrument (where the exact data sit)
SHAS = {f: hashlib.sha256(open(os.path.join(ENG, f), 'rb').read()).hexdigest() for f in
        ['engine/' + x for x in sorted(os.listdir(ENG + '/engine')) if x.endswith('.py')]}
TREE = open(os.path.join(ENG, 'TREE')).read().strip() if os.path.exists(os.path.join(ENG, 'TREE')) else None
HERE = os.path.dirname(os.path.abspath(__file__))
put(stage='provenance', driver_sha=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(),
    brenner_sha=hashlib.sha256(open(os.path.join(HERE, 'brenner.py'), 'rb').read()).hexdigest(), engine_tree=TREE,
    engine_sha_all=hashlib.sha256(''.join(SHAS[k] for k in sorted(SHAS)).encode()).hexdigest(), job=job, ok=True)
POSE = {'xbs': [0.0], 'cy': 0.0, 'cz': 0.0}


class Blk:
    """R alone as a Geo-shaped object (the attributes engine.declared's checks, dg_basis, build_Rdg and readout.traction read)"""


def build_block(eps, arm, ov):
    """fresh setup, the plane (or no wall), the layout; returns (G, cal)"""
    tag = JOB.get('tag'); JOB.clear(); JOB.update(dict(hM=float(job.get('hM', 1.0)), ny=int(job.get('ny', 8)), n=int(job['n']), tag=tag))
    if arm.startswith('U'):
        JOB['h80'] = dict(job.get('h80', {}), Kf=int(arm[1:]), declares=['Kf'])
    elif job.get('h80'):
        JOB['h80'] = dict(job['h80'])
    a, T, B, sp3, M = setup(POSE); b, mco, bco = calibrate(sp3); BCO[0] = bco; EXACT[0] = True
    M.plane = (0, 0, -(1.0 + eps) if eps is not None else NOWALL); cen = (a['xbs'][0], a['cy'], a['cz'])
    G = Blk(); G.override = declared.set_override(ov); G.layout = 'column'; G.skin_build = None
    if arm == 'S':
        G.skin_build = fold.skin_construct(a, B, M, cen, F_COL, None, None, declared.OUTER_C)
    B.place(cen); G.B, G.M = B, M; G.c = c = np.asarray(B.cen, float); G.Kf = Kf = int(B.Kf); G.nl = nl = 2 * Kf
    if arm == 'S':
        G.XR, G.rim_dev, G.colinfo = fold.column_layout(B, Kf, c, M, F_COL, None, None, declared.OUTER_C)
    else:
        B.ff = np.linspace(0.0, 1.0, nl + 1); G.XR, G.rim_dev, G.colinfo = fold.column_layout(B, Kf, c, M, F_COL, None, None, None)
    G.colwall = G.colinfo.pop('wall'); G.colinfo['skin'] = G.skin_build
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
    """v0.8's checks as built (wt2's): check_lengths on the column layout (rim 'fold'), check_cells (rim 'q2', det J, skin lines)"""
    G.rim = 'fold'; G.kout = 'point'; G.rimtie = 'lift'
    rl = declared.check_lengths(G) if arm == 'S' else {'outer_cell': dict(value='n/a (arm %s: uniform)' % arm, ok=None)}
    G.rim = 'q2'
    rc = declared.check_cells(G)
    return rl, rc


def pole_width(G):
    """w at the footprint: the four skin cells around the -x pole, each one's mean width in its two surface directions"""
    sk = np.nonzero(G.cl == 0)[0]; Fc = G.XR[G.vnR[sk]].reshape(len(sk), 3, 3, 3, 3)[:, :, :, 0] - G.c
    wi = np.linalg.norm(Fc[:, 1:, 1] - Fc[:, :-1, 1], axis=-1).sum(1); wj = np.linalg.norm(Fc[:, 1, 1:] - Fc[:, 1, :-1], axis=-1).sum(1)
    cen = Fc[:, 1, 1] / np.linalg.norm(Fc[:, 1, 1], axis=-1)[:, None]; k = np.argsort(-(cen @ np.array([-1.0, 0, 0])))[:4]
    nodes = Fc.reshape(-1, 3); nodes = nodes / np.linalg.norm(nodes, axis=1)[:, None]
    return dict(w=float(np.r_[wi[k], wj[k]].mean()), w_i=[float(x) for x in wi[k]], w_j=[float(x) for x in wj[k]],
                cell_centre_cos=[float(x) for x in (cen[k] @ np.array([-1.0, 0, 0]))], pole_node_cos=float((nodes @ np.array([-1.0, 0, 0])).max()))


def skin_samples(G, ng=12):
    """Gauss ng x ng on every skin face: points (relative to c), weights x |J| (the skin's own area)"""
    gq, wq = np.polynomial.legendre.leggauss(ng); A_, B_ = np.meshgrid(gq, gq, indexing='ij'); W2 = np.outer(wq, wq).ravel()
    N, dN = m.shape27(np.c_[A_.ravel(), B_.ravel(), -np.ones(ng * ng)]); sk = np.nonzero(G.cl == 0)[0]; Xk = G.XR[G.vnR[sk]]
    x = np.einsum('qn,enk->eqk', N, Xk) - G.c
    nv = np.cross(np.einsum('qn,enk->eqk', dN[:, :, 0], Xk), np.einsum('qn,enk->eqk', dN[:, :, 1], Xk))
    return x.reshape(-1, 3), (np.linalg.norm(nv, axis=2) * W2[None]).ravel()


def reference(G, eps, mu):
    """Brenner's force (or Stokes's, no wall) on the exact sphere, and the skin's first-order shape correction"""
    x, dA = skin_samples(G); r = np.linalg.norm(x, axis=1); dlt = r - 1.0
    th = np.arccos(np.clip(-x[:, 0] / r, -1, 1))                                     # from the wall side of the axis
    if eps is None:
        F0 = 6 * np.pi * mu; lam = 1.0; s2 = (1.5 * np.sin(th)) ** 2; br = None
    else:
        lam, tail = brn.lam_series(eps); F0 = 6 * np.pi * mu * lam; br = brn.Brenner(eps, mu=1.0)
        tq = np.pi * np.linspace(0, 1, 6001) ** 2; tq[0] = 1e-9
        s2 = np.interp(th, tq, br.wall_shear2(tq))
    dF = mu * float((dlt * s2 * dA).sum())
    fp = th < (np.sqrt(2 * eps) if eps is not None else 0.3)                       # within the footprint length of the pole
    gap = float((x[:, 0] + 1.0 + eps).min()) if eps is not None else None
    return dict(lam=lam, F_sphere=F0, dF_skin=dF, F_skin=F0 + dF, dF_rel=dF / F0, delta_min=float(dlt.min()), delta_max=float(dlt.max()),
                delta_fp_min=float(dlt[fp].min()) if fp.any() else None, delta_fp_max=float(dlt[fp].max()) if fp.any() else None,
                delta_fp_mean=float((dlt[fp] * dA[fp]).sum() / dA[fp].sum()) if fp.any() else None,
                skin_gap_min=gap, skin_gap_over_eps=(gap / eps if eps else None), area=float(dA.sum())), br


def operators(G, b, bco):
    nM = G.M.nn; nR = G.nR; Rr = m.rule(int(job.get('ngK', 5))); TD, TW = Rr['D'], Rr['W']; Pr = [[[] for _ in range(3)] for _ in range(3)]
    for i0 in range(0, len(G.fc), 128):
        ce = np.arange(i0, min(i0 + 128, len(G.fc))); X = G.XR[G.vnR[ce]]; det, Ji = jac(X, TD); w0 = TW[None] * np.abs(det)
        dN = np.einsum('qnd,eqdk->eqnk', TD, Ji); nd = G.ridx[G.vnR[ce]]
        for k in range(3):
            for l in range(3):
                Pr[k][l].append((np.einsum('eq,eqa,eqb->eab', w0, dN[..., k], dN[..., l]).ravel(), np.repeat(nd, 27, axis=1).ravel(), np.tile(nd, (1, 27)).ravel()))
    K = kmat(Pr, nR, b, form=FORM); D2 = dg_basis(G); Bd, nface = build_Rdg(G, D2, bco)
    if not job.get('no_rim_face'):                                           # wt3: the rim face, as every other face of R's rows
        Bd = (Bd + rim_face_rows(G, D2, bco)).tocsr()
    B = Bd[:, 3 * nM:].tocsr()
    return K, B, D2


def rim_face_rows(G, D, bco):
    """the rim face (d 2, s +1) of R's rim-layer cells in R's DG P1 rows, by engine.dg.rdg_parts's own face arithmetic. build_Rdg
    leaves it out (the join's rim pieces read M there; T2's wall face had data 0); with the exact field on the free ends the face's
    flux is the data's, so it is integrated here as every other face is."""
    import scipy.sparse as sp
    from engine.dg import face_tabs
    nM = G.M.nn; nRc = len(G.fc); ar3 = np.arange(3); sv = 1.0 / np.sqrt(D['V'])
    cols = 3 * (nM + G.ridx[G.vnR])[:, :, None] + ar3; rows = 4 * np.arange(nRc)[:, None] + np.arange(4)
    for (d, s, wf, N, d1, d2) in face_tabs():
        if not (d == 2 and s > 0):
            continue
        sel = np.nonzero(G.cl == G.Kf - 1)[0]
        Xs = G.XR[G.vnR[sel]]; xq = np.einsum('qn,enk->eqk', N, Xs)
        nv = np.cross(np.einsum('qn,enk->eqk', d1, Xs), np.einsum('qn,enk->eqk', d2, Xs))
        sg = s * G.osg[sel]; nv *= sg[:, None, None]
        ph = np.concatenate([np.broadcast_to(sv[sel][:, None, None], (len(sel), len(wf), 1)),
                             np.einsum('eij,eqj->eqi', D['W'][sel], xq - D['c'][sel][:, None]) * sv[sel][:, None, None]], 2)
        F = np.einsum('q,eqj,qa,eqk->ejak', wf, ph, N, nv)
        R_ = np.broadcast_to(rows[sel][:, :, None, None], F.shape).ravel(); C_ = np.broadcast_to(cols[sel][:, None], F.shape).ravel()
        return sp.coo_matrix((F.ravel() * bco, (R_, C_)), shape=(4 * nRc, 3 * G.nsc)).tocsr()


def spaces_of(D2, nrows):
    sq = np.sqrt(D2['V']); ph = np.concatenate([np.ones(D2['xq'].shape[:2] + (1,)), np.einsum('eij,eqj->eqi', D2['W'], D2['xq'] - D2['c'][:, None])], 2) / sq[:, None, None]
    cR = np.zeros((len(sq), 4)); cR[:, 0] = sq
    return [dict(name='R_dg', region='R', rows=np.arange(nrows), const=cR.ravel(), mass=np.einsum('eq,eqi->ei', D2['w0'], ph).ravel())]


def solve(G, cal, eps, arm, ref, br):
    b, mco, bco = cal; mu = float(b[0]); t0 = time.time(); K, B, D2 = operators(G, b, bco); t_op = time.time() - t0
    skin = G.layR == 0; rim = G.layR == G.nl; Xs = G.XR[G.rn]
    E = np.zeros((3 * G.nR, 6)); si = (3 * np.nonzero(skin)[0][:, None] + np.arange(3)).ravel(); E[si] = ro.rigid(Xs[skin], G.c).reshape(6, -1).T
    E0 = E[:, [0]]
    Xr = Xs - G.c; onwall = rim & (np.abs(Xr[:, 0] + 1.0 + eps) < 1e-12) if eps is not None else np.zeros(G.nR, bool)
    free_end = rim & ~onwall
    zd = E0.copy(); iF = np.nonzero(free_end)[0]
    if eps is None:
        u = brn.stokes_free(Xr[iF])
    else:
        zB = Xr[iF, 0] + 1.0 + eps; rho = np.hypot(Xr[iF, 1], Xr[iF, 2]); uz, ur = br.velocity(zB, rho)
        er = np.zeros((len(iF), 3)); nz = rho > 0; er[nz, 1] = Xr[iF[nz], 1] / rho[nz]; er[nz, 2] = Xr[iF[nz], 2] / rho[nz]
        u = uz[:, None] * np.array([1.0, 0, 0])[None] + ur[:, None] * er
    for k in range(3):
        zd[3 * iF + k, 0] = u[:, k]
    fr = ~np.repeat(skin | rim, 3); spaces = spaces_of(D2, B.shape[0])
    pmask = np.zeros(3 * G.nR, bool); pmask[(3 * iF[:, None] + np.arange(3)).ravel()] = True
    ports = {'outer': dict(mask=pmask, rule='least_norm', target=0.0)}
    t1 = time.time()
    try:
        sol = ct.held_solve(K, B, fr, zd, np.zeros_like(zd), spaces, nref=2, ports=ports,
                            hold=ct.no_hold('T3: R alone, the plane and the exact field on the free ends: no hold'))
    except Exception as ex:
        put(stage='solve', eps=eps, arm=arm, stopped=type(ex).__name__, msg=str(ex)[:800], record=getattr(ex, 'record', None),
            tb=traceback.format_exc()[-1200:], ok=False)
        return
    rec = sol['rec']; fa = rec['factor']; z, p = sol['z'], sol['p']
    r = K @ z + B.T @ p; Fv = float((E0[:, 0] * r[:, 0]).sum())
    if job.get('dump'):                                                      # filmx: the mesh, the data and the solution, for bk3x
        dd = os.environ['OUT'] if job['dump'] == '@OUT' else job['dump']
        np.savez(os.path.join(dd, '%s_%s_%g.npz' % (job.get('tag'), arm, eps if eps is not None else -1)), X=Xs - G.c,
                 cells=G.ridx[G.vnR], skin=skin, rim=rim, onwall=onwall, free_end=free_end, z=np.asarray(z)[:, 0], zd=zd[:, 0],
                 bn=G.B.bn, quads=G.B.quads, eps=-1.0 if eps is None else eps, F=Fv, F_skin=ref['F_skin'], F_sphere=ref['F_sphere'], mu=mu)
    zf = np.zeros((3 * G.nsc, 1)); zf[3 * G.M.nn:] = z
    try:
        Rf, Rs, Vh = ro.traction(G, None, dict(D=D2, o2=0), zf, p, list(viscous(b, FORM)), bco, 5); Ft = float(np.asarray(Rf)[0, 0])
    except Exception as ex:                                                  # the control read only
        Ft = None; put(stage='note', msg='traction control failed: %r' % (ex,), ok=True)
    e = Fv / ref['F_skin'] - 1; es = Fv / ref['F_sphere'] - 1
    pl = Fv / (1.01 * ref['F_skin']) - 1; pl_dev = abs((pl - e) + (1 + e) / 101.0)
    inertia_ok = not rec['lifted'] and bool(fa['definite']) and rec['kneg'] == 0 and rec['kpert'] == 0
    pd = rec.get('port_data') or {}
    put(stage='solve', eps=eps, arm=arm, stopped=None, mu=mu, F=Fv, F_traction=Ft, err=e, err_sphere_ref=es,
        err_traction=(Ft / ref['F_skin'] - 1 if Ft is not None else None), plant_1pc=dict(err=pl, moved_minus_expected=pl_dev, ok=bool(pl_dev <= 1e-12)),
        n_wall_end_nodes=int(onwall.sum()), n_free_end_nodes=int(free_end.sum()),
        port={k_: {kk: v_.get(kk) for kk in ('move_rel_max', 'n_dofs')} for k_, v_ in (pd.get('ports') or {}).items()},
        net_flux_in=pd.get('net_flux_in'), nulls=rec['nulls'], lifted=rec['lifted'], kneg=rec['kneg'], kpert=rec['kpert'], definite=fa['definite'],
        lam_min=fa.get('lam_min'), floor=fa.get('floor'), lam_over_floor=fa.get('lam_over_floor'), route=rec.get('route'),
        n_u=rec['n_u'], n_p=rec['n_p'], con_res_max=rec.get('con_res_max'), t_solve=round(time.time() - t1, 1), t_op=round(t_op, 1),
        inertia_ok=bool(inertia_ok), ok=bool(inertia_ok))


def main():
    for arm in job['arms']:
        # w at the footprint from this arm's block (no wall), then the gaps
        G0, _ = build_block(None, arm, {'skin': 'wt3: w is read on a no-wall layout', 'fold_floor': 'wt3: w only'} if arm == 'S' else {})
        pw = pole_width(G0); del G0
        poses = ([('free', None, None)] if job.get('free', True) else [])
        if job.get('eps'):
            poses += [('eps%g' % e, e, np.sqrt(2 * e) / pw['w']) for e in job['eps']]
        poses += [('nf%g' % nf, 0.5 * (nf * pw['w']) ** 2, nf) for nf in job.get('nfs', [])]
        put(stage='poses', arm=arm, n=int(job['n']), pole=pw, poses=[dict(label=l_, eps=e_, nf=nf_) for l_, e_, nf_ in poses], ok=True)
        for label, eps, nf in poses:
            t0 = time.time(); ov = {}; named = []; G = None
            for attempt in range(4):
                try:
                    G, cal = build_block(eps, arm, ov); rl, rc = checks(G, arm); break
                except Breach as ex:
                    put(stage='refused', label=label, eps=eps, arm=arm, attempt=attempt, entry=ex.entry, measured=ex.measured, line=ex.line, msg=str(ex)[:500], named_so_far=named, ok=True)
                    if ex.entry in ('fold_floor', 'skin') and ex.entry not in ov:
                        ov[ex.entry] = ('T3 (SYN90): v0.8 refuses the sphere-to-plane film on %s (measured %r, line %r); named so the film can be read'
                                        % (ex.entry, ex.measured, ex.line))
                        named.append(ex.entry); G = None; continue
                    G = None; break
            if G is None:
                put(stage='pose_done', label=label, eps=eps, arm=arm, built=False, t=round(time.time() - t0, 1), ok=False); continue
            ref, br = reference(G, eps, float(cal[0][0]))
            gm = skin_gap(G)
            wend = G.colwall; bn = G.B.bn
            cap = float(np.degrees(np.arccos(np.clip(-bn[wend, 0], -1, 1))).max()) if wend.any() else 0.0
            put(stage='layout', label=label, eps=eps, nf=nf, arm=arm, n=int(job['n']), w=pw['w'], Kf=int(G.Kf), nR=int(G.nR), n_cells=int(len(G.fc)),
                n_skin_cells=int((G.cl == 0).sum()), hR=G.hR, colinfo={k: v for k, v in G.colinfo.items() if k != 'skin'}, skin_build=G.skin_build,
                build='strict' if not named else 'named:' + ','.join(named), checks_lengths=rl, checks_cells=rc, body_geometry=gm,
                n_wall_cols=int(wend.sum()), cap_deg=cap, footprint_deg=float(np.degrees(np.arcsin(min(1.0, np.sqrt(2 * eps))))) if eps else None,
                ref=ref, ok=True)
            if not job.get('build_only'):
                solve(G, cal, eps, arm, ref, br)
            put(stage='pose_done', label=label, eps=eps, arm=arm, built=True, t=round(time.time() - t0, 1), ok=True)
            del G
    put(stage='done', ok=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        put(stage='fatal', error=repr(e), tb=traceback.format_exc()[-2500:], ok=False); sys.exit(1)

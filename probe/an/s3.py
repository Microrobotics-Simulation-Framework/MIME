#!/usr/bin/env python3
"""seam3d (wave 84): the seam's arms (Geo(seam=...): I, H2, Rs) on the duct's poses, then the held drag against the exact value.
wt1's driver (copied) with the job key seam (the arm) passed to Geo and a layout record of the arm.
usage: WT1_ENG=<engine tree> WT1_REF=<folder with stokes_sphere.py> python -I -B an/s3.py <job.json> <out.jsonl>
Job keys: tag, hM, ny, n (the duct rung), poses [[name, {xbs, cy, cz}], ...], c (the outer cell th = c hR; 0.2 is the default),
allow (registry entries the measurement arm may name when the strict build refuses on them: never detJ_cells), stages:
  build  : the strict build (only outer_cell named when c != 0.2), each refusal recorded; then the arm's build naming the allowed
           entries that fired (each a departure in every record from there)
  face   : arm (i): L3 (B z for the four linear fields, per row against |B| |z|; all, M, R, R at wall-ended columns) and the
           declared nulls' verify (|n^T B| against its floor on every column), first without the data face (the control), then
           with engine.seam.add_wall_pieces (the arm; G keeps it from here)
  locate : arm (ii): hold_rows on the build's body rule ('skin', onebody's one description), then the control body_rule 'sphere'
           (named override CTL_two_descriptions): LocateStop's nodes recorded
  held   : (iii): the held saddle (readout.saddle, the build's contract) with the exact unbounded field on M's walls, the rigid mode
           on the skin and the body-held rows; per dtype; drag against 6 pi mu a; the 1 % plant on the exact value
  plant  : a whole-cell inversion planted in the orientation check (declared.check_cells(plant=)): must stop
  kneg   : the 0.83 fh control's K inertia (K alone, and K + sigma H when the hold builds)
Records: one JSON line each (engine.rt.put); every build's override in every record."""
import os, sys, json, time, hashlib, subprocess, traceback, re
ENG = os.environ['WT1_ENG']; REF = os.environ['WT1_REF']
sys.path.insert(0, ENG); sys.path.insert(0, REF)
import numpy as np   # noqa: E402
from engine import rt, fold, declared, seam, contract as ct, readout as ro, locate as LOC   # noqa: E402
from engine.rt import put, JOB, EXACT, BCO   # noqa: E402
from engine.core import setup, calibrate, Geo, assemble, zfields, m   # noqa: E402
from engine.hold import hold_rows, hmat, sym   # noqa: E402
from engine.dg import build_dg, constraint_spaces   # noqa: E402
from engine.declared import sigma, Breach   # noqa: E402
import stokes_sphere as SS   # noqa: E402

FORM = 'grad_dd'
job = json.load(open(sys.argv[1])); rt.start(job, sys.argv[2])
_git = lambda *a: subprocess.run(['git', '-C', ENG] + list(a), capture_output=True, text=True).stdout.strip()   # noqa: E731
SHAS = {f: hashlib.sha256(open(os.path.join(ENG, f), 'rb').read()).hexdigest() for f in
        ['engine/' + x for x in sorted(os.listdir(ENG + '/engine')) if x.endswith('.py')]}
HEAD = _git('rev-parse', 'HEAD') or (open(os.path.join(ENG, 'TREE')).read().strip() if os.path.exists(os.path.join(ENG, 'TREE')) else None)
put(stage='provenance', driver_sha=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(), engine_head=HEAD, engine_sha=SHAS,
    engine_sha_all=hashlib.sha256(''.join(SHAS[k] for k in sorted(SHAS)).encode()).hexdigest(),
    ref_sha=hashlib.sha256(open(os.path.join(REF, 'stokes_sphere.py'), 'rb').read()).hexdigest(), job=job, ok=True)
KEYS = dict(hM=float(job.get('hM', 1.0)), ny=int(job.get('ny', 8)), n=int(job['n']))
if job.get('h80'):
    KEYS['h80'] = dict(job['h80'])
if job.get('uniform'):                                # int7 item (c): H80 rebuilt with Kf = k declared
    KEYS['h80'] = dict(KEYS.get('h80', {}), Kf=int(job['uniform']), declares=['Kf'])
C = float(job.get('c', declared.OUTER_C)); ALLOW = list(job.get('allow', [])); SEAM = job.get('seam', 'I')
assert 'detJ_cells' not in ALLOW, 'the measurement arm never names detJ_cells'


def geo_try(pose, kw, ov):
    """one Geo build (fresh setup, so H80's Kf rebuild starts from the rung's keys); returns (G, cal) or raises Breach"""
    tag = JOB.get('tag'); JOB.clear(); JOB.update(dict(KEYS, tag=tag))
    a, T, B_, sp3, M = setup(pose); b, mco, bco = calibrate(sp3); BCO[0] = bco; EXACT[0] = True
    cen = (a['xbs'][0], a['cy'], a['cz'])
    if job.get('uniform'):                            # int7 item (c): k uniform Q2 cells across the gap (wt2's U<k>; H80 Kf = k declared)
        B_.ff = np.linspace(0.0, 1.0, 2 * int(B_.Kf) + 1)
    G = Geo(a, B_, M, cen, override=dict(ov) if ov else None, **kw)
    for k_, v_ in job.get('attrs', {}).items():      # a named comparison arm's rule given in full (suite.build's way): kout, rimtie, lift
        setattr(G, k_, dict(v_) if isinstance(v_, dict) else v_)
    return G, (b, mco, bco)


def layout_rec(G, pname, arm):
    if getattr(G, 'layout', None) != 'column':
        put(stage='layout', pose=pname, arm=arm, n=KEYS['n'], layout=G.layout, rim=G.rim, nR=int(G.nR), nM=int(G.M.nn), Kf=int(G.Kf),
            n_Rcells=int(len(G.fc)), ncut=int((G.status == 1).sum()), n_pieces=int(len(G.pieces)), registry=G.registry, ok=True)
        return
    cg = fold.cell_geom(G); r_ = cg['th'] / cg['fh']; kind = np.asarray(cg['kind']).astype(str); seamc = (kind == 'seam') | (kind == 'wall')
    reg = {k: {kk: vv for kk, vv in v.items() if kk != 'construction'} for k, v in G.registry.items()} if hasattr(G, 'registry') else None
    import hashlib as _h
    put(stage='layout', pose=pname, arm=arm, seam=SEAM, seam_rule=(G.registry or {}).get('seam_rule'), n_folded=int(G.folded.sum()), XR_sha=_h.sha256(G.XR.tobytes()).hexdigest(), n=KEYS['n'], c=C, colinfo={k: v for k, v in G.colinfo.items() if k != 'skin'}, skin_build=G.colinfo.get('skin'),
        nR=int(G.nR), nM=int(G.M.nn), Kf=int(G.Kf), n_Rcells=int(len(G.fc)), ncut=int((G.status == 1).sum()), n_pieces=int(len(G.pieces)),
        th_over_fh_least=float(r_.min()), n_below_1p5=int((r_ < 1.5).sum()), n_seam_cells=int(seamc.sum()),
        th_over_fh_least_seam=float(r_[seamc].min()) if seamc.any() else None, kinds={k: int((kind == k).sum()) for k in set(kind)},
        n_centre_inverted=int((G.osg != G.osg_ref).sum()), registry=reg, ok=True)


def build(pname, pose):
    """the strict build, then the measurement arm naming each allowed entry that refused; returns (G, cal) or None"""
    kw = dict(tout_fh=float(job['tout_fh'])) if job.get('tout_fh') else ({} if job.get('geo', {}).get('layout') == 'bilinear' else dict(tout_hR=C))
    kw.update(job.get('geo', {})); kw['seam'] = SEAM
    ov = dict(job.get('override', {}))
    if job.get('uniform'):                            # int7 item (c): the outer cell is the last of k uniform cells; the rung's fractions
        k_ = int(job['uniform']); kw.pop('tout_hR', None); kw.update(tout=(1.6 - 1.0) / k_, skin='rung')
        ov['outer_cell'] = 'int7 item (c): %d uniform Q2 cells across the gap (no separate thin skin cell), comparison arm' % k_
    if not job.get('tout_fh') and 'tout_hR' in kw and C != declared.OUTER_C:
        ov['outer_cell'] = 'T1 measurement arm (SYN90 section 4): c %r, decides nothing about c' % C
    named = []
    for attempt in range(6):
        try:
            G, cal = geo_try(pose, kw, ov)
        except Breach as ex:
            put(stage='refused', pose=pname, attempt=attempt, entry=ex.entry, measured=ex.measured, line=ex.line, msg=str(ex)[:600], named_so_far=named,
                ok=bool(job.get('refusal_expected')))
            if ex.entry in ALLOW and ex.entry not in ov:
                ov[ex.entry] = 'T1 measurement arm: v0.8 refuses this pose on %s (measured %r, line %r); named so the three repairs can be read' % (ex.entry, ex.measured, ex.line)
                named.append(ex.entry); continue
            return None
        layout_rec(G, pname, 'strict' if not named else 'named:' + ','.join(named))
        return G, cal
    return None


def wall_rows(G, Q):
    """R's DG rows of the cells on a wall-ended column (4 a cell in G.fc's order, after o2)"""
    if getattr(G, 'colwall', None) is None:
        return np.zeros(0, int), 0
    wl = G.colwall; ends = G.B.cbase[G.fc]; cw = wl[ends].any(1); o2 = Q['o2']
    return (o2 + 4 * np.nonzero(cw)[0][:, None] + np.arange(4)).ravel(), int(cw.sum())


def l3_rec(G, Q):
    B = Q['B'].tocsr(); nr = B.shape[0]; o2 = Q['o2']; rw, ncw = wall_rows(G, Q); out = dict(n_rows=int(nr), o2=int(o2), n_R_rows=int(nr - o2),
                                                                                         four_x_cells=int(4 * len(G.fc)), n_wall_cells=ncw)
    sel = dict(all=np.ones(nr, bool), M=np.arange(nr) < o2, R=np.arange(nr) >= o2, R_wall=np.isin(np.arange(nr), rw))
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, 'HY', kind); r = B @ z; s_ = abs(B) @ np.abs(z); q = s_ > 1e-12 * s_.max(); rr = {}
        for nm, sl in sel.items():
            qq = q & sl
            if qq.any():
                v = np.abs(r[qq]) / s_[qq]; k = int(np.argmax(v)); rr[nm] = float(v[k]); rr[nm + '_row'] = int(np.nonzero(qq)[0][k])
            else:
                rr[nm] = None
        out[kind] = rr
    out['R_wall_max'] = max((out[k]['R_wall'] or 0.0) for k in ('const', 'rot', 'shear', 'ext'))
    out['R_max'] = max((out[k]['R'] or 0.0) for k in ('const', 'rot', 'shear', 'ext'))
    return out


def verify_rec(G, A, Q):
    B = Q['B'].tocsr(); fr = ~A['dir']; decl = ct.declare_nulls(B, fr, constraint_spaces(G, Q))
    nul = [(d['kind'], d['name']) for d in decl['nulls']]
    try:
        v = ct.verify(decl, B, fr); return dict(nulls=nul, stopped=None, verify=v, worst_over_floor=max(x['worst_over_floor'] for x in v))
    except ct.ContractStop as ex:
        mm = re.search(r'\|n\^T B\| = ([0-9.e+-]+) on column (\d+), ([0-9.e+-]+) x', str(ex))
        return dict(nulls=nul, stopped=type(ex).__name__, msg=str(ex)[:400], verify=ex.record.get('verify'),
                    nTB=float(mm.group(1)) if mm else None, column=int(mm.group(2)) if mm else None, over_floor=float(mm.group(3)) if mm else None)


def face_stage(G, cal, pname):
    b, mco, bco = cal; keep = None
    for arm in tuple(job.get('face_arms', ['data_face'])):
        t0 = time.time(); wp = None
        if arm == 'data_face':
            wp = seam.add_wall_pieces(G)
        try:
            A = assemble(G, 'HY', b, mco, form=FORM); Q = build_dg(G, A, bco, mco)
        except Exception as ex:
            put(stage='face', pose=pname, arm=arm, wall_pieces=wp, stopped=type(ex).__name__, msg=str(ex)[:600], tb=traceback.format_exc()[-1500:], ok=False)
            return None
        l3 = l3_rec(G, Q); vr = verify_rec(G, A, Q)
        ok = (l3['R_wall_max'] <= 1e-12 and vr['stopped'] is None) if arm == 'data_face' else True
        put(stage='face', pose=pname, arm=arm, wall_pieces=wp, L3=l3, verify=vr, n_dof=int(A['K'].shape[0]), n_p=int(Q['B'].shape[0]),
            t_stage=round(time.time() - t0, 1), ok=bool(ok))
        if arm == 'data_face':
            keep = (A, Q)
        else:
            del A, Q
    return keep


def locate_stage(G, cal, pname):
    b, mco, bco = cal; h_keep = None; ov0 = dict(G.override)
    for rule in ('skin', 'sphere'):
        if rule == 'sphere':
            G.body_rule = 'sphere'; G.override = dict(ov0, body_rule='CTL_two_descriptions: T1 (ii) control (the exact sphere back in the locate); must stop')
            declared.set_override(G.override)
        t0 = time.time()
        try:
            h = hold_rows(G, b, mco, form=FORM); i = h['info']
            put(stage='locate', pose=pname, rule=rule, stopped=None, n_held=i['n_held'], n_inH=i['n_inH'], n_located=i['n_located'], n_body=i['n_body'],
                n_err=i['n_err'], n_body_r_ge_1=i['n_body_r_ge_1'], n_located_r_lt_1=i['n_located_r_lt_1'], locate=i['locate'], body_r_max=i['body_r_max'],
                t_stage=round(time.time() - t0, 1), ok=bool(rule == 'skin' and i['n_err'] == 0))
            if rule == 'skin':
                h_keep = h
        except LOC.LocateStop as ex:
            rows = getattr(ex, 'rows', [])
            put(stage='locate', pose=pname, rule=rule, stopped='LocateStop', nodes=[r_['node'] for r_ in rows], rows=rows[:10], msg=str(ex)[:600],
                t_stage=round(time.time() - t0, 1), ok=bool(rule == 'sphere'))
    G.body_rule = 'skin'; G.override = ov0; declared.set_override(ov0)
    return h_keep


def exact_cols(G, h):
    """Zd (3 nsc x 6): skin = rigid mode k, M's walls = the exact unbounded field of mode k; Tt: body-held rows' targets = mode k"""
    nM = G.M.nn; wn = np.nonzero(G.M.wall)[0]; sk = np.nonzero(G.layR == 0)[0]; Xs = G.XR[G.rn[sk]]; Xw = G.M.X[wn]
    bi = np.nonzero(h['body'])[0]; Xb = h['X'][bi]
    Zd = np.zeros((3 * G.nsc, 6)); Tt = np.zeros((3 * len(h['hn']), 6))
    iw = (3 * wn[:, None] + np.arange(3)).ravel(); isk = (3 * (nM + sk)[:, None] + np.arange(3)).ravel(); ib = (3 * bi[:, None] + np.arange(3)).ravel()
    for k in range(6):
        Zd[isk, k] = ro.rigid(Xs, G.c)[k].ravel()
        if job.get('walls', 'exact') == 'exact':
            Zd[iw, k] = SS.field(Xw, G.c, k)[0].ravel()                   # else 'rest' (CTL_w0): the closed duct
        if not h['pin'] and len(bi):
            Tt[ib, k] = ro.rigid(Xb, G.c)[k].ravel()
    return Zd, Tt, dict(n_wall_nodes=int(len(wn)), n_skin=int(len(sk)), n_body_held=int(len(bi)),
                        wall_r_min=float(np.linalg.norm(Xw - G.c, axis=1).min()), wall_u_max=float(np.abs(Zd[iw, :3]).max()))


def held_stage(G, cal, A, Q, h, pname, arm, dtypes):
    b, mco, bco = cal; sig = sigma(); mu = float(b[0]); d = 6 * np.pi * mu
    Zd, Tt, info = exact_cols(G, h); E, T, _ = ro.body_maps(G, h); out = {}
    for dt in dtypes:
        t0 = time.time()
        try:
            sol = ro.saddle(G, A, h, Q, sig, Zd, Tt, cal=cal, form=FORM, dtype=np.dtype(dt).type, rig=None)
        except (ct.ContractStop, LOC.LocateStop, Breach, np.linalg.LinAlgError) as ex:
            put(stage='held', pose=pname, arm=arm, dtype=dt, stopped=type(ex).__name__, msg=str(ex)[:600], record=getattr(ex, 'record', None),
                t_stage=round(time.time() - t0, 1), ok=False)
            continue
        rec = sol['rec']; fa = rec['factor']; R, scale, _ = ro.var_readout(A, h, E, T, sol)
        err = [float((R[k, k] - d) / d) for k in range(3)]; offd = [float(np.abs(np.delete(R[:3, k], k)).max() / d) for k in range(3)]
        pl = [float((R[k, k] - 1.01 * d) / (1.01 * d)) for k in range(3)]; pl_dev = [abs((pl[k] - err[k]) + (1 + err[k]) / 101.0) for k in range(3)]
        lg = rec.get('ledger', {}); nulls = sorted(k_ for k_, _ in rec['nulls'])
        inertia_ok = nulls == ['conservation', 'gauge'] and not rec['lifted'] and bool(fa['definite']) and rec['kneg'] == 0 and rec['kpert'] == 0
        put(stage='held', pose=pname, arm=arm, dtype=dt, stopped=None, walls=job.get('walls', 'exact'), data=info, mu=mu, exact=d, drag_err=err, worst_drag_err=float(max(abs(e) for e in err)),
            drag_offdiag_rel=offd, R=[[float(x) for x in row] for row in R], scale_diag=[float(scale[k, k]) for k in range(6)],
            plant_1pc=dict(err=pl, moved_minus_expected=pl_dev, ok=bool(max(pl_dev) <= 1e-12)),
            nulls=rec['nulls'], lifted=rec['lifted'], kneg=rec['kneg'], kpert=rec['kpert'], definite=fa['definite'], lam_min=fa.get('lam_min'),
            floor=fa.get('floor'), lam_over_floor=(fa['lam_min'] / fa['floor']) if fa.get('lam_min') is not None and fa.get('floor') else None,
            route=rec.get('route'), route_reason=rec.get('route_reason'), n_u=rec['n_u'], n_p=rec['n_p'], n_live=rec['n_live'], n_dead=rec['n_dead'],
            port_data=rec.get('port_data'), rows_rank={k_: v_ for k_, v_ in (rec.get('rows_rank') or {}).items() if k_ in ('rank', 'n_live', 'ok', 'least_over_tol')},
            refine=rec.get('refine'), ledger=dict(booked=lg.get('booked'), closes=lg.get('closes'), resolves=lg.get('resolves'),
                                                  closure_rel_FU_max=max(lg['closure_rel_FU']) if lg.get('closure_rel_FU') else None),
            dtype_guard=rec.get('dtype_guard'), t_stage=round(time.time() - t0, 1), inertia_ok=bool(inertia_ok), ok=bool(inertia_ok))
        out[dt] = err; del sol
    return out


def plant_stage(G, pname):
    oc = fold.outer_cells(G); ic = np.setdiff1d(np.arange(len(G.fc)), oc); maj = 1.0 if (G.osg_ref > 0).sum() >= (G.osg_ref < 0).sum() else -1.0
    mi = ic[G.osg_ref[ic] != maj]; wl = G.colwall; cwc = wl[G.B.cbase[G.fc]].any(1); wi = ic[cwc[ic]]
    for nm, cand in (('minority', mi), ('wall_column', wi)):
        if not len(cand):
            put(stage='plant', pose=pname, which=nm, note='no candidate cell', ok=None); continue
        e = int(cand[0]); res = dict(cell=e)
        for ref in (True, False):
            try:
                r0 = declared.check_cells(G, plant=dict(invert=e), ref=ref)['detJ_cells']; res['ref' if ref else 'old_rule'] = dict(stopped=False, record=r0)
            except Breach as ex:
                res['ref' if ref else 'old_rule'] = dict(stopped=True, entry=ex.entry, measured=ex.measured)
        put(stage='plant', pose=pname, which=nm, **res, ok=bool(res['ref']['stopped']))


def kneg_stage(G, cal, pname):
    b, mco, bco = cal; A = assemble(G, 'HY', b, mco, form=FORM); fr = ~A['dir']; out = {}
    ps, Ku, fi = m.factor_pardiso(sym(A['K'], fr), True); out['K'] = dict(nneg=int(fi['nneg']), perturbed=int(fi['perturbed'])); ps.free_memory(everything=True)
    try:
        h = hold_rows(G, b, mco, form=FORM); Kh = (A['K'] + hmat(h, h['wK'], sigma())).tocsr()
        ps, Ku, fi = m.factor_pardiso(sym(Kh, fr), True); out['K_hold'] = dict(nneg=int(fi['nneg']), perturbed=int(fi['perturbed'])); ps.free_memory(everything=True)
    except LOC.LocateStop as ex:
        out['K_hold'] = dict(stopped='LocateStop', msg=str(ex)[:300])
    put(stage='kneg', pose=pname, **out, ok=bool(out['K']['nneg'] > 0))


def main():
    stages = job['stages']
    for pname, pose in job['poses']:
        t0 = time.time(); r = build(pname, pose)
        if r is None:
            put(stage='pose_done', pose=pname, built=False, t_pose=round(time.time() - t0, 1), ok=bool(job.get('refusal_expected'))); continue
        G, cal = r
        if 'plant' in stages:
            plant_stage(G, pname)
        if 'kneg' in stages:
            kneg_stage(G, cal, pname)
        AQ = face_stage(G, cal, pname) if ('face' in stages or 'held' in stages) else None
        h = locate_stage(G, cal, pname) if ('locate' in stages or 'held' in stages) else None
        if 'held' in stages:
            if AQ is None or h is None:
                put(stage='held', pose=pname, stopped='upstream', why='face' if AQ is None else 'locate', ok=False)
            else:
                for arm in job.get('arms', ['S' if job.get('slave') else 'build']):
                    A_, Q_, h_ = AQ[0], AQ[1], h
                    if arm == 'S':                            # a comparison arm: arm S, R's end nodes slaved to M's trace (hk's gram_S, cw's end iii)
                        Z, ed, inf = fold.slave_full(G); A_, h_, Q_ = fold.apply_slave(A_, h_, Q_, Z, ed)
                        put(stage='slave', pose=pname, n_end_dofs=int(ed.sum()), ok=True)
                    held_stage(G, cal, A_, Q_, h_, pname, arm, job.get('dtypes_S', job.get('dtypes', ['float64'])) if arm == 'S' else job.get('dtypes', ['float64']))
                    del A_, Q_, h_
        del G, AQ, h
        put(stage='pose_done', pose=pname, built=True, t_pose=round(time.time() - t0, 1), ok=True)
    put(stage='done', ok=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:
        put(stage='fatal', error=repr(e), tb=traceback.format_exc()[-2500:], ok=False); sys.exit(1)

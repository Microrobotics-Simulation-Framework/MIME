"""v05: the feasibility contract's suite (engine.contract). One job a rung; poses a comma list (default centred,off,near).
usage: python -I -B suite/contract.py <rung> <out.jsonl> [draws] [poses]
Every verdict is against a computed floor (the line is 1: value = measured / floor), so this file reads no lines file.
'TEST <name> <pose> PASS|FAIL|MEASURED value=..' a test, 'TEST <name>@plant_.. DETECTED|MISSED' a plant draw, 'SUITE ..' at the
end; exit 0 only if no test fails and no plant is missed.
- C1 the declared nulls verified on B (free columns; a gauge on every column); C2 the read-out's rigid data compatible; C3 the
  dead rows' data residual; C4 the deflated factor definite (float64), the read-out solved with no row dropped (C5: the
  constraint residual on every live row against its floor).
- Plants that must stop, every draw: a flux above the floor (@plant_flux, its size drawn 10 to 1000 x the floor), a deleted
  declaration (@plant_drop_cv, @plant_drop_gauge), a duplicate live row (@plant_dup_row, its two rows named; and in float32).
- The clean arms (must not stop): a flux at 0.1 x the floor (CTL_flux_below_floor, the count that passed).
- MEASURED: float32's check and factor; the gain of a planted unit wall flux through the solve with stop off, per residue arm
  (mass, the build; jacobi; euclid), amendment 2.
- int6 (lead92): the accuracy rows on the default build at centred and off (run_accuracy; registry drag_exact): ACC_drag_exact against
  the closed form (value = worst relative error / the rung's line), its plant @plant_exact_1pct and its control @free_ends (both must
  fail the row), ACC_torque_exact and ACC_drag_exact_s100 (MEASURED)."""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
import scipy.sparse.linalg   # noqa: E402,F401  (sp.linalg.norm)
from engine import rt   # noqa: E402
from engine.rt import put   # noqa: E402
from engine import contract as ct, ports as po, readout as ro   # noqa: E402
from engine.dg import constraint_spaces   # noqa: E402
from engine.hold import hmat   # noqa: E402
import suite as su   # noqa: E402

RES = []
RUNG = [None]   # lead84: the rung's name, the rig of engine.declared.DTYPE_GUARDS
ROUTE = 'dense'  # fro: this suite reads the dense S (its plants and float32 arms factor it directly): it is the dense route's suite, the
                 # control; the sparse route (the build, engine.sparse_cert) is held to it pose by pose by fro's an/xcheck.py (fro's own
                 # folder, not in this suite: int2, lead88: no suite test runs the sparse route; flow/INTEGRATION_W84.md)


def rig():
    """int2 (lead88): the rig whose declared precision guard applies: the rung's name on the default build, '<rung>:<cfg>' on a named
    comparison arm (engine.declared.DTYPE_GUARDS: the duct's float64 guard is the as-built arm's, 'duct:asbuilt'; F0 decision 2)"""
    return RUNG[0] if su.CFG['name'] == 'build' else '%s:%s' % (RUNG[0], su.CFG['name'])
su.POSES.setdefault('near', dict(xbs=[-0.229], cy=-0.47, cz=0.36))   # the read-out's third pose (an84/readout_run.py)
# int2 (lead88, F0 decision 1) declared a near CASE, R's box L 1.8, so that the outer cell then declared (th = 0.125 hR, 1.432 fold
# heights at this pose on the rung's own L 2.5 build) met the 1.5 fh floor. int5 (lead91, F0's brief W84_INT5 item 4): at the default
# c 0.2 the rung's own L 2.5 build meets the floor at near (int4: 2.291), so the special length is deleted (ideal 3): the near pose
# builds the rung itself, and the refusal control stays on the named c 0.125 arm (REG@near_floor_refusal: Breach every run).


def near_refusal(rung):
    """the refusal control: the rung's own build at near must stop at Geo on the fold floor (declared.Breach 'fold_floor').
    int4 (lead90): at the default c 0.2 the rung's own L 2.5 build at near meets the floor (th/fh about 1.6 x 1.432), so the control
    builds the named c 0.125 arm (suite.CFGS 'c0125', ct1's c) on the rung's own build. int5 (lead91): the default c 0.2 build there
    is now the near pose's own build (the special length deleted), so its separate record (REG_near_rung_build_c02) is gone: the
    pose's registry record carries its floor"""
    from engine.declared import Breach
    t0 = time.time(); keep = su.CFG['name']; su.CFG['name'] = 'c0125'
    try:
        su.build('near', rung)
    except Breach as ex:
        hit = ex.entry == 'fold_floor'
        say('REG@near_floor_refusal', 'near', float(hit), kind='plant', entry=ex.entry, measured=ex.measured, line=ex.line, t=round(time.time() - t0, 1),
            note="the rung's own build at the near pose, c 0.125 named (th/fh 1.432 < 1.5): DETECTED iff the build raises Breach on the fold floor")
        return
    finally:
        su.CFG['name'] = keep; su.set_override(None)
    say('REG@near_floor_refusal', 'near', 0.0, kind='plant', entry=None, t=round(time.time() - t0, 1),
        note="the rung's own build at the near pose built without a Breach: the floor did not refuse it (MISSED)")


def code_sha():
    root = os.path.dirname(HERE); fs = ['engine/' + f for f in sorted(os.listdir(os.path.join(root, 'engine'))) if f.endswith(('.py', '.json'))]
    fs += ['suite/' + f for f in sorted(os.listdir(HERE)) if f.endswith(('.py', '.json'))]
    return {f: hashlib.sha256(open(os.path.join(root, f), 'rb').read()).hexdigest() for f in fs}


def say(name, pose, value, kind='test', **rec):
    """kind test: PASS iff value <= 1 (value = measured / its floor); plant: DETECTED iff the plant stopped (value 1); measured"""
    if kind == 'plant':
        v = 'DETECTED' if value else 'MISSED'
    elif kind == 'measured':
        v = 'MEASURED'
    else:
        v = 'PASS' if value <= 1 else 'FAIL'
    RES.append((name, pose, v)); put(stage='test', name=name, pose=pose, value=float(value), verdict=v, **rec, ok=True)
    print(f'TEST {name} {pose} {v} value={float(value):.3e}', flush=True)
    return v


def run_pose(P, pose, rng, draws):
    """lead84: the build's step is the held one (fold88's constraint self-hold through the contract); v05's unheld step runs first
    as the control arm (records 'contract_unheld', its Schur complement reused by the held steps).
    lead85: the build's hold never acts on a declared null (cv and the gauge both declared, C1_hold_orthogonal; each one's deleted
    declaration stops); lead84's hold, which lifts the gauge, is the control arm ('contract_hold_acts', C1_lifted_by_hold,
    CTL_hold_acts_dtype_guard, and the forced-gauge plant on it)."""
    from engine.selfhold import constraint_hold
    from engine.declared import read_dtype
    G, A, h, Q, sig = P['G'], P['A'], P['h'], P['Q'], P['sig']
    Kh = (A['K'] + hmat(h, h['wK'], sig)).tocsr(); fr = ~A['dir']; W = sig * h['wK']; C3 = h['C3']; B = Q['B'].tocsr()
    E, T, sk = ro.body_maps(G, h); fx = C3.T @ (W[:, None] * T); spaces = constraint_spaces(G, Q); port = po.box_walls(G)
    ports = dict(M_walls=port['mask'], R_skin=A['dir'] & ~port['mask']); cal = (P['b'], P['mco'], P['bco'])
    s0 = ct.held_solve(Kh, B, fr, E, fx, spaces, ports=ports, keep=True, hold=ct.no_hold("control: v05's unheld operator"), route=ROUTE)
    put(stage='contract_unheld', pose=pose, **s0['rec'], ok=True)
    f0 = s0['rec']['factor']
    say('CTL_unheld', pose, 0.0, kind='measured', nulls=s0['rec']['nulls'], lam_min=f0['lam_min'], floor=f0['floor'], definite=f0['definite'])
    S0, lv0, se0 = s0.pop('S'), s0['lv'], s0['s_err']; del s0
    # lead85, the control arm: lead84's hold, which acts on the gauge and lifts it (orth=False); its float32 reading and guard
    # verdict are recorded (micro centred: the FAIL it reproduces), and the forced-gauge plant runs on it below
    ha = constraint_hold(G, Q, *cal, sigma_p=sig, orth=False)
    sa = ct.held_solve(Kh, B, fr, E, fx, spaces, ports=ports, keep=True, hold=ha, S_plain=[S0.copy(), lv0, se0], route=ROUTE)
    put(stage='contract_hold_acts', pose=pose, **sa['rec'], ok=True)
    vl = [v for v in sa['rec']['verify'] if 'H_lift_over_floor' in v]
    # the structural decision's margin on the control: each lifted candidate's |H n| must stand above its floor (value = floor / lift)
    say('C1_lifted_by_hold', pose, max([1.0 / max(v['H_lift_over_floor'], 1e-300) for v in vl] or [0.0]), lifted=vl, hold=ha['tag'])
    try:
        ra32 = ct.Deflated(sa['S'], sa['decl'], sa['lv'], s_err=sa['s_err'], dtype=np.float32, stop=False).rec
    except ct.IndefiniteFactor as ex:
        ra32 = ex.record
    ca32 = bool(ra32.get('definite', False)); _, gra = read_dtype(rig(), np.float32); fa_ = sa['rec']['factor']
    say('CTL_hold_acts_dtype_guard', pose, 0.0 if (gra is not None and gra['changed']) == (not ca32) else 2.0, kind='measured', hold=ha['tag'],
        nulls=sa['rec']['nulls'], lifted=sa['rec']['lifted'], lam_min=fa_['lam_min'], floor=fa_['floor'], f32_lam_min=ra32.get('lam_min'),
        f32_floor=ra32.get('floor'), f32_floor_over_lam=ra32.get('floor', np.nan) / ra32.get('lam_min', np.nan), float32_certifies=ca32,
        note="lead84's hold (acts on the gauge): 2 where its guard verdict fails (the FAIL reproduced), 0 where it passes")
    del sa
    hold = constraint_hold(G, Q, *cal, sigma_p=sig)
    sol = ct.held_solve(Kh, B, fr, E, fx, spaces, ports=ports, keep=True, hold=hold, S_plain=[S0.copy(), lv0, se0], route=ROUTE)
    rec = sol['rec']; decl = sol['decl']; lv = sol['lv']; Hl = sol['Hl']
    S, s_err, D = sol['S'], sol['s_err'], sol['defl']
    put(stage='contract', pose=pose, **rec, ok=True)
    # int4 (lead90, registry 'rows_rank'): a planted three-row dependence (a new row the sum of two live rows, each at unit norm), which
    # row_check (pairs) passes; the rank check must stop naming all three. Its own generator, so the draws below are unchanged
    rg3 = np.random.default_rng(840 + ['centred', 'off', 'near'].index(pose)); rowsB = np.nonzero(ct.live_rows(B, fr))[0]; n3 = max(3, draws // 4); det3 = 0
    for _ in range(n3):
        a_, b_ = (int(x) for x in rg3.choice(rowsB, 2, replace=False)); nb_ = B.shape[0]
        B3 = sp.vstack([B, B[a_] / sp.linalg.norm(B[a_]) + B[b_] / sp.linalg.norm(B[b_])]).tocsr(); d3 = dict(decl)
        for key_ in ('nulls', 'lifted'):
            d3[key_] = [dict(x, vec=np.r_[x['vec'], 0.0]) for x in decl.get(key_, [])]
        try:
            ct.row_check(B3, fr, spaces); pair = False
        except ct.DependentRows:
            pair = True
        try:
            r3 = ct.row_rank(B3, fr, d3); hit = False; named = []
        except ct.DependentRows as ex:
            r3 = ex.record['rows_rank']; named = [x['row'] for x in r3['dependent']]; hit = {a_, b_, nb_} <= set(named)
        det3 += hit
        say('C0_rows_rank@plant_three_row', pose, float(hit), kind='plant', rows=[a_, b_, nb_], named=named, pairs_saw_it=pair,
            rank=r3['rank'], n_live=r3['n_live'], least_over_tol=r3['least_over_tol'], t=r3['t'])
    put(stage='plant_count', name='C0@plant_three_row', pose=pose, detected=det3, draws=n3, ok=True)
    rr_ = rec['rows_rank']
    say('C0_rows_rank', pose, 2.0 * float(rr_['n_live'] - rr_['rank']), kind='test', rank=rr_['rank'], n_live=rr_['n_live'], k_filled=rr_['k_filled'],
        least_over_tol=rr_['least_over_tol'], t=rr_['t'], note='int4: the clean build has full rank with the declared nulls filled (value 2 x the rank deficiency; 0 is PASS)')
    kinds = [k for k, _ in rec['nulls']]
    say('C0_declared', pose, 0.0, kind='measured', n_comp=rec['n_comp'], n_conservation=kinds.count('conservation'), n_gauge=kinds.count('gauge'),
        lifted=rec['lifted'], orth=rec['orth'], n_dead=rec['n_dead'], n_live=rec['n_live'], n_live_B=rec['n_live_B'], n_held_only=rec['n_held_only'],
        hold=hold['tag'])
    vv = [v for v in rec['verify'] if 'worst_over_floor' in v]
    say('C1_nulls_verified', pose, max(max(v['worst_over_floor'], v.get('H_worst_over_floor', 0.0)) for v in vv), verify=rec['verify'])
    # lead85: a hold never acts on a declared null. The hold the step used (H') against each declared null at verify's floor; the
    # test fails if a pinning row acts on no candidate (the orthogonalisation had nothing to do: the build is not exercised)
    say('C1_hold_orthogonal', pose, max([v.get('H_worst_over_floor', 0.0) for v in vv] + [0.0 if rec['orth'] else 2.0]), orth=rec['orth'],
        note='max |H\' n| / floor over the declared nulls; 2 if no null was acted on')
    op = rec['operator']
    say('C6_factor_sees_held_operator', pose, op['tr_factored_minus_S_plain_minus_H_rel'] / (len(lv) * ct.unit(np.float64)), H_share=op['H_share'],
        tr_H=op['tr_H'], tr_S_plain=op['tr_S_plain'], note='(tr factored - tr S0 - tr H) / tr factored, over n u')
    fn = rec['check']['functionals']
    say('C2_rigid_data_compatible', pose, max(max(f['over_floor']) for f in fn), gamma=[f['gamma'] for f in fn], floor=[f['floor'] for f in fn])
    say('C3_dead_rows_data', pose, rec['check']['dead_rows']['over_floor'], **rec['check']['dead_rows'])
    fa = rec['factor']; say('C4_deflated_definite', pose, fa['floor'] / fa['lam_min'], lam_min=fa['lam_min'], floor=fa['floor'], cos_Y_N=fa['cos_Y_N'])
    z = sol['z']; pl = sol['p'][lv]; Bl = B[lv]; rc = np.abs(Bl @ z - Hl @ pl); sc = abs(Bl) @ np.abs(z) + abs(Hl) @ np.abs(pl)
    u_ = ct.unit(np.float64)
    say('C5_live_rows_residual', pose, float((rc / np.maximum(u_ * sc, 1e-300)).max()), kind='measured', con_res_max=rec['con_res_max'],
        con_res_unheld_max=rec['con_res_unheld_max'], Hp_max=rec['Hp_max'], D_p=rec['D_p'],
        note='the largest kept row residual |B z - H p| over u (|B||z| + |H||p|) (no row dropped; the refinement level, measured)')
    # lead85: the steady power ledger of the held solve (engine.readout.ledger), in float64 and float32: the closure against its
    # floor (test), and a 1 % viscosity error booked in one description, M and R in turn (plants: each column a draw)
    sd = dict(z=sol['z'], p=sol['p'], t=T, W=W, Kh=Kh, B=B, fr=fr, lv=lv, Hl=Hl)
    for dt in (np.float64, np.float32):
        sfx = '' if dt == np.float64 else '_f32'; lg = ro.ledger(G, A, h, E, T, sd, P['b'], dtype=dt)
        put(stage='ledger', pose=pose, **lg, ok=True)
        say('L1_ledger_closes' + sfx, pose, max(lg['closure_over_floor']), closure=lg['closure'], floor=lg['floor'], FU=lg['FU'],
            books_vs_zKz_rel=lg['books_vs_zKz_rel'], shares={k: lg[k] for k in lg if k.startswith('share_')},
            note='closure / the a-priori rounding bound (gamma_m of each line: a correct ledger never exceeds it)')
        say('L1_ledger_resolves' + sfx, pose, max(lg['closure_over_floor_16eps']), floor_16eps=lg['floor_16eps'],
            note="closure / MIME's resolution line (16 eps of |F.U| + every line's magnitude, plus the solve's residual bound)")
        for reg in ('M', 'R'):
            pl_ = lg['plant_viscous_x1.01'][reg]; p16 = lg['plant_viscous_x1.01_16eps'][reg]
            for j, (hit, of) in enumerate(zip(pl_['detected'], pl_['over_floor'])):
                say('L1_ledger_resolves%s@plant_viscous_%s' % (sfx, reg), pose, float(p16[j]), kind='plant', column=j, apriori_detected=bool(hit),
                    apriori_over_floor=of)
    # plants on the check: a flux on one wall dof, sized k x the floor of the column it lands in
    # Only a dof whose own flux |n^T B e_j| stands above its column's rounding resolution can carry a resolvable flux: a planted
    # move of k x floor / f_j on a dof whose f_j is rounding-sized raises the floor by more than it adds (probes a2 and c missed
    # 1 to 3 draws in 20 for this reason, the plant's premise, not the check's). Resolution as verify's: gamma(terms m_j) x
    # (pattern^T (|n| scale))_j; the draw keeps dofs 10 x above it, and the count of wall dofs left out is recorded.
    nv = decl['nulls'][0]['vec']; f = np.asarray(B.T @ nv).ravel()
    res = ct.gam(ct.ASSEMBLY_TERMS * ct._col_terms(B)) * np.asarray(ct._pattern(B).T @ (np.abs(nv) * decl['scale'])).ravel()
    wd = np.nonzero(port['mask'] & (np.abs(f) > 10 * res))[0]
    put(stage='plant_dofs', pose=pose, wall_dofs=int(port['mask'].sum()), resolvable=int(len(wd)), nonzero=int((port['mask'] & (f != 0)).sum()), ok=True)
    det = 0; clean = 0
    for _ in range(draws):
        j = int(rng.choice(wd)); col = int(rng.integers(E.shape[1])); k = 10 ** rng.uniform(1, 3)
        fl = fn[0]['floor'][col]; zp = E.copy(); zp[j, col] += k * fl / f[j]
        try:
            ct.check(decl, B, fr, zp, ports=ports); hit = False
        except ct.InfeasibleData:
            hit = True
        det += hit; say('C2_rigid_data_compatible@plant_flux', pose, float(hit), kind='plant', dof=j, col=col, k=float(k))
        zc = E.copy(); zc[j, col] += 0.1 * fl / f[j]
        try:
            ct.check(decl, B, fr, zc, ports=ports); clean += 1
        except ct.InfeasibleData:
            pass
    put(stage='plant_count', name='C2@plant_flux', pose=pose, detected=det, draws=draws, ok=True)
    say('CTL_flux_below_floor', pose, float(clean), kind='measured', passed=clean, draws=draws)
    # a deleted declaration: the factor must stop (lead85: under the orthogonal hold cv and the gauge are both declared; each
    # dropped in turn)
    for pre, nm_ in (('cv', 'C4_deflated_definite@plant_drop_cv'), ('g', 'C4_deflated_definite@plant_drop_gauge')):
        dd = dict(decl); dd['nulls'] = [x for x in decl['nulls'] if not x['name'].startswith(pre)]
        try:
            ct.Deflated(S, dd, lv, s_err=s_err); hit = False; r_ = {}
        except ct.IndefiniteFactor as ex:
            hit = True; r_ = ex.record
        rows = np.nonzero(lv)[0][r_.get('rows', [])] if hit else []
        say(nm_, pose, float(hit and len(dd['nulls']) < len(decl['nulls'])), kind='plant', named=[cls(Q, int(i)) for i in rows][:24],
            lam_min=r_.get('lam_min'), floor=r_.get('floor'), n_dropped=len(decl['nulls']) - len(dd['nulls']))
    # a wrong declaration: the gauge lead84's hold (the control, which acts on it) lifts, declared anyway, must stop at verify (on H)
    df = ct.declare_nulls(B, fr, spaces, hold=ha, force=('g',))
    try:
        ct.verify(df, B, fr, H=ha['H']); hit = False; msg = None
    except ct.DeclarationError as ex:
        hit = True; msg = str(ex)[:300]
    say('C1_nulls_verified@plant_force_gauge', pose, float(hit), kind='plant', forced=[d['name'] for d in df['nulls'] if d.get('forced')], msg=msg)
    # the hold without P0 (p0=False): no hold acts on the gauge, so it is declared by structure; definite; dropping it stops
    hn = constraint_hold(G, Q, *cal, sigma_p=sig, p0=False)
    sn = ct.held_solve(Kh, B, fr, E, fx, spaces, ports=ports, keep=True, hold=hn, S_plain=[S0, lv0, se0], route=ROUTE); del S0
    kn = [k for k, _ in sn['rec']['nulls']]; fn_ = sn['rec']['factor']
    say('CTL_nop0_declared', pose, 0.0 if (kn.count('gauge') == kn.count('conservation') == 1 and not sn['rec']['lifted']) else 2.0,
        nulls=sn['rec']['nulls'], lifted=sn['rec']['lifted'], hold=hn['tag'])
    say('CTL_nop0_definite', pose, fn_['floor'] / fn_['lam_min'], lam_min=fn_['lam_min'], floor=fn_['floor'])
    dg_ = dict(sn['decl']); dg_['nulls'] = [x for x in sn['decl']['nulls'] if not x['name'].startswith('g')]
    try:
        ct.Deflated(sn['S'], dg_, sn['lv'], s_err=sn['s_err']); hit = False; r_ = {}
    except ct.IndefiniteFactor as ex:
        hit = True; r_ = ex.record
    rows = np.nonzero(sn['lv'])[0][r_.get('rows', [])] if hit else []
    say('C4_deflated_definite@plant_drop_gauge_nop0', pose, float(hit), kind='plant', named=[cls(Q, int(i)) for i in rows][:24], lam_min=r_.get('lam_min'), floor=r_.get('floor'))
    del sn, dg_
    # a duplicate kept row: S grows by one row and column; the declared vectors read 0 on the copy
    for dt in (np.float64, np.float32):
        det = 0; nd = draws if dt == np.float64 else max(3, draws // 4)
        for _ in range(nd):
            j = int(rng.integers(S.shape[0])); n_ = S.shape[0]
            Sd = np.empty((n_ + 1, n_ + 1)); Sd[:n_, :n_] = S; Sd[:n_, n_] = S[:, j]; Sd[n_, :n_] = S[j]; Sd[n_, n_] = S[j, j]
            lv2 = np.r_[lv, True]; d2 = dict(decl); d2['nulls'] = [dict(x, vec=np.r_[x['vec'], 0.0], mass=None if x['mass'] is None else np.r_[x['mass'], 0.0]) for x in decl['nulls']]
            try:
                ct.Deflated(Sd, d2, lv2, s_err=s_err, dtype=dt); hit = False; rr = []
            except ct.IndefiniteFactor as ex:
                rr = ex.record.get('rows', []); hit = (j in rr[:2]) and (n_ in rr[:2])
            det += hit
            say('C4_deflated_definite@plant_dup_row' + ('_f32' if dt == np.float32 else ''), pose, float(hit), kind='plant', row=j, named=rr[:4])
        put(stage='plant_count', name='C4@plant_dup_row_' + np.dtype(dt).name, pose=pose, detected=det, draws=nd, ok=True)
    # float32: the check and the factor in float32 (measured; what float32 can see), and the rig's declared guard against it
    c32 = ct.check(decl, B, fr, E, ports=ports, dtype=np.float32, stop=False)
    say('F32_check_rigid', pose, max(max(x['over_floor']) for x in c32['functionals']), kind='measured', functionals=c32['functionals'])
    try:
        D32 = ct.Deflated(S, decl, lv, s_err=s_err, dtype=np.float32, stop=False); r32 = D32.rec
    except ct.IndefiniteFactor as ex:
        r32 = ex.record
    say('F32_deflated_factor', pose, r32.get('floor', np.nan) / r32.get('lam_min', np.nan), kind='measured', **{k: v for k, v in r32.items() if k != 'rows'})
    cert32 = bool(r32.get('definite', False)); dt_, grd = read_dtype(rig(), np.float32)
    say('G_dtype_guard', pose, 0.0 if (grd is not None and grd['changed']) == (not cert32) else 2.0, rig=rig(), float32_certifies=cert32,
        guard=grd, read_dtype=np.dtype(dt_).name, note='a float64 guard is declared exactly where float32 cannot certify the factor (measured)')
    # amendment 2: the gain of a planted unit wall flux (uniform normal velocity), solved with the stop off, per residue arm
    nu = port['normal']; fl_n = float(f[port['mask']] @ nu[port['mask']]); eps = 1.0 / fl_n   # unit B-flux
    zg = E[:, :1].copy(); zg[port['mask'], 0] += eps * nu[port['mask']]
    base = sol['z'][:, :1]
    for arm in ('mass', 'jacobi', 'euclid'):
        sg = ct.held_solve(Kh, B, fr, zg, fx[:, :1], spaces, S=S, S_tag=sol['S_tag'], s_err=s_err, yarm=arm, stop=False, hold=hold, route=ROUTE)
        du = np.abs(sg['z'] - base)[fr].max(); dp = np.abs((sg['z'] - base)[fr]).reshape(-1, 3).max(1)
        say('GAIN_unit_flux_' + arm, pose, float(du), kind='measured', gamma=sg['rec']['check']['functionals'][0]['gamma'][0],
            cos_Y_N=sg['rec']['factor']['cos_Y_N'], du_max=float(du), du_p99=float(np.quantile(dp, 0.99)), con_res_max=sg['rec']['con_res_max'])
    ro.var_readout  # noqa: B018  (the read-out itself is run by an84/readout_run.py)


def run_accuracy(P, pose):
    """int6 (lead92, F0's brief W84_INT6 item 3; engine.declared REGISTRY 'drag_exact'): the held sphere's drag against the closed form
    on the default build, hk's recipe as wt1 ran it on the engine lead (coord_work/flow_wt1/an/wt1.py exact_cols and held_stage):
    readout.saddle (the build's contract and hold) with R's skin the rigid mode, M's walls the exact unbounded field of that mode
    (suite/stokes_sphere.py; s > 0 suite/brinkman_sphere.py), the body-held rows' targets the rigid mode; readout.var_readout.
    - ACC_drag_exact (s 0): worst of Fx, Fy, Fz relative to 6 pi mu a, over DRAG_EXACT_LINE[rung] (value <= 1 PASS; no line: MEASURED);
    - ACC_drag_exact@plant_exact_1pct: the same read against 1.01 x the exact value must fail the line (every run);
    - ACC_drag_exact@free_ends: the same read with R's end nodes free (the build's system before engine.fold.end_rule, the free ends
      named) must fail the line: the control that the row sees the end-node error;
    - ACC_torque_exact (MEASURED): the torque against 8 pi mu a^3, labelled with the viscous form it was read with;
    - ACC_drag_exact_s100 (MEASURED, no line at s > 0) with its 1 % plant, when the build meets layer_delta at s 100 (else the refusal)
    int7 (lead93, F0's brief W84_INT7 items 6-7): micro's drag judged on DRAG_REGRESSION_LINE (a regression line, not an accuracy
    claim; its 1.01 plant recorded); ACC_torque_exact on the corrected read (R_var + TORQUE_FORM_TERM[form] b0 V_h, V_h
    readout.skin_volume) against TORQUE_EXACT_LINE, its 1.01 plant and the uncorrected read (ACC_torque_exact@uncorrected) must fail
    it; ACC_drag_exact_s100 judged on DRAG_EXACT_S_LINE (1 %)"""
    import stokes_sphere as SS
    import brinkman_sphere as BS
    from engine import declared as dc
    from engine.core import _FORM
    from engine.selfhold import constraint_hold
    G, A, h, Q, sig = P['G'], P['A'], P['h'], P['Q'], P['sig']; cal = (P['b'], P['mco'], P['bco']); mu = float(P['b'][0])
    form = su.CFG['form'] or _FORM[0]; line = dc.DRAG_EXACT_LINE.get(RUNG[0]); a_ = 1.0
    regl = dc.DRAG_REGRESSION_LINE.get(RUNG[0]) if line is None else None          # int7: micro's regression line
    tline = dc.TORQUE_EXACT_LINE.get(RUNG[0]); tterm = dc.TORQUE_FORM_TERM.get(form)
    from engine.core import viscous as _visc
    Vh = ro.skin_volume(G); tcorr = None if tterm is None else float(tterm * _visc(P['b'], form)[0] * Vh)
    nM = G.M.nn; wn = np.nonzero(G.M.wall)[0]; sk = np.nonzero(G.layR == 0)[0]; Xs = G.XR[G.rn[sk]]; Xw = G.M.X[wn]
    iw = (3 * wn[:, None] + np.arange(3)).ravel(); isk = (3 * (nM + sk)[:, None] + np.arange(3)).ravel()
    ref = dict(stokes_sphere=hashlib.sha256(open(SS.__file__, 'rb').read()).hexdigest(), brinkman_sphere=hashlib.sha256(open(BS.__file__, 'rb').read()).hexdigest())

    def cols(h_, s, modes):
        bi = np.nonzero(h_['body'])[0]; Xb = h_['X'][bi]; ib = (3 * bi[:, None] + np.arange(3)).ravel()
        Zd = np.zeros((3 * G.nsc, len(modes))); Tt = np.zeros((3 * len(h_['hn']), len(modes)))
        for j, k in enumerate(modes):
            Zd[isk, j] = ro.rigid(Xs, G.c)[k].ravel()
            Zd[iw, j] = (SS.field(Xw, G.c, k, a=a_)[0] if s == 0 else BS.field(Xw, G.c, k, s, a=a_, mu=mu)[0]).ravel()
            if not h_['pin'] and len(bi):
                Tt[ib, j] = ro.rigid(Xb, G.c)[k].ravel()
        return Zd, Tt, dict(n_wall_nodes=int(len(wn)), n_skin=int(len(sk)), n_body_held=int(len(bi)),
                            wall_r_min=float(np.linalg.norm(Xw - G.c, axis=1).min()), wall_u_max=float(np.abs(Zd[iw]).max()))

    def held(A_, h_, Q_, hold, s, modes, label, ledger):
        Zd, Tt, info = cols(h_, s, modes); t0 = time.time()
        sol = ro.saddle(G, A_, h_, Q_, sig, Zd, Tt, cal=cal if ledger else None, hold=hold, form=form, dtype=np.float64, rig=None)
        E_, T_, _ = ro.body_maps(G, h_); R, scale, _ = ro.var_readout(A_, h_, E_, T_, sol); rec = sol['rec']; fa = rec['factor']
        dex = 6 * np.pi * mu * a_ if s == 0 else float(BS.drag(s, a_, mu)); tex = 8 * np.pi * mu * a_ ** 3
        out = dict(label=label, s=s, modes=list(modes), drag_exact=dex, torque_exact=tex, data=info, form=form, ref_sha256=ref,
                   drag_err=[float((R[k, j] - dex) / dex) for j, k in enumerate(modes) if k < 3],
                   drag_err_planted=[float((R[k, j] - 1.01 * dex) / (1.01 * dex)) for j, k in enumerate(modes) if k < 3],
                   drag_offdiag_rel=[float(np.abs(np.delete(R[:3, j], k)).max() / dex) for j, k in enumerate(modes) if k < 3],
                   torque_err=[float((R[k, j] - tex) / tex) for j, k in enumerate(modes) if k >= 3],
                   torque_err_corrected=None if tcorr is None else [float((R[k, j] + tcorr - tex) / tex) for j, k in enumerate(modes) if k >= 3],
                   torque_err_corrected_planted=None if tcorr is None else [float((R[k, j] + tcorr - 1.01 * tex) / (1.01 * tex)) for j, k in enumerate(modes) if k >= 3],
                   torque_form_term=tcorr, V_h=Vh,
                   scale_rel=[float(scale[k, j] / (dex if k < 3 else tex)) for j, k in enumerate(modes)],
                   nulls=rec['nulls'], lifted=rec['lifted'], kneg=rec.get('kneg'), kpert=rec.get('kpert'), definite=fa.get('definite'),
                   lam_over_floor=(fa['lam_min'] / fa['floor']) if fa.get('lam_min') is not None and fa.get('floor') else None,
                   route=rec.get('route'), n_u=rec.get('n_u'), n_live=rec.get('n_live'), con_res_max=rec.get('con_res_max'),
                   port_data=rec.get('port_data'), t=round(time.time() - t0, 1))
        lg = rec.get('ledger') or {}
        out['ledger'] = dict(booked=lg.get('booked'), closes=lg.get('closes'), resolves=lg.get('resolves'), closure_rel_FU=lg.get('closure_rel_FU'),
                             closure_over_floor=lg.get('closure_over_floor'), share_wall=lg.get('share_wall'), wall_moves=lg.get('wall_moves'),
                             CTL_without_wall=lg.get('CTL_without_wall'), reason=lg.get('reason'))
        put(stage='accuracy', pose=pose, **out, ok=True); del sol
        out['worst'] = max(abs(e) for e in out['drag_err']); out['worst_planted'] = max(abs(e) for e in out['drag_err_planted'])
        return out

    hold_S = constraint_hold(G, Q, *cal, sigma_p=sig)
    r0 = held(A, h, Q, hold_S, 0.0, range(6), 'default (slaved ends)', True)
    if line is None and regl is not None:            # int7 (item 7e): micro, a regression line
        say('ACC_drag_exact', pose, r0['worst'] / regl, line=regl, line_kind='regression', drag_err=r0['drag_err'], offdiag=r0['drag_offdiag_rel'], form=form,
            note='a regression line, not an accuracy claim (registry drag_exact, DRAG_REGRESSION_LINE; int6 measured 0.452 / 0.577 %)')
    elif line is None:
        say('ACC_drag_exact', pose, r0['worst'], kind='measured', line=None, drag_err=r0['drag_err'], note='no line declared for this rung')
    else:
        say('ACC_drag_exact', pose, r0['worst'] / line, line=line, drag_err=r0['drag_err'], offdiag=r0['drag_offdiag_rel'], form=form,
            note='worst |F_k - 6 pi mu a| / (6 pi mu a) over the line (registry drag_exact)')
        say('ACC_drag_exact@plant_exact_1pct', pose, float(r0['worst_planted'] > line), kind='plant', line=line, drag_err_planted=r0['drag_err_planted'],
            note='the exact value x 1.01: DETECTED iff the row fails')
    if line is None:                                 # no line: the plant's read is recorded, not judged
        say('ACC_drag_exact@plant_exact_1pct', pose, r0['worst_planted'], kind='measured', line=regl, drag_err_planted=r0['drag_err_planted'],
            note='no accuracy line for this rung: the planted read MEASURED' + ('' if regl is None else
                 ' (micro: the error is positive, so the 1.01 plant moves the read inside the regression line; not judged)'))
    # int7 (item 6d): the torque on the corrected read (R_var + the form's term), the uncorrected read the control
    tw = max(abs(e) for e in r0['torque_err'])
    if tcorr is None or tline is None:
        say('ACC_torque_exact', pose, tw if tcorr is None else max(abs(e) for e in r0['torque_err_corrected']), kind='measured', torque_err=r0['torque_err'],
            torque_err_corrected=r0['torque_err_corrected'], torque_form_term=tcorr, V_h=Vh, form=form,
            note="MEASURED: %s" % ('no form term declared for %r' % form if tcorr is None else 'no torque line declared for this rung'))
    else:
        twc = max(abs(e) for e in r0['torque_err_corrected']); twp = max(abs(e) for e in r0['torque_err_corrected_planted'])
        say('ACC_torque_exact', pose, twc / tline, line=tline, torque_err_corrected=r0['torque_err_corrected'], torque_err=r0['torque_err'],
            torque_form_term=tcorr, V_h=Vh, form=form, note="worst |T_k + %g b0 V_h - 8 pi mu a^3| / (8 pi mu a^3) over the line "
            "(registry drag_exact: TORQUE_EXACT_LINE; grad_dd's variational torque is the Newtonian one less 2 b0 V_h)" % tterm)
        say('ACC_torque_exact@plant_exact_1pct', pose, float(twp > tline), kind='plant', line=tline, torque_err_corrected_planted=r0['torque_err_corrected_planted'],
            note='the exact torque x 1.01 against the corrected read: DETECTED iff the row fails')
        say('ACC_torque_exact@uncorrected', pose, float(tw > tline), kind='plant', line=tline, torque_err=r0['torque_err'],
            note="the control: the uncorrected variational read (no form term) must fail the line")
    if P.get('free') is not None:                    # the control: the same read with R's end nodes free (named)
        A0, h0, Q0 = P['free']; ov0 = dict(getattr(G, 'override', {}))
        G.override = dict(ov0, end_nodes='ACC_drag_exact@free_ends: the control, R\'s end nodes free (must fail the row)'); su.set_override(G.override)
        try:
            rf = held(A0, h0, Q0, constraint_hold(G, Q0, *cal, sigma_p=sig), 0.0, range(3), 'control: free ends', False)
        finally:
            G.override = ov0; su.set_override(ov0)
        lf = line if line is not None else regl
        if lf is None:
            say('ACC_drag_exact@free_ends', pose, rf['worst'], kind='measured', line=None, drag_err=rf['drag_err'],
                note="R's end nodes free; no line declared for this rung: MEASURED")
        else:
            say('ACC_drag_exact@free_ends', pose, float(rf['worst'] > lf), kind='plant', line=lf, drag_err=rf['drag_err'],
                worst=rf['worst'], note="R's end nodes free: DETECTED iff the row fails (the row sees the end-node error)" +
                ('' if line is not None else ' (micro: on its regression line)'))
    for s_ in dc.DRAG_EXACT_S:
        if s_ == 0:
            continue
        try:
            lay = dc.check_layer(G, s_, mu)
        except dc.Breach as ex:
            say('ACC_drag_exact_s%g' % s_, pose, float('nan'), kind='measured', refused=True, entry=ex.entry, measured=ex.measured, msg=str(ex)[:400],
                note='the default build is refused at this s (layer_delta): no read')
            continue
        As = dict(A, K=(A['K'] + s_ * A['Mass']).tocsr()); hs = dict(h, wK=h['wK'] + s_ * h['wM'])   # hk's K_s and W_s (the hold's own mass rows)
        rs = held(As, hs, Q, hold_S, s_, range(3), 'default (slaved ends), s %g' % s_, False); sl = dc.DRAG_EXACT_S_LINE.get(s_)
        say('ACC_drag_exact_s%g' % s_, pose, rs['worst'] if sl is None else rs['worst'] / sl, kind='measured' if sl is None else 'test', line=sl,
            refused=False, layer=lay, drag_err=rs['drag_err'], drag_exact=rs['drag_exact'],
            plant_moves=[float(p_ - e_) for p_, e_ in zip(rs['drag_err_planted'], rs['drag_err'])],
            note=('MEASURED: no line is declared at this s' if sl is None else 'over the line DRAG_EXACT_S_LINE (int7, item 7f; the 1 % '
                  'plant cannot fail a 1 % line: plant_moves recorded)') + '; against 6 pi mu a (1 + alpha + alpha^2 / 9), K_s = K + s Mass, W_s = sigma (wK + s wM)')
    del hold_S


def cls(Q, i):
    o1, o2 = Q['o1'], Q['o2']
    return 'Mq1' if i < o1 else ('Mp0' if i < o2 else 'R%d' % ((i - o2) % 4))


def main():
    cfg = [a_[4:] for a_ in sys.argv[1:] if a_.startswith('cfg=')]; sys.argv = [a_ for a_ in sys.argv if not a_.startswith('cfg=')]
    if cfg:                                       # int (lead87): a comparison arm by its suite.CFGS name (default: the engine's build)
        assert cfg[0] in su.CFGS, cfg; su.CFG['name'] = cfg[0]
    rung_name, out = sys.argv[1], sys.argv[2]; draws = int(sys.argv[3]) if len(sys.argv) > 3 else 20; RUNG[0] = rung_name
    poses = sys.argv[4].split(',') if len(sys.argv) > 4 else ['centred', 'off', 'near']
    rung = {**su.RUNGS, **json.load(open(os.path.join(HERE, 'rungs.json'))), **__import__('fast').FAST_RUNGS}[rung_name]
    rt.start(dict(tag=f'contract-{rung_name}'), out, echo=False); t0 = time.time()
    put(stage='code', sha256=code_sha(), argv=sys.argv[1:], ok=True)
    for pose in poses:
        tp = time.time(); rp = rung
        if pose == 'near' and su.CFG['name'] == 'build':    # the refusal control (c 0.125 named); int5: then the rung's own build
            near_refusal(rung)
        P = su.build(pose, rp); rng = np.random.default_rng(84 + ['centred', 'off', 'near'].index(pose))
        put(stage='features', pose=pose, rung=rung_name, t_build=round(time.time() - tp, 1), ok=True)
        run_pose(P, pose, rng, draws)
        if su.CFG['name'] == 'build' and pose in ('centred', 'off'):   # int6: the accuracy rows on the default build (registry drag_exact)
            ta = time.time(); run_accuracy(P, pose); put(stage='accuracy_done', pose=pose, t=round(time.time() - ta, 1), ok=True)
        del P; put(stage='pose_done', pose=pose, t_pose=round(time.time() - tp, 1), ok=True)
    tests = [r for r in RES if '@' not in r[0]]; plants = [r for r in RES if '@' in r[0]]
    nfail = sum(v == 'FAIL' for _, _, v in tests); nmiss = sum(v == 'MISSED' for _, _, v in plants)
    put(stage='summary', n_tests=len(tests), n_fail=nfail, n_measured=sum(v == 'MEASURED' for _, _, v in tests), n_plant_draws=len(plants),
        n_missed=nmiss, t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE contract {rung_name}: tests {len(tests)} fail {nfail}; plant draws {len(plants)} missed {nmiss}; {time.time() - t0:.0f} s', flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()

"""int3 (lead89): the sparse route in a suite. The read-out's default (engine.sparse_cert, route 'sparse') against the dense route
(lead85's, the control) on one rung at every pose (default centred, off, near; int5: near on the rung's own build),
same build. The comparison is fro's an/xcheck.py (fro's folder), copied unchanged from FIELDS to run_pose; int3 added the judged
bounds (fro's, flow/SPIKE_W84_FRO.md head, F0's brief W84_INT3 item 4): R within 6e-15 relative, lambda_min within 1e-15 absolute
(Jacobi frame), z and p within 3e-11 relative; the verdicts on both routes agree on every arm (unheld, held, both residue arms,
the drop-cv and drop-gauge plants: both stop; three duplicated-row plants: both stop naming both rows).
int4 (lead90): at centred, fro's case for saddle_counts' pivoting (fro_case): the old pivoting must fail it, the new count it exactly.
usage: python -I -B suite/sparse_route.py <rung> <out.jsonl> [poses]       exit 0 only if every arm passes."""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
from engine import rt, contract as ct, readout as ro, sparse_cert as sc, ports as po   # noqa: E402
from engine.rt import put   # noqa: E402
from engine.hold import hmat, sym   # noqa: E402
from engine.dg import constraint_spaces   # noqa: E402
from engine.selfhold import constraint_hold   # noqa: E402
from engine.core import m   # noqa: E402
import suite as su   # noqa: E402
import fast   # noqa: E402
import contract as cs   # noqa: E402   (the near pose; its code record)

BOUNDS = dict(R=6e-15, lam=1e-15, zp=3e-11)

FIELDS = ('lam_min', 'floor', 'rho_N', 'rho_chol_apriori', 'tr_factored', 'lam_over_floor')
BAD = []


def rel(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float); s = max(float(np.abs(a).max(initial=0)), float(np.abs(b).max(initial=0)), 1e-300)
    return float(np.abs(a - b).max(initial=0) / s)


def fcmp(fd, fs):
    out = {k: dict(dense=fd.get(k), sparse=fs.get(k), rel=None if fd.get(k) is None or fs.get(k) is None else rel(fd[k], fs[k])) for k in FIELDS}
    out['cos_Y_N'] = dict(dense=fd.get('cos_Y_N'), sparse=fs.get('cos_Y_N'), rel=rel(fd['cos_Y_N'], fs['cos_Y_N']) if fd.get('cos_Y_N') else 0.0)
    out['lam_iter'] = [fd.get('lam_iter'), fs.get('lam_iter')]; out['definite'] = [fd.get('definite'), fs.get('definite')]
    out['rho_sym'] = [fd.get('rho_sym'), fs.get('rho_sym')]; out['rho_res'] = fs.get('rho_res'); out['min_pivot_dense'] = fd.get('min_pivot')
    return out


def judge(pose, arm, same, **rec):
    """int3: fro's verdict agreement, and fro's bounds judged (BOUNDS; flow/SPIKE_W84_FRO.md head): z, p relative; R relative;
    lambda_min absolute (Jacobi frame). A bound broken or a verdict differing fails the suite."""
    lines = {}
    for k, key in (('z_rel', 'zp'), ('p_rel', 'zp'), ('R_rel', 'R')):
        if rec.get(k) is not None:
            lines[k] = dict(value=rec[k], line=BOUNDS[key], ok=bool(rec[k] <= BOUNDS[key]))
    f = rec.get('factor') or {}
    lm = f.get('lam_min') or {}
    if lm.get('dense') is not None and lm.get('sparse') is not None:
        dl = abs(float(lm['dense']) - float(lm['sparse'])); lines['lam_min_abs'] = dict(value=dl, line=BOUNDS['lam'], ok=bool(dl <= BOUNDS['lam']))
    ok = bool(same) and all(v['ok'] for v in lines.values())
    if not ok:
        BAD.append((pose, arm))
    put(stage='xc', pose=pose, arm=arm, verdicts_agree=bool(same), lines=lines, verdict='PASS' if ok else 'FAIL', **rec, ok=True)
    print('XC %s %s %s %s' % (pose, arm, 'AGREE' if same else 'DIFFER', 'PASS' if ok else 'FAIL'), flush=True)


def sols(a, b, lv):
    return dict(z_rel=rel(a['z'], b['z']), p_rel=rel(a['p'][lv], b['p'][lv]), D_p=[a['rec']['D_p'], b['rec']['D_p']],
                con_res_max=[a['rec']['con_res_max'], b['rec']['con_res_max']], refine=[a['rec']['refine'], b['rec']['refine']],
                check_same=json.dumps(a['rec']['check'], default=float) == json.dumps(b['rec']['check'], default=float),
                verify_same=json.dumps(a['rec']['verify'], default=float) == json.dumps(b['rec']['verify'], default=float))


def plant(fn):
    try:
        fn(); return False, {}
    except ct.IndefiniteFactor as ex:
        return True, ex.record


def fro_case(op, d, decl, lv, pose, judged=True):
    """int4 (lead90, F0's brief W84_INT4 item 4): a saddle_counts plant that tells the old pivoting from the new. fro's case
    (flow/SPIKE_W84_FRO.md, 'The route'; fro's an/diag_z.py): the unshifted bordered held saddle Z_0 (SparseDeflated._border at
    delta 0), whose inertia is known by Sylvester and Haynsworth, (n_u + k, n), when S_a is definite (the held step certifies it).
    The old route (PARDISO's default symmetric pivoting, saddle_counts through lead88) must miscount or perturb a pivot (fro: 17,503 /
    3,057 against 17,783 / 2,777, 4 perturbed); the new (fast.SADDLE_PIVOT, 1 x 1 pivoting) must count it exactly (fro: exact, 6
    perturbed: its perturbed count is recorded; saddle_counts fails closed on any). judged on the micro rung (fro's case); on another
    rung both are MEASURED (probe int4-a: on small both pivotings count Z_0 exactly with none perturbed)."""
    Dz = sc.SparseDeflated(op, d, decl, lv, stop=False); Z0 = Dz._border(0.0, d); exp = [int(Dz.nu + Dz.k), int(Dz.n)]
    definite = bool(Dz.rec.get('definite')); Dz.free(); t0 = time.time()
    old = fast.ldl(Z0, over=None); t_old = time.time() - t0; t0 = time.time(); new = fast.ldl(Z0, over=fast.SADDLE_PIVOT); t_new = time.time() - t0; del Z0
    exact = lambda f: [f['npos'], f['nneg']] == exp   # noqa: E731
    old_fails = (not exact(old)) or old['perturbed'] > 0
    put(stage='xc', pose=pose, arm='plant_saddle_counts_fro_old', verdict=('DETECTED' if old_fails else 'MISSED') if judged else 'MEASURED', expect=exp, counts=old,
        count_exact=exact(old), held_definite=definite, t=round(t_old, 2), pivot='PARDISO default (Bunch-Kaufman with matching)', ok=True)
    put(stage='xc', pose=pose, arm='CTL_saddle_counts_fro_new', verdict=('PASS' if exact(new) else 'FAIL') if judged else 'MEASURED', expect=exp, counts=new,
        count_exact=exact(new), held_definite=definite, t=round(t_new, 2), pivot=dict(fast.SADDLE_PIVOT),
        fails_closed=bool(new['perturbed'] > 0), ok=True)
    if not judged:
        return
    if not definite:
        BAD.append('%s fro_case: the held S_a is not certified definite, the expected inertia is not known' % pose)
    if not old_fails:
        BAD.append('%s plant_saddle_counts_fro_old MISSED: the old pivoting counted Z_0 exactly with no perturbed pivot' % pose)
    if not exact(new):
        BAD.append('%s CTL_saddle_counts_fro_new FAIL: 1 x 1 pivoting miscounted Z_0' % pose)


def run_pose(P, pose, rng, rung_name='micro'):
    G, A, h, Q, sig = P['G'], P['A'], P['h'], P['Q'], P['sig']
    Kh = (A['K'] + hmat(h, h['wK'], sig)).tocsr(); fr = ~A['dir']; W = sig * h['wK']; C3 = h['C3']; B = Q['B'].tocsr()
    E, T, sk = ro.body_maps(G, h); fx = C3.T @ (W[:, None] * T); spaces = constraint_spaces(G, Q); port = po.box_walls(G)
    ports = dict(M_walls=port['mask'], R_skin=A['dir'] & ~port['mask']); cal = (P['b'], P['mco'], P['bco'])
    run = lambda route, **k: ct.held_solve(Kh, B, fr, E, fx, spaces, ports=ports, keep=True, route=route, **k)   # noqa: E731
    t0 = time.time(); s0d = run('dense', hold=ct.no_hold('xcheck: unheld')); t_d = time.time() - t0
    t0 = time.time(); s0s = run('sparse', hold=ct.no_hold('xcheck: unheld')); t_s = time.time() - t0
    lv0 = s0d['lv']; fd, fs = s0d['rec']['factor'], s0s['rec']['factor']
    judge(pose, 'unheld', fd['definite'] == fs['definite'], d_bit_identical=bool(np.array_equal(np.diag(s0d['S']), s0s['S']['d'])),
          d_rel=rel(np.diag(s0d['S']), s0s['S']['d']), factor=fcmp(fd, fs), certificate=fs.get('certificate'), factor_Z=fs.get('factor_Z'),
          solve_refine=fs.get('solve_refine'), t_dense=round(t_d, 2), t_sparse=round(t_s, 2), n_live=int(lv0.sum()), **sols(s0d, s0s, lv0))
    S0, se0, d0 = s0d['S'], s0d['s_err'], s0s['S']['d0']; s0s['defl'].free(); del s0d, s0s
    Kf = sym(Kh, fr); ps, Ku, fi = m.factor_pardiso(Kf, True); Bl0 = B[:, fr].tocsr()[lv0].tocsr(); arms = {}
    for arm, blk in (('solve', 256), ('fwd', 64), ('fwd', 256)):                        # the diagonal's arms: time and agreement ('solve' first:
        # 'fwd' releases pypardiso's kept copy, after which its own solve would re-factor)
        t0 = time.time(); da = sc.schur_diag(ps, Ku, Bl0, arm=arm, block=blk)
        arms['%s_%d' % (arm, blk)] = dict(t=round(time.time() - t0, 2), bit_identical=bool(np.array_equal(da, d0)), rel=rel(da, d0),
                                          rel_entry_max=float((np.abs(da - d0) / np.abs(d0)).max()))
    ps.free_memory(everything=True); del Bl0
    put(stage='xc_diag_arms', pose=pose, arms=arms, nnz_fact=int(fi['nnz_fact']), n_u=int(fr.sum()), ok=True)
    hold = constraint_hold(G, Q, *cal, sigma_p=sig)
    t0 = time.time(); sd = run('dense', hold=hold, S_plain=[S0.copy(), lv0, se0]); t_d = time.time() - t0
    t0 = time.time(); ss = run('sparse', hold=hold, S_plain=[d0.copy(), lv0]); t_s = time.time() - t0
    lv = sd['lv']; fd, fs = sd['rec']['factor'], ss['rec']['factor']; S, s_err, d = sd['S'], sd['s_err'], ss['S']['d']
    Rs = {}
    for nm, so in (('dense', sd), ('sparse', ss)):
        Rs[nm] = ro.var_readout(A, h, E, T, dict(z=so['z'], p=so['p'], t=T, W=W, Kh=Kh, B=B))[0]
    judge(pose, 'held', fd['definite'] == fs['definite'], d_bit_identical=bool(np.array_equal(np.diag(S), d)), d_rel=rel(np.diag(S), d),
          factor=fcmp(fd, fs), certificate=fs.get('certificate'), factor_Z=fs.get('factor_Z'), solve_refine=fs.get('solve_refine'),
          R_rel=rel(Rs['dense'], Rs['sparse']), R_dense=Rs['dense'].tolist(), t_dense=round(t_d, 2), t_sparse=round(t_s, 2), n_live=int(lv.sum()),
          **sols(sd, ss, lv))
    decl = sd['decl']; Hl = ss['Hl']; ss['defl'].free()
    for arm in ('jacobi', 'euclid'):                                         # the residue arms, stop off (the gain rows' solves)
        gd = ct.held_solve(Kh, B, fr, E[:, :1], fx[:, :1], spaces, S=S, S_tag=sd['S_tag'], s_err=s_err, yarm=arm, stop=False, hold=hold, route='dense')
        gs = ct.held_solve(Kh, B, fr, E[:, :1], fx[:, :1], spaces, S=ss['S'], S_tag=ss['S_tag'], yarm=arm, stop=False, hold=hold, route='sparse')
        judge(pose, 'yarm_' + arm, gd['rec']['factor']['definite'] == gs['rec']['factor']['definite'], factor=fcmp(gd['rec']['factor'], gs['rec']['factor']),
              **sols(gd, gs, lv))
    del sd, ss
    Kf = sym(Kh, fr); ps, Ku, fi = m.factor_pardiso(Kf, True); Bl = B[:, fr].tocsr()[lv].tocsr(); op = dict(Kf=Kf, ps=ps, Ku=Ku, Bl=Bl, Hl=Hl)
    for pre, nm in (('cv', 'drop_cv'), ('g', 'drop_gauge')):
        dd = dict(decl); dd['nulls'] = [x for x in decl['nulls'] if not x['name'].startswith(pre)]
        t0 = time.time(); hd, rd = plant(lambda: ct.Deflated(S, dd, lv, s_err=s_err)); t_d = time.time() - t0
        t0 = time.time(); hs, rs_ = plant(lambda: sc.SparseDeflated(op, d, dd, lv)); t_s = time.time() - t0
        judge(pose, 'plant_' + nm, hd == hs and hd, hit=[hd, hs], rows=[rd.get('rows', [])[:8], rs_.get('rows', [])[:8]],
              rows_same8=rd.get('rows', [])[:8] == rs_.get('rows', [])[:8], lam=[rd.get('lam_min'), rs_.get('lam_min')], floor=[rd.get('floor'), rs_.get('floor')],
              certificate=rs_.get('certificate'), factor_Z=rs_.get('factor_Z'), t_dense=round(t_d, 2), t_sparse=round(t_s, 2))
    # int7 (lead93, F0's brief W84_INT7 item 4): the frame's refactor (sparse_cert ZSCALE) must refuse the planted indefinite cases too:
    # the drop-cv and drop-gauge plants again with the frame's factor forced; plus its unplanted control (certified, definite)
    sc.ZSCALE_FORCE[0] = True
    try:
        for pre, nm in (('cv', 'drop_cv'), ('g', 'drop_gauge')):
            dd = dict(decl); dd['nulls'] = [x for x in decl['nulls'] if not x['name'].startswith(pre)]
            hs, rs_ = plant(lambda: sc.SparseDeflated(op, d, dd, lv))
            judge(pose, 'plant_' + nm + '_frame', hs, hit=hs, rows=rs_.get('rows', [])[:8], lam=rs_.get('lam_min'), floor=rs_.get('floor'),
                  certificate=rs_.get('certificate'), factor_Z=rs_.get('factor_Z'))
        try:
            X_ = sc.SparseDeflated(op, d, decl, lv); hs, cr = False, X_.rec; X_.free(); del X_
        except ct.IndefiniteFactor as ex:
            hs, cr = True, ex.record
        judge(pose, 'CTL_frame_unplanted', not hs, certificate=cr.get('certificate'), lam=cr.get('lam_min'), floor=cr.get('floor'))
    finally:
        sc.ZSCALE_FORCE[0] = False
    if pose == 'centred':
        fro_case(op, d, decl, lv, pose, judged=rung_name == 'micro')
    n_ = len(d)
    for k_ in range(3):
        j = int(rng.integers(n_))
        Sd = np.empty((n_ + 1, n_ + 1)); Sd[:n_, :n_] = S; Sd[:n_, n_] = S[:, j]; Sd[n_, :n_] = S[j]; Sd[n_, n_] = S[j, j]
        lv2 = np.r_[lv, True]; d2 = dict(decl)
        d2['nulls'] = [dict(x, vec=np.r_[x['vec'], 0.0], mass=None if x['mass'] is None else np.r_[x['mass'], 0.0]) for x in decl['nulls']]
        Hc = sp.hstack([Hl, Hl[:, j]]).tocsr(); op2 = dict(op, Bl=sp.vstack([Bl, Bl[j]]).tocsr(), Hl=sp.vstack([Hc, Hc[j]]).tocsr())
        t0 = time.time(); hd, rd = plant(lambda: ct.Deflated(Sd, d2, lv2, s_err=s_err)); t_d = time.time() - t0; del Sd
        t0 = time.time(); hs, rs_ = plant(lambda: sc.SparseDeflated(op2, np.r_[d, d[j]], d2, lv2)); t_s = time.time() - t0
        cd = hd and j in rd.get('rows', [])[:2] and n_ in rd.get('rows', [])[:2]; cs = hs and j in rs_.get('rows', [])[:2] and n_ in rs_.get('rows', [])[:2]
        judge(pose, 'plant_dup_row', cd == cs and cd, row=j, hit=[hd, hs], named_both=[bool(cd), bool(cs)], rows=[rd.get('rows', [])[:4], rs_.get('rows', [])[:4]],
              lam=[rd.get('lam_min'), rs_.get('lam_min')], floor=[rd.get('floor'), rs_.get('floor')], certificate=rs_.get('certificate'),
              factor_Z=rs_.get('factor_Z'), t_dense=round(t_d, 2), t_sparse=round(t_s, 2))
    ps.free_memory(everything=True)


def main():
    rung_name, out = sys.argv[1], sys.argv[2]; poses = sys.argv[3].split(',') if len(sys.argv) > 3 else ['centred', 'off', 'near']
    rung = {**su.RUNGS, **json.load(open(os.path.join(HERE, 'rungs.json'))), **fast.FAST_RUNGS}[rung_name]
    rt.start(dict(tag='sparse_route-' + rung_name), out, echo=False); t0 = time.time()
    put(stage='code', sha256=cs.code_sha(), argv=sys.argv[1:], bounds=BOUNDS, ok=True)
    for pose in poses:
        rp = rung                                          # int5 (lead91): near builds the rung itself (the near case's L 1.8 deleted)
        P = su.build(pose, rp); rng = np.random.default_rng(84 + ['centred', 'off', 'near'].index(pose)); run_pose(P, pose, rng, rung_name)
    put(stage='summary', n_differ=len(BAD), differ=BAD, t_total=round(time.time() - t0, 1), ok=True)
    print('SUITE sparse_route %s: %d arms fail; %.0f s' % (rung_name, len(BAD), time.time() - t0), flush=True)
    sys.exit(1 if BAD else 0)


if __name__ == '__main__':
    main()

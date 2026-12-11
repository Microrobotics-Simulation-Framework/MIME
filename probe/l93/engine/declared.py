"""declared: the engine's named declared numbers (declared, not fitted). Numbers written inline in the copied functions are
listed in ../INTERFACE.md with their file and line, so that nothing moves in a function's bytes."""
from .rt import JOB

S1381 = 1381.0          # the step's mass scale (st81: STEP = 1.5 S1381, the step operator K + STEP Mass)
SIGMA = 1e-2            # the hold's strength sigma, working value (st81; r1c's window: upper end ~0.11 by flatness at r0)
CLIP = 0.5              # the hold's weight w = (1 - theta / CLIP)_+^2 (st81's (1 - 2 theta)_+^2)
BODY_R = 1.0            # the EXACT body's radius: read only by comparisons (the geometric error core.skin_gap, exact solutions) and by the
                        # control CTL_two_descriptions (r < BODY_R); the build's body is what R's Q2 skin bounds (onebody, 'body_rule')
BODY_RULES = ('skin', 'sphere')   # onebody: the build (R's skin, one description) and the control (v0.6's r < BODY_R: two descriptions)
EPS32 = 2.0 ** -24      # r1c's float32 storage proxy


def sigma():
    """the run's sigma: the job's 'sigma' if given, else SIGMA (st81's SIG, read at call time instead of import time)"""
    return float(JOB.get('sigma', SIGMA))


def step_s():
    """int5 (lead91): the mass term s of the run's step, K + s Mass (the job's 's', declared before core.assemble; default 0, the
    steady step every engine read-out solves). The layer check (check_layer) reads it at assemble"""
    return float(JOB.get('s', 0.0))

# lead84: precision guards, declared per rig (CLAUDE.md: a rig that needs float64 says so by a declared guard, never by a blanket
# switch). A read-out names its rig; a rig with no entry runs in the dtype asked for (dtype-general).
DTYPE_GUARDS = {
    # int2 (lead88, F0 decision 2, 11 Dec): the duct's float64 guard is the AS-BUILT arm's (rig 'duct:asbuilt': the rung's name, ':',
    # the suite cfg's name for a named comparison arm), where it was measured and float32 still fails. It is DELETED from the default
    # (lead) build: there float32 certifies the duct (int's probe B, run 48690402083: lambda_min 2.2e-3 against 1.6e-5 as built,
    # floor/lambda 0.0083 against 8.0), so the default duct runs in the dtype asked for (CLAUDE.md: a rig that needs float64 says so
    # by a declared guard, and one that does not, does not).
    'duct:asbuilt': dict(dtype='float64', what="the read-out's deflated Schur factor and its definiteness verdict, on the as-built rim",
                         why='v05 probe d (run 48619420336, flow/SPIKE_W84_V05.md section 7): float32 cannot certify the as-built duct: the '
                             'factor\'s measured float32 floor 4.8e-5 stands 3.1 to 3.8 x above lam_min 1.2e-5 to 1.6e-5, so a float32 duct '
                             'read-out stops (IndefiniteFactor); float64\'s floor is 6.8e-9. Not on the default build (F0 decision 2, 11 Dec)'),
}


def read_dtype(rig, requested=None):
    """the read-out's arithmetic for a rig: the dtype asked for (default float64) unless the rig declares a guard. Returns
    (dtype, record): the record names the guard and why when it changed the dtype, else None. A rig is the rung's name on the
    default build and '<rung>:<arm>' on a named comparison arm (int2, lead88: the duct's guard is 'duct:asbuilt' only)."""
    import numpy as np
    req = np.dtype(requested or np.float64); g = DTYPE_GUARDS.get(rig)
    if g is None or req == np.dtype(g['dtype']):
        return req.type, (None if g is None else dict(rig=rig, guard=g['dtype'], requested=req.name, changed=False, why=g['why']))
    return np.dtype(g['dtype']).type, dict(rig=rig, guard=g['dtype'], requested=req.name, changed=True, what=g['what'], why=g['why'])


# ------------------------------------------------------------------ int (lead87, wave 84): the registry of declared values
# One entry per declared number, length, rule and kink: its value or formula, what it bounds, whether it is a validity refusal,
# an accuracy claim or neither (a declared choice), the report that decided it, and its check. The build calls every check
# (core.Geo: the lengths; core.assemble: the rule); a breach is a loud stop (Breach) naming the length, the measured value and
# the line. A comparison arm names each departure: Geo(..., override={'<entry>': '<why>'}); the override is written into every
# output record (rt.put adds it while the build that set it is current). No silent default. flow/INTEGRATION_W84.md is the table
# of decisions against the code that carries them.
OUTER_C = 0.2           # the outer fold cell th = OUTER_C x hR (int4, F0 from cw: 0.2 beats 0.125 on accuracy, near-wall validity and films;
                        # 0.3 fails accuracy). 0.125 (ct1's) stays a named arm: Geo(tout_hR=OUTER_C_ARM, override={'outer_cell': ...})
OUTER_C_ARM = 0.125     # ct1's c, the named comparison arm
FOLD_FLOOR_FH = 1.5     # th >= 1.5 x the largest fold height: a validity refusal (the cell inverts at 1.0 fh), not an accuracy claim
HR_OVER_HM_MAX = 1.0    # hR / hM <= 1 (Korn's 0.80 crossing near 1.30, g1rk)
SIGMA_WINDOW = (1e-4, 1.0)   # sigma's flat window on the lead layout (g1rb): the declared sigma must sit inside
SEAM_COURANT_MAX = 0.1      # the seam's travel a step over R's layer, provisional (flow/SPIKE_W84_SK.md: d20's 0.2 killed on rung n)
LOCATE_DTYPE = 'float64'    # the locate's internal precision, whatever the run's dtype (a declared guard)
SKIN_ROUND = 1e-12          # int4: the skin lines' read-out rounding: bowH meets the bow line with equality at its longest arc, and the
                            # measured t / (H^2/8R) there is 1 within a few ulp (t read through the fractions' rescale), so the line is
                            # judged at 1 - SKIN_ROUND (three orders above the read's ~1e-15; no absolute part)
LAYER_K = 1.7               # int5 (F0's brief W84_INT5 item 3, hk2's verdict 4): R's first layer h1 <= LAYER_K delta on a step with a
                            # mass term s > 0, delta = sqrt(mu / s); s = 0 is exempt by the formula (delta infinite)
LEAD_RULE = dict(layout='column', rim='fold', kout='point', rimtie='lift', lift_sub='piece')   # the lead layout, the default
DRAG_EXACT_LINE = {'small': 5e-3, 'duct': 5e-3, 'f15': 3e-3}   # int6 (F0's brief W84_INT6 item 3): the held sphere's drag against
                            # the closed form, worst component, relative: 0.5 % at small (and duct: small's M and R, ny 8, n 2; int6's
                            # reading), 0.3 % at f15-level; a rung not listed reads MEASURED (no line). micro (ny 6, a coarser M than
                            # small) has no declared line: int6 probe E read 0.45 % (centred) and 0.58 % (off) there; F0's call
DRAG_EXACT_S = (0.0, 100.0)  # the steps the contract suite reads it at: s 0 (judged), s 100 (int7: judged on DRAG_EXACT_S_LINE)
DRAG_REGRESSION_LINE = {'micro': 7.5e-3}   # int7 (lead93, F0's brief W84_INT7 item 7e): micro's drag row, a regression line, not an
                            # accuracy claim (int6 measured 0.452 % centred, 0.577 % off; micro's M is coarser than small's)
DRAG_EXACT_S_LINE = {100.0: 1e-2}          # int7 (item 7f): ACC_drag_exact_s100's line, every rung (int6 measured 0.44-0.63 %); the 1 %
                            # plant cannot fail a 1 % line, so the s 100 plant stays recorded (plant_moves), not judged
TORQUE_FORM_TERM = {'grad_dd': 2.0}        # int7 (item 6d): grad_dd's variational torque is the Newtonian one less 2 b0 V_h (readout's
                            # header; b0 = mu): the corrected read adds TORQUE_FORM_TERM[form] b0 V_h, V_h the volume R's skin encloses
TORQUE_EXACT_LINE = {'small': 5e-3, 'duct': 5e-3}   # int7 (item 6d): the corrected torque's line, the drag row's line at the same rungs
                            # (micro MEASURED); the uncorrected read is the control that must fail it, the exact x 1.01 the plant
SEAM_DEFAULT = 'H2'         # int7 (lead93, F0's brief W84_INT7 item 2, his decision 3 of 11 Dec): the seam is H2q (engine.fold.SEAM_ARMS
                            # 'H2'); v0.10's 'I' (the whole fold in the fixed-length outer cell) and 'H2i' are named arms (override 'seam_rule')
END_RULE = 'slaved'         # int6 (F0's brief W84_INT6 item 2, revising int stage 1's 'free'): R's end nodes slaved to M's Q2 trace
                            # (arm S: engine.fold.slave_full + apply_slave) on every build; the free ends are a named arm

REGISTRY = {
    'rim_rule': dict(
        value="the fold: layout 'column', rim 'fold', the outer cells' K pointwise (kout 'point'), the lift tie (rimtie 'lift') with "
              "sub-rule liftsub (lift sub 'piece', engine.fold.LIFT_SUB)",
        bounds="which rule assembles R's outer cells and ties them to M (the default build)",
        kind='rule: a declared choice (neither a validity refusal nor an accuracy claim)',
        source="F0 11 Dec; flow/SPIKE_W84_OPF2.md item 1 (lead84's default build still carried the Gram tie); fold87, fold90",
        check="check_rule at core.assemble: (layout, rim, kout, rimtie, lift sub) equals LEAD_RULE, else a named override",
        arms="the as-built q2 rim with the Gram tie (layout 'bilinear', rim 'q2'); L_S (lift sub 'quad'); the fold with the Gram tie "
             "(kout 'gram'); the pointwise fold untied (rimtie 'none'); Nitsche (rimtie 'nitsche'): each a comparison arm, named"),
    'outer_cell': dict(
        value='th = OUTER_C x hR, OUTER_C = 0.2 (int4, lead90; 0.125 through lead89, now the named arm OUTER_C_ARM)',
        formula="tout = 0.125 x hR, hR = the median over R's outer cells of the mean of the top face's four sides (fold90's hr_cell, "
                "engine.fold.rim_cell_size); tout at a free column, scaled with r_e at a wall-ended one (engine.fold.column_layout)",
        bounds="the outer fold cell's thickness on the column layout",
        kind='rule (c measured: L2 falls from 0.125 to 0.2 at every point and rises after; 0.3 fails accuracy at (3,9) centred; no '
             'accuracy claim is attached to 0.2)',
        source='F0 11 Dec from flow/SPIKE_W84_CW.md lines 1-60 (0.2 better than 0.125 on accuracy, near-wall validity and films); '
               'flow/SPIKE_W84_CT1.md lines 1-40 (0.125, the arm); fold90 (the definition), lay',
        check="check_lengths at core.Geo: colinfo['tout_hR'] == OUTER_C, else a named override (e.g. 'tout_fh 2.0, comparison arm')"),
    'seam_rule': dict(
        value="'H2' = map H2q (int7, lead93; his decision 3 of 11 Dec): the end rule min(F - 1, hit - 1, K2-3's cone), the outer cell "
              "th = OUTER_C hR (tau = th / (F - 1)) with the fold split down the column; through v0.10 'I' (the hard minimum, the whole "
              "fold in the outer cell), now a named arm",
        formula="engine.fold.SEAM_ARMS: 'H2' (team90 K2: e = min(F - 1, hit - 1, K2-3's cone at kappa SEAM_KAPPA); per outer cell rho = "
                "tau max(e_min - fh, 0) / (SEAM_FLOOR fh), lambda = clip(1 - (1 - rho) / fb_out^2, 0, 1), the least per column, phi = "
                "1 - lambda; map H2q: the interface at fraction f carries phi f (T_f - Q_f), the outer top T (seam3d-h2)); 'I' (v0.9-v0.10: "
                "min(F, wall hit), th = OUTER_C hR scaled with r_e, the fold in the outer cell); 'H2i' (phi (T_f - Q_f), lambda = min(1, "
                "rho)). Dropped at lead93: 'Rs' (team90 K3's R*); struck: 'H2k' (not conforming: a hat jumps 0.35 across a radial interface)",
        bounds="the seam's end rule and where the fold is carried (the outer cell's thickness is 'outer_cell')",
        kind='rule: a declared choice (neither a validity refusal nor an accuracy claim)',
        source='F0 11 Dec (decision 3; flow/BRIEF_W84_INT7.md item 2); flow/SPIKE_W84_SEAM3D.md lines 9-99; flow/TEAM90_SYN.md section 4 '
               'CHANGE 1; flow/TEAM90_K2.md',
        check="check_lengths at core.Geo on the column layout: the arm (Geo(seam=...)) equals SEAM_DEFAULT, else a named override "
              "(override={'seam_rule': '<arm>, comparison arm'}); recorded in every record (colinfo['seam'])",
        arms="'I' (v0.10's default, the control); 'H2i' (the briefed map)"),
    'fold_floor': dict(
        value='th_cell >= 1.5 x fh_cell for every outer cell (int4, lead90; through lead89 tout / fh_max)',
        formula='min over the outer cells of fold.cell_geom th / fh >= FOLD_FLOOR_FH (th the least end-to-inner-face distance on the '
                "cell's nine columns, fh its own fold height; g1rb's per-cell floor); tout / fh_max is recorded beside it",
        bounds='the outer fold cell against its fold: below about 1.0 fh the cell inverts (det J ratio 0.010-0.021 at 1.0 fh; -0.17 at 0.83)',
        kind='validity refusal (not an accuracy claim: 1.5 fh is 1.14-2.12 x the c = 0.125 error in L2)',
        source='flow/SPIKE_W84_CT1.md lines 1-40 (verdict 1)',
        check='check_lengths at core.Geo on the column layout: Breach when any outer cell is below the line (cw: at c 0.4 the old '
              'tout / fh_max check accepted seam cells at 0.548 of their own fold height). int7 (lead93, F0 W84_INT7 item 3): an outer '
              "cell all of whose nine columns end on the wall (cell_geom kind 'wall', a film) is not judged here: det J at the fold's "
              'rule points (detJ_cells) is its validity refusal and the accuracy rows its accuracy guard (wt2: the floor refused g <= '
              '0.1 with det J > 0 and drag within 0.015 %; seam3d: det J caught every planted inversion, the thickness rule 0.4-2.3 %)'),
    'hR_over_hM': dict(
        value='hR / hM <= 1.0', formula="hR as 'outer_cell'; hM fold90's: 8 / ny when the job has 'mx', else the job's hM (rt.JOB)",
        bounds="R's rim cell size against M's cell size (Korn's constant falls as hR/hM grows; its 0.80 crossing is near 1.30)",
        kind='validity refusal (a measured range, not an accuracy claim)',
        source='flow/SPIKE_W84_G1RK.md lines 1-40',
        check='check_lengths at core.Geo, every layout: Breach above the line'),
    'skin': dict(
        value="R's skin (layer 0) by wl86's two lines, per build: t >= H^2 / 8R (the bow line) and t >= H / 20 on held cells",
        formula="wl86's geometry(): per layer-0 cell, H the longer mid-line arc, bow its sagitta, t the radial thickness through the "
                "centre column, read on G.XR",
        bounds="R's skin cell on the body",
        kind='validity refusal (a declared length that stops the build)',
        source="flow/SPIKE_W84_LAY.md lines 18-60; wl86; the construction g1rb's bowH (flow/SPIKE_W84_G1RB.md section 1)",
        construction="int4 (lead90): every column-layout build constructs its skin by g1rb's bowH rule (engine.fold.skin_construct, "
                     "copied from coord_work/flow_g1rb/an/g1rb.py): t = max(the pi/2n line, H^2/8R, H/20), H the pose's longest skin arc; "
                     "Kf = min(Kf_rung, 2 + floor((F - 1 - t - tout)/t)), H80 rebuilt with Kf declared when it changes; middle cells t g^i",
        check="REFUSAL (int4, lead90) on the column layout: check_cells reads g1rb's skin geometry on every build (each skin cell's "
              "t / (H^2 / 8R) and t / (H / 20), H its own arc) and raises Breach when either is under 1 - SKIN_ROUND (1e-12, the "
              "read's rounding: bowH meets the bow line with equality at its longest arc) unless the build names "
              "override 'skin' (a comparison arm on the rung's own fractions); the margins go into every record (rt.SKIN). On the "
              "bilinear layout (the as-built arm) the lines are measured only. int7 (lead93, F0 W84_INT7 item 3): judged on the "
              "skin cells whose centre column ends on the free rim (r_e = F); on a wall-ended or shortened column det J at the fold's "
              "rule points (detJ_cells) is the validity refusal and the accuracy rows the accuracy guard (v0.8's bow line refused "
              "every concentric-film gap, and every seam arm at P3/P4 n 3, 4); their margins are recorded (margin_all, n_not_judged)"),
    'kink_col267': dict(
        value="column 267's landing kink, 0.13 % of the local slope",
        bounds='a declared non-smoothness of a read-out along a pose sweep (a held target switching), not an error',
        kind='declared kink (neither: recorded so a study does not read it as noise or error)',
        source='flow/SPIKE_W84_G1RK.md',
        check='none at build: declared for the record'),
    'S1381': dict(value=S1381, bounds="the step's mass scale (STEP = 1.5 S1381)", kind='declared value (neither)', source='st81',
                  check='none'),
    'SIGMA': dict(value=SIGMA, bounds="the hold's strength sigma (working value; a job's 'sigma' overrides it)", kind='declared value (neither)',
                  source="st81; r1c's window", check='none'),
    'CLIP': dict(value=CLIP, bounds="the hold's weight (1 - theta / CLIP)_+^2", kind='declared value (neither)', source='st81', check='none'),
    'BODY_R': dict(value=BODY_R, bounds="the exact body's radius, read only in comparisons with exact values (body_geometry) and by the "
                                         "control arm of body_rule (r < BODY_R); no build test reads it",
                   kind='declared value (neither)', source='the hold (st81); onebody (wave 84) moved it off the build', check='none'),
    'body_rule': dict(
        value="the body is what R's Q2 skin bounds: a held node in H that R's locate puts in no cell targets the body's data iff it "
              "lies inside the skin (the cl == 0 cells' face xi3 = -1, the map R's cells use): seam.inside_skin on the 'newton' locate "
              "(the point's ray from c against the skin face it crosses), locx.inside_skin_exact on 'exact' (winding number)",
        bounds="which description of the body every engine test of 'inside the body' reads (one: R's skin)",
        kind='rule: a declared choice (neither); its gap to the exact sphere is body_geometry',
        source="F0 11 Dec (ideal 3: one description; r2t's N1, flow/SPIKE_W84_R2T.md lines 67-80); flow/SPIKE_W84_ONEBODY.md",
        check="check_body at core.assemble and at the hold (hold.body_rule): G.body_rule (default 'skin') is 'skin', else a named override",
        arms="'sphere': CTL_two_descriptions, v0.6's rule (r < BODY_R, the exact sphere, beside R's skin as R's cells mesh it)"),
    'body_geometry': dict(
        value="d_geo = max over R's skin of | |x - c| - BODY_R | (core.skin_gap, 65 x 65 samples a skin face), recorded on every Geo",
        bounds="the distance between the body's one description (R's Q2 skin) and the exact sphere (the Hausdorff distance, the skin "
               "being a radial graph about c: cos_min > 0 in the record)",
        kind='declared geometric error (an accuracy statement on the body\'s geometry, measured per build; no line, no refusal); it falls '
             "with R's resolution (flow/SPIKE_W84_ONEBODY.md)",
        source='flow/SPIKE_W84_ONEBODY.md', check="core.Geo records it (G.registry['body_geometry']); no line"),
    'EPS32': dict(value=EPS32, bounds="r1c's float32 storage proxy", kind='declared value (neither)', source='r1c', check='none'),
    'F_column': dict(value=1.6, bounds="the column layout's end radius r_e = min(F, the duct-wall hit) (core.Geo's F)",
                     kind='declared value (neither)', source='fold84', check='none'),
    'dtype_duct': dict(value="float64 on the as-built arm only (rig 'duct:asbuilt'); none on the default build (deleted, F0 decision 2)",
                       bounds="the as-built duct read-out's deflated Schur factor and its definiteness verdict",
                       kind='validity refusal on the as-built arm (float32 cannot certify it there); the default build declares no guard '
                            '(float32 certifies it: lambda_min 2.2e-3, floor/lambda 0.0083, int probe B)',
                       source='flow/SPIKE_W84_V05.md section 7 (the guard, as built); F0 decision 2, 11 Dec (deleted from the default)',
                       check="read_dtype at the read-out (DTYPE_GUARDS); suite/contract.py G_dtype_guard judges the rule on each arm"),
    'ledger_16eps': dict(value='16 eps of |F.U| (float32); float64 closure ~3e-14 F.U',
                         bounds="the steady power ledger's closure on a held read-out (hrd: closure = F.U + P_wall - books; P_wall the "
                                "wall-power line, z_d . r on the data dofs the body does not own; CTL_without_wall the control)",
                         kind="accuracy claim on the ledger's books (MIME's resolution line)",
                         source='flow/SPIKE_W84_G1RA.md item 3; SPIKE_W84_LT; SPIKE_W84_HRD.md section 2 (the wall line)',
                         check="readout.ledger, booked by readout.saddle on every held read-out given cal="),
    # int2 (lead88): hrd's three items (flow/SPIKE_W84_HRD.md; F0's decision on its question, 11 Dec)
    'port_rule': dict(value="every data port declares its compatibility rule: 'least_norm', 'uniform' or 'uncorrected' (the named "
                            "control: records the correction, applies none); readout.saddle passes M's walls as one port, 'least_norm'",
                      bounds="the data's net flux through each structural conservation functional before the contract's check",
                      kind='rule: a declared choice; each correction\'s size in every solve\'s record (rec["port_data"]: net flux in and '
                           'out, move_max, move_rel_max per port)',
                      source='flow/SPIKE_W84_G1RS.md; flow/SPIKE_W84_HRD.md section 1',
                      check='ports.receive inside contract.held_solve: a port dict without a declared rule raises (a bare mask is named only)'),
    'row_check_pairs': dict(value='two live constraint rows of one pattern on the free columns are the same constraint when '
                                  'o - c r <= 2 gamma (s_o + |c| s_r) + 2u (max|o| + |c| max|r|) on their resolved entries',
                            bounds='a duplicated constraint row, which a hold would regularise rather than report (g1rs)',
                            kind='validity refusal for PAIRS only (DependentRows names both): a dependence among three or more rows '
                                 'passes it (hrd: 35/35 three-row plants not caught); a rank check is queued separately; the unheld '
                                 "factor's definiteness verdict stays the general detector",
                            source='flow/SPIKE_W84_HRD.md section 3; flow/SPIKE_W84_G1RS.md',
                            check='contract.row_check, first in every held_solve, before the hold enters (rec["rows_check"])'),
    'rows_at_rounding': dict(value='a live constraint row with no entry above 2 gamma s (s its space\'s largest |B| entry) is at rounding',
                             bounds='a constraint row that carries nothing the solve can use (hrd: f15 near M_q1 row 919, theta 4.8e-9, '
                                    'largest entry 2.1e-15 of scale)',
                             kind="REPORTED (neither a refusal nor a claim): listed in every solve's record with its size, neither "
                                  "dropped nor stopped on; the step's definiteness verdict stays the loud stop",
                             source="F0 11 Dec (decision on hrd's open question); flow/SPIKE_W84_HRD.md section 3 (c)",
                             check='contract.row_check lists every one (rec["rows_check"]: n_rows_at_rounding, rows_at_rounding with '
                                   'max_abs, scale, max_over_scale)'),
    # int3 (lead89): F0's brief W84_INT3 item 6
    'sigma_window': dict(value='sigma in [1e-4, 1] on the lead layout (SIGMA_WINDOW); the declared SIGMA 1e-2 sits inside',
                         bounds="the hold's strength sigma: the read-out is flat across this window on the lead layout",
                         kind='validity refusal (a measured window, not an accuracy claim)',
                         source='flow/SPIKE_W84_G1RB.md (the flat window on the lead layout)',
                         check="check_lengths at core.Geo on the fold rim: Breach when sigma() (the job's 'sigma' or SIGMA) leaves the window"),
    'seam_courant': dict(value='C <= 0.1 (SEAM_COURANT_MAX), PROVISIONAL',
                         bounds="the seam's normal travel per step over R's layer (d20's travel bound; turn C_t likewise)",
                         kind='validity refusal, provisional: 0.1 held on every judged cell of rungs m, f, n; PiS_true / D rises with '
                              'refinement, so 0.1 is likely to fail one or two rungs finer (sk, inferred)',
                         source='flow/SPIKE_W84_SK.md head (verdict 1: line 1 killed at C 0.2, holds at C <= 0.1)',
                         check='check_courant(C): Breach above the line. The engine marches no seam (its read-out is steady), so no '
                               'build calls it; a marched driver calls it each step'),
    'locate_dtype': dict(value="the locate runs in float64 internally (LOCATE_DTYPE), whatever the run's dtype",
                         bounds="the hold's position finder (engine/locate.py newton: xi as np.array(xi0, float); fold.hats and tri_of "
                                "cast xi to float64; the geometry G.XR is float64)",
                         kind='a declared precision guard (CLAUDE.md: a rig that needs float64 says so by a declared guard)',
                         source="int2 verification item (b): a float32 locate test cannot discriminate (a float64 residual judged on a "
                                "float32 floor passes by construction); ht85's suites measured the float64 locate",
                         check='none at build: the guard is the locate code\'s own casts (a dtype-general locate is a method change)'),
    'detJ_cells': dict(value="det J > 0 at every rule point of every built R cell, with the sign of the cell's own reference orientation (int4: "
                             "osg_ref, its centre sign on the straight layout; through lead89 the cell's own centre sign osg, which an "
                             "inversion at the centre carries along): "
                             'Gauss 5 on Q2 cells, the fold\'s storage rule on folded outer cells; M on tetrahedra checks det > 0 at '
                             'its own build (mtet.TetDuct)',
                       bounds='an inverted or tangled cell (team88\'s refuter: closure stays 1e-15 on inverted cells, so closure '
                              'cannot see inversion)',
                       kind='validity refusal',
                       source="team88's refuter (F0's brief W84_INT3 item 6); the rule points are fold.l1_check's",
                       check='check_cells at core.Geo (after osg and osg_ref): Breach naming the count and the least det ratio; a cell whose '
              'centre sign differs from its reference is inverted at its centre and counts (n_centre_inverted); the cells in the '
              'minority orientation are counted in the record'),
    # int4 (lead90): F0's brief W84_INT4 item 6
    'rows_rank': dict(value="the live constraint rows on the free columns have full rank once the declared nulls are filled: a pivoted "
                            "Cholesky (LAPACK pstrf, its default tolerance n u max diag) of the rows' Gram, rows scaled to unit norm, "
                            "plus the projector on the declared null vectors (scaled alike), reaches rank n_live",
                      bounds='a dependence among any number of constraint rows that no declared null accounts for (row_check sees pairs only)',
                      kind='validity refusal (DependentRows naming the rows of the dependence)',
                      source="F0's brief W84_INT4 item 6; flow/SPIKE_W84_HRD.md section 3 (35/35 three-row plants passed row_check)",
                      check='contract.row_rank in every held_solve after declare_nulls (rec["rows_rank"], its time; cached on the same rows '
                            'and nulls)'),
    # int5 (lead91): F0's brief W84_INT5 item 3
    'layer_delta': dict(
        value="R's first layer h1 <= LAYER_K delta (LAYER_K 1.7), delta = sqrt(mu / s), on a step with a mass term s > 0",
        formula="h1: the largest radial thickness of R's first cell layer (cl == 0, the skin cells) over its node columns, "
                "|x(i, j, xi3 = 1) - c| - |x(i, j, xi3 = -1) - c| on G.XR (hk2's h1 = d(l = 2)); mu: calibrate's viscous coefficient "
                "c_L (b[0]); s: the step's mass term, the job's 's' (declared.step_s, default 0)",
        bounds="R's first layer against the step's viscous layer delta: above the line the drag read carries the first layer's part of "
               "the error, a positive one that cancels part of a larger negative error (hk2: Fx flat once h1 <= 1.7 delta, within "
               "0.06 pp of its 0.2 delta value). Meeting it is not an accuracy claim (hk2: small 1.6-2.4 %, f15 0.43-0.54 % with it)",
        kind='validity refusal for a read at s > 0 (a declared length that stops the build); s = 0 builds are exempt by the formula '
             '(delta infinite, h1 / delta = 0)',
        source="F0's brief W84_INT5 item 3; flow/SPIKE_W84_HK2.md verdict 4 (measured on gram_S's FOLDG layout, s 1381, rungs small "
               "and f15; delta = 0.0269 a at s 1381)",
        check="check_layer at core.assemble (the build's checks, beside rim_rule and body_rule): Breach naming h1, delta and the line when "
              "h1 > LAYER_K delta unless the build names override 'layer_delta'; G.registry['layer_delta'] on every build"),
    'drag_exact': dict(
        value="the held sphere's drag against the closed form, worst of Fx, Fy, Fz relative: <= 0.5 % at small and duct (small's M and "
              "R), <= 0.3 % at f15-level (DRAG_EXACT_LINE), at s = 0, centred and off, on the default build; micro MEASURED (no line "
              "declared: F0's call)",
        formula="suite/contract.py run_accuracy: readout.saddle on the default build with the data: R's skin the rigid mode, M's walls the "
                "exact unbounded field of that mode (hk's recipe; suite/stokes_sphere.py, a byte copy of coord_work/flow_hk/ref, "
                "c4e8a802), the body-held rows' targets the rigid mode; drag by readout.var_readout against 6 pi mu a (a = 1, mu "
                "calibrate's c_L). The torque against 8 pi mu a^3 is read beside it, MEASURED and labelled with its viscous form "
                "(grad_dd's torque carries the form's boundary term: hk). At s 100 the same read against 6 pi mu a (1 + alpha + "
                "alpha^2 / 9) with suite/brinkman_sphere.py on the walls (MEASURED, no line), when the build meets layer_delta there",
        bounds="the default build's discretisation error in the held drag at the suite's poses (an accuracy line against an exact value)",
        kind='accuracy line (declared, leaning strict, from the slaved measurements; a FAIL is an accuracy loss, not a refusal)',
        source="F0's brief W84_INT6 item 3 (no suite compared drag with an exact value, so the free-ends default's accuracy loss passed "
               "every suite); flow/SPIKE_W84_WT1.md (arm S 0.1-0.3 %), flow/SPIKE_W84_HK.md (the recipe)",
        check="contract suite rows ACC_drag_exact (test), its plant ACC_drag_exact@plant_exact_1pct (the exact value x 1.01 must fail "
              "the row) and its control ACC_drag_exact@free_ends (the same read with R's end nodes free must fail it); not a build check. "
              "int7 (lead93, F0's brief W84_INT7 items 6-7): duct judged on small's line (F0 confirmed); micro judged on "
              "DRAG_REGRESSION_LINE 0.75 %, 'a regression line, not an accuracy claim' (its 1.01 plant recorded, not judged: micro's "
              "positive error puts the planted read inside 0.75 %); ACC_drag_exact_s100 judged on DRAG_EXACT_S_LINE 1 % at every rung; "
              "ACC_torque_exact on the corrected read (R_var + TORQUE_FORM_TERM b0 V_h) against 8 pi mu a^3 on TORQUE_EXACT_LINE, with "
              "ACC_torque_exact@plant_exact_1pct and the control ACC_torque_exact@uncorrected (both must fail it)"),
    'end_nodes': dict(
        value="R's end nodes slaved to M's Q2 trace (END_RULE 'slaved'): arm S, engine.fold.slave_full + apply_slave (every end node's "
              "components replaced by M's trace there, the whole space kept, the end dofs data)",
        bounds="how R's end nodes (the free columns' last layer) meet M: slaved to M's trace, or free unknowns tied by the rim rule alone",
        kind='rule: a declared choice (neither a validity refusal nor an accuracy claim; the accuracy it buys is read by the contract '
             "suite's ACC_drag_exact rows)",
        source="F0 11 Dec (brief W84_INT6 item 2), revising int stage 1's 'free'; flow/SPIKE_W84_WT1.md lines 20-40: free ends misread "
               "the centred drag by 2.6 % at c 0.2 and 15 % at c 0.4, slaved 0.1-0.3 %",
        check="engine.fold.end_rule applies it on every suite build (suite.build); check_ends at engine.fold.end_rule and at the "
              "read-out (engine.readout.saddle): Breach on free ends unless the build names override 'end_nodes'",
        arms="free ends (the lift tie alone; the default through v0.9): override={'end_nodes': '<what>, comparison arm'}; the "
             "as-built arm and every unslaved fold arm name it"),
}
CHECKED = ('rim_rule', 'outer_cell', 'fold_floor', 'hR_over_hM', 'sigma_window', 'detJ_cells', 'skin', 'rows_rank', 'body_rule',
           'layer_delta', 'end_nodes', 'seam_rule')   # the entries checked (int5: + onebody's body_rule, + layer_delta; int6: + end_nodes; int7: + seam_rule)


class Breach(RuntimeError):
    """a build breaks a declared value: the entry, the measured value and the line"""

    def __init__(self, entry, measured, line, msg):
        super().__init__('%s: %s (measured %r, line %r; engine.declared.REGISTRY[%r]: %s, %s)'
                         % (entry, msg, measured, line, entry, REGISTRY[entry]['kind'], REGISTRY[entry]['source']))
        self.entry, self.measured, self.line = entry, measured, line


def set_override(override):
    """a build's named departures: {entry: why}; every key a registry entry and every reason a non-empty string. It becomes the
    run's current override (rt.OVERRIDE), written into every output record until the next build sets its own."""
    from .rt import OVERRIDE
    ov = dict(override or {})
    for k, v in ov.items():
        if k not in REGISTRY:
            raise ValueError('override %r: not a registry entry (%s)' % (k, sorted(REGISTRY)))
        if not (isinstance(v, str) and v.strip()):
            raise ValueError('override %r needs its reason as a string' % (k,))
    OVERRIDE.clear(); OVERRIDE.update(ov)
    return ov


def _res(G, entry, value, line, ok, **kw):
    ov = getattr(G, 'override', {}).get(entry)
    r = dict(value=value, line=line, ok=bool(ok), **kw)
    if not ok and ov is None:
        return r, True
    if ov is not None:
        r['override'] = ov
    return r, False


def check_lengths(G):
    """the declared lengths of one Geo (called by core.Geo once R's layout is known): the outer cell's rule, the fold floor, hR / hM,
    the skin (pending g1rb). Returns the record; raises Breach on a breach no override names."""
    import numpy as np
    from .rt import JOB
    out = {}
    hM = 8.0 / int(JOB.get('ny', 8)) if JOB.get('mx') is not None else float(JOB.get('hM', 1.0))
    if G.layout == 'column':
        ci = G.colinfo; how = ('tout_hR %r' % ci['tout_hR']) if ci.get('tout_hR') is not None else (
            ('tout_fh %r' % ci['tout_fh']) if ci.get('tout_fh') is not None else ('tout %r' % ci['tout'] if ci['tout'] is not None else "the rung's fractions"))
        r, stop = _res(G, 'outer_cell', how, 'tout_hR %r' % OUTER_C, ci.get('tout_hR') == OUTER_C, tout=ci['tout'], hR=G.hR)
        out['outer_cell'] = r
        arm = ci.get('seam', {}).get('arm', 'I')          # int7 (lead93): the declared seam; another arm is named
        rsm, stop_s = _res(G, 'seam_rule', arm, SEAM_DEFAULT, arm == SEAM_DEFAULT, **{k_: v_ for k_, v_ in ci.get('seam', {}).items() if k_ != 'arm'})
        out['seam_rule'] = rsm
        if stop_s:
            raise Breach('seam_rule', arm, SEAM_DEFAULT, "the seam is not the declared %r (H2q); a comparison arm names it: "
                         "override={'seam_rule': '<arm>, comparison arm'}" % SEAM_DEFAULT)
        if stop:
            raise Breach('outer_cell', how, 'tout_hR %r' % OUTER_C, "the outer fold cell is not the declared th = %r hR; a comparison arm names "
                         "it: override={'outer_cell': '<what>, comparison arm'}" % OUTER_C)
        th = ci['tout']; ratio0 = None if th is None else th / G.fh_max
        from . import fold as _fold                       # int4 (lead90): the floor per cell, th_cell / fh_cell (g1rb's), every outer cell
        cg = _fold.cell_geom(G); rc = cg['th'] / cg['fh']
        # int7 (lead93, F0's brief W84_INT7 item 3): an outer cell all of whose nine columns end on the wall (cell_geom's kind 'wall':
        # a film) is not judged by the floor; det J at the fold's rule points (check_cells) is its validity refusal there, and the
        # accuracy rows its accuracy guard. Its ratio is recorded (wall_cells_*), never a refusal
        wj = np.asarray(cg['kind'] == 'wall', bool); rj = np.where(wj, np.inf, rc)
        if (~wj).any():
            k = int(np.argmin(rj)); ratio = float(rj[k]); kk = str(cg['kind'][k])
        else:
            k, ratio, kk = None, None, None
        nb = int((rj < FOLD_FLOOR_FH).sum()); xw = {}
        if wj.any():
            xw = dict(wall_cells_not_judged=int(wj.sum()), wall_cells_least_ratio=float(rc[wj].min()),
                      wall_cells_below=int((rc[wj] < FOLD_FLOOR_FH).sum()), wall_cells_rule='det J at the fold rule points (detJ_cells)')
        r, stop = _res(G, 'fold_floor', ratio, FOLD_FLOOR_FH, ratio is None or ratio >= FOLD_FLOOR_FH, rule='per cell: min th_cell / fh_cell',
                       n_cells=int(len(rc)), n_below=nb, least_cell=k, least_cell_kind=kk, tout=th, fh_max=G.fh_max, tout_over_fh_max=ratio0, **xw)
        out['fold_floor'] = r
        if stop:
            raise Breach('fold_floor', ratio, FOLD_FLOOR_FH, '%d outer fold cells are under %r of their own fold heights (least %.4g, cell %d, %s; '
                         'tout %r, tout / fh_max %r): refused, the cell nears inversion' % (nb, FOLD_FLOOR_FH, ratio, k, cg['kind'][k], th, ratio0))
    else:
        out['outer_cell'] = dict(value='n/a (layout %r)' % G.layout, ok=True)
        out['fold_floor'] = dict(value='n/a (layout %r)' % G.layout, ok=True)
    q = G.hR / hM
    r, stop = _res(G, 'hR_over_hM', q, HR_OVER_HM_MAX, q <= HR_OVER_HM_MAX, hR=G.hR, hM=hM)
    out['hR_over_hM'] = r
    if stop:
        raise Breach('hR_over_hM', q, HR_OVER_HM_MAX, "R's rim cell size hR %r against M's hM %r: refused above the line" % (G.hR, hM))
    if G.rim == 'fold':                                   # int3: sigma's flat window on the lead layout (g1rb)
        sg = sigma(); lo, hi = SIGMA_WINDOW
        r, stop = _res(G, 'sigma_window', sg, list(SIGMA_WINDOW), lo <= sg <= hi)
        out['sigma_window'] = r
        if stop:
            raise Breach('sigma_window', sg, list(SIGMA_WINDOW), "the hold's sigma %r is outside the lead layout's flat window" % sg)
    else:
        out['sigma_window'] = dict(value='n/a (rim %r)' % G.rim, ok=True)
    return out


def check_courant(C, Ct=None):
    """the seam's travel bound (provisional): Breach when the step's normal travel C (or turn travel Ct) over R's layer passes
    SEAM_COURANT_MAX. For a marched driver; the engine's steady read-out marches nothing."""
    for nm, v in (('C', C), ('C_t', Ct)):
        if v is not None and not v <= SEAM_COURANT_MAX:
            raise Breach('seam_courant', v, SEAM_COURANT_MAX, 'the seam travels %s = %r a step, above the provisional bound' % (nm, v))
    return dict(value=[C, Ct], line=SEAM_COURANT_MAX, ok=True)


def skin_geometry(G):
    """g1rb's an/g1rb.py skin_geometry (wl86's skin-cell read, layer 0) on the placed nodes G.XR, copied (the declared-length part):
    per skin cell the radial thickness t through the centre column, the longer tangential mid-line arc H (Gauss 8 on the Q2 curve)
    and its sagitta (the bow)"""
    import numpy as np
    c = G.c; Xs = G.XR[G.vnR]; gx, gw = np.polynomial.legendre.leggauss(8)

    def arc(Xk, i0, i1, i2):
        P0, P1, P2 = Xk[:, i0], Xk[:, i1], Xk[:, i2]; L = 0.0
        for s_, w_ in zip(gx, gw):
            L = L + w_ * np.linalg.norm((s_ - 0.5) * P0 - 2 * s_ * P1 + (s_ + 0.5) * P2, axis=1)
        return L, np.linalg.norm(P1 - 0.5 * (P0 + P2), axis=1)
    L0, s0 = arc(Xs, 3, 12, 21); L1, s1 = arc(Xs, 9, 12, 15); H = np.maximum(L0, L1); bow = np.where(L0 >= L1, s0, s1)
    th = np.linalg.norm(Xs[:, 14] - c, axis=1) - np.linalg.norm(Xs[:, 12] - c, axis=1)
    sk = G.cl == 0
    return th[sk], H[sk], bow[sk]


def check_cells(G, plant=None, ref=True):
    """int3 (lead89): every built R cell's det J (Breach on det <= 0, 'detJ_cells'). int4 (lead90): judged against each cell's own
    reference orientation G.osg_ref (core.Geo: its centre sign on the straight layout), so a cell inverted at its centre counts
    (ref=False: lead89's rule, the cell's own centre sign G.osg, kept for the registry suite's control). plant=dict(invert=e): the
    check reads inner cell e turned inside out (its radial node layers swapped: det J changes sign at every point, the centre
    included), a detector test. The skin's two lines per skin cell, H its own arc (t >= H^2 / 8R, R = BODY_R, and t >= H / 20):
    a REFUSAL on the column layout unless the build names override 'skin'; measured only on the bilinear layout (the as-built arm).
    Called by core.Geo once osg and osg_ref are known."""
    import numpy as np
    from . import fold as _fold
    from .core import m as _m
    out = {}
    fold = G.rim == 'fold'
    sref = G.osg_ref if ref else G.osg
    oc = _fold.folded_cells(G) if fold else np.zeros(0, int)              # seam3d-h2: every folded cell (G.folded) on the fold's rule
    ic = np.setdiff1d(np.arange(len(G.fc)), oc)
    Rr = _m.rule(5); Xc = G.XR[G.vnR[ic]]; osg_c = G.osg[ic].copy()
    pf = plant is not None and int(plant['invert']) in set(oc.tolist())     # seam3d-h2: the planted cell is a folded one
    if plant is not None and not pf:
        j = int(np.nonzero(ic == int(plant['invert']))[0][0]); Xc = Xc.copy()
        Xc[j] = Xc[j].reshape(3, 3, 3, 3)[:, :, ::-1].reshape(27, 3); osg_c[j] = -osg_c[j]   # the centre sign follows the inversion
    sg = sref[ic] if ref else osg_c
    det = np.linalg.det(np.einsum('qnd,enk->eqkd', Rr['D'], Xc)) * sg[:, None]
    ratio = det.min(1) / np.abs(det).mean(1); bad = int((det <= 0).any(1).sum()); n_out_bad = 0; r_out = None
    if fold and len(oc):
        Xo = wo = None; so = G.osg[oc] * sref[oc]
        if pf:                                    # seam3d-h2: a folded cell turned inside out: its layers and its fold weights swapped
            j = int(np.nonzero(oc == int(plant['invert']))[0][0]); Xo = G.XR[G.vnR[oc]].copy()      # (the map's mirror image: det J
            Xo[j] = Xo[j].reshape(3, 3, 3, 3)[:, :, ::-1].reshape(27, 3)                              # changes sign at every point)
            fw = getattr(G, 'foldw', None)
            ph, Kw = (fw[0][oc].copy(), fw[1][oc].copy()) if fw is not None else (np.zeros((len(oc), 9)), np.tile(_fold.STD_K, (len(oc), 1, 1)))
            Kw[j] = _fold.mirror_w(ph[j], Kw[j])[1]; wo = (ph, Kw)
            if not ref:
                so = so.copy(); so[j] = -so[j]    # lead89's rule: the centre sign follows the inversion, as the inner plant's
        S = _fold.storage(G, oc, X=Xo, w=wo); do = S['det'] * so[:, None]     # storage's det carries osg; read on sref
        n_out_bad = int((do <= 0).any(1).sum()); r_out = float((do.min(1) / np.abs(do).mean(1)).min())
    nb = bad + n_out_bad; major = 1.0 if (G.osg > 0).sum() >= (G.osg < 0).sum() else -1.0
    r, stop = _res(G, 'detJ_cells', nb, 0, nb == 0, n_cells=int(len(G.fc)), n_inner_bad=bad, n_outer_bad=n_out_bad,
                   det_ratio_min_inner=float(ratio.min()) if len(ratio) else None, det_ratio_min_outer=r_out,
                   n_orient_minority=int((G.osg != major).sum()), against='osg_ref' if ref else 'osg (lead89)',
                   n_centre_inverted=int((G.osg != G.osg_ref).sum()) + (1 if plant is not None else 0), plant=plant)
    out['detJ_cells'] = r
    if stop:
        raise Breach('detJ_cells', nb, 0, '%d built R cells have det J <= 0 at a rule point (inner %d, folded outer %d), judged on %s'
                     % (nb, bad, n_out_bad, r['against']))
    if plant is not None:
        return out
    t, H, bow = skin_geometry(G); q1 = t / (H * H / (8 * BODY_R)); q2 = t / (H / 20.0); q = np.minimum(q1, q2)
    judged = G.layout == 'column'
    # int7 (lead93, F0's brief W84_INT7 item 3): on the column layout the skin's lines are judged on the skin cells whose centre column
    # (the column t is read on) ends on the free rim (r_e = F); a skin cell on a wall-ended or shortened column is judged by det J at
    # the fold's rule points (above), the accuracy rows its accuracy guard; its margins are recorded (all-cell margins as before)
    cfr = getattr(G, 'colfree', None) if judged else None
    jm = cfr[G.B.cbase[G.fc[G.cl == 0], 4]] if cfr is not None else np.ones(len(t), bool)
    broken = bool((q[jm] < 1.0 - SKIN_ROUND).any())
    st = ('REFUSAL on the column layout (bowH construction)' if G.skin_build is not None else "REFUSAL on the column layout (the rung's fractions)") \
        if judged else "MEASURED ONLY (layout %r: the as-built arm keeps the rung's fractions)" % G.layout
    from .rt import SKIN
    SKIN.clear(); SKIN.update(status=st, skin_lines_broken=broken,
                              margin_bow_line=float(q1.min()), margin_H20_line=float(q2.min()), n_skin=int(len(t)),
                              n_under_bow_line=int((q1 < 1.0 - SKIN_ROUND).sum()), n_under_H20_line=int((q2 < 1.0 - SKIN_ROUND).sum()))
    if judged:
        rs, stop = _res(G, 'skin', float(q[jm].min()) if jm.any() else None, 1.0, not broken)
        if cfr is not None and not jm.all():                              # int7: cells off the free rim, recorded only
            rs.update(n_judged=int(jm.sum()), n_not_judged=int((~jm).sum()), margin_all=float(q.min()),
                      n_under_not_judged=int((q[~jm] < 1.0 - SKIN_ROUND).sum()), scope='skin cells whose centre column ends on the free rim')
    else:
        rs, stop = dict(value=float(q.min()), line=1.0, ok=None), False
    rs.update(would_fire=broken, skin_lines_broken=broken, margin_bow_line=float(q1.min()), margin_H20_line=float(q2.min()), n_skin=int(len(t)),
              n_under=int((q[jm] < 1.0 - SKIN_ROUND).sum()), line_rounding=SKIN_ROUND, t_min=float(t.min()), t_max=float(t.max()), H_max=float(H.max()), bow_over_t_max=float((bow / t).max()),
              H_over_t_max=float((H / t).max()), status=st, construction=G.skin_build)
    out['skin'] = rs
    if stop:
        raise Breach('skin', float(q[jm].min()), 1.0, "R's skin breaks wl86's lines on the free-rim columns: margin bow line %.4g, H/20 line %.4g (%d of %d skin cells under); "
                     "a comparison arm on the rung's own fractions names it: override={'skin': '<what>, comparison arm'}"
                     % (q1[jm].min(), q2[jm].min(), int((q[jm] < 1.0 - SKIN_ROUND).sum()), len(t)))
    if broken:
        print('SKIN LINES BROKEN (%s): margin bow line %.3g, H/20 line %.3g over %d skin cells' % (st, q1.min(), q2.min(), len(t)), flush=True)
    return out


def check_body(G):
    """the body rule of one build (onebody; called by core.assemble and the hold): G.body_rule, default 'skin' (R's skin, the one
    description). Returns the record; raises Breach on another rule no override names (the control 'sphere' names 'body_rule')"""
    rule = getattr(G, 'body_rule', 'skin')
    if rule not in BODY_RULES:
        raise ValueError('body_rule %r: one of %r' % (rule, BODY_RULES))
    r, stop = _res(G, 'body_rule', rule, 'skin', rule == 'skin')
    if stop:
        raise Breach('body_rule', rule, 'skin', "the body is not R's skin (the one description); a comparison arm names it: "
                     "override={'body_rule': 'CTL_two_descriptions, <why>'}")
    return r


def first_layer(G):
    """R's first cell layer's radial thickness h1 (int5): per first-layer cell (cl == 0) and node column (i, j) of its 27 nodes
    (9 i + 3 j + k, k along xi3, k = 0 on the skin), |x_k2 - c| - |x_k0 - c| on G.XR; max, min and median over every column"""
    import numpy as np
    c = np.asarray(G.c, float); Xs = G.XR[G.vnR[G.cl == 0]]; i0 = [9 * i + 3 * j for i in range(3) for j in range(3)]
    d = np.linalg.norm(Xs[:, [k + 2 for k in i0]] - c, axis=2) - np.linalg.norm(Xs[:, i0] - c, axis=2)
    return dict(h1=float(d.max()), h1_min=float(d.min()), h1_median=float(np.median(d)), n_cells=int(Xs.shape[0]))


def check_layer(G, s, mu):
    """the step's layer check of one build (int5, lead91; called by core.assemble with s = step_s() and mu = calibrate's c_L):
    R's first layer h1 <= LAYER_K delta, delta = sqrt(mu / s). s = 0 meets it by the formula (delta infinite: h1 / delta = 0).
    Returns the record; raises Breach naming h1, delta and the line unless the build names override 'layer_delta'"""
    import math
    s = float(s); mu = float(mu); fl = first_layer(G)
    if not (s >= 0.0 and mu > 0.0):
        raise ValueError('check_layer: s %r must be >= 0 and mu %r > 0' % (s, mu))
    q = fl['h1'] * math.sqrt(s / mu); delta = math.sqrt(mu / s) if s > 0 else None
    lines = None
    if s > 0 and getattr(G, 'layout', None) == 'column':     # int6 (F0's brief W84_INT6 item 4): both lines on R's first layer, named
        import numpy as np
        t_, H_, _b = skin_geometry(G); need = np.maximum(H_ * H_ / (8 * BODY_R), H_ / 20.0); i_ = int(np.argmax(need))
        lines = dict(skin_bow_line_t_min=float(need[i_]), skin_bow_line_H=float(H_[i_]), skin_bow_line='t >= max(H^2 / 8R, H / 20) (registry skin)',
                     layer_line_t_max=float(LAYER_K * delta), layer_line='h1 <= %g delta (registry layer_delta)' % LAYER_K,
                     both_met_possible=bool(need[i_] <= LAYER_K * delta))
    r, stop = _res(G, 'layer_delta', q, LAYER_K, q <= LAYER_K, s=s, mu=mu, delta=delta, h1_over_delta=q,
                   exempt=None if s > 0 else 's = 0: delta infinite, h1 / delta = 0 by the formula', **fl, **({'lines': lines} if lines else {}))
    if stop:
        both = '' if lines is None else (
            "; the skin's bow line needs t >= %.6g (H %.6g at its longest arc; registry 'skin') and the layer line allows t <= %.6g "
            "(%g delta): %s" % (lines['skin_bow_line_t_min'], lines['skin_bow_line_H'], lines['layer_line_t_max'], LAYER_K,
                                'no skin at this tangential resolution meets both' if not lines['both_met_possible'] else 'both can be met'))
        b = Breach('layer_delta', q, LAYER_K, "R's first layer h1 %.6g is %.4g delta, over the line %g delta (delta = sqrt(mu / s) = %.6g "
                   "at s %g, mu %g)%s: refused; a comparison arm names it: override={'layer_delta': '<what>, comparison arm'}"
                   % (fl['h1'], q, LAYER_K, delta, s, mu, both))
        b.lines = lines
        raise b
    return r


def check_ends(G, A):
    """R's end-node rule of one assembled system (int6, lead92; called by engine.fold.end_rule and engine.readout.saddle): 'slaved'
    when the system carries arm S's map (A['slave'], engine.fold.apply_slave), else 'free'. Returns the record; raises Breach on
    free ends that no override names (the free ends are the named arm override={'end_nodes': ...})"""
    rule = 'slaved' if A.get('slave') else 'free'
    r, stop = _res(G, 'end_nodes', rule, END_RULE, rule == END_RULE)
    if stop:
        raise Breach('end_nodes', rule, END_RULE, "R's end nodes are free (the rim rule alone ties them): the declared rule slaves them to "
                     "M's trace (engine.fold.end_rule); a comparison arm names it: override={'end_nodes': '<what>, comparison arm'}")
    return r


def check_rule(G, lift_default):
    """the rim rule of one build (called by core.assemble: drivers may set kout, rimtie and lift after Geo; lift_default is
    engine.fold.LIFT_SUB, passed in so that this layer imports only rt). Raises Breach on a departure from LEAD_RULE that no
    override names."""
    LIFT_SUB = lift_default
    tie = getattr(G, 'rimtie', 'none')
    got = dict(layout=G.layout, rim=G.rim, kout=getattr(G, 'kout', 'gram'), rimtie=tie,
               lift_sub=(dict(getattr(G, 'lift', {})).get('sub') or LIFT_SUB) if tie == 'lift' else None)
    ok = got == LEAD_RULE
    r, stop = _res(G, 'rim_rule', got, LEAD_RULE, ok)
    if stop:
        raise Breach('rim_rule', got, LEAD_RULE, 'the rim rule is not the declared lead layout; a comparison arm names it: '
                     "override={'rim_rule': '<what>, comparison arm'}")
    return r

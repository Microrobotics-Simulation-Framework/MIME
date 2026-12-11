#!/usr/bin/env python3
"""suite: the engine's regression suite. One command per rung:
    python -I -B suite/suite.py <rung> <out.jsonl> [draws]      rung: small | duct | probe
Every test writes its whole output as one JSON record and one line 'TEST <name> <pose> PASS|FAIL ...' on stdout. Lines come from
suite/lines.json (each a multiple of its floor, measured on the unplanted build); with no line for a test, it is MEASURED only.
Plants must FAIL: each random plant is drawn `draws` times (default 20) and its detection count is reported."""
import os, sys, json, time, hashlib, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
import scipy.linalg as sla   # noqa: E402
from engine import rt   # noqa: E402
from engine.rt import JOB, put, EXACT, BCO   # noqa: E402
from engine.core import Geo, setup, calibrate, gram, assemble, m_surface_check, set_k0_route, node_classes, cstat, zfields, build_B  # noqa: E402
from engine.adjoint import layout, build_Badj, k4, Gp, schur  # noqa: E402
from engine.hold import hold_rows, hmat, dtab, sym, k3_hold  # noqa: E402
from engine.dg import build_dg, build_Rdg, dg_vectors, pcls_dg, Gp_dg, prow_read  # noqa: E402
from engine.declared import sigma, set_override  # noqa: E402
import s3h80 as m  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNGS = {'duct': dict(hM=1.0, n=2, ny=8)}            # the record's rung (r0); 'small' is read from suite/rungs.json
POSES = {'centred': dict(xbs=[0.0], cy=0.0, cz=0.0), 'off': dict(xbs=[0.317], cy=0.21, cz=-0.13)}
LINES_ALL = json.load(open(os.path.join(HERE, 'lines.json'))) if os.path.exists(os.path.join(HERE, 'lines.json')) else {}
LINES = {}                                           # this rung's lines: LINES_ALL[rung] (Rule B, F0 10 Dec: curved rows per rung)
RES = []
# fold85: the configuration the suite runs (an arm; 'build' = the engine's defaults, untouched). fold_point_S: R's outer cell folded on the
# column layout at 2 fold heights (F0's floor), its K pointwise on the storage rule, R's end nodes slaved to M's trace (arm S,
# engine.fold.slave_full, the whole space kept: end dofs become data). Select with cfg=<name> after the other arguments;
# form=<viscous form> likewise (default: the engine's).
# int (lead87): 'build' is the engine's default, now the lead layout (engine.declared REGISTRY 'rim_rule', 'outer_cell'). Every
# other cfg is a comparison arm: it gives its rim rule in full (kout, tie, lift; their old defaults 'gram', 'none', {} where it gave
# none, so each keeps its meaning) and names its departures (override, written into every record). 'asbuilt' is the build
# through v0.5 (bilinear q2 rim, the Gram tie); it reads the lines the build had (suite/lines.json[<rung>], lines_fast.json[<rung>]).
_TFH = 'tout_fh 2.0 (2 fold heights), comparison arm: the cfg as calibrated'
_SKR = "the rung's own fractions (skin 'rung', not g1rb's bowH skin), comparison arm: the cfg as calibrated"   # int4 (lead90)
_SEI = "seam 'I' (v0.10's: the whole fold in the outer cell), comparison arm: the cfg as calibrated"   # int7 (lead93): registry 'seam_rule'
_FREE = "the free ends (the rim rule alone ties R's end nodes; the default through v0.9), comparison arm"   # int6 (lead92): registry 'end_nodes'
CFGS = {'build': {},
        # int4 (lead90): ct1's c 0.125 on the lead layout (bowH skin), the named arm beside the default c 0.2 (engine.declared OUTER_C_ARM)
        'c0125': dict(geo=dict(layout='column', rim='fold', tout_hR=0.125), kout='point', tie='lift', lift=dict(sub='piece'),
                      override={'outer_cell': "c 0.125 (ct1's, OUTER_C_ARM): th = 0.125 hR, comparison arm"}),
        # int7 (lead93): v0.10's default layout (seam 'I'), the control beside the default H2q (registry 'seam_rule')
        'seamI': dict(geo=dict(layout='column', rim='fold', seam='I'), kout='point', tie='lift', lift=dict(sub='piece'),
                      override={'seam_rule': "seam 'I' (v0.10's default: the whole fold in the fixed-length outer cell), the control arm"}),
        'asbuilt': dict(geo=dict(layout='bilinear', rim='q2'), kout='gram', tie='none',
                        slave=False, override={'rim_rule': "the as-built rim: bilinear layout, q2 rim, the Gram tie (the build through v0.5), comparison arm",
                                               'end_nodes': _FREE}),
        'fold_point_S': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='none', slave=True,
                             override={'rim_rule': 'the pointwise fold untied (rimtie none), comparison arm', 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI}),
        'fold_point': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='none', slave=False,
                           override={'rim_rule': 'the pointwise fold untied (rimtie none), comparison arm', 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI, 'end_nodes': _FREE}),
        'fold_gram_S': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='gram', tie='none', slave=True,
                            override={'rim_rule': 'the fold with the Gram tie (kout gram), comparison arm', 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI}),
        # fold86: the third rim rule on the pointwise fold (engine.fold.rim_tie): Nitsche at its computed bound, or the lifting
        'fold_nit_S': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='nitsche', slave=True,
                           override={'rim_rule': 'Nitsche (rimtie nitsche), comparison arm', 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI}),
        'fold_nit': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='nitsche', slave=False,
                         override={'rim_rule': 'Nitsche (rimtie nitsche), comparison arm', 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI, 'end_nodes': _FREE}),
        # lead84: the lift's sub named in every lift cfg (engine.fold.LIFT_SUB is 'piece', liftsub, the lead; 'quad' is L_S, an arm)
        'fold_lift_S': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='lift', lift=dict(sub='quad'), slave=True,
                            override={'rim_rule': "L_S (lift sub 'quad'), comparison arm", 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI}),
        'fold_lift': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='lift', lift=dict(sub='quad'), slave=False,
                          override={'rim_rule': "L_S (lift sub 'quad'), comparison arm", 'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI, 'end_nodes': _FREE}),
        'fold_liftsub_S': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='lift', lift=dict(sub='piece'), slave=True,
                               override={'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI}),
        'fold_liftsub': dict(geo=dict(layout='column', rim='fold', tout_fh=2.0, skin='rung', seam='I'), kout='point', tie='lift', lift=dict(sub='piece'), slave=False,
                             override={'outer_cell': _TFH, 'skin': _SKR, 'seam_rule': _SEI, 'end_nodes': _FREE})}
LINES_AS_BUILD = ('build', 'asbuilt')                # int (lead87): the cfgs that read a rung's lines (lines.json[<rung>]); see CFGS
CFG = dict(name='build', form=None)
GEO_CACHE = {}                                       # fro: the last build's Geo by its inputs (the fast tier's two lift cases share one)
PLANT_REL, RES_MARGIN, CAL_MULT = 1e-6, 10.0, 100.0  # the rim-piece plant's size (core.gram, m_surface_check); Rule A's margin; set_lines' MULT
K0_ROUTE = 'pos_own'                                 # K0's surface route (v0.3, F0 10 Dec: k0f's arm); passed to every call explicitly
K0_CALLS = {}                                        # m_surface_check calls by route: the job's record of its arm


def code_sha():
    """the sha256 of the code this job runs (engine, H80, suite: .py and .json), recorded at start"""
    root = os.path.dirname(HERE); out = {}
    for sub in ('engine', 'engine/h80', 'suite'):
        for f in sorted(os.listdir(os.path.join(root, sub))):
            fp = os.path.join(root, sub, f)
            if os.path.isfile(fp) and f.endswith(('.py', '.json')):
                out[f'{sub}/{f}'] = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
    return out


def k0_surface(G, plant=None):
    """K0's surface route on the suite's arm, counted by route"""
    K0_CALLS[K0_ROUTE] = K0_CALLS.get(K0_ROUTE, 0) + 1
    return m_surface_check(G, plant=plant, route=K0_ROUTE)


def line_of(name, pose):
    ln = LINES.get(name)
    return None if ln is None else (ln['line'][pose] if isinstance(ln['line'], dict) else ln['line'])


def plant_pool(name, P, floor_val):
    """Rule A (F0, 10 Dec; v0.3: drawn on c1's own normalisation): draw rim-piece plants only above the oracle's resolution. A piece
    is drawn when its planted change, PLANT_REL x its area share (area / Ab, Ab its cell's outside surface area by K0's surface
    route, which is c1's normalisation), is at least RES_MARGIN x the resolution: the line in force, or in calibration CAL_MULT x
    this pose's unplanted value. K0's c1 alone then detects every drawn piece (c1_bound_min_over_res >= RES_MARGIN - 1 while the
    unplanted K0 passes). The pieces below are reported as a MEASURED line (count, area range), with the count under v0.2's
    share (area / V_out^(2/3)) at the same resolution."""
    res = line_of(name, P['pose']); res = CAL_MULT * floor_val if res is None else res
    sh, ar = P['piece_share'], P['piece_area']; ok = sh * PLANT_REL >= RES_MARGIN * res; lo = ~ok
    lo_old = ~(P['piece_share_old'] * PLANT_REL >= RES_MARGIN * res)
    rec = dict(resolution=res, margin=RES_MARGIN, share='area/Ab', n_below=int(lo.sum()), n_pieces=int(len(sh)),
               area_min=float(ar[lo].min()) if lo.any() else None, area_max=float(ar[lo].max()) if lo.any() else None,
               share_max=float(sh[lo].max()) if lo.any() else None, least_drawable_share=float(sh[ok].min()) if ok.any() else None,
               n_below_old_share=int(lo_old.sum()), area_min_old=float(ar[lo_old].min()) if lo_old.any() else None,
               area_max_old=float(ar[lo_old].max()) if lo_old.any() else None)
    if name == 'K0_closure' and ok.any():   # the planted cell's c1 >= (PLANT_REL share - c1) / (1 + PLANT_REL share), c1 its unplanted value
        rec['c1_bound_min_over_res'] = float((((sh * PLANT_REL - P['piece_c1']) / (1 + sh * PLANT_REL))[ok]).min() / res)
    put(stage='measured', name=f'{name}@pieces_below_resolution', pose=P['pose'], **rec, ok=True)
    print(f'MEASURED {name}@pieces_below_resolution {P["pose"]} count={rec["n_below"]}/{rec["n_pieces"]} area=[{rec["area_min"]}, '
          f'{rec["area_max"]}] share_max={rec["share_max"]} resolution={res:.3e} old_share_count={rec["n_below_old_share"]}'
          f' c1_bound_min_over_res={rec.get("c1_bound_min_over_res")}', flush=True)
    return np.nonzero(ok)[0]


def verdict(name, pose, value, plant=False, **rec):
    """value: the test's metric (larger = worse). A plant passes the suite when it FAILS its test's line."""
    ln = LINES.get(name.split('@')[0]); L = None
    if ln is None:
        v = 'MEASURED'
    else:
        # a line given as a rule (a dict with 'rule') is computed per pose by its test and passed as line_value (fold86, F0 10 Dec)
        L = ln['line'] if not isinstance(ln['line'], dict) else (rec['line_value'] if 'rule' in ln['line'] else ln['line'][pose])
        bad = (value > L) if ln.get('kind', 'max') == 'max' else (value != L)
        v = ('DETECTED' if bad else 'MISSED') if plant else ('FAIL' if bad else 'PASS')
    RES.append((name, pose, v)); put(stage='test', name=name, pose=pose, value=value, line=ln, verdict=v, **rec, ok=True)
    print(f'TEST {name} {pose} {v} value={value:.3e} line={L}', flush=True)
    return v


def build(pose, rung):
    tag = JOB.get('tag'); JOB.clear(); JOB.update(dict(rung, pose=pose, tag=tag))
    cf = CFGS[CFG['name']]; fk = {} if CFG['form'] is None else dict(form=CFG['form'])
    set_override(cf.get('override'))                     # int (lead87): this build's named departures, in every record from here
    a, T, B_, sp3, M = setup(POSES[pose]); b, mco, bco = calibrate(sp3); BCO[0] = bco
    EXACT[0] = True; cen = (a['xbs'][0], a['cy'], a['cz']); gk = cf.get('geo', {}); ov = cf.get('override')
    key = json.dumps([pose, {k_: v_ for k_, v_ in JOB.items() if k_ != 'tag'}, gk, ov, cen], sort_keys=True, default=str)   # int2: + override
    if key in GEO_CACHE:                                 # fro: a deep copy of the same inputs' Geo (a, B_, M and G together, as built)
        a, B_, M, G = copy.deepcopy(GEO_CACHE[key])
    else:
        G = Geo(a, B_, M, cen, **gk, override=ov); GEO_CACHE.clear(); GEO_CACHE[key] = copy.deepcopy((a, B_, M, G))
    if cf:                                               # int (lead87): a comparison arm gives its rule in full (old defaults)
        G.kout = cf.get('kout', 'gram'); G.rimtie = cf.get('tie', 'none'); G.lift = dict(cf.get('lift', {}))
    A = assemble(G, 'HY', b, mco, **fk); h = hold_rows(G, b, mco, **fk); Q = build_dg(G, A, bco, mco); Z = None
    ti_ = A.get('tie')                                   # lead84: every job records the rim rule it ran (the build: q2 rim, no tie)
    # int6 (lead92, F0's brief W84_INT6 item 2): R's end nodes slaved to M's trace by default (engine.fold.end_rule, registry
    # 'end_nodes'); a cfg with slave=False names the free ends (override 'end_nodes'). The free system is kept (P['free']) for the
    # contract suite's control arm (ACC_drag_exact@free_ends)
    from engine import fold
    free = (A, h, Q); A, h, Q, Z, er = fold.end_rule(G, A, h, Q)
    if bool(cf.get('slave', True)) != (Z is not None):
        raise ValueError("cfg %r: slave=%r disagrees with its end-node rule (%s): a free cfg names override 'end_nodes'" % (CFG['name'], cf.get('slave'), er['value']))
    put(stage='rim_rule', pose=pose, cfg=CFG['name'], layout=getattr(G, 'layout', None), rim=getattr(G, 'rim', None), kout=getattr(G, 'kout', 'gram'),
        tie=getattr(G, 'rimtie', 'none'), lift_sub=None if ti_ is None else ti_['info'].get('lift_sub'), slave=Z is not None, ok=True)
    put(stage='end_nodes', pose=pose, end_nodes=er, ok=True)
    if Z is not None:
        put(stage='slave', pose=pose, **{k: v for k, v in er.items() if k in ('n_end_dofs', 'n_end', 'xi_max')}, ok=True)
    if cf:
        ti = A.get('tie'); ti = None if ti is None else {k: v for k, v in ti['info'].items()}
        put(stage='config', pose=pose, cfg=CFG, spec=cf, colinfo=getattr(G, 'colinfo', None), tie=ti, ok=True)
    return dict(a=a, B_=B_, M=M, b=b, mco=mco, bco=bco, G=G, A=A, h=h, Q=Q, sig=sigma(), Z=Z, free=free if Z is not None else None)


def gram_cfg(G, gcells, arm, plant=None):
    """the Gram sub-cells of the configuration's rim (core.gram, or engine.fold's gram_fold on the folded rim)"""
    if getattr(G, 'rim', 'q2') == 'fold':
        from engine import fold
        return fold.gram_fold(G, gcells, arm, plant=plant)
    return gram(G, gcells, arm, plant=plant)


def features(P):
    """the rung's census: what a smallest rung must still have (cut cells, skin-straddling held hats, a dying row, dead rows)"""
    G, A, h, Q = P['G'], P['A'], P['h'], P['Q']; M = G.M
    lv = np.asarray(abs(Q['B'][:, ~A['dir']]).sum(1)).ravel() > 0; th, _ = prow_read(G, Q)
    vrel = [G.vout[e] / np.prod(M.hi[e] - M.lo[e]) for e in G.mu]
    return dict(rim=getattr(G, 'rim', 'q2'), layout=getattr(G, 'layout', 'bilinear'), nM=int(M.nn), M_cells=int(M.ne), nR=int(G.nR), R_cells=int(len(G.fc)), nz=int(3 * G.nsc), n_p=int(Q['B'].shape[0]),
                ncut=len(G.mu), npieces=len(G.pieces), ntri=len(G.tri), vout_rel_min=float(min(vrel)), n_held=h['info']['n_held'],
                n_body=h['info']['n_body'], n_located=h['info']['n_located'], n_err=h['info']['n_err'], n_dead_p=int((~lv).sum()),
                theta_p_min_live=float(th[lv & (th > 0)].min()), n_p_live_below_0p05=int((lv & (th > 0) & (th < 0.05)).sum()))


def t_k0(P, rng, draws):
    G = P['G']; gr = P['A']['gr']; ms = k0_surface(G)
    k0 = lambda gr_, ms_: max(float(gr_['c1'].max()), float(gr_['c2'].max()), max(v[0] for v in ms_.values()), max(v[1] for v in ms_.values()))
    vmin = min(float(gr['V'].min()), min(v[2] for v in ms.values()), min(float(w.sum()) for (_, _, _, w) in G.pieces))
    verdict('K0_closure', P['pose'], k0(gr, ms), gram_c1=float(gr['c1'].max()), gram_c2=float(gr['c2'].max()),
            mcut_c1=max(v[0] for v in ms.values()), mcut_c2=max(v[1] for v in ms.values()), route=K0_ROUTE)
    verdict('K0_volumes_nonpos', P['pose'], float(vmin <= 0), V_min=vmin, n_V_nonpos=int((gr['V'] <= 0).sum()))
    P['piece_area'] = np.array([float(w.sum()) for (_, _, _, w) in G.pieces])
    P['piece_share'] = np.array([float(w.sum()) / ms[int(e)][3] for (_, e, _, w) in G.pieces])                 # Rule A (v0.3): area / Ab
    P['piece_share_old'] = np.array([float(w.sum() / ms[int(e)][2] ** (2 / 3)) for (_, e, _, w) in G.pieces])  # v0.2's: area / V^(2/3)
    P['piece_c1'] = np.array([ms[int(e)][0] for (_, e, _, w) in G.pieces])
    pool = plant_pool('K0_closure', P, k0(gr, ms))
    det = 0; info = []
    for ip in rng.choice(pool, size=draws, replace=draws > len(pool)):
        ip = int(ip); grp = gram_cfg(G, gr['gcells'], 'HY', plant=ip); msp = k0_surface(G, plant=ip); val = k0(grp, msp)
        t, e, X, w = G.pieces[ip]; share = float(P['piece_share'][ip])
        d = verdict('K0_closure@plant_piece', P['pose'], val, plant=True, piece=ip, piece_area=float(w.sum()), area_share=share,
                    area_share_old=float(P['piece_share_old'][ip]), mcut_c1_cell=msp[int(e)][0]) == 'DETECTED'
        det += d; info.append((ip, share, d))
    put(stage='plant_count', name='K0_closure@plant_piece', pose=P['pose'], detected=det, draws=draws, ok=True)
    return det


def t_k1(P, rng, draws):
    G, A = P['G'], P['A']; gr = A['gr']; cls = node_classes(G, 'HY', A); free_n = ~A['dir'][0::3]
    live = np.asarray(abs(A['K']).sum(1)).ravel()[0::3] > 0; gs = np.linalg.norm(A['ga'], axis=1)
    rel = lambda gv: float((np.linalg.norm(gv, axis=1) / np.maximum(gs, 1e-300))[free_n & live].max())
    verdict('K1_closure', P['pose'], rel(A['g']), by_class=cstat(np.linalg.norm(A['g'], axis=1), gs, free_n & live, cls))
    base = np.stack([np.asarray(gr['Sig'][k].sum(0)).ravel() for k in range(3)], 1); det = 0
    pool = plant_pool('K1_closure', P, rel(A['g']))
    point = getattr(G, 'kout', 'gram') == 'point'     # fold85: pointwise outer cells' K (and closure) read no rim piece
    tie = getattr(G, 'rimtie', 'none') != 'none'      # fold86: the rim tie's closure reads every rim piece; the plant goes through it
    if tie:
        from engine import fold
        g0, _ = fold.rim_closure(G); Zk = [None] * 3 if P.get('Z') is None else [P['Z'][k::3][:, k::3] for k in range(3)]
    for ip in rng.choice(pool, size=draws, replace=draws > len(pool)):
        if tie:
            gpl, _ = fold.rim_closure(G, plant=int(ip)); dg_ = gpl - g0
            gp = A['g'] + np.stack([dg_[:, k] if Zk[k] is None else Zk[k].T @ dg_[:, k] for k in range(3)], 1)
            put(stage='k1_plant_diff', pose=P['pose'], piece=int(ip), max_abs_change=float(np.abs(gp - A['g']).max()), ok=True)
            det += verdict('K1_closure@plant_piece', P['pose'], rel(gp), plant=True, piece=int(ip), piece_area=float(G.pieces[int(ip)][3].sum())) == 'DETECTED'
            continue
        grp = gram_cfg(G, gr['gcells'], 'HY', plant=int(ip))
        gp = A['g'] if point else A['g'] - base + np.stack([np.asarray(grp['Sig'][k].sum(0)).ravel() for k in range(3)], 1)
        det += verdict('K1_closure@plant_piece', P['pose'], rel(gp), plant=True, piece=int(ip), piece_area=float(G.pieces[int(ip)][3].sum())) == 'DETECTED'
    put(stage='plant_count', name='K1_closure@plant_piece', pose=P['pose'], detected=det, draws=draws, ok=True)
    return det


def t_lin(P):
    """K2 (P): the build's constraint (DG) on the 4 linear fields, by row class; K3 (L): K's rows; the hold's own residual"""
    G, A, Q, h = P['G'], P['A'], P['Q'], P['h']; B = Q['B']; pc = pcls_dg(G, Q); cls = {k: np.repeat(v, 3) for k, v in node_classes(G, 'HY', A).items()}
    live = np.repeat(np.asarray(abs(A['K']).sum(1)).ravel()[0::3] > 0, 3); fr = ~A['dir']
    P_ = {}; L_ = {}
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, 'HY', kind); r = B @ z; s_ = abs(B) @ np.abs(z); q = s_ > 1e-12 * s_.max()
        for k, v in pc.items():
            if (q & v).any():
                P_[k] = max(P_.get(k, 0.0), float((np.abs(r[q & v]) / s_[q & v]).max()))
        rk = A['K'] @ z; sk = abs(A['K']) @ np.abs(z)
        for k, v in cstat(rk, sk, fr & live, cls).items():
            if v[1] is not None:
                L_[k] = max(L_.get(k, 0.0), v[1])
    g_ = lambda *ks: max(P_.get(k, 0.0) for k in ks)
    verdict('K2_P_M', P['pose'], g_('Mq1_cut', 'Mq1_out', 'Mp0'), by_class=P_)
    verdict('K2_P_R_inner_skin', P['pose'], g_('R_inner', 'R_skin'), by_class=P_)
    verdict('K2_P_R_rimlayer', P['pose'], g_('R_rimlayer'), note='twisted rim: L3 twist gap, consistent not exact')
    verdict('K3_L_M', P['pose'], max(L_[k] for k in ('M_out', 'M_cut', 'M_in') if k in L_), by_class=L_)
    verdict('K3_L_R', P['pose'], max(L_[k] for k in L_ if k.startswith('R_')), by_class=L_, note='curved Q2 cells: consistent not exact')
    k3_hold(G, A, h, P['sig'], cls)
    Hk = hmat(h, h['wK'], P['sig']); hown = 0.0
    from engine.hold import hrhs
    from engine.core import fld
    for kind in ('const', 'rot', 'shear', 'ext'):
        z = zfields(G, 'HY', kind); f = hrhs(h, h['wK'], P['sig'], lambda X: fld(kind, X, G.c)); rh = Hk @ z - f
        s = abs(A['K'] + Hk) @ np.abs(z) + np.abs(f); q = fr & (s > 0); hown = max(hown, float((np.abs(rh[q]) / s[q]).max()))
    verdict('K3_hold_own', P['pose'], hown)


def mass_id(G, A, Q):
    px, cv, sM = dg_vectors(G, Q); B = Q['B']; zr = np.random.default_rng(7).standard_normal(3 * G.nsc); zr[A['dir']] = 0.0; rr = B @ zr
    fr = ~A['dir']; nb = abs(B).T
    return (float(abs(cv @ rr) / np.abs(cv * rr).sum()), float(np.abs((B.T @ cv)[fr]).max() / (nb @ np.abs(cv))[fr].max()),
            float(np.abs((B.T @ sM)[fr]).max() / (nb @ np.abs(sM))[fr].max()))


def t_k5(P, rng, draws, planter=None):
    G, A, Q = P['G'], P['A'], P['Q']; r, nc, ns = mass_id(G, A, Q)
    verdict('K5_mass_identity', P['pose'], max(r, nc, ns), rel=r, null_const=nc, null_sM=ns)
    det = 0; Kf = G.Kf
    for _ in range(draws):
        e = int(rng.integers(len(G.fc))); faces = [(d, s) for d in range(3) for s in (-1.0, 1.0)
                                                   if not (d == 2 and s < 0 and G.cl[e] == 0) and not (d == 2 and s > 0 and G.cl[e] == Kf - 1)]
        d, s = faces[int(rng.integers(len(faces)))]; Rp = planter(e, d, s) if planter else build_Rdg(G, Q['D'], P['bco'], skip=(e, d, s))[0]
        if P.get('Z') is not None:                     # fold85: arm S maps the planted rows like the rest of B
            Rp = (Rp @ P['Z']).tocsr()
        Qp = dict(Q, B=sp.vstack([Q['Ba'][:Q['o2']], Rp]).tocsr()); r, nc, ns = mass_id(G, A, Qp)   # build_dg's own stacking
        det += verdict('K5_mass_identity@plant_face', P['pose'], max(r, nc, ns), plant=True, cell=e, face=[d, s], rel=r, null_const=nc) == 'DETECTED'
    put(stage='plant_count', name='K5_mass_identity@plant_face', pose=P['pose'], detected=det, draws=draws, ok=True)
    return det


def pstar(G, A, Q, B, kind, mco, bco):
    """raw (P*) by velocity class; kind 'dg' (the build) or 'q1map' (L4's control, pa81's k4 on R's mapped Q1 + P0)"""
    one = np.tile([1.0, 0, 0], G.nsc); load = A['Mass'] @ one; cth = mco / bco
    if kind == 'dg':
        px = dg_vectors(G, Q)[0]
    else:
        Rq, rq, o1, o2, o3, nr = layout(G); px = np.zeros(nr); px[:o1] = G.M.X[G.M.qn][:, 0] - G.c[0]; px[o2:o3] = G.XR[Rq][:, 0] - G.c[0]
    gp_ = B.T @ px; r = load + cth * gp_; s_ = np.abs(load) + np.abs(cth) * (abs(B).T @ np.abs(px)); sel = ~A['dir'] & (np.arange(3 * G.nsc) % 3 == 0)
    cls = {k: np.repeat(v, 3) for k, v in node_classes(G, 'HY', A).items()}; byc = cstat(r, s_, sel, cls)
    return max(v[1] for v in byc.values() if v[1] is not None), byc


def t_pstar(P):
    G, A, Q = P['G'], P['A'], P['Q']
    v, byc = pstar(G, A, Q, Q['B'], 'dg', P['mco'], P['bco']); verdict('L4_Pstar_raw', P['pose'], v, by_class=byc)
    v, byc = pstar(G, A, Q, Q['Ba'], 'q1map', P['mco'], P['bco']); verdict('L4_Pstar_raw@plant_q1map', P['pose'], v, plant=True, by_class=byc)


def inertia(Kx):
    ps, Ku, fi = m.factor_pardiso(Kx, True); ps.free_memory(everything=True)
    return dict(n=int(Kx.shape[0]), npos=fi['npos'], nneg=fi['nneg'], perturbed=fi['perturbed'])


def t_inertia(P, rng, draws):
    Kh, fr, _ = t_inertia_K(P); return t_inertia_S(P, rng, draws, Kh, fr)


def t_inertia_K(P):
    """the hold scale, K's and Mass's inertia (PARDISO), dead rows, the hold-off control"""
    G, A, h, Q = P['G'], P['A'], P['h'], P['Q']; fr = ~A['dir']; sg = P['sig']
    Kh = (A['K'] + hmat(h, h['wK'], sg)).tocsr(); Mh = (A['Mass'] + hmat(h, h['wM'], sg)).tocsr()
    DK, DM = dtab(G.M, P['b'], P['mco']); mo = np.repeat(node_classes(G, 'HY', A)['M_out'], 3) & fr; n3 = 3 * G.M.nn
    dck = float(np.abs(DK - A['K'].diagonal()[:n3])[mo[:n3]].max() / DK.max()); dcm = float(np.abs(DM - A['Mass'].diagonal()[:n3])[mo[:n3]].max() / DM.max())
    verdict('hold_scale_per_role', P['pose'], max(dck, dcm), K=dck, Mass=dcm, note='D8: the hold scale is each role\'s own uncut diagonal')
    iK = inertia(sym(Kh, fr)); iM = inertia(sym(Mh, fr))
    dead = int((fr & (Kh.diagonal() == 0)).sum()) + int((fr & (Mh.diagonal() == 0)).sum())
    verdict('K_inertia_neg', P['pose'], float(iK['nneg'] + iK['perturbed'] + iM['nneg'] + iM['perturbed']), K=iK, Mass=iM)
    verdict('dead_velocity_rows', P['pose'], float(dead))
    iK0 = inertia(sym(A['K'], fr)); dead0 = int((fr & (A['K'].diagonal() == 0)).sum())
    verdict('K_inertia_neg@plant_hold_off', P['pose'], float(iK0['nneg'] + iK0['perturbed'] + dead0), plant=True, K=iK0, dead_rows=dead0)
    return Kh, fr, iK


def t_inertia_S(P, rng, draws, Kh, fr):
    """the dense route: the saddle by its Schur complement, the pressure nulls, G's nulls, the duplicate-row plant"""
    G, Q = P['G'], P['Q']
    # the saddle by Haynsworth: In(saddle) = In(K + H) + In(-S), S over every row (dead rows kept, counted apart); Jacobi-scaled S counted
    Bf = Q['B'][:, fr].tocsr(); S, inf = schur(sym(Kh, fr), Bf); n_p = S.shape[0]
    dS = np.diag(S).copy(); pos = dS > 0; Dh = 1.0 / np.sqrt(dS[pos]); Sj = S[np.ix_(pos, pos)] * Dh[:, None] * Dh[None, :]
    lj = sla.eigvalsh(Sj); jmax = float(lj[-1]); nneg = int((lj < -1e-12 * jmax).sum()); nzero = int((np.abs(lj) <= 1e-12 * jmax).sum())
    nzr = int((~pos).sum())
    verdict('saddle_S_neg', P['pose'], float(nneg), n_u=int(fr.sum()), n_p=int(n_p), K_inertia=[inf['kpos'], inf['kneg'], inf['kpert']],
            S_nneg_jac=nneg, S_nzero_jac=nzero, n_zero_rows=nzr, inertia_saddle=[int(inf['kpos'] + nneg), int(n_p - nneg - nzero - nzr), nzero + nzr],
            S_jac_low=[float(x) for x in lj[:8]])
    # the line: S's declared nulls plus the census's dead pressure rows (n_dead_p, B's rows with no live velocity column), per pose
    ndp = int((np.asarray(abs(Q['B'][:, ~P['A']['dir']]).sum(1)).ravel() == 0).sum()); pl = LINES['pressure_nulls']['line']
    pnl = dict(line_value=float(pl['S_NULLS'] + ndp), n_dead_p=ndp) if isinstance(pl, dict) and 'rule' in pl else {}
    verdict('pressure_nulls', P['pose'], float(nzero + nzr), kind='eq', S_nzero_jac=nzero, n_zero_rows=nzr, **pnl)
    lv = np.asarray(abs(Bf).sum(1)).ravel() > 0; Gd = Gp_dg(G, Q, lv); lG = sla.eigvalsh(Gd)
    verdict('G_nulls_dg', P['pose'], float((lG < 1e-12 * lG[-1]).sum()), kind='eq')
    Gq = Gp(G)[Q['livea']][:, Q['livea']].toarray(); lq = sla.eigvalsh(Gq)
    verdict('G_nulls_dg@plant_q1map', P['pose'], float((lq < 1e-12 * lq[-1]).sum()), plant=True)
    # the duplicate pressure row: a copy of live row j adds one null to the Jacobi-scaled S
    idx = np.nonzero(pos)[0]; det = 0; draws = draws if len(idx) <= 4000 else min(draws, 3)   # a dense eigensolve a draw
    for _ in range(draws):
        j = int(rng.integers(len(idx))); n_ = len(idx)
        Sd = np.empty((n_ + 1, n_ + 1)); Sd[:n_, :n_] = Sj; Sd[:n_, n_] = Sj[:, j]; Sd[n_, :n_] = Sj[j]; Sd[n_, n_] = Sj[j, j]
        ld = sla.eigvalsh(Sd); nz2 = int((np.abs(ld) <= 1e-12 * ld[-1]).sum())
        det += verdict('pressure_nulls@plant_dup_row', P['pose'], float(nz2 + nzr), plant=True, row=int(idx[j]), **pnl) == 'DETECTED'
    put(stage='plant_count', name='pressure_nulls@plant_dup_row', pose=P['pose'], detected=det, draws=draws, ok=True)
    return det


def main():
    rung_name, out = sys.argv[1], sys.argv[2]                       # argv[3] 'lin': the curved rows' calibration; or the draws
    for a_ in sys.argv[3:]:
        if a_.startswith('cfg='):
            CFG['name'] = a_[4:]
        if a_.startswith('form='):
            CFG['form'] = a_[5:]
    assert CFG['name'] in CFGS, CFG
    argv = [x for x in sys.argv if not (x.startswith('cfg=') or x.startswith('form='))]
    lin_only = len(argv) > 3 and argv[3] == 'lin'
    draws = int(argv[3]) if len(argv) > 3 and rung_name != 'probe' and not lin_only else 20
    LINES.update(LINES_ALL.get(rung_name if CFG['name'] in LINES_AS_BUILD else rung_name + ':' + CFG['name'], {})); set_k0_route(K0_ROUTE)
    rt.start(dict(tag=f'suite-{rung_name}'), out, echo=False); t0 = time.time()
    put(stage='code', sha256=code_sha(), k0_route=K0_ROUTE, lines_present=bool(LINES), argv=sys.argv[1:], ok=True)
    if rung_name == 'probe':
        for nm, rg in json.load(open(os.path.join(HERE, sys.argv[3] if len(sys.argv) > 3 else 'probe_rungs.json'))).items():
            for pose in POSES:
                try:
                    P = build(pose, rg); put(stage='probe', rung=nm, pose=pose, spec=rg, **features(P), ok=True)
                except Exception as e:
                    put(stage='probe', rung=nm, pose=pose, spec=rg, error=repr(e)[:400], ok=False)
                print('probe', nm, pose, round(time.time() - t0, 1), flush=True)
        return
    rung = RUNGS.get(rung_name) or json.load(open(os.path.join(HERE, 'rungs.json')))[rung_name]
    for pose in POSES:
        tp = time.time(); P = build(pose, rung); P['pose'] = pose; rng = np.random.default_rng(83 + (pose == 'off'))
        put(stage='features', pose=pose, rung=rung_name, **features(P), t_build=round(time.time() - tp, 1), ok=True)
        if lin_only:
            t_lin(P)
        else:
            t_k0(P, rng, draws); t_k1(P, rng, draws); t_lin(P); t_k5(P, rng, draws); t_pstar(P); t_inertia(P, rng, draws)
        put(stage='pose_done', pose=pose, t_pose=round(time.time() - tp, 1), ok=True)
    tests = [r for r in RES if '@' not in r[0]]; plants = [r for r in RES if '@' in r[0]]
    nfail = sum(v == 'FAIL' for _, _, v in tests); nmiss = sum(v == 'MISSED' for _, _, v in plants)
    put(stage='summary', n_tests=len(tests), n_fail=nfail, n_measured=sum(v == 'MEASURED' for _, _, v in tests), n_plant_draws=len(plants),
        n_missed=nmiss, k0_calls=dict(K0_CALLS), t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE {rung_name}: tests {len(tests)} fail {nfail}; plant draws {len(plants)} missed {nmiss}; {time.time() - t0:.0f} s', flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()

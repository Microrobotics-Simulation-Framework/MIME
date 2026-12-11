#!/usr/bin/env python3
"""fast (eng84, wave 84): the seconds-scale tier of the regression suite. The full suite (suite/suite.py) stays the slow check.
usage: python -I -B suite/fast.py <tier> <rung> <out.jsonl> [draws] [poses]
  tier: fast | slow | xcheck (slow: the suite's own tests and plant detectors, for the verdict comparison on the same rung;
        xcheck: levers 1 and 4 beside the dense route and build_Rdg on the same build)
  rung: micro (FAST_RUNGS; the default for the fast tier) or any rung in suite/rungs.json; poses: comma list (default off).
Lines: the slow suite's own for the rung (suite/lines.json[rung]), then suite/lines_fast.json[rung] for the fast tier's own tests and
for a rung the slow suite has no lines for (100x the floor on the unplanted build; counts by equality; suite/set_lines_fast.py).

What the fast tier keeps and what it replaces (the plant classes are the suite's; every unplanted test is the suite's own code):
- every unplanted test of the suite, run by the suite's own functions (K0 by both routes once, K1, K2, K3, K5, L4, the inertia,
  the nulls, the controls q1map and hold off);
- the rim-piece plant (the suite's K0 and K1 draws, a gram and a surface route each) is detected by K0_rim_tiling: the pieces of
  every rim triangle must tile it (sum of areas and first moments against the triangle's own), O(pieces) a draw;
- the duplicate-row plant (the suite: a dense eigensolve of the Jacobi-scaled S a draw) is detected by dup_rows: the number of
  pairs of proportional live rows of B on the free columns (rows grouped by sparsity pattern; entries equal to 1e-12 after
  scaling by the largest), O(nnz) a draw;
- the missing-face plant keeps the suite's detector (the mass identity; one build of R's DG rows a draw).
Rim-piece draws: Rule A for this detector: a piece is drawn when PLANT_REL x its share of its triangle is at least RES_MARGIN x
the detector's line (calibration: CAL_MULT x the unplanted value); the rest are reported as a MEASURED line."""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
import scipy.sparse as sp   # noqa: E402
from engine import rt   # noqa: E402
from engine.rt import put   # noqa: E402
import suite as su   # noqa: E402
from engine.dg import Gp_dg, rdg_planter, build_Rdg   # noqa: E402

FAST_RUNGS = {'micro': dict(hM=1.0, ny=6, n=2, h80=dict(XT=4.0, ngl=1, Kf=4, declares=['Kf']))}
# micro = small's body block (n 2: R 512 cells) in a coarser duct (ny 6: M 288 cells; small ny 8, 512). eng83's s2 (n 1) has rim-layer Gram
# sub-cells with negative volume (64 and 48 of 496 at centred and off; out84/micro_census): with n 1 the rim facets sit too far
# from the Q2 rim face. Kf 3 or 2 do not cure it (Kf 2 off: 24), ny 6 does not; n 2 does (min 1.0e-3 / 9.3e-4, median 2.8e-3).
# ny 6 (M 288 cells), not 4: at ny 4 no M cell lies wholly in the body, K keeps no dead row without the hold and the hold-off
# control reads 0 (mcal); dead K rows without the hold: ny 4 0/0, ny 5 9/3, ny 6 81/27 (centred/off; out84/micro_census2).
PLANT_REL, RES_MARGIN, CAL_MULT = 1e-6, 10.0, 100.0
LP = os.path.join(HERE, 'lines_fast.json')


def tiling(G, plant=None):
    """per rim triangle: |sum of its pieces' areas - its area| / area and |sum w x - area centroid| / (area diam); the largest"""
    nt = len(G.tri); A = np.zeros(nt); X1 = np.zeros((nt, 3))
    for ip, (t, e, X, w) in enumerate(G.pieces):
        if plant is not None and ip == plant:
            w = w * (1 + PLANT_REL)
        A[t] += w.sum(); X1[t] += w @ X
    ar = G.tri_area; cen = G.tri.mean(1); dia = np.linalg.norm(G.tri - cen[:, None], axis=2).max(1)
    c0 = np.abs(A - ar) / ar; c1 = np.linalg.norm(X1 - ar[:, None] * cen, axis=1) / (ar * dia)
    return float(max(c0.max(), c1.max())), dict(area=float(c0.max()), moment=float(c1.max()))


def prop_pairs(Bl, tol=1e-12):
    """pairs of proportional nonzero rows: rows grouped by their nonzero pattern; each scaled by its largest-magnitude entry"""
    Bl = Bl.tocsr(); Bl.sort_indices(); groups = {}
    for i in range(Bl.shape[0]):
        s, e = Bl.indptr[i], Bl.indptr[i + 1]; v = Bl.data[s:e]; nz = v != 0
        if not nz.any():
            continue
        idx = Bl.indices[s:e][nz]; v = v[nz]; groups.setdefault(idx.tobytes(), []).append(v / v[np.argmax(np.abs(v))])
    n = 0
    for vs in groups.values():
        for a in range(len(vs)):
            for b in range(a + 1, len(vs)):
                n += bool(np.abs(vs[a] - vs[b]).max() <= tol)
    return n


def t_k0_fast(P, rng, draws):
    G = P['G']; gr = P['A']['gr']; ms = su.k0_surface(G)     # v0.4: the suite's route ('pos_own', passed explicitly and counted);
    # m_surface_check returns (c1, c2, V_out, Ab) a cut cell from v0.3: K0 reads the first two, the volume check the third
    k0 = max(float(gr['c1'].max()), float(gr['c2'].max()), max(v[0] for v in ms.values()), max(v[1] for v in ms.values()))
    vmin = min(float(gr['V'].min()), min(v[2] for v in ms.values()), min(float(w.sum()) for (_, _, _, w) in G.pieces))
    su.verdict('K0_closure', P['pose'], k0, gram_c1=float(gr['c1'].max()), gram_c2=float(gr['c2'].max()),
               mcut_c1=max(v[0] for v in ms.values()), mcut_c2=max(v[1] for v in ms.values()), route=su.K0_ROUTE)   # the slow suite's fields
    su.verdict('K0_volumes_nonpos', P['pose'], float(vmin <= 0), V_min=vmin, n_V_nonpos=int((gr['V'] <= 0).sum()))
    val, parts = tiling(G); su.verdict('K0_rim_tiling', P['pose'], val, **parts)
    ln = su.LINES.get('K0_rim_tiling'); res = (ln['line'] if ln else CAL_MULT * val)
    share = np.array([float(w.sum() / G.tri_area[t]) for (t, e, X, w) in G.pieces]); ok = share * PLANT_REL >= RES_MARGIN * res
    put(stage='measured', name='K0_rim_tiling@pieces_below_resolution', pose=P['pose'], n_below=int((~ok).sum()), n_pieces=int(len(share)),
        share_max_below=float(share[~ok].max()) if (~ok).any() else None, resolution=res, ok=True)
    pool = np.nonzero(ok)[0]; det = 0
    for ip in rng.choice(pool, size=draws, replace=draws > len(pool)):
        v, p_ = tiling(G, plant=int(ip))
        det += su.verdict('K0_rim_tiling@plant_piece', P['pose'], v, plant=True, piece=int(ip), share=float(share[ip])) == 'DETECTED'
    put(stage='plant_count', name='K0_rim_tiling@plant_piece', pose=P['pose'], detected=int(det), draws=int(draws), ok=True)


def t_k1_fast(P):
    G, A = P['G'], P['A']; cls = su.node_classes(G, 'HY', A); free_n = ~A['dir'][0::3]
    live = np.asarray(abs(A['K']).sum(1)).ravel()[0::3] > 0; gs = np.linalg.norm(A['ga'], axis=1)
    su.verdict('K1_closure', P['pose'], float((np.linalg.norm(A['g'], axis=1) / np.maximum(gs, 1e-300))[free_n & live].max()))


def t_dup_fast(P, rng, draws):
    A, Q = P['A'], P['Q']; Bf = Q['B'][:, ~A['dir']].tocsr(); lv = np.asarray(abs(Bf).sum(1)).ravel() > 0; Bl = Bf[lv].tocsr()
    su.verdict('dup_rows', P['pose'], float(prop_pairs(Bl)), kind='eq'); det = 0
    for _ in range(draws):
        j = int(rng.integers(Bl.shape[0])); Bd = sp.vstack([Bl, Bl[j]]).tocsr()
        det += su.verdict('dup_rows@plant_dup_row', P['pose'], float(prop_pairs(Bd)), plant=True, row=int(np.nonzero(lv)[0][j])) == 'DETECTED'
    put(stage='plant_count', name='dup_rows@plant_dup_row', pose=P['pose'], detected=int(det), draws=int(draws), ok=True)


DELTA_S, DELTA_G, BAND = 1e-9, 1e-9, (1e-6, 1e-9, 1e-12)    # lever 1's shifts (relative to D), the middle of the band the xcheck tier
# measured on small (xcheck1, 10 Dec): saddle and G counts equal the dense route's at 1e-6 and 1e-9 at both poses with no perturbed
# pivot; at 1e-12 the saddle factors perturb 4-6 pivots and G's 1 (off), and the unshifted saddle perturbs 2-4 and its inertia is wrong


def ldl(Z, over=None):
    """In(Z) by one PARDISO LDL^T, the suite's own set-up (s3h80.factor_pardiso; over: iparm overrides): npos, nneg, perturbed pivots"""
    ps, Ku, fi = su.m.factor_pardiso(Z, True, over=over); ps.free_memory(everything=True)
    return dict(n=int(Z.shape[0]), npos=int(fi['npos']), nneg=int(fi['nneg']), perturbed=int(fi['perturbed']))


# int3 (lead89; fro, flow/SPIKE_W84_FRO.md 'The route'): PARDISO's default symmetric pivoting (Bunch-Kaufman 1x1/2x2 with matching)
# miscounted the unshifted held micro saddle's inertia by 280 (17,503 / 3,057 against 17,783 / 2,777) with only 4 pivots reported
# perturbed; 1 x 1 pivoting (iparm 21 = 0) counted it exactly, and at the floor's shift every variant counted exactly with none
# perturbed. The saddle's counts are taken with 1 x 1 pivoting; any perturbed pivot, or a factor whose npos + nneg is not its
# order, fails closed (the caller's verdict is inf).
SADDLE_PIVOT = {21: 0}


def saddle_counts(Kf, Bl, delta, kin):
    """the pencil (S, D) counted by two shifted LDL^T, S = B K^-1 B^T on the live rows, D = sum_j B_ij^2 / K_jj (Jacobi's estimate of
    S's diagonal). Haynsworth and Sylvester: In([K, B^T; B, -+delta D]) = In(K) + In(-(S +- delta D)), so with kin = In(K):
    S_nneg = n_live - (nneg(Z-) - kneg) counts mu < -delta, nulls = nneg(Z-) - nneg(Z+) counts |mu| <= delta. A perturbed pivot
    in either factor leaves the counts untrusted (the caller fails closed)."""
    D = np.asarray(Bl.multiply(Bl) @ (1.0 / Kf.diagonal())).ravel(); nl = Bl.shape[0]; f = {}
    for key, sg in (('minus', -1.0), ('plus', 1.0)):
        f[key] = ldl(sp.bmat([[Kf, Bl.T], [Bl, sp.diags(sg * delta * D)]], format='csr'), over=SADDLE_PIVOT)
    short = int(sum(v['n'] - v['npos'] - v['nneg'] for v in f.values()))        # int3: a zero pivot left uncounted fails closed too
    return dict(S_nneg=int(nl - (f['minus']['nneg'] - kin['nneg'])), nulls=int(f['minus']['nneg'] - f['plus']['nneg']),
                perturbed=int(f['minus']['perturbed'] + f['plus']['perturbed'] + short), n_short=short, n_live=int(nl), delta=delta,
                pivot=dict(SADDLE_PIVOT), factors=f)


def psd_nulls(Gs, delta):
    """nulls of a Gram matrix: the eigenvalues of the pencil (G, diag G) below delta, nneg of one LDL^T of G - delta diag(G)"""
    f = ldl((Gs - sp.diags(delta * Gs.diagonal())).tocsr()); return dict(nulls=int(f['nneg']), perturbed=int(f['perturbed']), n=f['n'], delta=delta)


def t_inertia_fast(P, band=False, rng=None, dup_draws=0):
    """lever 1: the suite's K part (su.t_inertia_K), then the saddle's and G's counts by sparse LDL^T in place of the dense Schur
    complement and eigensolves (su.t_inertia_S, the slow tier's control). band: also every shift in BAND, the unshifted saddle and
    dup_draws duplicate-row plants counted the sparse way (the xcheck tier)"""
    Kh, fr, iK = su.t_inertia_K(P); G, Q, pose = P['G'], P['Q'], P['pose']; t1 = time.time()
    Kf = su.sym(Kh, fr); Bf = Q['B'][:, fr].tocsr(); lv = np.asarray(abs(Bf).sum(1)).ravel() > 0; Bl = Bf[lv].tocsr(); nzr = int((~lv).sum())
    c = saddle_counts(Kf, Bl, DELTA_S, iK); bad = c['perturbed'] > 0
    # int3: the plant, fro's miscounting case's kind: the saddle counted unshifted (delta 0, the declared nulls exactly singular)
    # must fail closed every run (a perturbed pivot or a short count), never return a count
    # int4 (lead90, F0's brief W84_INT4 item 5): the default command (cfg build) keeps it at one pose (centred); its other poses' run
    # in the slow tier (t_saddle_plant, PLANT_MOVED), so no coverage is lost and the fast tier pays one pose's two LDL^T. The as-built
    # arm (no slow tier of its own, not the timed command) keeps it at every pose
    c0 = saddle_counts(Kf, Bl, 0.0, iK) if (su.CFG['name'] == 'asbuilt' or (su.CFG['name'] == 'build' and pose == 'centred')) else None
    c0 is not None and su.verdict('saddle_S_neg@plant_unshifted_fails_closed', pose, float('inf') if c0['perturbed'] > 0 else float(c0['S_nneg']), plant=True, route='sparse_ldlt',
               **{k: v for k, v in c0.items() if k != 'factors'})
    su.verdict('saddle_S_neg', pose, float('inf') if bad else float(c['S_nneg']), route='sparse_ldlt', n_u=int(fr.sum()), n_p=int(Bf.shape[0]),
               K_inertia=[iK['npos'], iK['nneg'], iK['perturbed']], n_zero_rows=nzr, **{k: v for k, v in c.items() if k != 'S_nneg'})
    # lead84: a line given as a rule (lines.json's small and duct: S_NULLS + n_dead_p, 466d633) is computed here as in suite.py's
    # t_inertia_S (n_dead_p = the rows with no free column = nzr); 466d633 changed the line, not this call, so the fast small tier
    # stopped with KeyError 'line_value' on fold88 and on the merge (probe g1m-a)
    pl_ = su.LINES.get('pressure_nulls', {}).get('line'); pnl = dict(line_value=float(pl_['S_NULLS'] + nzr), n_dead_p=nzr) if isinstance(pl_, dict) and 'rule' in pl_ else {}
    su.verdict('pressure_nulls', pose, float('inf') if bad else float(c['nulls'] + nzr), kind='eq', route='sparse_ldlt', S_nulls=c['nulls'], n_zero_rows=nzr, **pnl)
    g1 = psd_nulls(Gp_dg(G, Q, lv, dense=False), DELTA_G)
    su.verdict('G_nulls_dg', pose, float('inf') if g1['perturbed'] else float(g1['nulls']), kind='eq', route='sparse_ldlt', **g1)
    Gq = su.Gp(G)[Q['livea']][:, Q['livea']].tocsr(); g2 = psd_nulls(Gq, DELTA_G)
    su.verdict('G_nulls_dg@plant_q1map', pose, float('inf') if g2['perturbed'] else float(g2['nulls']), plant=True, route='sparse_ldlt', **g2)
    put(stage='t_counts', pose=pose, t=round(time.time() - t1, 1), ok=True)
    if band:
        un = ldl(sp.bmat([[Kf, Bl.T], [Bl, None]], format='csr'))
        put(stage='xcheck_band', pose=pose, unshifted=un, n_zero_rows=nzr,
            saddle={str(d): {k: v for k, v in saddle_counts(Kf, Bl, d, iK).items() if k != 'factors'} for d in BAND},
            G_dg={str(d): psd_nulls(Gp_dg(G, Q, lv, dense=False), d) for d in BAND}, G_q1map={str(d): psd_nulls(Gq, d) for d in BAND}, ok=True)
        det = 0
        for _ in range(dup_draws):
            j = int(rng.integers(Bl.shape[0])); cd = saddle_counts(Kf, sp.vstack([Bl, Bl[j]]).tocsr(), DELTA_S, iK)
            det += su.verdict('pressure_nulls@plant_dup_row', pose, float(cd['nulls'] + nzr), plant=True, route='sparse_ldlt', row=int(np.nonzero(lv)[0][j]),
                              perturbed=cd['perturbed'], **pnl) == 'DETECTED'
        put(stage='plant_count', name='pressure_nulls@plant_dup_row', pose=pose, detected=int(det), draws=int(dup_draws), route='sparse_ldlt', ok=True)


PLANT_MOVED = "moved from the fast tier to the slow tier (int4, F0's brief W84_INT4 item 5: the fast tier's 120 s line; the fast tier keeps centred)"


def t_saddle_plant(P):
    """int4 (lead90): t_inertia_fast's unshifted-saddle plant at a pose the fast tier no longer runs it on (the slow tier's), the same
    counts on the same operator (K + the hold, the live rows on the free columns)"""
    G, A, h, Q, pose = P['G'], P['A'], P['h'], P['Q'], P['pose']; fr = ~A['dir']
    Kh = (A['K'] + su.hmat(h, h['wK'], P['sig'])).tocsr(); Kf = su.sym(Kh, fr); iK = su.inertia(Kf)
    Bf = Q['B'][:, fr].tocsr(); lv = np.asarray(abs(Bf).sum(1)).ravel() > 0; Bl = Bf[lv].tocsr()
    c0 = saddle_counts(Kf, Bl, 0.0, iK)
    su.verdict('saddle_S_neg@plant_unshifted_fails_closed', pose, float('inf') if c0['perturbed'] > 0 else float(c0['S_nneg']), plant=True, route='sparse_ldlt',
               tier=PLANT_MOVED, **{k: v for k, v in c0.items() if k != 'factors'})


def t_k5_fast(P, rng, draws, check=0):
    """lever 4: K5 with the face plant's rows rebuilt for the planted cell only (engine.dg.rdg_planter); check: that many draws are
    also built the suite's way (build_Rdg(skip)) and compared bit for bit, as are the unplanted rows against the build's"""
    G, Q = P['G'], P['Q']; R0, plant = rdg_planter(G, Q['D'], P['bco']); o2 = Q['o2']; Bq = Q['B'][o2:].tocsr()
    if P.get('Z') is not None:                     # lead85: arm S (the lift cases) maps R's rows like the rest of B (as suite.t_k5's plant)
        R0 = (R0 @ P['Z']).tocsr()
    same = lambda X, Y: bool(X.shape == Y.shape and np.array_equal(X.indptr, Y.indptr) and np.array_equal(X.indices, Y.indices) and np.array_equal(X.data, Y.data))   # noqa: E731
    # int6 (lead92, F0's brief W84_INT6 item 5): the rows are compared bit for bit in one storage order (each row's columns sorted,
    # copies). Under arm S, B = B Z leaves SpGEMM's row order; by K5, Q['B']'s rows read sorted (an operation of an earlier test
    # sorted it in place; which one is not isolated) while R0 Z is fresh and unsorted: the stored orders differed with every entry
    # equal (local F3, int6), which read bit_identical false at off/fold_liftsub_S through lead91 (a representation, not a value). The
    # stored order is recorded beside it; the control: one ulp in one entry of the planter's rows must read not identical
    srt = lambda X: X.tocsr().sorted_indices()   # noqa: E731
    R0c, Bqc = srt(R0), srt(Bq); bit = same(R0c, Bqc); Rp = R0c.copy(); Rp.data[Rp.nnz // 2] = np.nextafter(Rp.data[Rp.nnz // 2], np.inf)
    pl_hit = not same(Rp, Bqc)
    put(stage='k5_rows_unplanted', pose=P['pose'], bit_identical=bit, stored_order_identical=same(R0.tocsr(), Bq), plant_ulp_detected=pl_hit,
        ok=bool(bit and pl_hit))
    if check:
        rc = np.random.default_rng(840); res = []
        for _ in range(check):
            e = int(rc.integers(len(G.fc))); d = int(rc.integers(3)); s_ = float(rc.choice([-1.0, 1.0]))
            if d == 2 and ((s_ < 0 and G.cl[e] == 0) or (s_ > 0 and G.cl[e] == G.Kf - 1)):
                continue
            res.append(same(plant(e, d, s_), build_Rdg(G, Q['D'], P['bco'], skip=(e, d, s_))[0].tocsr()))
        put(stage='k5_plant_rows', pose=P['pose'], n_checked=len(res), n_bit_identical=int(sum(res)), ok=all(res))
    return su.t_k5(P, rng, draws, planter=plant)


def t_korn(P):
    """d11's reference-free Korn test (engine.readout.korn), a MEASURED line (smaller is worse; >= 1 on a conforming mesh)"""
    from engine import readout as ro
    r = ro.korn(P['G'], P['A'], P['b'], Z=P.get('Z')); su.verdict('Korn_strain_over_grad', P['pose'], r.pop('lam_min'), **r, note='MEASURED (d11)')


# lead85: the fast tier's rim-lift cases (the rim rule had no suite case: every suite ran cfg 'build', tie none). Each is one pose
# of the micro rung on the fold with the lift tie and arm S: liftsub (the lead, sub 'piece') and L_S (sub 'quad'). They run after the
# build's poses in the fast tier (no cfg= given) on the rungs that have their lines (lines_fast.json['<rung>:<cfg>'], set by
# `set_lines_fast.py <rung>:<cfg> <calib>` from a calibration run `fast.py fast <rung> <out> <draws> off cfg=<cfg>` with that key
# absent), and their verdicts carry the pose label '<pose>/<cfg>'. cfg=<name> runs that configuration alone (a lift case, or any
# suite.CFGS entry).
LIFT_CASES = (('fold_liftsub_S', 'off'),)
# lead86 (g1rb, F0's fast-tier margin: <= 120 s on a runner): the L_S arm (sub 'quad') runs in the slow tier, with the fast tier's
# tests (the ones its lines were calibrated on, lines_fast.json['<rung>:fold_lift_S']); liftsub, the default rule, stays fast.
SLOW_LIFT_CASES = (('fold_lift_S', 'off'),)


def t_m_side_shared(P):
    """int5 (lead91, F0's brief W84_INT5 item 5): a build whose M side core.Geo shared from an earlier build with the same rim (the
    lift case beside the default at off) against a fresh computation of it on the same build: PASS iff bit-equal (status, mu, vout,
    ntet, every rim piece). The control of the sharing; the slow tier runs it, so the fast tier keeps its time"""
    import copy
    G = P['G']
    if not getattr(G, 'm_side_shared', False):
        return None

    def same(x, y):
        (st, mu, vo, nt, pc), (st2, mu2, vo2, nt2, pc2) = x, y
        return dict(status=bool(np.array_equal(st, st2)), mu=sorted(mu) == sorted(mu2) and all(np.array_equal(mu[e], mu2[e]) for e in mu),
                    vout=vo == vo2, ntet=nt == nt2, pieces=len(pc) == len(pc2) and all(
                        a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3]) for a, b in zip(pc, pc2)))
    t0 = time.time(); fresh = G.m_side(None); shared = (G.status, G.mu, G.vout, G.ntet, G.pieces); sm = same(fresh, shared)
    v = 'PASS' if all(sm.values()) else 'FAIL'; su.RES.append(('CTL_m_side_shared', P['pose'], v))
    put(stage='test', name='CTL_m_side_shared', pose=P['pose'], value=float(not all(sm.values())), line=0.0, verdict=v, same=sm,
        key=G.m_side_key[:16], n_cut=len(G.mu), n_pieces=len(G.pieces), t_fresh=round(time.time() - t0, 1), ok=True)
    print(f'TEST CTL_m_side_shared {P["pose"]} {v}', flush=True)
    pl = copy.deepcopy(shared); e0 = sorted(pl[1])[0]; pl[1][e0].flat[0] = np.nextafter(pl[1][e0].flat[0], np.inf)   # one ulp in one moment
    sp_ = same(fresh, pl); vp = 'DETECTED' if not all(sp_.values()) else 'MISSED'; su.RES.append(('CTL_m_side_shared@plant_mu_ulp', P['pose'], vp))
    put(stage='test', name='CTL_m_side_shared@plant_mu_ulp', pose=P['pose'], value=float(not all(sp_.values())), verdict=vp, same=sp_, cell=int(e0),
        note='the comparison must see one ulp in one moment of one cut cell', ok=True)
    print(f'TEST CTL_m_side_shared@plant_mu_ulp {P["pose"]} {vp}', flush=True)
    return v


def case_lines(rung_name, cfg):
    if cfg in su.LINES_AS_BUILD:                                           # int (lead87): 'build' and the as-built arm read the rung's lines
        lines = dict(su.LINES_ALL.get(rung_name, {}))                      # the slow suite's lines for this rung (suite/lines.json)
        lines.update(json.load(open(LP)).get(rung_name, {}) if os.path.exists(LP) else {})   # the fast tier's own (lines_fast.json)
        return lines
    return dict(json.load(open(LP)).get(rung_name + ':' + cfg, {}) if os.path.exists(LP) else {})   # a case: its own lines only


def main():
    cfg_arg = [a_[4:] for a_ in sys.argv[1:] if a_.startswith('cfg=')]; argv = [a_ for a_ in sys.argv if not a_.startswith('cfg=')]
    tier, rung_name, out = argv[1], argv[2], argv[3]
    draws = int(argv[4]) if len(argv) > 4 else 20; poses = (argv[5] if len(argv) > 5 else 'off').split(',')
    t0 = time.time(); rt.start(dict(tag=f'{tier}-{rung_name}'), out, echo=False); su.set_k0_route(su.K0_ROUTE)
    put(stage='start', sha256=su.code_sha(), k0_route=su.K0_ROUTE, argv=sys.argv[1:], ok=True)   # v0.4: the suite's record of its code and arm
    rung = FAST_RUNGS.get(rung_name) or su.RUNGS.get(rung_name) or json.load(open(os.path.join(HERE, 'rungs.json')))[rung_name]
    if cfg_arg:
        jobs = [(cfg_arg[0], p_) for p_ in poses]
    else:
        lf = json.load(open(LP)) if os.path.exists(LP) else {}         # a lift case runs on the rungs it has lines for (calibrated by cfg=)
        cases = LIFT_CASES if tier == 'fast' else (SLOW_LIFT_CASES if tier == 'slow' else ())
        jobs = [('build', p_) for p_ in poses] + [c_ for c_ in cases if rung_name + ':' + c_[0] in lf]
    for cfg, pose in jobs:
        assert cfg in su.CFGS, cfg
        su.CFG['name'] = cfg; su.LINES.clear(); su.LINES.update(case_lines(rung_name, cfg)); lab = pose if cfg in su.LINES_AS_BUILD else pose + '/' + cfg
        tp = time.time(); P = su.build(pose, rung); P['pose'] = lab; rng = np.random.default_rng(84 + (pose == 'off'))
        put(stage='features', pose=lab, rung=rung_name, tier=tier, cfg=cfg, **su.features(P), t_build=round(time.time() - tp, 1), ok=True); tb = time.time()
        if tier == 'slow':
            t_m_side_shared(P)                                                # int5: the shared M side against a fresh one (when shared)
        if tier == 'slow' and cfg == 'build':
            su.t_k0(P, rng, draws); su.t_k1(P, rng, draws); su.t_lin(P); su.t_k5(P, rng, draws); su.t_pstar(P); su.t_inertia(P, rng, draws)
            t_k0_fast(P, rng, 0); t_dup_fast(P, rng, 0)                      # the fast tier's own two tests, unplanted, for the comparison
            t_korn(P)                                                         # d11's Korn line, MEASURED (moved from the fast tier, F0 10 Dec)
            if pose != 'centred':
                t_saddle_plant(P)                                             # int4: the fast tier's plant at the poses it no longer covers
        elif tier == 'xcheck':                                                # levers 1 and 4 against the dense route and build_Rdg, same build
            su.t_inertia(P, rng, 0); t_inertia_fast(P, band=True, rng=rng, dup_draws=3); t_k5_fast(P, rng, 3, check=draws)
        else:
            t_k0_fast(P, rng, draws); t_k1_fast(P); su.t_lin(P); t_k5_fast(P, rng, draws); su.t_pstar(P)
            t_inertia_fast(P); t_dup_fast(P, rng, draws)
        put(stage='pose_done', pose=lab, cfg=cfg, t_pose=round(time.time() - tp, 1), t_build=round(tb - tp, 1), t_tests=round(time.time() - tb, 1), ok=True)
    su.CFG['name'] = 'build'; su.set_override(None)                     # int (lead87): the summary carries no build's override
    tests = [r for r in su.RES if '@' not in r[0]]; plants = [r for r in su.RES if '@' in r[0]]
    nfail = sum(v == 'FAIL' for _, _, v in tests); nmiss = sum(v == 'MISSED' for _, _, v in plants)
    put(stage='summary', tier=tier, n_tests=len(tests), n_fail=nfail, n_measured=sum(v == 'MEASURED' for _, _, v in tests), n_plant_draws=len(plants),
        n_missed=nmiss, k0_calls=dict(su.K0_CALLS), verdicts=[list(r) for r in su.RES if '@' not in r[0]], t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE {tier} {rung_name}: tests {len(tests)} fail {nfail}; plant draws {len(plants)} missed {nmiss}; {time.time() - t0:.1f} s', flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()

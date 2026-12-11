#!/usr/bin/env python3
"""fold_index (v041, wave 84): the fold's wedge index. fold.tri_of picks the table triangle (the wedge) that holds (xi1, xi2) by a floor
of xi + 1, clamped. A located xi just under -1 (the locate's rounding, about 1e-14) must still pick a wedge that holds the point's clamp
to [-1, 1]^2. Through v0.4 the floor had no lower clamp: i or j = -1 picked a wrong wedge and the folded hats read a linear field ~0.1 off
(sl85, seam84's open defect).

On every folded outer cell of one fold Geo (layout 'column', rim 'fold': fold84's arm) the test reads, through the engine's reader of the
folded hats (fold.rhats, which calls tri_of), at
  A  points of the reference cell's boundary, the grid GRID^3 (every outer face, edge and corner, and every wedge line's ends: xi1, xi2
     in {-1, 0, 1}), each nudged k ulps (k = 1..KMAX) across xi = +-1: each boundary coordinate alone, in and out, and on edges and
     corners all of them out and all of them in; and interior wedge-line points nudged k x 2^-52 across their line;
  B  physical points x(xi) of every outer cell at the boundary grid GRID_B^3, located by the engine (fold.rlocate_fold), as the hold
     reads them;
and checks
  wedge   tri_of's wedge holds the point's clamp (its barycentrics >= -BARY_TOL; cell-free; an index outside 0..7 is wrong);
  linear  |sum_a f(X_a) N~_a(xi) - f(x)| / max_a |f(X_a)| <= LINE, f sl85's generic linear field (three components); in A, x = the folded
          map at xi on the wedge that holds the clamp (picked by barycentrics, no floor); in B, x the located point;
  const   |sum_a N~_a(xi) - 1| <= LINE. NON-DISCRIMINATING for this fault by construction: on any wedge the P1 hats and the Q2 products
          each sum to 1, so the folded hats do too. A guard on the hats, not evidence about the index.
Where tri_of has no fault (the cases that pass on v0.4 too): nudges inward, across +1, in xi3 only, and across interior wedge lines.
Plant (must be DETECTED every run): A's base points with zeta > 0 read on the wedge farthest from the point (least barycentric),
which never holds it.
LINE 1e-13, rounding: the read's 27-term sum (sum |N~| about 4) and the true point's map are each <= about 1e-14 (27 x 1.1e-16 x 4); two
wedges that both hold the clamp differ at a point 64 ulps (1.4e-14 in xi) away by about 1.4e-14 x the cell's size. The floor is <= about
3e-14 and the line about 3x it (450 eps). The fault reads about 0.1.
A Geo with mcells empty: R's layout and cells are the build's; M's cut-cell moments and rim pieces, which no read here touches, are skipped.
usage: python -I -B suite/fold_index.py <out.jsonl> [rung] [poses]   rung: small (default; sl85's) | micro | duct; poses: centred,off"""
import os, sys, json, time, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
from engine import rt, fold   # noqa: E402
from engine.rt import JOB, put, EXACT   # noqa: E402
from engine.core import Geo, setup   # noqa: E402
import suite as su   # noqa: E402

GRID = np.array([-1.0, -0.6, -0.2, 0.0, 0.3, 0.7, 1.0])     # A: the reference grid (its boundary: 218 points)
GRID_B = np.array([-1.0, -0.2, 0.0, 0.7, 1.0])              # B: the located points' grid (its boundary: 98 points a cell)
KMAX = 64
LINE = 1e-13
BARY_TOL = 1e-12
AL = np.array([[0.3, -1.1, 0.7], [0.9, 0.2, -0.4], [-0.5, 0.8, 0.1]]); CL = np.array([0.7, -0.2, 1.3])   # sl85's generic linear field
CHUNK = 4096
RES = []


def verdict(name, pose, value, line, plant=False, **rec):
    bad = value > line
    v = ('DETECTED' if bad else 'MISSED') if plant else ('FAIL' if bad else 'PASS')
    RES.append((name, pose, v)); put(stage='test', name=name, pose=pose, value=value, line=line, verdict=v, **rec, ok=True)
    print(f'TEST {name} {pose} {v} value={value:.3e} line={line:.1e}', flush=True)
    return v


# ------------------------------------------------------------------ the oracle's wedge: barycentrics of the clamp, no floor
_BI = [np.linalg.inv(np.array([fold.TV[k][1] - fold.TV[k][0], fold.TV[k][2] - fold.TV[k][0]]).T) for k in range(8)]


def bary_min(xi):
    """(n, 8): each wedge's least barycentric at the point's clamp to [-1, 1]^2"""
    q = np.clip(xi[:, :2], -1.0, 1.0); out = np.empty((len(q), 8))
    for k in range(8):
        l12 = (q - fold.TV[k][0]) @ _BI[k].T; out[:, k] = np.minimum(1 - l12.sum(1), l12.min(1))
    return out


def wedge_true(xi):
    return np.argmax(bary_min(xi), 1)


def wedge_check(xi):
    """tri_of's wedge against the clamp: (index, ok, negative)"""
    k = np.asarray(fold.tri_of(xi[:, 0], xi[:, 1])); inr = (k >= 0) & (k < 8)
    bm = bary_min(xi); ok = inr.copy(); ok[inr] = bm[np.nonzero(inr)[0], k[inr]] >= -BARY_TOL
    return k, ok, ~inr


# ------------------------------------------------------------------ part A's points
def ulps(v, k, out):
    """v (+-1 or 0's line) moved k ulps: away from 0 (out) or towards it (in); np.nextafter k times"""
    x = np.full(len(k), v, float); tgt = np.where(out, np.sign(v) * np.inf, -np.sign(v) * np.inf)
    for s in range(int(k.max())):
        mv = k > s; x[mv] = np.nextafter(x[mv], tgt[mv])
    return x


def points_A():
    """(xi (n, 3), labels): the boundary grid at k = 0, its nudges for k = 1..KMAX, the interior wedge lines' nudges"""
    P0 = np.array(list(itertools.product(GRID, repeat=3))); S0 = np.abs(P0) == 1.0; keep = S0.any(1); P0, S0 = P0[keep], S0[keep]
    X, L = [P0], [dict(kind=np.array(['face', 'edge', 'corner'])[S0.sum(1) - 1], cls=np.full(len(P0), 'k0'), base=np.arange(len(P0)))]
    ks = np.arange(1, KMAX + 1)
    for b, (p, s) in enumerate(zip(P0, S0)):
        bd = list(np.nonzero(s)[0]); pats = [((d,), o) for d in bd for o in (True, False)]
        if len(bd) >= 2:
            pats += [(tuple(bd), True), (tuple(bd), False)]
        for (ds, out) in pats:
            Q = np.repeat(p[None], KMAX, 0)
            for d in ds:
                Q[:, d] = ulps(p[d], ks, np.full(KMAX, out))
            lo = any(d < 2 and p[d] == -1.0 for d in ds) and out; hi = any(d < 2 and p[d] == 1.0 for d in ds) and out
            cls = 'out_lo' if lo else ('out_hi' if hi else ('in' if any(d < 2 for d in ds) else 'xi3_only'))
            X.append(Q); L.append(dict(kind=np.full(KMAX, ['face', 'edge', 'corner'][len(bd) - 1]), cls=np.full(KMAX, cls), base=np.full(KMAX, b)))
    # interior wedge lines (xi1 = 0, xi2 = 0, the quads' diagonals), nudged across the line by k x 2^-52 in xi1 (xi2 for the xi2 = 0 line)
    t = GRID[1:-1]; lines = [(np.c_[np.zeros(len(t)), t], 0), (np.c_[t[t != 0], np.zeros((t != 0).sum())], 1)]
    td = t[t != 0]; lines.append((np.c_[td, td], 0))
    ta = np.array([-0.6, -0.2]); tb = np.array([0.3, 0.7]); lines.append((np.r_[np.c_[ta, ta + 1.0], np.c_[tb, tb - 1.0]], 0))
    for (Q2, d) in lines:
        for q in Q2:
            for z in GRID:
                for sg in (1.0, -1.0):
                    Q = np.repeat(np.r_[q, z][None], KMAX, 0); Q[:, d] = Q[:, d] + sg * ks * 2.0 ** -52
                    X.append(Q); L.append(dict(kind=np.full(KMAX, 'wedge_line'), cls=np.full(KMAX, 'across_line'), base=np.full(KMAX, -1)))
    xi = np.vstack(X); lab = {k: np.concatenate([l[k] for l in L]) for k in ('kind', 'cls', 'base')}
    q = xi[:, :2]; on_line = (q[:, 0] == 0) | (q[:, 1] == 0) | (q[:, 0] == q[:, 1]) | (np.abs(np.abs(q[:, 0] - q[:, 1]) - 1.0) == 0)
    lab['wedge_line_end'] = (lab['kind'] != 'wedge_line') & np.isin(np.round(q[:, 0]), [-1.0, 0.0, 1.0]) & np.isin(np.round(q[:, 1]), [-1.0, 0.0, 1.0]) \
        & (np.abs(q - np.round(q)) < 1e-13).all(1)
    lab['on_line'] = on_line
    return xi, lab


def read_A(G, xi):
    """per point: the largest relative linear error over the outer cells, the number of cells over the line, and |sum N~ - 1|"""
    oc = fold.outer_cells(G); X = G.XR[G.vnR[oc]]; fX = X @ AL.T + CL; sc = np.abs(fX).max((1, 2))
    lin = np.empty(len(xi)); nover = np.empty(len(xi), int); const = np.empty(len(xi))
    for i0 in range(0, len(xi), CHUNK):
        x = xi[i0:i0 + CHUNK]; N = fold.rhats(G, np.full(len(x), oc[0]), x)     # the engine's reader (tri_of inside); N~ is the same on every outer cell
        Nt, _ = fold.hats(x, wedge_true(x)); xt = np.einsum('pa,eak->epk', Nt, X)
        err = np.abs(np.einsum('pa,eac->epc', N, fX) - (xt @ AL.T + CL)).max(2) / sc[:, None]
        lin[i0:i0 + CHUNK] = err.max(0); nover[i0:i0 + CHUNK] = (err > LINE).sum(0); const[i0:i0 + CHUNK] = np.abs(N.sum(1) - 1.0)
    return lin, nover, const


def plant_A(G, xi):
    """the plant: base points with zeta > 0 read on the wedge farthest from the point (least barycentric: never one that holds it);
    per point the largest error over the outer cells"""
    oc = fold.outer_cells(G); X = G.XR[G.vnR[oc]]; fX = X @ AL.T + CL; sc = np.abs(fX).max((1, 2)); kt = wedge_true(xi)
    N, _ = fold.hats(xi, np.argmin(bary_min(xi), 1)); Nt, _ = fold.hats(xi, kt); xt = np.einsum('pa,eak->epk', Nt, X)
    return (np.abs(np.einsum('pa,eac->epc', N, fX) - (xt @ AL.T + CL)).max(2) / sc[:, None]).max(0)


def part_B(G):
    """physical points of every outer cell at GRID_B's boundary, located by fold.rlocate_fold and read by fold.rhats"""
    oc = fold.outer_cells(G); P0 = np.array(list(itertools.product(GRID_B, repeat=3))); P0 = P0[(np.abs(P0) == 1.0).any(1)]
    Nt, _ = fold.hats(P0, wedge_true(P0)); X = G.XR[G.vnR[oc]]; xp = np.einsum('pa,eak->epk', Nt, X).reshape(-1, 3)
    own = np.repeat(oc, len(P0)); kind = np.tile(np.array(['face', 'edge', 'corner'])[(np.abs(P0) == 1.0).sum(1) - 1], len(oc))
    t0 = time.time(); cell, xi, res, V = fold.rlocate_fold(G, xp); t_loc = time.time() - t0; loc = cell >= 0   # ht85: with the locate's verdict
    N = fold.rhats(G, cell[loc], xi[loc]); fX = G.XR[G.vnR[cell[loc]]] @ AL.T + CL
    err = np.full(len(xp), np.nan); err[loc] = np.abs(np.einsum('pa,pac->pc', N, fX) - (xp[loc] @ AL.T + CL)).max(1) / np.abs(fX).max((1, 2))
    const = np.full(len(xp), np.nan); const[loc] = np.abs(N.sum(1) - 1.0)
    isout = np.zeros(len(G.fc), bool); isout[oc] = True; onout = loc & isout[np.maximum(cell, 0)]
    k, ok, neg = wedge_check(np.where(onout[:, None], xi, 0.0))
    return dict(n=len(xp), loc=loc, onout=onout, err=err, const=const, wedge_ok=ok | ~onout, wedge_neg=neg & onout, kind=kind,
                other_cell=loc & (cell != own), below=onout & (xi[:, :2].min(1) < -1.0), above=onout & (xi[:, :2].max(1) > 1.0),
                xi12_min=float(xi[onout, :2].min()) if onout.any() else None, res_max=float(res[loc].max()) if loc.any() else None, t_locate=t_loc,
                verdict=V['counts'])


def mx(v):
    v = v[np.isfinite(v)] if v.dtype.kind == 'f' else v
    return float(v.max()) if len(v) else None


def main():
    out = sys.argv[1]; rung_name = sys.argv[2] if len(sys.argv) > 2 else 'small'; poses = (sys.argv[3] if len(sys.argv) > 3 else 'centred,off').split(',')
    t0 = time.time(); rt.start(dict(tag=f'fold_index-{rung_name}'), out, echo=False)
    put(stage='start', sha256=su.code_sha(), argv=sys.argv[1:], line=LINE, kmax=KMAX, bary_tol=BARY_TOL, grid=GRID.tolist(), grid_B=GRID_B.tolist(), ok=True)
    sys.path.insert(0, HERE); import fast   # noqa: E402  (the micro rung's keys)
    rung = fast.FAST_RUNGS.get(rung_name) or su.RUNGS.get(rung_name) or json.load(open(os.path.join(HERE, 'rungs.json')))[rung_name]
    xi, lab = points_A(); kq, okq, negq = wedge_check(xi); nud = lab['cls'] != 'k0'
    for pose in poses:
        tp = time.time(); tag = JOB.get('tag'); JOB.clear(); JOB.update(dict(rung, pose=pose, tag=tag))
        a, T, B_, sp3, M = setup(su.POSES[pose]); EXACT[0] = True
        G = Geo(a, B_, M, (a['xbs'][0], a['cy'], a['cz']), mcells=np.zeros(0, int), layout='column', rim='fold')
        oc = fold.outer_cells(G); cg = fold.cell_geom(G, oc)
        put(stage='geo', pose=pose, rung=rung_name, rim=G.rim, layout=G.layout, n_outer=int(len(oc)), R_cells=int(len(G.fc)), colinfo=G.colinfo,
            fold_height=[float(cg['fh'].min()), float(cg['fh'].max())], n_fold_gt_1e6=int((cg['fh'] > 1e-6).sum()), t_build=round(time.time() - tp, 1), ok=True)
        # A: the index, the linear read and the constant at the nudged points
        lin, nover, const = read_A(G, xi); ta = time.time()
        cats = {}
        for key in sorted(set(zip(lab['kind'], lab['cls']))):
            s = (lab['kind'] == key[0]) & (lab['cls'] == key[1])
            cats['%s/%s' % key] = dict(n_points=int(s.sum()), n_wrong_wedge=int((~okq[s]).sum()), n_negative_index=int(negq[s].sum()),
                                       n_reads=int(s.sum() * len(oc)), n_reads_over_line=int(nover[s].sum()), n_points_over_line=int((lin[s] > LINE).sum()),
                                       lin_max=mx(lin[s]), const_max=mx(const[s]))
        for nm, s in (('wedge_line_end', lab['wedge_line_end']), ('on_wedge_line', lab['on_line']), ('xi3_eq_m1', xi[:, 2] == -1.0)):
            cats['subset/' + nm] = dict(n_points=int(s.sum()), n_wrong_wedge=int((~okq[s]).sum()), n_reads_over_line=int(nover[s].sum()), lin_max=mx(lin[s]))
        put(stage='fold_cats', pose=pose, part='A', cats=cats, ok=True)
        for c, v in cats.items():
            print(f'CAT A {pose} {c}: points {v["n_points"]} wrong_wedge {v["n_wrong_wedge"]} reads_over_line {v["n_reads_over_line"]} lin_max {v["lin_max"]:.2e}', flush=True)
        verdict('fold_wedge_index', pose, float((~okq).sum()), 0.0, n_points=int(len(xi)), n_nudged=int(nud.sum()), n_negative_index=int(negq.sum()),
                n_wrong_by_cls={c: int((~okq[lab['cls'] == c]).sum()) for c in sorted(set(lab['cls']))})
        verdict('fold_linear_nudged', pose, float(lin.max()), LINE, n_points=int(len(xi)), n_cells=int(len(oc)), n_reads=int(len(xi) * len(oc)),
                n_reads_over_line=int(nover.sum()), n_points_over_line=int((lin > LINE).sum()), lin_max_ok_wedge=mx(lin[okq]),
                lin_min_wrong_wedge=float(lin[~okq].min()) if (~okq).any() else None)
        verdict('fold_const_nudged', pose, float(const.max()), LINE, nondiscriminating='on any wedge the folded hats sum to 1: a guard, not evidence on the index')
        b0 = (lab['cls'] == 'k0') & (xi[:, 2] > -1.0); pl = plant_A(G, xi[b0])
        verdict('fold_linear_nudged@plant_far_wedge', pose, float(pl.min()), LINE, plant=True, n_points=int(b0.sum()), n_missed=int((pl <= LINE).sum()), plant_max=float(pl.max()))
        # B: through the engine's locate
        tb = time.time(); r = part_B(G); loc = r['loc']; e = r['err']
        catsB = {}
        for kd in ('face', 'edge', 'corner'):
            s = (r['kind'] == kd) & loc
            catsB[kd] = dict(n=int((r['kind'] == kd).sum()), n_located=int(s.sum()), n_over_line=int((e[s] > LINE).sum()), lin_max=mx(e[s]),
                             n_other_cell=int((r['other_cell'] & s).sum()), n_xi_below_m1=int((r['below'] & s).sum()), n_wrong_wedge=int((~r['wedge_ok'] & s).sum()))
        put(stage='fold_cats', pose=pose, part='B', cats=catsB, n=r['n'], n_unlocated=int((~loc).sum()), n_on_outer=int(r['onout'].sum()), xi12_min=r['xi12_min'],
            n_xi_above_p1=int(r['above'].sum()), res_max=r['res_max'], t_locate=round(r['t_locate'], 1), locate_verdict=r['verdict'], ok=True)
        for c, v in catsB.items():
            print(f'CAT B {pose} {c}: located {v["n_located"]}/{v["n"]} other_cell {v["n_other_cell"]} xi<-1 {v["n_xi_below_m1"]} wrong_wedge {v["n_wrong_wedge"]} over_line {v["n_over_line"]} lin_max {v["lin_max"]:.2e}', flush=True)
        verdict('fold_wedge_index_locate', pose, float((~r['wedge_ok'] & loc).sum()), 0.0, n=r['n'], n_on_outer=int(r['onout'].sum()), n_negative_index=int(r['wedge_neg'].sum()),
                n_xi_below_m1=int(r['below'].sum()), xi12_min=r['xi12_min'])
        verdict('fold_linear_locate', pose, mx(e[loc]), LINE, n=r['n'], n_located=int(loc.sum()), n_unlocated=int((~loc).sum()), n_over_line=int((e[loc] > LINE).sum()),
                lin_max_ok_wedge=mx(e[loc & r['wedge_ok']]))
        verdict('fold_const_locate', pose, mx(r['const'][loc]), LINE, nondiscriminating='on any wedge the folded hats sum to 1: a guard, not evidence on the index')
        verdict('fold_locate_verdict', pose, float(r['n'] - r['verdict']['in']), 0.0, counts=r['verdict'],
                why='ht85: every B point is a point of an outer cell, so the locate must take each one (in); an out or open is a failure, never a skip')
        put(stage='pose_done', pose=pose, t_pose=round(time.time() - tp, 1), t_A=round(tb - ta, 1), t_B=round(time.time() - tb, 1), ok=True)
    tests = [v for v in RES if '@' not in v[0]]; plants = [v for v in RES if '@' in v[0]]
    nfail = sum(v == 'FAIL' for _, _, v in tests); nmiss = sum(v == 'MISSED' for _, _, v in plants)
    put(stage='summary', n_tests=len(tests), n_fail=nfail, n_plant_draws=len(plants), n_missed=nmiss, verdicts=[list(v) for v in RES], t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE fold_index {rung_name}: tests {len(tests)} fail {nfail}; plants {len(plants)} missed {nmiss}; {time.time() - t0:.1f} s', flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()

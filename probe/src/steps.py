"""steps.py POSE ECC OUT [h L m]: the drag matrix and the rows left at every step of the loop; and one diagnostic, the loop with the rows restored
by the tree after every step. Records only; the loop itself is loop.block_cg as it stands."""
import json, math, sys, time, resource
import numpy as np
from geom import Rig, pose
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, direct
from run import write


def restored_cg(S, F, G, restore=True, limit=30, stop=1e-10):
    """loop.block_cg (block form) line for line, with ONE line added: the rows restored by one tree pass after every step.
    restore=False must give loop.block_cg to the last bit (checked in main)."""
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H = []
    t0 = None
    before = None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        E = -F.T @ U
        E = E + E.T + DU.T @ DU
        H.append(dict(whole=w, scaled=sc, rows=rows, before=before, E=E, R=-F.T @ U - G.T @ p, U=U.copy()))
        if w < stop or k == limit:
            break
        Z = sv.cycle(rr)
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if (t < 1e-24 * t0).all():
            break
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = np.linalg.norm(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        DQ = q
        U = U + Q @ (Q.T @ rr)
        if restore:
            g = G - S.pj(S.B @ U)
            before = float((np.linalg.norm(g, axis=0) / np.linalg.norm(G, axis=0)).max())
            U = U + sv.tree(g)                                  # the added line
    return U, p, H


def ops(S):
    """numbers touched (stored numbers used, one multiply-add each) in one step of the loop, for ONE column, by kind; the block work for the six together."""
    sv = S.sv
    lv = sv.lv
    dn = [int(sum(D.size for D in l.D)) for l in lv]
    o = dict(root_products=0, sweeps_roots=0, sweeps_Y=0, transfers=0, last_level=0)
    by = []
    for i, l in enumerate(lv[:-1]):
        a = sum(int(D.shape[0]) * len(lc) for C, Y, q in sv.patch[i] for D, lc in ((l.D[c], lc) for c, lc, _ in q))
        y = sum(Y.size for _, Y, _ in sv.patch[i])
        b = dict(level=l.K, roots=dn[i], sweep_roots=4 * a, sweep_Y=4 * y, defect=2 * dn[i], transfer=2 * int(sv.P[i].nnz), Y_numbers=int(y), root_part_in_patches=int(a))
        by.append(b)
        o['sweeps_roots'] += b['sweep_roots']
        o['sweeps_Y'] += b['sweep_Y']
        o['root_products'] += b['defect']
        o['transfers'] += b['transfer']
    o['last_level'] = 2 * int(sv.patch[-1][0][1].size)
    cyc = sum(o.values())
    tree = 2 * sum(int(T.nnz) for T in sv.Tt) + sum(int(P.nnz) for P in sv.P) + int(sv.T0.size) + sum(int(R.nnz) for R in sv.R) + sum(int(l.G.nnz) for l in lv[:-1])
    n, m = lv[0].n, int(lv[0].off[-1])
    c = 6
    return dict(cycle=o, cycle_total=cyc, cycle_by_level=by, tree_transpose=tree, system=3 * dn[0] + 1 * int(S.B.nnz), monitor=2 * dn[0] + 5 * int(S.B.nnz),
                step_one_column=cyc + tree + 3 * dn[0] + int(S.B.nnz), block_six_columns=dict(against_old_block=4 * c * c * (n + m), qr_of_image=2 * c * c * m, solve=c * c * n, update=2 * c * c * n),
                n=n, root_rows=m, note='system = D U, D transpose of it, D Z and the rows transposed; monitor = the residual report, not needed by the loop')


def bytes_split(S):
    sv = S.sv
    sm = lambda M: M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
    b = sv.bytes()
    leaf_root, leaf_rows = sum(d.nbytes for d in sv.lv[0].D) + sum(c.nbytes for c in sv.lv[0].cols), sm(sv.lv[0].G)
    k = dict(kept=b, system_leaf_root=leaf_root, system_leaf_rows=leaf_rows)
    k['coarse_roots'] = b['roots'] + b['root_columns'] - leaf_root
    k['coarse_rows'] = b['rows'] - leaf_rows
    k['beyond_the_system'] = b['total'] - leaf_root - leaf_rows
    k['beyond_the_system_in_vectors_of_n'] = k['beyond_the_system'] / (8 * sv.lv[0].n)
    k['by_level'] = [dict(level=l.K, cells=len(l.cells), unknowns=l.n, rows=l.G.shape[0], roots=sum(d.nbytes for d in l.D), Y=sum(Y.nbytes for _, Y, _ in q), patches=len(q),
                          largest_patch=max(Y.shape[0] for _, Y, _ in q), largest_patch_kernel=max(Y.shape[1] for _, Y, _ in q), most_cells=max(len(x) for _, _, x in q)) for l, q in zip(sv.lv, sv.patch)]
    return k


def main(p, ecc, out, h=1.0, L=3, m=3.0):
    t0 = time.time()
    dc = Disc(Rig(*pose(p), ecc, h, L, m))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    F, G, D0 = dc.F, dc.G, dc.D0
    rec = dict(pose=p, ecc=ecc, gap=round(4 - ecc, 6), h=h, L=L, m=m, unknowns=dc.n, rows=4 * len(dc.leaves), bytes=bytes_split(S), operations=ops(S),
               least_row_values=[(s['K'], s['least_row_sv'], s['most_restoring']) for s in sv.stats if 'to' in s])
    print('built', dc.n, rec['rows'], round(time.time() - t0), flush=True)
    write(rec, out)
    U, pl, H = block_cg(S, F, G)
    X = restored_cg(S, F, G, restore=False)[2]
    rec['copy_check'] = dict(same_steps=len(X) == len(H), largest_difference=max(float(abs(a['U'] - b['U']).max()) for a, b in zip(H, X)))
    del X
    V, pv, W = restored_cg(S, F, G)
    print('loops', len(H) - 1, len(W) - 1, rec['copy_check'], round(time.time() - t0), flush=True)
    Ud, pd, rec['direct'] = direct(S, F, G, lambda *a: None)
    sym = lambda M: 0.5 * (M + M.T)

    def Er(U):
        DU = S.l.Dx(U)
        c = F.T @ U
        return D0 - c - c.T + DU.T @ DU
    Ds = sym(Er(Ud))
    nD = float(np.linalg.norm(Ds))
    gn = np.linalg.norm(G, axis=0)
    miss = lambda U: S.pj(S.B @ U) - G
    ends = lambda M: [float(x) for x in np.linalg.eigvalsh(sym(M))[[0, -1]] / nD]
    gd = miss(Ud)
    lin = lambda g: -sym(pd.T @ g) * 2                              # energy change that goes with a miss g of the rows
    Ue = Ud + sv.tree(-gd)
    rec.update(size=nD, drag_direct=Ds.tolist(), lift_energy=D0.tolist(), lift_over_size=float(np.linalg.norm(D0)) / nD,
               direct_rows=(np.linalg.norm(gd, axis=0) / gn).tolist(), direct_rows_part=ends(lin(gd)), direct_restored=dict(rows=float((np.linalg.norm(miss(Ue), axis=0) / gn).max()), change=ends(Er(Ue) - Ds)),
               direct_reaction_against_energy=float(np.linalg.norm(D0 - F.T @ Ud - G.T @ pd - Ds)) / nD,
               identity='E(U) - E(direct) = |D (U - Ud)|^2 - 2 sym(pd (miss(U) - miss(Ud))): quad + rows_part; left_over = what that does not explain')
    for name, h_ in (('loop', H), ('restored', W)):
        end, end0 = sym(D0 + h_[-1]['E']), sym(D0 + H[-1]['E'])
        N = count(h_, 'whole') or count(h_, 'scaled') or len(h_) - 1
        T = []
        for k, x in enumerate(h_):
            E = D0 + x['E']
            g = miss(x['U'])
            d = S.l.Dx(x['U'] - Ud)
            quad, lp = d.T @ d, lin(g - gd)
            T.append(dict(step=k, whole=x['whole'], scaled=x['scaled'], rows=x['rows'], rows_by_column=(np.linalg.norm(g, axis=0) / gn).tolist(), rows_before_restoring=x.get('before'),
                          drag=E.tolist(), against_direct=ends(E - Ds), against_own_end=ends(E - end), against_loop_end=ends(E - end0), quad=ends(quad), rows_part=ends(lp),
                          left_over=float(np.linalg.norm(sym(E) - Ds - quad - lp)) / nD, asym=float(np.linalg.norm(E - E.T)) / 2 / nD))
        rec[name] = dict(steps_whole=count(h_, 'whole'), steps_scaled=count(h_, 'scaled'), steps_run=len(h_) - 1, stopped_steps=[math.ceil(s * N) for s in (.25, .5, .75)], steps=T)
        print(name, rec[name]['steps_whole'], rec[name]['steps_scaled'], [(t['step'], '%.1e' % t['rows'], '%.1e' % t['against_direct'][0], '%.1e' % t['against_own_end'][0], '%.1e' % t['rows_part'][0]) for t in T], flush=True)
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    print('direct', rec['direct'], rec['direct_rows_part'], rec['direct_restored'], round(rec['seconds']), rec['peak_bytes'] / 2**30)


if __name__ == '__main__':
    a = sys.argv
    main(int(a[1]), float(a[2]), a[3], *([float(a[4]), int(a[5]), float(a[6])] if len(a) > 4 else []))

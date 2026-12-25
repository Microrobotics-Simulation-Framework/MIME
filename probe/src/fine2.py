"""fine2.py CFG POSE L OUT [direct]: what a stop sees of each level. Second code, solver files unchanged (geom, disc, levels, loop).
Per step of the unchanged block loop: whole and scaled residual, the error of the drag matrix and of the field by leaf level against a
converged iterate, and three reference-free measures by level. Then the same with the finest level's patches left out, and planted
errors made of one level's own patch functions (rows kept)."""
import json, resource, sys, time
import numpy as np
from disc import Disc
from levels import Solver
from loop import Sys
from rigs2 import make, gap_of

nr = np.linalg.norm


def run_loop(S, F, G, limit, stop, past, hook, drop=None):
    """the block loop of loop.block_cg without its early ending and drag reads; drop = index of a solver level whose patches are left out"""
    sv = S.sv

    def cyc(r):
        if drop is None:
            return sv.cycle(r)
        keep, sv.patch[drop] = sv.patch[drop], []
        try:
            return sv.cycle(r)
        finally:
            sv.patch[drop] = keep
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H, end = [], None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        Z = cyc(rr)
        DZ = S.l.Dx(Z)
        H.append(hook(k, U, DU, rr, p, w, sc, rows, Z, DZ))
        if w < stop and end is None:
            end = k
        if (end is not None and k >= end + past) or k == limit or not np.isfinite(w):
            break
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = nr(DZ, axis=0)
        q, r = np.linalg.qr(DZ / s)
        Q = np.linalg.solve(r.T, (Z / s).T).T
        DQ = q
        U = U + Q @ (Q.T @ rr)
    return H, end


def main(cfg, p, L, out, mode=''):
    do_direct = mode == 'direct'
    t0 = time.time()
    dc = Disc(make(cfg, p, L))
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    l, F, G, D0 = S.l, dc.F, dc.G, dc.D0
    levs = sorted({c[0] for c in l.cells})
    lev = np.repeat([c[0] for c in l.cells], np.diff(l.off))                 # leaf level of each energy row
    ulev = np.full(l.n, -99)
    for c, cols in zip(l.cells, l.cols):
        ulev[cols] = np.maximum(ulev[cols], c[0])                           # an unknown belongs to the finest leaf it touches
    diag = dc.diag
    sym = lambda A: 0.5 * (A + A.T)
    bylev = lambda V: np.array([nr(V[lev == k], axis=0) for k in levs])     # (levels, 6)
    drag = lambda U, DU: D0 + sym(-2 * F.T @ U + DU.T @ DU)
    rec = dict(cfg=cfg, pose=p, L=L, gap=gap_of(cfg, L), unknowns=int(l.n), levels=[int(k) for k in levs], solver_levels=[int(x.K) for x in sv.lv],
               unknowns_by_level=[int((ulev == k).sum()) for k in levs])
    # ---- the plain run, far past the stop: its best iterate is the reference
    keep = []

    def raw(k, U, DU, rr, p_, w, sc, rows, Z, DZ):
        keep.append((U.copy(), w))
        own = bylev(DU)
        jac = np.array([np.sqrt((rr[ulev == q]**2 / diag[ulev == q, None]).sum(0)) for q in levs])
        return dict(whole=w, scaled=sc, rows=rows, DUn=nr(DU, axis=0), own=own, jac=jac, mz=bylev(DZ), drag=drag(U, DU), rz=(rr * Z).sum(0))
    H, end = run_loop(S, F, G, 60, 1e-13, 6, raw)
    ib = int(np.argmin([w for _, w in keep]))
    Ur = keep[ib][0]
    DUr = l.Dx(Ur)
    ownr, Er, totr = bylev(DUr), drag(Ur, DUr), nr(DUr, axis=0)
    En = nr(Er, 2)
    rig = dc.rig
    rec['drag_axis'], rec['pieces'] = float(rig.d @ Er[:3, :3] @ rig.d), len(dc.leaves)
    rec['reference'] = dict(step=ib, whole=keep[ib][1], share=((ownr**2) / (totr**2)).max(1).tolist(), drag=Er.tolist(), stop13=end)

    def digest(x, U):
        d = l.Dx(U - Ur)
        e = bylev(d)
        ev = np.linalg.eigvalsh(sym(x['drag'] - Er)) / En
        return dict(whole=x['whole'], scaled=x['scaled'], rows=x['rows'], force=float(abs(ev).max()), force_under=float(-ev.min()), force_over=float(ev.max()),
                    field=float((nr(d, axis=0) / totr).max()), field_own=(e / ownr).max(1).tolist(), field_of_whole=(e / totr).max(1).tolist(),
                    jac_own=(x['jac'] / x['own']).max(1).tolist(), jac_whole=float((np.sqrt((x['jac']**2).sum(0)) / x['DUn']).max()),
                    mz_own=(x['mz'] / x['own']).max(1).tolist(), mz_whole=float((np.sqrt((x['mz']**2).sum(0)) / x['DUn']).max()),
                    rz=float(np.sqrt(np.abs(x['rz']).max()) / x['DUn'].min()))
    rec['plain'] = [digest(x, U) for x, (U, _) in zip(H, keep)]
    last = keep[-1][0]
    dl = l.Dx(last - Ur)
    rec['reference'].update(last_against_best_own=(bylev(dl) / ownr).max(1).tolist(), last_against_best_force=float(nr(drag(last, l.Dx(last)) - Er, 2) / En))
    keep.clear()
    json.dump(rec, open(out, 'w'))
    print('plain', end, ib, rec['reference']['whole'], round(time.time() - t0), flush=True)
    # ---- control: the patches of one solver level left out (0 = finest), measured with the SAME cycle (mz) as the loop uses
    rec['left_out'] = {}
    for i in ([] if mode == 'plain' else [0] if L < 2 else [0, 1]):

        def raw2(k, U, DU, rr, p_, w, sc, rows, Z, DZ):
            x = raw(k, U, DU, rr, p_, w, sc, rows, Z, DZ)
            x['U'] = keep.pop()[0]
            x['mzf'] = bylev(l.Dx(sv.cycle(rr)))                            # the same measure through the complete cycle
            return x
        X, e2 = run_loop(S, F, G, 45, 1e-10, 0, raw2, drop=i)
        o = []
        for x in X:
            q = digest(x, x['U'])
            q['mzf_own'] = (x['mzf'] / x['own']).max(1).tolist()
            o.append(q)
        rec['left_out'][str(sv.lv[i].K)] = dict(steps=o, whole8=next((k for k, x in enumerate(o) if x['whole'] < 1e-8), None), end=e2)
        del X
        json.dump(rec, open(out, 'w'))
        print('left out', sv.lv[i].K, rec['left_out'][str(sv.lv[i].K)]['whole8'], round(time.time() - t0), flush=True)
    # ---- planted: a random combination of ONE solver level's patch functions (each keeps the rows), sized to 1e-3 and 1e-6 of that leaf level's own energy
    rng = np.random.default_rng(7)
    S.norms(F, G)
    rec['planted'] = []
    for i in (range(len(sv.lv) - 1) if mode != 'plain' else []):
        x = np.zeros((sv.lv[i].n, 6))
        for C, Y, _ in sv.patch[i]:
            x[C] += Y @ rng.standard_normal((Y.shape[1], 6)) / np.sqrt(Y.shape[1])
        for P in sv.P[:i][::-1]:
            x = P @ x
        dx = l.Dx(x)
        K = sv.lv[i].K
        for size in (1e-3, 1e-6):
            t = size * ownr[levs.index(K)] / bylev(dx)[levs.index(K)] if K in levs else size * totr / nr(dx, axis=0)   # a coarser level: over the whole energy
            U = Ur + x * t
            DU = l.Dx(U)
            KU = l.Dty(DU)
            rr = F - KU
            p_ = S.pj(sv.treeT(rr))
            rr = rr - S.BT @ p_
            w, sc, rows = S.resid(U, p_, KU)
            Z = sv.cycle(rr)
            q = digest(raw(0, U, DU, rr, p_, w, sc, rows, Z, l.Dx(Z)), U)
            q.update(level=int(K), size=size)
            rec['planted'].append(q)
    if do_direct:
        from loop import direct
        Ud, pd, info = direct(S, F, G, log=lambda *a: None)
        dd_ = l.Dx(Ud - Ur)
        rec['direct'] = dict(residual=info['residual'], field_own=(bylev(dd_) / ownr).max(1).tolist(), force=float(nr(drag(Ud, l.Dx(Ud)) - Er, 2) / En))
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    json.dump(rec, open(out, 'w'))
    print('done', round(rec['seconds']), rec['peak_bytes'] / 2**30, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], a[5] if len(a) > 5 else '')

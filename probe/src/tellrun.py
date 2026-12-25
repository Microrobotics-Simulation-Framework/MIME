"""tellrun.py CFG POSE L OUT [SHIFT]: where does the loop lose the rows? Second code, solver files unchanged. Before the loop: the row image of every patch's
functions and of every transfer (numbers of the set-up alone). In the loop: the rows left, by the part of the cycle that made them, and by leaf."""
import json, resource, sys, time
import numpy as np
from disc import Disc
from levels import Solver
from loop import Sys
import rigs2

nr = np.linalg.norm


def parts_of_cycle(sv, b):
    """levels.Solver.cycle, line for line, also returning each level's two sweeps as leaf-level fields"""
    pieces = []

    def up(x, i):
        for P in sv.P[:i][::-1]:
            x = P @ x
        return x

    def cyc(b, i):
        l = sv.lv[i]
        if i == len(sv.lv) - 1:
            C, Y, _ = sv.patch[i][0]
            x = Y @ (Y.T @ b)
            pieces.append((i, 'last', up(x, i)))
            return x
        x = np.zeros_like(b)
        y = np.zeros((l.off[-1], b.shape[1]))
        sv.sweep(l, sv.patch[i], b, x, y)
        x1 = x.copy()
        pieces.append((i, 'down', up(x1, i)))
        x += sv.P[i] @ cyc(sv.P[i].T @ (b - l.Dty(y)), i + 1)
        x2 = x.copy()
        y = l.Dx(x)
        sv.sweep(l, sv.patch[i][::-1], b, x, y)
        pieces.append((i, 'up', up(x - x2, i)))
        return x
    return cyc(b, 0), pieces


def main(cfg, p, L, out, shift=None):
    t0 = time.time()
    rig = rigs2.make(cfg, p, L) if shift is None else rigs2.shifted(p, L, shift)
    dc = Disc(rig)
    dc.assemble()
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    l, F, G, B, pj = S.l, dc.F, dc.G, S.B, S.pj
    gn = nr(G, axis=0)
    rec = dict(cfg=cfg, pose=p, L=L, shift=shift, unknowns=int(l.n), smallest_share=min(x.vol / x.h**3 for x in dc.leaves), solver_levels=[int(x.K) for x in sv.lv])
    # ---- before the loop: what each patch's functions and each transfer do to the rows of their own level and of the leaves
    pre = []
    rng = np.random.default_rng(3)
    for i, lv in enumerate(sv.lv):
        Gi = lv.G.tocsc()
        gs = float(np.sqrt(Gi.multiply(Gi).sum()))
        worst, tot, who = 0.0, 0.0, None
        for j, (C, Y, parts) in enumerate(sv.patch[i]):
            a = nr(Gi[:, C] @ Y, axis=0).max() if Y.shape[1] else 0.0       # each column of Y has unit energy
            tot += a**2
            if a > worst:
                worst, who = float(a), (j, len(C), int(Y.shape[1]), [list(map(int, (lv.cells[c][0],) + tuple(lv.cells[c][1]))) for c, _, _ in parts][:4])
        q = dict(level=int(lv.K), patches=len(sv.patch[i]), row_size=gs, worst_patch_rows=worst, all_patches_rows=float(np.sqrt(tot)), worst_patch=who)
        if i < len(sv.P):                                                   # a random level-(i+1) field with its own rows met to rounding: its image's rows at level i
            x = rng.standard_normal((sv.lv[i + 1].n, 4))
            Gc = sv.lv[i + 1].G
            q['transfer_rows'] = float((nr(Gi @ (sv.P[i] @ x), axis=0) / nr(lv.Dx(sv.P[i] @ x), axis=0)).max())
            q['coarse_rows_of_it'] = float((nr(Gc @ x, axis=0) / nr(sv.lv[i + 1].Dx(x), axis=0)).max())
        pre.append(q)
    rec['before'] = pre
    json.dump(rec, open(out, 'w'))
    print('before', [(q['level'], '%.1e' % q['worst_patch_rows']) for q in pre], round(time.time() - t0), flush=True)
    # ---- the loop (loop.block_cg without early ending), with the cycle taken apart
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H = []
    lev = np.array([c[0] for c in l.cells])
    for k in range(46):
        DU = l.Dx(U)
        KU = l.Dty(DU)
        rr = F - KU
        p_ = pj(sv.treeT(rr))
        rr = rr - S.BT @ p_
        w, sc, rows = S.resid(U, p_, KU)
        m = pj(B @ U) - G
        byleaf = nr(m.reshape(-1, 4, m.shape[1]), axis=(1, 2))
        top = np.argsort(-byleaf)[:3]
        h = dict(whole=w, scaled=sc, rows=rows, rows_top=[dict(leaf=int(j), level=int(lev[j]), I=list(map(int, l.cells[j][1])), share=float(dc.leaves[j].vol / dc.leaves[j].h**3), part=float(byleaf[j] / nr(byleaf))) for j in top])
        if w < 1e-10 or k == 45 or not np.isfinite(w):
            H.append(h)
            break
        Z, pieces = parts_of_cycle(sv, rr)
        if k < 3 or k % 5 == 0:
            Zc = sv.cycle(rr)
            h['cycle_copy_error'] = float(nr(Z - Zc) / nr(Zc))
            zs = nr(l.Dx(Z), axis=0)
            h['cycle_rows'] = float((nr(B @ Z, axis=0) / zs).max())           # rows made by one cycle, per unit energy of its field
            h['cycle_rows_by_part'] = [[int(sv.lv[i].K), tag, float((nr(B @ x, axis=0) / zs).max())] for i, tag, x in pieces]
        del pieces
        H.append(h)
        DZ = l.Dx(Z)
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
    rec.update(history=H, steps8=next((k for k, x in enumerate(H) if x['whole'] < 1e-8), None), floor=min(x['whole'] for x in H), rows_worst=max(x['rows'] for x in H),
               seconds=time.time() - t0, peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    json.dump(rec, open(out, 'w'))
    print('done', rec['steps8'], '%.1e %.1e' % (rec['floor'], rec['rows_worst']), round(rec['seconds']), flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], float(a[5]) if len(a) > 5 else None)

"""depth.py CFG POSE L OUT [h m]: one rig at one depth: steps, rows left, ends of the spectrum, live bytes, numbers touched, merges; then the left-out-level controls."""
import json, resource, sys, time
import numpy as np
import scipy.sparse as sp
from disc import Disc
from levels import Solver
from loop import Sys, block_cg, count, least_value
from run import write
from steps import ops
from rigs import make, gap_of


def cg45(S, F, G, limit=45, stop=1e-10):
    """loop.block_cg, block form, line for line, without its early ending by the fallen energy and without the drag reads."""
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        H.append(dict(whole=w, scaled=sc, rows=rows))
        if w < stop or k == limit or not np.isfinite(w):
            break
        Z = sv.cycle(rr)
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
    return U, p, H


def live(S, F, G):
    """every array buffer alive at the second call of the cycle inside the unchanged loop, each counted once, by kind"""
    sv, dc = S.sv, S.sv.dc
    seen, hold, kinds, calls = set(), [], {}, [0]

    def walk(o, box):
        if isinstance(o, np.ndarray):
            while isinstance(o.base, np.ndarray):
                o = o.base
            if id(o) not in seen:
                seen.add(id(o)), hold.append(o)
                box[0] += o.nbytes
            return
        if o is None or isinstance(o, (bool, type, str, int, float)) or callable(o) and not hasattr(o, 'data') or type(o).__name__ == 'module' or id(o) in seen:
            return
        seen.add(id(o)), hold.append(o)
        box[1] += sys.getsizeof(o)
        if sp.issparse(o):
            for q in ('data', 'indices', 'indptr'):
                walk(getattr(o, q), box)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k, box), walk(v, box)
        elif isinstance(o, (list, tuple, set, frozenset)):
            for v in o:
                walk(v, box)
        elif hasattr(o, '__dict__'):
            for v in vars(o).values():
                walk(v, box)
        elif hasattr(o, '__slots__'):
            for k in o.__slots__:
                walk(getattr(o, k, None), box)

    def put(kind, *os):
        b = kinds.setdefault(kind, [0, 0])
        for o in os:
            walk(o, b)
    frozen = sv.cycle

    def spy(b, i=0):
        if i == 0:
            calls[0] += 1
            if calls[0] == 2:
                f = dict(sys._getframe(1).f_locals)
                for q in ('H', 'S', 'sv', 'log'):
                    f.pop(q, None)
                l0 = sv.lv[0]
                put('system: leaf roots and lists', l0.D, l0.cols), put('system: rows', l0.G), put('system: loads', dc.F, dc.G, dc.D0, dc.one, dc.diag)
                for l in sv.lv[1:]:
                    put('method: coarser roots', l.D), put('method: coarser lists', l.cols), put('method: coarser rows', l.G)
                for q in sv.patch:
                    for C, Y, parts in q:
                        put('method: patch blocks', Y), put('method: patch lists', C, parts)
                put('method: transfers', sv.P), put('method: tree', sv.Tt, sv.T0, sv.R), put('method: rows transposed', S.BT)
                put('report', S.aD, S.aB, S.aBT)
                put('method: loop blocks', f)
                put('left over', sv, S, dc)
        return frozen(b, i)
    sv.cycle = spy
    H = block_cg(S, F, G, limit=2, keep=False)[2]
    del sv.cycle
    g = lambda w: sum(v[0] for k, v in kinds.items() if k.startswith(w))
    # unchanged cells stored again on a coarser level
    again = sum(D.nbytes for a, l in zip(sv.lv[:-1], sv.lv[1:]) for c, D in zip(l.cells, l.D) if c in set(a.cells))
    return dict(kinds={k: dict(arrays=v[0], objects=v[1]) for k, v in kinds.items()}, method=g('method'), system=g('system'), report=g('report'), left_over=g('left over'),
                kept=g('method') + g('system'), unchanged_cells_stored_again=again, by_level=[dict(level=l.K, cells=len(l.cells), roots=sum(D.nbytes for D in l.D), patch_blocks=sum(Y.nbytes for _, Y, _ in q)) for l, q in zip(sv.lv, sv.patch)])


def main(cfg, p, L, out, h=1.0, m=3.0):
    t0 = time.time()
    rig = make(cfg, p, L, h, m)
    dc = Disc(rig)
    dc.assemble()
    lv = dc.leaves
    rec = dict(cfg=cfg, pose=p, L=L, h=h, m=m, gap=gap_of(cfg, L), off=rig.off.tolist(), d=rig.d.tolist(), regions=[[list(map(int, o)), int(n)] for o, n in zip(rig.o, rig.n)],
               unknowns=dc.n, rows=4 * len(lv), pieces=len(lv), pieces_by_level=[sum(l.k == k for l in lv) for k in range(L + 1)],
               cut_by_level=[sum(l.k == k and l.vol < l.h**3 * (1 - 1e-9) for l in lv) for k in range(L + 1)], smallest_share=min(l.vol / l.h**3 for l in lv))
    print(cfg, p, L, dc.n, rec['pieces_by_level'], rec['cut_by_level'], round(time.time() - t0), flush=True)
    sv = Solver(dc, lambda *a: None)
    S = Sys(sv)
    F, G = dc.F, dc.G
    rec['levels'], rec['last_level'] = sv.stats, sv.last
    rec['unknowns_by_solver_level'] = [(l.K, l.n, len(l.cells), l.G.shape[0]) for l in sv.lv]
    rec['ops'] = ops(S)
    rec['live'] = live(S, F, G)
    write(rec, out)
    _, _, H = cg45(S, F, G)
    rec.update(steps8=count(H, 'whole'), steps10=count(H, 'whole', 1e-10), steps_scaled8=count(H, 'scaled'), steps_run=len(H) - 1, history=H, rows_worst=max(x['rows'] for x in H), rows_end=H[-1]['rows'])
    print('steps', rec['steps8'], rec['steps10'], rec['steps_scaled8'], 'rows', rec['rows_worst'], round(time.time() - t0), flush=True)
    rec['least_value'] = [least_value(S, s) for s in (1, 2)]
    write(rec, out)
    rec['left_out'] = {}
    if cfg in ('a1', 'a2', 'b') and L in (1, 3, 5):
        for i in sorted({0, L - 1, L}):                             # finest region, the first region, the lattice
            keep, sv.patch[i] = sv.patch[i], []
            _, _, X = cg45(S, F, G)
            sv.patch[i] = keep
            rec['left_out'][str(sv.lv[i].K)] = dict(steps8=count(X, 'whole'), run=len(X) - 1, last=X[-1]['whole'])
        print('left out', rec['left_out'], flush=True)
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write(rec, out)
    print('done', [x['least'] for x in rec['least_value']], [x['top'] for x in rec['least_value']], rec['live']['kept'], rec['ops']['step_one_column'] / dc.n, round(rec['seconds']), rec['peak_bytes'] / 2**30, flush=True)


if __name__ == '__main__':
    a = sys.argv
    main(a[1], int(a[2]), int(a[3]), a[4], *map(float, a[5:7]))

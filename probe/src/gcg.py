"""the solver loop of seats/d1shape/d3.py, unchanged, with the graph start and read"""
import numpy as np
nr = np.linalg.norm
def loop(S, F, G, limit, Er=None, Ed=None, nD=1.0, start=None, read=None, pj=None, back=None, stop=1e-10, more=4):
    """the block loop of the solver, line for line, with the drag read at every step; ends 4 steps after the stop, at 1e-10 or at the limit"""
    sv = S.sv
    start, read, pj = start or sv.start, read or sv.treeT, pj or S.pj
    S.norms(F, G)
    U = start(G)
    Q = DQ = None
    H, why, hit, US = [], 'limit', None, None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = pj(read(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        if not np.isfinite(w) or w > 1e60:
            why = 'broke'
            break
        H.append([w, sc, rows, float(nr(Er(U, DU) - Ed) / nD) if Ed is not None else None])
        if w < 1e-8 and hit is None:
            hit, why, US = k, 'stopped', U
        if w < stop or k == limit or (hit is not None and k >= hit + more):
            break
        Z = sv.cycle(rr)
        if back is not None:
            Z = Z - back(pj(S.B @ Z))
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                q = DQ.T @ DZ
                Z = Z - Q @ q
                DZ = DZ - DQ @ q
        s = nr(DZ, axis=0)
        try:
            q, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except (np.linalg.LinAlgError, ValueError):
            why = 'broke' if hit is None else why
            break
        DQ = q
        U = U + Q @ (Q.T @ rr)
    if not H:
        return dict(steps=None, reason='broke', history=[]), U
    ks = next((k for k, h in enumerate(H) if h[1] < 1e-8), None)
    e = H[hit] if hit is not None else H[-1]
    R = dict(steps=hit, reason=why, steps10=next((k for k, h in enumerate(H) if h[0] < 1e-10), None), steps_scaled=ks, rows_start=H[0][2], rows1=H[min(1, len(H) - 1)][2], rows_stop=e[2], rows_worst=max(h[2] for h in H), floor=min(h[0] for h in H),
             run=len(H) - 1, drag_error=e[3], drag_error_scaled=H[ks][3] if ks is not None else None, history=[[float('%.3g' % x) if x is not None else None for x in h] for h in H])
    return R, (US if US is not None else U)

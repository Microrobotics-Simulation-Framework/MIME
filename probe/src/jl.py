"""jl.py: the loop of the by-face form, its lines unchanged"""
import numpy as np
from facemap import nr
TH = False
TOL, ROWS, RAUG = 1e-8, 1e-10, 100.0


def loop(S, Y, P, f, d, limit, tr, fn, past=2):
    """block CG with one old block; every correction and the field itself put back by face"""
    U = P.start(d)
    Q = KQ = None
    H, hit = [], None
    e0 = nr(S.Dx(U))
    for k in range(limit + 1):
        if k:
            U = U + P.T(P.res(d, U))
        DU = S.Dx(U)
        un = np.maximum(nr(DU), 1e-300)
        h = dict(err=(nr(DU - tr['DU']) / tr['size']).tolist())
        if not TH:
            E = -f.T @ U
            E = Y.D0 + E + E.T + DU.T @ DU
            h['drag'] = float(np.linalg.norm(E - tr['E']) / np.linalg.norm(tr['E']))
        rr = P.rest(f - S.Dty(DU))
        del DU
        left = P.res(d, U)
        rows = P.rows(left) / un
        h['whole'] = float((nr(rr) / fn).max())
        h['rows'] = rows.max()
        Z = S.cycle(rr)
        h['cycle_rows'] = float((P.rows((P.F @ Z, Y.Bm @ Z)) / un).max())
        Z = P.back(Z)
        t = (rr * Z).sum(0)
        h['neg'] = bool((t < 0).any())
        h['energy'] = float(np.hypot(np.sqrt(abs(t)) / un, nr(S.Dx(P.T(left))) / un).max())
        h['diag'] = float((nr(P.wk * rr) / un).max())
        H.append(h)
        if not np.isfinite(h['energy']):
            break
        if hit is None and h['energy'] < TOL and h['rows'] < ROWS and h['whole'] < TOL and not h['neg']:
            hit = k
        if k == limit or hit is not None and k >= hit + past:
            break
        if Q is not None:
            for _ in range(2):
                Z = Z - Q @ (KQ.T @ Z)
        DZ = S.Dx(Z)
        s = nr(DZ)
        try:
            KQ, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            break
        KQ = S.Dty(KQ)
        U = U + Q @ (Q.T @ rr)
    return U, H, hit, (e0 / tr['size']).tolist()

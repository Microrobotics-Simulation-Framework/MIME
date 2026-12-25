"""the loop of lean.py with the residual read against the force it balances"""
import numpy as np
from lean import tidy, nr, TOL, ROWS


def loop4(S, Y, P, f, d, limit=40, fn=None, both=False, truth=None, D0=None, hook=None):
    """lean.loop with one more reading and nothing else changed: `force`, the residual against the larger of the load and K u (as the rooms' runs already read it) beside `whole`, against the load alone. hit: all readings with `force`; h2: with `whole`. both: go on until both. Was: j2.loop: same start, put-back twice a step and three readings; no image of the whole system is formed. truth: (field, its size) for the true error at each step"""
    tidy()
    fn = nr(f) if fn is None else fn
    U = P.start(d)
    Q = KQ = None
    H, hit, hit2 = [], None, None
    for k in range(limit + 1):
        if k:
            U += P.T(P.res(d, U))
        rr, E = S.KE(U)
        ku = nr(rr)
        un = np.maximum(np.sqrt(np.diag(E)), 1e-300)
        h = dict()
        if truth is not None:
            h['err'] = (S.size(U - truth[0]) / truth[1]).tolist()
        if D0 is not None:
            c = f.T @ U
            h['E'] = D0 - c - c.T + E
        np.subtract(f, rr, rr)
        rr = P.rest(rr)
        left = P.res(d, U)
        t = nr(rr)
        h['whole'], h['force'] = float((t / fn).max()), float((t / np.maximum(fn, ku)).max())
        h['rows'] = float((P.rows(left) / un).max())
        Z = P.back(S.cycle(rr))
        t = np.einsum('ij,ij->j', rr, Z)
        h['neg'] = bool((t < 0).any())
        h['energy'] = float(np.hypot(np.sqrt(abs(t)) / un, S.size(P.T(left)) / un).max())
        h['diag'] = float((nr(P.wk * rr) / un).max())
        H.append(h)
        if hook is not None:
            hook('step %d' % k)
        if not np.isfinite(h['energy']):
            break
        ok = h['energy'] < TOL and h['rows'] < ROWS and not h['neg']
        if hit is None and ok and h['force'] < TOL:
            hit = k
        if hit2 is None and ok and h['whole'] < TOL:
            hit2 = k
        if k == limit or hit is not None and (hit2 is not None or not both):
            break
        del left
        if Q is not None:
            for _ in range(2):
                Z -= Q @ (KQ.T @ Z)
        Q = KQ = None
        R = S.tri(Z)
        t = nr(R)
        try:
            Z /= t
            Q = np.linalg.solve((R / t).T, Z.T).T
        except np.linalg.LinAlgError:
            break
        del Z
        KQ = S.KE(Q)[0]
        U += Q @ (Q.T @ rr)
        del rr
    return U, H, hit, hit2



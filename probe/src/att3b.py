"""python att3b.py NAME OUT: where the rows are lost when each correction is put back: the block step. Arms: fix (correction put
back), fixq (the new search block put back after it is made conjugate and normalised, its image recomputed), both."""
import json, sys
import numpy as np
from att3 import Case, brief
from loop import direct


def loop(c, mode, limit=45, stop=1e-10):
    S, sv, F, l = c.S, c.sv, c.dc.F, c.l
    put = lambda z: z - sv.tree(c.pj(c.B @ z))
    U = sv.start(c.dc.G)
    Q = DQ = None
    H = []
    for k in range(limit + 1):
        rr = F - S.K(U)
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        H.append(c.watch(U, p))
        if H[-1]['whole'] < stop or k == limit:
            break
        Z = sv.cycle(rr)
        if mode in ('fix', 'both'):
            Z = put(Z)
        DZ = l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z, DZ = Z - Q @ a, DZ - DQ @ a
        sc = np.linalg.norm(DZ, axis=0)
        q, r = np.linalg.qr(DZ / sc)
        H[-1]['cond_r'] = float(np.linalg.cond(r))
        Q = np.linalg.solve(r.T, (Z / sc).T).T
        DQ = q
        rowsq = lambda X: float((np.linalg.norm(c.pj(c.B @ X), axis=0)).max())
        H[-1]['rows_q'] = rowsq(Q)
        if mode in ('fixq', 'both'):
            Q = put(Q)
            DQ = l.Dx(Q)
            H[-1]['rows_q_after'] = rowsq(Q)
            H[-1]['conj'] = float(np.abs(DQ.T @ DQ - np.eye(DQ.shape[1])).max())
        dU = Q @ (Q.T @ rr)
        H[-1]['drow'] = float((np.linalg.norm(c.pj(c.B @ dU), axis=0) / c.gn).max())
        U = U + dU
    return H


if __name__ == '__main__':
    name, out = sys.argv[1:3]
    c = Case(name)
    Ud, pd, info = direct(c.S, c.dc.F, c.dc.G, lambda *a: None)
    c.ref(Ud)
    rec = dict(name=name, arms={})
    for m in ('fix', 'fixq', 'both'):
        H = rec['arms'][m] = loop(c, m)
        print('%-5s' % m, brief(H), '| largest cond of the block %.1e, rows of the block before %.1e after %.1e, conj %.1e, sum of update rows %.1e' % (
            max(h.get('cond_r', 0) for h in H), max(h.get('rows_q', 0) for h in H), max(h.get('rows_q_after', 0) for h in H),
            max(h.get('conj', 0) for h in H), sum(h.get('drow', 0) for h in H)), flush=True)
        json.dump(rec, open(out, 'w'), default=lambda o: o.item())

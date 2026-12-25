"""own.py OUTDIR SCENE...: a second truth that shares nothing with the first: the whole system dense, no normal equations.
Rows B U = G taken out by a QR of B' (columns scaled by energy), the rest solved by least squares on D itself (orthogonal factors, least singular value reported).
Compared: this, the refined reference, and the loop's answer."""
import json, os, sys, time
import numpy as np
import scipy.linalg as sl
import scene, levels, block, run
from disc import Disc
from levels import Solver
from slots import Plain, Slots
from gmap import Graph, ByRows, Settled
import graph as whole_rows
nr = lambda x: np.linalg.norm(x, axis=0)


def one(spec, out):
    t0 = time.time()
    c = run.get(spec)
    dc = Disc(scene.Scene(c))
    dc.assemble()
    sv = Solver(dc, lambda *x: None)
    P = Plain(sv)
    gs = whole_rows.Graph(dc, P.B)
    Uref, info, _ = block.reference(dc, P, sv.lv[0], dc.pj, dc.D0)
    st = Settled(ByRows(gs), P.Bx, P.BTx)
    truth = dict(Dx=P.Dx, DU=P.Dx(Uref))
    truth['size'] = nr(truth['DU'])
    U, H, hit, why = block.loop(P, st.T, st.read, st.M.pj, st.T, False, 60, None, lift=st.T, truth=truth, mend=True)
    n, m = dc.n, P.B.shape[0]
    a = 1 / np.sqrt(dc.diag)
    D = np.zeros((sum(len(x) for x in dc.D), n))
    r = 0
    for x, q in zip(dc.D, dc.cols):
        D[r:r + len(x), q] += x
        r += len(x)
    D *= a
    B = P.B.toarray() * a
    keep = np.setdiff1d(np.arange(m), 4 * np.array(gs.anchor))         # one mean row a joined set depends on the others
    Q, R = sl.qr(B[keep].T, mode='economic')
    y = Q @ sl.solve_triangular(R, P.G[keep], trans='T')
    # y lies in the rows' space; the rest in its complement, by Householder: apply the full Q through its factors
    (qr_, tau), _ = sl.qr(B[keep].T, mode='raw')
    k = len(keep)
    ormqr = sl.get_lapack_funcs('ormqr', (qr_,))
    X = ormqr('R', 'N', qr_, tau, D, lwork=64 * n)[0][:, k:]
    # load: minimise |D U|^2 - 2 F'U ; F = -D'L, so the least-squares right side is found from F by the same factors
    Fz = ormqr('L', 'T', qr_, tau, np.asfortranarray(a[:, None] * dc.F), lwork=64 * n)[0][k:]
    s0 = D @ y
    q, rr = sl.qr(X, mode='economic')
    sig = np.linalg.svd(rr, compute_uv=False)
    z = sl.solve_triangular(rr, sl.solve_triangular(rr, Fz, trans='T') - q.T @ s0)
    DV = X @ z + s0
    f = lambda x: float((nr(x) / truth['size']).max())
    rec = dict(spec=spec, n=n, leaves=len(dc.leaves), reference=info, loop=dict(stop=hit, own=float(H[-1]['err'].max())), least=float(sig[-1] / sig[0]), dense_against_reference=f(DV - truth['DU']),
               loop_against_dense=f(P.Dx(U) - DV), rows=float((nr(gs.pj(P.B @ (a[:, None] * y) - P.G)) / nr(P.G)).max()), seconds=time.time() - t0)
    json.dump(rec, open('%s/own_%s.json' % (out, spec.replace(':', '_').replace(';', '__')[:90]), 'w'))
    print(rec, flush=True)


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for q in sys.argv[2:]:
        try:
            one(q, sys.argv[1])
        except Exception as x:
            print(q, 'BROKE', type(x).__name__, x, flush=True)

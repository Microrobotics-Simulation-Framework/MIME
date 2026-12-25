"""block.py: the loop under test and the reference, both as in the frozen build (same lines), without its driver."""
import numpy as np
import scipy.sparse as sp
from loop import RAUG
nr = lambda x: np.linalg.norm(x, axis=0)
TOL, ROWS = 1e-8, 1e-10


def loop(S, start, read, pj, back=None, lean=False, limit=60, flat=None, lift=None, truth=None, spy=None, U=None, past=3, final=1e-10, mend=False):
    """block CG with one old block. back: Z <- Z - T(B Z) before Z is made conjugate. lift: the map that turns rows left into energy (measured beside, or part of the stop).
    Runs on `past` steps after all three readings are met (whole under `final` at the latest), so that nothing after a stop stays unseen."""
    F, G = S.F, S.G
    fn = np.sqrt(((F + RAUG * S.BTx(G))**2).sum(0) + (G**2).sum(0))
    gn = nr(G)
    U = start(G) if U is None else U
    Q = KQ = None
    H, hit, why = [], None, 'limit'
    for k in range(limit + 1):
        if mend and k:
            U = U + back(pj(G - S.Bx(U)))                              # the field's own rows put back too
        DU = S.Dx(U)
        un = nr(DU)
        E = -F.T @ U
        E = S.D0 + E + E.T + DU.T @ DU
        h = dict(E=E)
        if truth is not None:
            h['err'] = nr(truth['Dx'](U) - truth['DU']) / truth['size']
        rr = F - S.Dty(DU)
        del DU
        p = pj(read(rr))
        rr = rr - S.BTx(p)
        gB = G - S.Bx(U)
        gq = pj(gB)
        q = rr - S.BTx(pj(p) - p) + RAUG * S.BTx(gB)
        h.update(whole=float((np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / fn).max()), rows=float((nr(gq) / gn).max()))
        del q, gB
        H.append(h)
        if not np.isfinite(h['whole']):
            why = 'broke'
            break
        if spy is not None and k == 1:
            spy(dict(U=U, rr=rr, p=p, Q=Q, KQ=KQ, fn=fn, E=E))
        Z = S.cycle(rr)
        zr = pj(S.Bx(Z))
        h['cycle_rows'] = float((nr(zr) / gn).max())                   # rows one correction loses, before it is put back
        if back is not None:
            Z = Z - back(zr)
            h['back_rows'] = float((nr(pj(S.Bx(Z))) / gn).max()) if truth is not None else None      # measured only
        del zr
        h['rz'] = np.sqrt(np.maximum((rr * Z).sum(0), 0)) / un
        h['lift'] = nr(S.Dx(lift(gq))) / un if lift is not None else 0 * un
        h['energy'] = float(np.hypot(h['rz'], h['lift']).max())
        if hit is None and h['whole'] < TOL and h['rows'] < ROWS and h['energy'] < TOL:
            hit, why = k, 'stopped'
        if k == limit or (hit is not None and k >= hit + past) or h['whole'] < final and h['energy'] < final:
            break
        if flat and hit is None and k - int(np.argmin([x['whole'] for x in H])) >= flat:
            why = 'flat'
            break
        if lean and Q is not None:
            for _ in range(2):
                Z = Z - Q @ (KQ.T @ Z)
        DZ = S.Dx(Z)
        if Q is not None and not lean:
            for _ in range(2):
                c = KQ.T @ DZ
                Z = Z - Q @ c
                DZ = DZ - KQ @ c
        s = nr(DZ)
        try:
            KQ, r = np.linalg.qr(DZ / s)                               # KQ holds D Q; lean: turned into K Q, as long as the unknowns
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            why = 'broke'
            break
        del Z, DZ
        if lean:
            KQ = S.Dty(KQ)
        c = Q.T @ rr
        h['step'] = nr(c) / un
        U = U + Q @ c
    return U, H, hit, why


def reference(dc, S, l, pj, D0, O=None):
    import corr, ref
    i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)])
    j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)])
    D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n))
    D.eliminate_zeros()
    C = corr.Corr(D, S.B, l)
    Y = ref.System(D, S.B, dc.F, dc.G, D0, dc.one)
    if O is not None and O.shape[1] > 1:                              # mine: one constant a joined set taken out, not one for all
        from dd import Proj
        each = [Proj(o) for o in O.T]

        def out(x):
            for q in each:
                x = q(x)
            return x
        Y.pj = out
    U, P, h = Y.refine(C, 25)
    C.free()
    return U.f(), dict(ru=h[-1]['ru'], rp=h[-1]['rp'], last_change=h[-1]['dE'], rounds=len(h) - 1, last_step=h[-2].get('step')), np.array(h[-1]['D'])

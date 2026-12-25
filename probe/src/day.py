"""day.py: the everyday solver (block of one, levels with patches on the one store, rows put back by face) at the scorer's loads; stops by its own three readings. Memory counted in vectors of the unknowns."""
import time, resource, numpy as np
nr = lambda x: np.linalg.norm(x, axis=0)
TOL, ROWS = 1e-8, 1e-10


def one(S, Y, P, A, f, limit=80):
    d = (np.zeros((len(Y.pi), 1)), np.zeros((3 * Y.nl, 1))); U = np.zeros_like(f); Q = KQ = None; H = []
    for k in range(limit + 1):
        if k: U = U + P.T(P.res(d, U))
        DU = S.Dx(U); un = np.maximum(nr(DU), 1e-300); rr = P.rest(f - S.Dty(DU)); left = P.res(d, U); rows = float((P.rows(left) / un).max()); Z = P.back(S.cycle(rr)); t = (rr * Z).sum(0); fn = np.maximum(nr(f), 1e-300); whole = float((nr(rr) / fn).max()); e = float(np.hypot(np.sqrt(abs(t)) / un, nr(S.Dx(P.T(left))) / un).max()) if k else 9.; H.append(e)
        if not np.isfinite(e): return U, None, H
        if k and e < TOL and rows < ROWS and whole < TOL and (t >= 0).all(): return U, k, H
        if Q is not None:
            for _ in (0, 1): Z = Z - Q @ (KQ.T @ Z)
        DZ = S.Dx(Z); s = nr(DZ); Q = Z / s; KQ = S.Dty(DZ / s); U = U + Q @ (Q.T @ rr)
    return U, None, H


def run(rig, loads, tag):
    from wdisc import WDisc
    from facemap import FaceMap
    from wslots import Slots
    t0 = time.time(); Y = WDisc(rig); Y.assemble(); t1 = time.time(); A = Y.sparse_root(); F, vol = loads(Y, A); P = FaceMap(Y); S = Slots(Y, 'long')
    S.lv_M = None
    for v in S.lv: v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
    S.T0 = S.last_rows = S.rowid = S.rowblk = None; by = lambda x: int(sum(b.nbytes for b in x)); o = dict(t_system=t1 - t0, t_build=time.time() - t0, t_form=time.time() - t1, peak_build=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, n=Y.n, leaves=Y.nl)
    b = dict(roots=by(R.a for R in S.roots if R is not None), lists=by(S.cols), patches=sum(by(q[2].a for q in v.patches) for v in S.lv) + S.last.a.nbytes, patch_lists=sum(by(q[0] for q in v.patches) + by(q[1] for q in v.patches) for v in S.lv), transfers=sum(by(m[3] for m in v.M if m[4]) + by(m[2] for m in v.M if m[4]) + v.P2.data.nbytes + v.P2.indices.nbytes + v.P2.indptr.nbytes for v in S.lv), **P.bytes_kept()); o['mem'] = sum(b.values()) / 8 / Y.n
    X, st, last = [], [], []; t2 = time.time()
    for j in range(F.shape[1]): x, k, H = one(S, Y, P, A, F[:, [j]]); X.append(x); st.append(k); last.append(H[-1])
    o.update(steps=st, last=last, t_solve=time.time() - t2, verdict='given' if None not in st else 'no stop', why=[] if None not in st else ['no stop']); return np.hstack(X), o

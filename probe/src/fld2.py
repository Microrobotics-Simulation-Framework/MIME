"""fld2.py OUT: second 3-D code, the leaf system unchanged, a slab with one square hole (or a slit through the whole width); a unit flux is sent through; the velocity beyond the mouth.
args: OUT kind(hole|slit) T widths levels"""
import sys, json, time, numpy as np, scipy.sparse as sp
import boxrig, corr, space
from geom import near_far
from disc import bern
from dd import DD, mv
from levels import leaf_level
from wdisc import WDisc
from facemap import FaceMap, nr
from grid3 import grid, table, boxes_of, SLABS


def solve(Y, P, A, lev, y, m, rounds=40):
    """direct solve, one row a forest cut, residuals in double-double"""
    fo = P.fo; Zt = fo.Z.T.tocsr(); q = 1 / np.sqrt(P.cap[fo.t]); C = corr.Corr(A, sp.vstack([sp.diags(q) @ (fo.Z @ Y.F), Y.Bm]).tocsr(), lev); At, Ft = A.T.tocsr(), Y.F.T.tocsr(); C.Z = []; U, s, pm, h = DD(np.zeros((Y.n, 1))), DD(np.zeros((len(q), 1))), DD(np.zeros((3 * Y.nl, 1))), []
    for it in range(rounds):
        r = DD(np.zeros((Y.n, 1))) - mv(At, mv(A, U)) - mv(Ft, mv(Zt, s)) - mv(Y.Bmt, pm); c = mv(fo.Z, DD(y) - mv(Y.F, U)); g = DD(m) - mv(Y.Bm, U); du, dp = C(r.f(), np.concatenate([q[:, None] * c.f(), g.f()])); U, s, pm = U + DD(du), s + DD(q[:, None] * dp[:len(q)]), pm + DD(dp[len(q):]); h.append(float((nr(A @ du) / nr(A @ U.f())).max()))
        if not np.isfinite(h[-1]) or it > 3 and (h[-1] < 1e-18 or it > 14 and min(h[-10:]) > .3 * min(h[:-10])): break
    C.free(); return U.f()[:, 0], h


def main():
    out, kind, T = sys.argv[1], sys.argv[2], float(sys.argv[3]); RES = []
    for w in map(float, sys.argv[4].split(',')):
        for L in map(int, sys.argv[5].split(',')):
            t0 = time.time(); rec = dict(code=2, kind=kind, T=T, w=w, L=L)
            try:
                rig = boxrig.BoxRig(SLABS(kind, w, T), L, boxes_of(w, T, L, np.full(3, -8.))); Y = WDisc(rig, 'wet'); Y.assemble(); P = FaceMap(Y); x = np.array([l.x0[0] + .5 * l.h for l in Y.leaves]); vol = np.array([l.vol for l in Y.leaves]); i, j = np.nonzero((x < -1) & (vol > .01))[0][0], np.nonzero((x > 1) & (vol > .01))[0][-1]; y, m = np.zeros((len(Y.pi), 1)), np.zeros((3 * Y.nl, 1))
                for p, v in P.fo.way(i, j): y[p, 0] += v
                A = Y.sparse_root(); U, h = solve(Y, P, A, leaf_level(Y), y, m); X, W = grid(w, T, kind); V = np.full(X.shape, np.nan)
                for n, lf in enumerate(Y.leaves):
                    k = np.flatnonzero(((X >= lf.x0) & (X < lf.x0 + lf.h)).all(1))
                    if not len(k): continue
                    q, E = Y.sp.local(n); t = (X[k] - lf.a) / lf.l; f = space.tens([bern(t[:, d], 2)[0] for d in range(3)]) @ E; w_ = rig.fields(X[k])[0]
                    for c in range(3): V[k, c] = w_ * (f @ U[3 * q + c])
                rec.update(leaves=Y.nl, n=int(Y.n), energy=float(nr((A @ U)[:, None])[0]**2), last=h[-1], its=len(h), lost=int(np.isnan(V).any(1).sum()), cells=table(X, W, np.nan_to_num(V)))
            except Exception as e:
                import traceback; rec['fail'] = traceback.format_exc()[-400:]
            rec['s'] = time.time() - t0; RES.append(rec); json.dump(RES, open(out, 'w')); print({k: v for k, v in rec.items() if k != 'cells'}, flush=True)
            for k in ('0,0,0', '1,0,0', '2,0,0', '1,1,0'): print('   cell', k, rec.get('cells', {}).get(k), flush=True)


main()

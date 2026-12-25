"""fld1.py OUT: first 3-D code, the leaf system unchanged, a slab with one square hole (or a slit through the whole width); a unit flux is sent through; the velocity beyond the mouth.
args: OUT kind(hole|slit) T widths levels"""
import sys, json, time, numpy as np
from numba import njit
import scenes, bx, lf, fd, faces, jmap, maps, fref
from fd import phis
from bx import scal
from grid3 import grid, table, boxes_of, SLABS, LO, HI
nr = np.linalg.norm


@njit(cache=False)
def values(P, x0, h, C, R, lk, ownp, e, a, l, z, deg, N, phi):
    m = len(P); X = np.empty((m, 27)); S = np.empty(27); G = np.empty((27, 3)); e1 = np.empty(3); e2 = np.empty(3)
    for i in range(m):
        p1, d1, p2, d2 = phis(P[i], C, R, phi, e1, e2); scal(P[i], x0, h, ownp, e, a, l, z, deg, N, S, G); X[i] = S / (1 + lk * (p1 + p2))
    return X


def main():
    out, kind, T = sys.argv[1], sys.argv[2], float(sys.argv[3]); RES = []
    for w in map(float, sys.argv[4].split(',')):
        for L in map(int, sys.argv[5].split(',')):
            t0 = time.time(); rec = dict(code=1, kind=kind, T=T, w=w, L=L)
            try:
                org = np.full(3, -3.); B = [((0, 0, 0), (6, 6, 6))] + [(tuple(2 * q for q in o), (2 * M,) * 3) for o, M in boxes_of(w, T, L, org)]
                c = dict(org=org, h=1., boxes=B, C=np.zeros(3), R=np.concatenate([[1., 0.], LO, HI, np.array(SLABS(kind, w, T), float).ravel()])); S = scenes.Room(**c); d = np.array([0., 0., 1.]); Lf = bx.BLeaf(S, d, lf.Leaf(S, d), 'box', 'parts', 'block'); nl = len(S.leaf); K = Lf.D[:Lf.nk].tocsr(); sy = faces.Faces(S, Lf, *faces.from_sparse(K, nl)); cap = maps.Map.capacity(sy)
                x = np.array([(S.org + S.h0 / 2.**k * (np.array(q) + .5))[0] for k, q in S.leaf]); v = S.piv[:, 0]; raw = np.zeros((nl, 1)); i, j = np.flatnonzero((x < -1) & (v > .01 * v.max()))[0], np.flatnonzero((x > 1) & (v > .01 * v.max()))[-1]; raw[i, 0], raw[j, 0] = 1., -1.; psi, left, sets = jmap.routed(sy, cap, raw); F, gm = np.zeros((Lf.n, 1)), np.zeros((3 * nl, 1))
                U, DU, E, info, C = fref.answer(sy, K, F, psi, gm, np.zeros((1, 1)), True, np.where(sy.own, 0., sy.di), cap); C.free(); X, W = grid(w, T, kind); V = np.full(X.shape, np.nan); Z, hk, og, Cc, R, lk, gx, gw, hx, hw, qx, qw, ownp, ee, a_, l_, z, deg, N, refd, rows, phi = Lf.arg; full = (Lf.Gact @ U[:, 0]).reshape(nl, 27, 3)
                for n in range(nl):
                    x0 = og + hk[n] * Z[n]; k = np.flatnonzero(((X >= x0) & (X < x0 + hk[n])).all(1))
                    if len(k): V[k] = values(X[k], x0, hk[n], Cc, R, lk, ownp[n], ee[n], a_[n], l_[n], z[n], deg[n], N[n], phi) @ full[n]
                rec.update(leaves=nl, n=int(Lf.n), energy=float(E[0, 0]), last=info['last'], lost=int(np.isnan(V).any(1).sum()), cells=table(X, W, np.nan_to_num(V)))
            except Exception as e:
                import traceback; rec['fail'] = traceback.format_exc()[-400:]
            rec['s'] = time.time() - t0; RES.append(rec); json.dump(RES, open(out, 'w')); print({k: v for k, v in rec.items() if k != 'cells'}, flush=True)
            for k in ('0,0,0', '1,0,0', '2,0,0', '1,1,0'): print('   cell', k, rec.get('cells', {}).get(k), flush=True)


main()

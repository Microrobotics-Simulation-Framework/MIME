"""Bare capped rod in a closed round tube, axisymmetric: axial motion and spin. Q3 velocity, Q2 pressure, grid graded to the rod's edges.
python refaxi.py OUT rc below rod above  (lengths: fluid below the rod, rod, fluid above)"""
import json, math, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from ref2d import basis, graded


def solve(rc, a, l, b, n, m):
    r = np.concatenate([graded(0, rc, 0, 1, n, m=m), graded(rc, 1, 1, 0, n, m=2 * m)[1:]])
    z = np.concatenate([graded(-a, 0, 0, 1, n, m=m), graded(0, l, 1, 1, n, m=2 * m)[1:], graded(l, l + b, 1, 0, n, m=m)[1:]])
    nr, nz = len(r) - 1, len(z) - 1
    gx, gw = np.polynomial.legendre.leggauss(6)
    gx, gw = (gx + 1) / 2, gw / 2
    B3, D3 = basis(3, gx)
    B2, _ = basis(2, gx)
    A3, A2 = 3 * nz + 1, 2 * nz + 1
    NU, NP = (3 * nr + 1) * A3, (2 * nr + 1) * A2
    I, J, V, IB, JB, VB, VS, IS, JS = ([] for _ in range(9))
    seen, wp = np.zeros(NU, bool), np.zeros(NP, bool)
    for i in range(nr):
        for j in range(nz):
            if r[i + 1] <= rc + 1e-12 and z[j] >= -1e-12 and z[j + 1] <= l + 1e-12:
                continue
            hr, hz = r[i + 1] - r[i], z[j + 1] - z[j]
            R = (r[i] + hr * gx)[:, None] * np.ones(6)
            W = (2 * math.pi * R * np.outer(gw, gw) * hr * hz).ravel()
            R = R.ravel()[:, None]
            f = np.einsum('qi,pj->qpij', B3, B3).reshape(36, 16)
            fr = np.einsum('qi,pj->qpij', D3, B3).reshape(36, 16) / hr
            fz = np.einsum('qi,pj->qpij', B3, D3).reshape(36, 16) / hz
            P = np.einsum('qi,pj->qpij', B2, B2).reshape(36, 9)
            nu = np.array([(3 * i + p) * A3 + 3 * j + q for p in range(4) for q in range(4)])
            npp = np.array([(2 * i + p) * A2 + 2 * j + q for p in range(3) for q in range(3)])
            seen[nu], wp[npp] = True, True
            w = W[:, None]
            rr, zz, rz = fr.T @ (w * fr), fz.T @ (w * fz), fr.T @ (w * fz)
            K = np.zeros((32, 32))
            K[:16, :16] = 2 * rr + 2 * (f / R).T @ (w * f / R) + zz
            K[16:, 16:] = 2 * zz + rr
            K[:16, 16:] = rz.T
            K[16:, :16] = rz
            g = np.concatenate([nu, nu + NU])
            I.append(np.repeat(g, 32)), J.append(np.tile(g, 32)), V.append(K.ravel())
            IB.append(np.repeat(npp, 32)), JB.append(np.tile(g, 9))
            VB.append(np.concatenate([P.T @ (w * (fr + f / R)), P.T @ (w * fz)], 1).ravel())
            e = fr - f / R                                            # swirl: r d(v/r)/dr
            IS.append(np.repeat(nu, 16)), JS.append(np.tile(nu, 16)), VS.append((e.T @ (w * e) + zz).ravel())
    c = np.concatenate
    K = sp.csr_matrix((c(V), (c(I), c(J))), (2 * NU, 2 * NU))
    S = sp.csr_matrix((c(VS), (c(IS), c(JS))), (NU, NU))
    B = sp.csr_matrix((c(VB), (c(IB), c(JB))), (NP, 2 * NU))
    line = lambda x: np.concatenate([x[:-1, None] + np.diff(x)[:, None] * np.array([0, 1 / 3, 2 / 3])]).ravel().tolist() + [x[-1]]
    R, Z = [q.ravel() for q in np.meshgrid(line(r), line(z), indexing='ij')]
    e = 1e-10
    body = (R <= rc + e) & (Z >= -e) & (Z <= l + e)
    wall = (R > 1 - e) | (Z < -a + e) | (Z > l + b - e)
    fix = body | wall | ~seen
    ax = R < e
    fr_ = np.nonzero(np.concatenate([~fix & ~ax, ~fix]))[0]
    ip = np.nonzero(wp)[0][1:]
    g = np.concatenate([np.zeros(NU), body * 1.0])
    M = sp.bmat([[K[fr_][:, fr_], B[ip][:, fr_].T], [B[ip][:, fr_], None]], format='csc')
    x = splu(M).solve(-np.concatenate([(K @ g)[fr_], (B @ g)[ip]]))
    u = g.copy()
    u[fr_] += x[:len(fr_)]
    v = body * R / rc
    fs = np.nonzero(~fix & ~ax)[0]
    q = v.copy()
    q[fs] += splu(S[fs][:, fs].tocsc()).solve(-(S @ v)[fs])
    return float(u @ (K @ u)), float(q @ (S @ q)), len(fr_)


if __name__ == '__main__':
    p = [float(v) for v in sys.argv[2:6]]
    out = []
    for n, m in ((4, 3), (7, 5), (10, 7)):
        out.append(solve(*p, n, m))
        print(n, m, out[-1], flush=True)
    json.dump(dict(p=p, axial=out[-1][0], spin=out[-1][1], own=[abs(out[-1][k] / out[-2][k] - 1) for k in (0, 1)]), open(sys.argv[1], 'w'))

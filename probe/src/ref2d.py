"""Cross-section reference: plane Stokes flow and axial flow between a rod with straight fins and a round tube, per unit length.
Q3 velocity, Q2 pressure on a grid in (ln r, angle) graded to the fin's corners. python ref2d.py OUT rc rf nf dl"""
import json, math, sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


def basis(n, t):
    x = np.linspace(0, 1, n + 1)
    V, D = np.ones((len(t), n + 1)), np.zeros((len(t), n + 1))
    for i in range(n + 1):
        for j in range(n + 1):
            if j != i:
                D[:, i] = (D[:, i] * (t - x[j]) + V[:, i]) / (x[i] - x[j])
                V[:, i] *= (t - x[j]) / (x[i] - x[j])
    return V, D


def graded(a, b, ga, gb, n, q=0.3, m=3):
    """grid lines of [a, b], n geometric layers at an end that is a corner, m equal cells between."""
    t = [0.0] + ([q**k * .4 for k in range(n, 0, -1)] if ga else [])
    e = [1.0] + ([1 - q**k * .4 for k in range(n, 0, -1)] if gb else [])
    lo, hi = t[-1], e[-1]
    mid = np.linspace(lo, hi, m + 1)[1:-1]
    return a + (b - a) * np.array(t + list(mid) + e[::-1])


def solve(rc, rf, nf, dl, n, m):
    pi = math.pi
    if nf:
        s = np.concatenate([graded(math.log(rc), math.log(rf), 0, 1, n, m=m), graded(math.log(rf), 0, 1, 0, n, m=m)[1:]])
        th = []
        for i in range(nf):
            c, c1 = 2 * pi * i / nf, 2 * pi * (i + 1) / nf
            th += list(graded(c - dl, c + dl, 1, 1, n, m=2)[:-1]) + list(graded(c + dl, c1 - dl, 1, 1, n, m=3 * m)[:-1])
        th = np.array(th + [2 * pi - dl])
    else:
        s, th = np.linspace(math.log(rc), 0, 4 * m + 1), np.linspace(0, 2 * pi, 6 * m + 1)
    ns, nt = len(s) - 1, len(th) - 1
    gx, gw = np.polynomial.legendre.leggauss(6)
    gx, gw = (gx + 1) / 2, gw / 2
    B3, D3 = basis(3, gx)
    B2, _ = basis(2, gx)
    NU, NP = (3 * ns + 1) * 3 * nt, (2 * ns + 1) * 2 * nt
    I, J, V, IB, JB, VB = [], [], [], [], [], []
    Lap = ([], [], [])
    seen, wet_p = np.zeros(NU, bool), np.zeros(NP, bool)
    for a in range(ns):
        for b in range(nt):
            if nf and s[a + 1] <= math.log(rf) + 1e-12:
                tm = (th[b] + th[b + 1]) / 2
                if any(abs((tm - 2 * pi * i / nf + pi) % (2 * pi) - pi) < dl for i in range(nf)):
                    continue
            hs, ht = s[a + 1] - s[a], th[b + 1] - th[b]
            r = np.exp(s[a] + hs * gx)[:, None] * np.ones(6)
            t = np.ones(6)[:, None] * (th[b] + ht * gx)
            W = np.outer(gw, gw) * hs * ht * r * r
            f = np.einsum('qi,pj->qpij', B3, B3).reshape(36, 16)
            fs = np.einsum('qi,pj->qpij', D3, B3).reshape(36, 16) / hs
            ft = np.einsum('qi,pj->qpij', B3, D3).reshape(36, 16) / ht
            r, t, W = r.ravel()[:, None], t.ravel()[:, None], W.ravel()
            gx_ = (np.cos(t) * fs - np.sin(t) * ft) / r
            gy_ = (np.sin(t) * fs + np.cos(t) * ft) / r
            P = np.einsum('qi,pj->qpij', B2, B2).reshape(36, 9)
            nu = np.array([(3 * a + i) * 3 * nt + (3 * b + j) % (3 * nt) for i in range(4) for j in range(4)])
            npp = np.array([(2 * a + i) * 2 * nt + (2 * b + j) % (2 * nt) for i in range(3) for j in range(3)])
            seen[nu], wet_p[npp] = True, True
            w = W[:, None]
            xx, yy, xy = gx_.T @ (w * gx_), gy_.T @ (w * gy_), gx_.T @ (w * gy_)
            K = np.zeros((32, 32))
            K[:16, :16] = 2 * xx + yy
            K[16:, 16:] = 2 * yy + xx
            K[:16, 16:] = xy.T                                        # (dy u)(dx v)
            K[16:, :16] = xy
            g = np.concatenate([nu, nu + NU])
            I.append(np.repeat(g, 32)), J.append(np.tile(g, 32)), V.append(K.ravel())
            Lap[0].append(np.repeat(nu, 16)), Lap[1].append(np.tile(nu, 16)), Lap[2].append((xx + yy).ravel())
            Bm = np.concatenate([P.T @ (w * gx_), P.T @ (w * gy_)], 1)
            IB.append(np.repeat(npp, 32)), JB.append(np.tile(g, 9)), VB.append(Bm.ravel())
    c = np.concatenate
    K = sp.csr_matrix((c(V), (c(I), c(J))), (2 * NU, 2 * NU))
    A = sp.csr_matrix((c(Lap[2]), (c(Lap[0]), c(Lap[1]))), (NU, NU))
    B = sp.csr_matrix((c(VB), (c(IB), c(JB))), (NP, 2 * NU))
    S = np.array([s[i // 3] + (s[i // 3 + 1] - s[i // 3]) * (i % 3) / 3 if i < 3 * ns else 0.0 for i in range(3 * ns + 1)])
    T = np.array([th[j // 3] + (th[j // 3 + 1] - th[j // 3]) * (j % 3) / 3 for j in range(3 * nt)])
    R_, T_ = [q.ravel() for q in np.meshgrid(np.exp(S), T, indexing='ij')]
    X, Y = R_ * np.cos(T_), R_ * np.sin(T_)
    tube = np.arange(NU) >= 3 * ns * 3 * nt
    body = R_ < rc * (1 + 1e-12)
    if nf:
        for i in range(nf):
            body |= (R_ < rf * (1 + 1e-12)) & (abs((T_ - 2 * pi * i / nf + pi) % (2 * pi) - pi) < dl * (1 + 1e-9))
    fix = tube | body | ~seen
    ls = rf if nf else rc
    # x, y, spin
    g = np.zeros((2 * NU, 3))
    g[:NU, 0], g[NU:, 1] = body, body
    g[:NU, 2], g[NU:, 2] = -Y * body / ls, X * body / ls
    fr = np.nonzero(~np.tile(fix, 2))[0]
    ip = np.nonzero(wet_p)[0][1:]
    M = sp.bmat([[K[fr][:, fr], B[ip][:, fr].T], [B[ip][:, fr], None]], format='csc')
    z = splu(M).solve(-np.concatenate([(K @ g)[fr], (B @ g)[ip]]))
    u = g.copy()
    u[fr] += z[:len(fr)]
    E = u.T @ (K @ u)
    w = body.astype(float)
    fz = np.nonzero(~fix)[0]
    w[fz] += splu(A[fz][:, fz].tocsc()).solve(-(A @ w)[fz])
    O = np.zeros((4, 4))
    q = [0, 1, 3]
    O[np.ix_(q, q)] = E
    O[2, 2] = w @ (A @ w)
    return O, len(fr)


if __name__ == '__main__':
    rc, rf, nf, dl = float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    out = []
    for n, m in ((4, 2), (7, 3), (10, 4)):
        O, N = solve(rc, rf, nf, dl, n, m)
        out.append(dict(layers=n, cells=m, unknowns=N, R=O.tolist()))
        print(n, m, N, np.round(np.diag(O), 6), O[1, 3], flush=True)
    a, b = np.array(out[-1]['R']), np.array(out[-2]['R'])
    ex = None
    if nf == 0:
        # concentric: axial 2 pi/ln(1/rc); spin 4 pi /(1 - rc^2); cross flow 4 pi/(ln(1/k) - (1-k^2)/(1+k^2))
        k = rc
        ex = [4 * math.pi / (math.log(1 / k) - (1 - k * k) / (1 + k * k))] * 2 + [2 * math.pi / math.log(1 / k), 4 * math.pi / (1 - k * k)]
        print('closed form', ex, np.diag(a) / ex - 1)
    json.dump(dict(rc=rc, rf=rf, nf=nf, dl=dl, levels=out, own_change=(abs(a - b).max() / abs(a).max()), closed=ex), open(sys.argv[1], 'w'), indent=1)

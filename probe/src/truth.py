"""The answer of the system as stored: refinement with residuals in double-double; rows W (F u - psi) = 0 and Bm u = gm, energy |A u|^2 / 2 - f u."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sl
from dd import DD, mv


def factor(sy, mp):
    """saddle matrix with the rows taken a cut (exact combinations of the volume rows); mp: a 'cut' map"""
    C = sp.vstack([sp.diags(mp.q) @ (mp.Z @ sy.F), sy.Bm]).tocsr()
    k = np.nonzero(sy.diag > 0)[0]
    d = np.sqrt(sy.di[k])
    A = sy.A[:, k] @ sp.diags(d)
    C = C[:, k] @ sp.diags(d)
    M = sp.bmat([[(A.T @ A), C.T], [C, None]]).tocsc()
    lu = sl.splu(M, diag_pivot_thresh=1.0)
    n = len(k)

    def solve(r, g):
        x = lu.solve(np.concatenate([d[:, None] * r[k], g]))
        u = np.zeros((sy.n, r.shape[1]))
        u[k] = d[:, None] * x[:n]
        return u, x[n:]
    return solve


def answer(sy, mp, f, psi, gm, rounds=40, solve=None):
    nr = np.linalg.norm
    solve = solve or factor(sy, mp)
    nt = len(mp.q)
    U = DD(np.zeros_like(f))
    s, pm = DD(np.zeros((nt, f.shape[1]))), DD(np.zeros_like(gm))
    ZT = mp.ZT
    h = []
    for it in range(rounds):
        V = mv(sy.A, U)
        jump = mv(ZT, s)
        r = DD(f) - mv(sy.AT, V) - mv(sy.FT, jump) - mv(sy.BmT, pm)
        c = mv(mp.Z, DD(psi) - mv(sy.F, U))
        g = DD(gm) - mv(sy.Bm, U)
        du, dp = solve(r.f(), np.concatenate([mp.q[:, None] * c.f(), g.f()]))
        U = U + DD(du)
        # s in units of the cut rows
        s = s + DD(mp.q[:, None] * dp[:nt])
        pm = pm + DD(dp[nt:])
        h.append(float((nr(sy.A @ du, axis=0) / nr(sy.A @ U.f(), axis=0)).max()))
        if not np.isfinite(h[-1]) or it > 3 and (h[-1] < 1e-20 or it > 8 and min(h[-4:]) > .3 * min(h[:-4])):
            break
    # rows a cut, over the strength of the cut, against the energy
    c = mv(mp.Z, DD(psi) - mv(sy.F, U)).f()
    return U.f(), dict(last=h[-1], best=min(h), rounds=len(h), rows=float((abs(mp.q[:, None] * c).max(0) / nr(sy.A @ U.f(), axis=0)).max()))

"""1-D model of lattice levels that enter and leave under a moving datum.
Periodic line [0,1), N coarse cells.  Unknown u(x).  Step: minimise
  rho/(2 dt) |u - u_old|^2 + mu/2 |u'|^2 - (f, u)   subject to  mean rows per cell (parent) and per child (split cells).
Functions a cell: two hats (shared), bubble, and the two a split adds: mid hat, signed child-bubble pair.
theta[c] in [0,1] is the strength of cell c's split.  numpy only."""
import numpy as np

GP, GW = np.polynomial.legendre.leggauss(8)


def loc(xi):
    L = xi < 0.5
    eta = np.where(L, 2 * xi, 2 * xi - 1)
    sg = np.where(L, 1.0, -1.0)
    v = np.array([1 - xi, xi, 4 * xi * (1 - xi), np.where(L, 2 * xi, 2 - 2 * xi), sg * 4 * eta * (1 - eta)])
    d = np.array([-np.ones_like(xi), np.ones_like(xi), 4 - 8 * xi, np.where(L, 2.0, -2.0), sg * (4 - 8 * eta) * 2])
    return v, d


class Line:
    def __init__(s, N, wall=None, comp='plain'):
        """wall: None, or x_w: only x < x_w is wet in the cell that holds x_w (a free end is NOT modelled: the line stays
        periodic, the cell's energy, mass and rows are integrated over its wet part only: a cut cell with a sliver).
        comp: 'plain' = mid hat and signed bubbles; 'orth' = the same made energy-orthogonal to the cell's bubble."""
        s.N, s.H = N, 1.0 / N
        n = s.n = 4 * N
        s.K = np.zeros((n, n)); s.M = np.zeros((n, n)); s.Bp = np.zeros((N, n)); s.Bd = np.zeros((N, n))
        X, W, V, C, SG = [], [], [], [], []
        s.wetlen = np.zeros((N, 2))
        for c in range(N):
            a = c * s.H
            idx = [c, (c + 1) % N, N + c, 2 * N + c, 3 * N + c]
            for half, sg in ((0, 1.0), (1, -1.0)):
                lo, hi = a + half * s.H / 2, a + (half + 1) * s.H / 2
                if wall is not None and a <= wall < a + s.H:
                    hi = min(hi, wall)
                    if hi <= lo:
                        continue
                s.wetlen[c, half] = hi - lo
                x = 0.5 * (hi - lo) * GP + 0.5 * (hi + lo); w = 0.5 * (hi - lo) * GW
                v, d = loc((x - a) / s.H); d = d / s.H
                for i in range(5):
                    s.Bp[c, idx[i]] += w @ v[i]; s.Bd[c, idx[i]] += sg * (w @ v[i])
                    for j in range(5):
                        s.K[idx[i], idx[j]] += np.sum(w * d[i] * d[j]); s.M[idx[i], idx[j]] += np.sum(w * v[i] * v[j])
                Vf = np.zeros((n, len(x)))
                for i in range(5):
                    Vf[idx[i]] += v[i]
                X.append(x); W.append(w); V.append(Vf); C.append(np.full(len(x), c)); SG.append(np.full(len(x), sg))
        s.x, s.w, s.V, s.pc, s.ps = np.concatenate(X), np.concatenate(W), np.hstack(V), np.concatenate(C), np.concatenate(SG)
        s.T = np.eye(n)
        if comp == 'orth':
            for c in range(N):
                b = N + c
                for j in (2 * N + c, 3 * N + c):
                    s.T[b, j] = -s.K[b, j] / s.K[b, b]
            s.K = s.T.T @ s.K @ s.T; s.M = s.T.T @ s.M @ s.T; s.Bp = s.Bp @ s.T; s.Bd = s.Bd @ s.T; s.V = s.T.T @ s.V

    def per(s, x, X):
        return (x - X + 0.5) % 1.0 - 0.5

    widths = (0.04, 0.1, 0.07)

    def data(s, X):
        wf, wg, wp = s.widths
        r = s.per(s.x, X)
        f = s.V @ (s.w * np.exp(-(r / wf) ** 2))
        psi = s.V @ (s.w * np.exp(-(r / wp) ** 2))
        dpsi = None
        g = s.w * 0.05 * np.exp(-(r / wg) ** 2)
        return f, np.bincount(s.pc, g, s.N), np.bincount(s.pc, s.ps * g, s.N), psi

    def step(s, X, theta, mode, uold=None, rho=0.0, dt=1.0, mu=1.0, rows=True, cond=False, thold=None, kin=False, load=True):
        """mode 'fade': split of strength theta (added energy (1-theta) a(d,d), row times sqrt(theta) with compliance
        (1-theta) c0).  'hard': a split is there (theta > 0) or not; with theta in (0,1) this is the weight-only control.
        Returns dict: u (coefficients in the all-split basis), F = (f,u), lam, cond."""
        N, n = s.N, s.n
        f, gp, gd, psi = s.data(X)
        if not load:
            f = 0 * f
        th2 = np.concatenate([theta, theta])
        on = th2 > 0
        keep = np.concatenate([np.ones(2 * N, bool), on])
        sc = np.ones(n); sc[2 * N:] = np.sqrt(th2)
        A0 = mu * s.K + (rho / dt) * s.M
        A = sc[:, None] * A0 * sc[None, :]
        if mode == 'fade':
            q = np.zeros(n); q[2 * N:] = np.sqrt(1 - th2)
            A = A + q[:, None] * (mu * s.K) * q[None, :]
        if kin and rho and thold is not None:
            # a split that weakens: its detail is damped at the geometric rate, in the step's inertia norm
            tho2 = np.concatenate([thold, thold])
            p = np.zeros(n); p[2 * N:] = np.where(th2 > 0, np.maximum(0.0, tho2 - th2), 0.0)       # theta_new * (theta_old / theta_new - 1)
            ps_ = np.sqrt(p)
            A = A + ps_[:, None] * ((rho / dt) * s.M) * ps_[None, :]
        b = f.copy()
        if uold is not None:
            b = b + (rho / dt) * (s.M @ uold)
        b = sc * b
        ki = np.where(keep)[0]
        if not rows:
            y = np.linalg.solve(A[np.ix_(ki, ki)], b[ki])
            u = np.zeros(n); u[ki] = y; u *= sc
            return dict(u=u, F=f @ u, psi=psi, f=f)
        rd = np.where(theta > 0)[0]
        r = np.sqrt(theta[rd])
        Bd = r[:, None] * s.Bd[rd][:, ki] * sc[ki][None, :]
        Bp = s.Bp[:, ki] * sc[ki][None, :]
        C = np.zeros((len(rd), len(rd)))
        if mode == 'fade':
            for k, c in enumerate(rd):
                l = [2 * N + c, 3 * N + c]
                bl = s.Bd[c, l]
                C[k, k] = (1 - theta[c]) * (bl @ np.linalg.solve(mu * s.K[np.ix_(l, l)], bl))
                if kin and rho and thold is not None and theta[c] < 1 and theta[c] > thold[c]:
                    # a split that strengthens: the row's misfit closes at the geometric rate (stiffness added to the viscous one)
                    kk = (rho / dt) * (theta[c] - thold[c]) / (1 - theta[c]) / (bl @ np.linalg.solve(s.M[np.ix_(l, l)], bl))
                    C[k, k] = theta[c] / (theta[c] / C[k, k] + kk)
        nk = len(ki)
        S = np.block([[A[np.ix_(ki, ki)], Bp.T, Bd.T], [Bp, np.zeros((N, N)), np.zeros((N, len(rd)))], [Bd, np.zeros((len(rd), N)), -C]])
        sol = np.linalg.solve(S, np.concatenate([b[ki], gp, r * gd[rd]]))
        u = np.zeros(n); u[ki] = sol[:nk]; u *= sc
        lam = sol[nk:nk + N]; lamd = np.zeros(N); lamd[rd] = sol[nk + N:] * r
        out = dict(u=u, F=f @ u, lam=lam, lamd=lamd, psi=psi, f=f, gp=gp, gd=gd,
                   rowp=np.abs(s.Bp @ u - gp).max(), rowd=np.abs((s.Bd @ u - gd)[theta >= 1]).max() if (theta >= 1).any() else 0.0)
        # reaction read against psi (a function that is not in the space): the step's residual
        out['R'] = ((rho / dt) * (psi @ (u - (uold if uold is not None else 0 * u)) if rho else 0.0)) + mu * 0.0
        if cond:
            # condition of the unit-diagonal primal block and of the row Schur complement (rows scaled to unit diagonal)
            Ak = A[np.ix_(ki, ki)]; dg = 1 / np.sqrt(np.diag(Ak)); As = dg[:, None] * Ak * dg[None, :]
            Bs = np.vstack([Bp, Bd]) * dg[None, :]
            Cs = np.zeros((N + len(rd), N + len(rd))); Cs[N:, N:] = C
            Sc = Bs @ np.linalg.solve(As + 1e-300, Bs.T) + Cs if False else None
            ev = np.linalg.eigvalsh(As)
            out['condA'] = ev.max() / max(ev[1] if not rho else ev[0], 1e-300)       # without the constant, which the rows hold
            # rows: Schur with a regularised inverse on the complement of the constants
            Ai = np.linalg.pinv(As, rcond=1e-13, hermitian=True)
            Sm = Bs @ Ai @ Bs.T + Cs
            ds = 1 / np.sqrt(np.diag(Sm)); Sm = ds[:, None] * Sm * ds[None, :]
            es = np.linalg.eigvalsh(Sm)
            out['condS'] = es.max() / max(es.min(), 1e-300); out['minS'] = es.min()
        return out


def theta_of(X, N, R2, W, kind):
    """strength of each coarse cell's split from the distance of the cell to the datum's centre X (geometry only).
    snap: 1 inside R2.  ramp: linear over the width W.  smooth: C1 ramp (3 t^2 - 2 t^3).  smooth2: C2 ramp."""
    H = 1.0 / N
    a = np.arange(N) * H
    r = (a - X + 0.5) % 1.0 - 0.5          # left end relative to X, periodic
    dist = np.maximum(0, np.maximum(r, -(r + H)))
    if kind == 'snap':
        return (dist < R2).astype(float)
    if kind == 'none':
        return np.zeros(N)
    if kind == 'all':
        return np.ones(N)
    t = np.clip((R2 - dist) / W, 0, 1)
    if kind == 'smooth':
        t = t * t * (3 - 2 * t)
    if kind == 'smooth2':
        t = t ** 3 * (10 - 15 * t + 6 * t * t)
    return t

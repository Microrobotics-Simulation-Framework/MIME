"""toy.py: 1-D model of reading the old field behind a moving wall.
u(x): transverse speed between a wall at x = a (moving along x through a fixed lattice) and a fixed wall at x = L.
Space: u = q V + w p;  q = (L - x) / (L - a),  w = 1 / (1 + h (1 / (x - a) + 1 / (L - x))),  p continuous P2 on the cells that hold fluid.
Step: backward Euler, minimise rho / (2 dt) int (u - old)^2 + mu / 2 int u_x^2 (+ jump term).  Read forms: see read()."""
import numpy as np
LD = np.longdouble
RHO, MU, H, NC = 1., 1., 1., 16
L = NC * H


def gauss(n, T=float):
    x, w = np.polynomial.legendre.leggauss(n); x = x.astype(T)
    def P(x):
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(2, n + 1): p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        return p1, n * (x * p1 - p0) / (x * x - 1)
    for _ in range(3): p, d = P(x); x = x - p / d
    p, d = P(x); return x, 2 / ((1 - x * x) * d * d)


_G = {}
def pts(lo, hi, n, T):
    if (n, T) not in _G: _G[(n, T)] = gauss(n, T)
    x, w = _G[(n, T)]; return lo + (hi - lo) * (x + 1) / 2, w * (hi - lo) / 2


def solve(A, b):
    A = A.copy(); b = b.copy(); n = len(b)
    for i in range(n):
        j = i + int(np.argmax(np.abs(A[i:, i])))
        if j != i: A[[i, j]] = A[[j, i]]; b[[i, j]] = b[[j, i]]
        f = A[i + 1:, i] / A[i, i]; A[i + 1:] -= f[:, None] * A[i]; b[i + 1:] -= f * b[i]
    x = np.zeros_like(b)
    for i in range(n - 1, -1, -1): x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x


def wq(x, a):
    g = (x - a) * (L - x); D = g + H * (L - a); return g / D, (L + a - 2 * x) * H * (L - a) / D ** 2, (L - x) / (L - a), -1 / (L - a) + 0 * x


def N(x, j):
    t = (x - j * H) / H
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1]) / H


def cell(x): return np.clip(np.floor(x / H).astype(int), 0, NC - 1)
def j0(a): return int(min(np.floor(float(a) / H), NC - 1))


class St:
    def __init__(s, a, V, c): s.a, s.V, s.c = a, V, c
    def u(s, x, j=None, dx=False):
        """the closed form of cell j (or of the point's own cell) at x: also behind the wall"""
        x = np.atleast_1d(x); j = cell(x) if j is None else np.broadcast_to(j, x.shape); w, dw, q, dq = wq(x, s.a); out = np.zeros_like(x); d = np.zeros_like(x)
        for jj in np.unique(j):
            m = j == jj; n, dn = N(x[m], jj); c = s.c[2 * jj:2 * jj + 3]; p, pp = c @ n, c @ dn; out[m] = q[m] * s.V + w[m] * p; d[m] = dq[m] * s.V + dw[m] * p + w[m] * pp
        return (out, d) if dx else out


def pieces(a, cuts=()):
    """fluid pieces of the lattice cut at the wall a and at the extra cuts -> (cell, lo, hi)"""
    out = []
    for j in range(j0(a), NC):
        b = sorted({max(a, j * H), (j + 1) * H} | {c for c in cuts if max(a, j * H) < c < (j + 1) * H})
        out += [(j, lo, hi) for lo, hi in zip(b[:-1], b[1:]) if hi > lo]
    return out


def matrices(a, n, T, cuts=(), gamma=0., dt=1.):
    nd = 2 * NC + 1; M = np.zeros((nd, nd), T); K = np.zeros((nd, nd), T); mq = np.zeros(nd, T); kq = np.zeros(nd, T); qq = T(0); dqq = T(0)
    for j, lo, hi in pieces(a, cuts):
        x, W = pts(T(lo), T(hi), n, T); w, dw, q, dq = wq(x, a); n_, dn = N(x, j); f = w * n_; df = dw * n_ + w * dn; k = slice(2 * j, 2 * j + 3)
        M[k, k] += (f * W) @ f.T; K[k, k] += (df * W) @ df.T; mq[k] += f @ (W * q); kq[k] += df @ (W * dq); qq += W @ (q * q); dqq += W @ (dq * dq)
    J = np.zeros((nd, nd), T); j = j0(a)
    if gamma and j + 1 < NC:
        g = gamma * (MU + RHO * H * H / dt); k = slice(2 * j, 2 * j + 5)
        j1 = np.array([-1, 4, -3 - 3, 4, -1], T) / H; j2 = np.array([-4, 8, -4 + 4, -8, 4], T) / H ** 2
        J[k, k] += g * H * np.outer(j1, j1) + g * H ** 3 * np.outer(j2, j2)
    return M, K, mq, kq, qq, dqq, J


def read(form, old, a2, n, T, m=3):
    """the load int (old field)(new function) over the new fluid, the same against the lift (whole box, 1 in the body), and the energy read.
    F1: new pieces, old closed form continued; strip (uncut) carries wall less continued.  A: cut by both.  K: no cut, no continuation.
    O: odd mirror behind the old wall, strip as F1.  F2: old pieces, new functions continued; strip of the entered part.
    B: cell by cell th F1 + (1 - th) F2, th = old^m / (old^m + new^m) with the cell's old and new fluid lengths."""
    cut = form.endswith('c'); form = form.rstrip('c')
    if form == 'B':
        (e1, q1, g1, mc), (e2, q2, g2, _) = read_('F1', old, a2, n, T, True, cut), read_('F2', old, a2, n, T, True, cut); a1 = old.a
        lo = np.array([max(0., min(H, (j + 1) * H - float(a1))) for j in range(NC)] + [1.]); ln = np.array([max(0., min(H, (j + 1) * H - float(a2))) for j in range(NC)] + [1.])
        th = np.where(lo + ln > 0, lo ** m / np.maximum(lo ** m + ln ** m, 1e-300), 1.).astype(T); th[-1] = 1
        return (th[:, None] * e1 + (1 - th[:, None]) * e2).sum(0), (th * q1 + (1 - th) * q2).sum(), (th * g1 + (1 - th) * g2).sum(), mc * float(th[j0(a1)])
    return read_(form, old, a2, n, T, False, cut)


def read_(form, old, a2, n, T, cells=False, cut=False):
    def spts(lo, hi):
        """the strip's points: one rule over the travel, or (cut) one a lattice cell"""
        b = [lo] + ([j * H for j in range(NC + 1) if lo < j * H < hi] if cut else []) + [hi]; z = [pts(T(p), T(q), n, T) for p, q in zip(b[:-1], b[1:])]; return np.concatenate([v[0] for v in z]), np.concatenate([v[1] for v in z])
    nd = 2 * NC + 1; ell = np.zeros((NC + 1, nd), T); a1, V = old.a, old.V; lq = np.zeros(NC + 1, T); e2 = np.zeros(NC + 1, T); mc = 0.
    def done(): return (ell, lq, RHO / 2 * e2, mc) if cells else (ell.sum(0), lq.sum(), RHO / 2 * e2.sum(), mc)
    def tests(x, j): w, dw, q, dq = wq(x, a2); n_, _ = N(x, j); return w * n_, q
    def ext(x, j):
        nonlocal mc
        if form in ('F1', 'G'):
            r = old.u(x, j); m = x < a1
            if m.any(): mc = max(mc, float(np.abs(r[m]).max()))
            return r
        if form == 'O': m = x < a1; r = old.u(np.where(m, 2 * a1 - x, x)); return np.where(m, 2 * V - r, r)
        return np.where(x < a1, V, old.u(np.maximum(x, a1), j))
    if form == 'F2':
        for j, lo, hi in pieces(a2):
            x, W = pts(T(lo), T(hi), n, T); f, q = tests(x, j); ell[j, 2 * j:2 * j + 3] += f @ (W * V); lq[j] += W @ (q * V); e2[j] += W @ (V * V + 0 * x)
        act = j0(a2)
        for j, lo, hi in pieces(a1):
            x, W = pts(T(lo), T(hi), n, T); f, q = tests(x, j); r = old.u(x, j) - V; lq[j] += W @ (q * r); e2[j] += W @ (old.u(x, j) ** 2 - V * V)
            if j >= act: ell[j, 2 * j:2 * j + 3] += f @ (W * r)
        lq[NC] += V * a2; e2[NC] += V * V * a2
        if a2 > a1:
            x, W = spts(a1, a2); j = cell(x)
            for jj in np.unique(j):
                m = j == jj; f, q = tests(x[m], jj); r = old.u(x[m], jj) - V; lq[jj] += W[m] @ ((1 - q) * r)
                if jj >= act: ell[jj, 2 * jj:2 * jj + 3] -= f @ (W[m] * r)
        return done()
    cuts = (a1,) if form == 'A' else ()
    for j, lo, hi in pieces(a2, cuts):
        x, W = pts(T(lo), T(hi), n, T); f, q = tests(x, j); r = ext(x, j) if form != 'A' else (V + 0 * x if hi <= a1 else old.u(x, j))
        ell[j, 2 * j:2 * j + 3] += f @ (W * r); lq[j] += W @ (q * r); e2[j] += W @ (r * r)
    lo, hi = min(a1, a2), max(a1, a2); lq[NC] += V * (a2 if form in ('F1', 'G', 'O') else lo); e2[NC] += V * V * (a2 if form in ('F1', 'G', 'O') else lo)
    if hi > lo:
        if form in ('F1', 'G', 'O'):
            x, W = spts(lo, hi); W = W * (1 if a2 < a1 else -1); j = cell(x)
            for jj in np.unique(j):
                m = j == jj; r = V - ext(x[m], jj); e2[jj] += W[m] @ (V * V - (V - r) ** 2)
                if a2 < a1: f, q = tests(x[m], jj); ell[jj, 2 * jj:2 * jj + 3] += f @ (W[m] * r); lq[jj] += W[m] @ (q * r)
                else: lq[jj] += W[m] @ r
        elif a2 > a1:
            for b0, b1 in ([(lo, hi)] if form == 'K' else [(max(lo, j * H), min(hi, (j + 1) * H)) for j in range(j0(lo), j0(hi) + 1) if min(hi, (j + 1) * H) > max(lo, j * H)]):
                x, W = pts(T(b0), T(b1), n, T); r = old.u(x); lq[NC] += W @ r; e2[NC] += W @ (r * r)
    return done()


def step(old, a2, V2, dt, form='F1', n=4, T=float, gamma=0., nm=None, given=None, noise=0.):
    """one step.  given: (ell, lq) from another read (the matrix stays this form's)"""
    a2 = T(a2); M, K, mq, kq, qq, dqq, J = matrices(a2, nm or n, T, (old.a,) if form == 'A' else (), gamma, dt)
    ell, lq, e2, mc = read(form.replace('G', 'F1'), old, a2, n, T) if given is None else given
    i = np.arange(2 * j0(a2), 2 * NC + 1); S = (RHO / dt * M + MU * K + J)[np.ix_(i, i)]; b = (RHO / dt * (ell - mq * V2) - MU * kq * V2)[i]
    if noise: d = np.sqrt(np.diag(RHO / dt * M + MU * K)[i[:2]] * RHO / dt); b[:2] += noise * d * np.array([1, -1])        # an error of relative size `noise` (energy norm) in the load on the cut cell's own two functions
    c = np.zeros(2 * NC + 1, T); c[i] = solve(S, b); new = St(a2, T(V2), c)
    F = RHO / dt * (V2 * a2 + V2 * qq + mq @ c - lq) + MU * (V2 * dqq + kq @ c)
    E = RHO / 2 * (V2 * V2 * a2 + V2 * V2 * qq + 2 * V2 * (mq @ c) + c @ M @ c)
    return new, dict(F=F, E=E, e2=e2, mc=mc, lq=lq, ell=ell)


def start(a, V, T=float, n=12, gamma=0., amp=1., warm=3, dt=.05):
    """a smooth field (wall speed's lift plus a bump), put in the space, then `warm` steps with the wall still"""
    a = T(a); s = St(a, T(V), np.zeros(2 * NC + 1, T)); M, K, mq, kq, qq, dqq, J = matrices(a, n, T, (), gamma, dt); ell = np.zeros(2 * NC + 1, T)
    for j, lo, hi in pieces(a):
        x, W = pts(T(lo), T(hi), n, T); w, dw, q, dq = wq(x, a); n_, _ = N(x, j); ell[2 * j:2 * j + 3] += (w * n_) @ (W * amp * np.sin(np.pi * (x - a) / (L - a)) * (1 + .5 * np.cos(3 * x)))
    i = np.arange(2 * j0(a), 2 * NC + 1); s.c[i] = solve((RHO / dt * M + 1e-3 * MU * K + J)[np.ix_(i, i)], RHO / dt * ell[i])
    for _ in range(warm): s, _ = step(s, a, V, dt, 'A', n, T, gamma)
    return s


def sample(s, m=400):
    x = np.linspace(float(s.a), L, m + 2)[1:-1].astype(s.c.dtype); return s.u(x)

"""2-D test code: node-mass transport (W) and point fit (P) on a square lattice of bilinear hats, unit box, a disc of points."""
import sys
import numpy as np
import scipy.sparse as sp
P = lambda *a: print(*a, flush=True)


def basis(N, x):
    g = x * N; c = np.floor(g).astype(int); f = g - c
    idx = []; val = []
    for a in (0, 1):
        for b in (0, 1):
            idx.append(((c[:, 0] + a) % N) * N + (c[:, 1] + b) % N)
            val.append((f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]))
    return np.stack(idx, 1), np.stack(val, 1)


def table(N, w, xo, xn):
    io, vo = basis(N, xo); i_n, vn = basis(N, xn)
    r = np.repeat(io, 4, 1).ravel(); c = np.tile(i_n, (1, 4)).ravel()
    d = (w[:, None] * np.repeat(vo, 4, 1) * np.tile(vn, (1, 4))).ravel()
    return sp.coo_matrix((d, (r, c)), (N * N, N * N)).tocsr()


def wedge(T, U):
    """U: (nodes, 2). returns U*, old and new masses."""
    m = np.asarray(T.sum(1)).ravel(); mp = np.asarray(T.sum(0)).ravel()
    a = np.sqrt(m); b = np.sqrt(mp); c = a + b; act = np.where(c > 0)[0]
    G = (T - T.T).tocsr()[act][:, act].toarray(); S = G / np.outer(c[act], c[act])
    p = a[act, None] * U[act]
    wv = np.linalg.solve(np.eye(len(act)) + S, (np.eye(len(act)) - S) @ p)
    Us = np.zeros_like(U); live = b[act] > 0
    Us[act[live]] = wv[live] / b[act][live, None]
    return Us, m, mp, .5 * (wv[~live] ** 2).sum()


def read(N, U, x):
    i, v = basis(N, x); return (U[i] * v[:, :, None]).sum(1)


def fit(N, w, xn, c):
    i, v = basis(N, xn); r = np.repeat(i, 4, 1).ravel(); cc = np.tile(i, (1, 4)).ravel()
    A = sp.coo_matrix(((w[:, None] * np.repeat(v, 4, 1) * np.tile(v, (1, 4))).ravel(), (r, cc)), (N * N, N * N)).tocsr()
    act = np.where(A.diagonal() > 0)[0]; Ad = A[act][:, act].toarray()
    rhs = np.zeros((N * N, 2))
    for a in range(4): np.add.at(rhs, i[:, a], (w * v[:, a])[:, None] * c)
    U = np.zeros((N * N, 2)); U[act] = np.linalg.lstsq(Ad, rhs[act], rcond=1e-12)[0]
    return U


def disc(c, R, sp_):
    n = int(np.ceil(R / sp_)) + 1; g = (np.arange(-n, n + 1) + .371) * sp_
    X = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2); X = X[(X ** 2).sum(1) < R * R]
    return X + c, np.full(len(X), sp_ * sp_)


def nodes(N):
    g = np.arange(N) / N; return np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)


def cross(a, b): return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
def perp(a): return np.stack([-a[:, 1], a[:, 0]], 1)


def flight(N, steps, om=2., tend=.4, dens=8):
    """test 12: free flight of a spun, drifting disc; exact answer known."""
    c0 = np.array([.35, .35]); Uc = np.array([.3, .2]); X, w = disc(c0, .2, 1. / (N * dens))
    u0 = Uc + om * perp(X - c0); dt = tend / steps; xn_ = nodes(N)
    Uw = Uc + om * perp(xn_ - c0); Up = Uw.copy(); L0 = (w * cross(X, u0)).sum(); K0 = .5 * (w * (u0 ** 2).sum(1)).sum(); drop = 0
    for k in range(steps):
        xo = X + k * dt * u0; xn = X + (k + 1) * dt * u0
        T = table(N, w, xo, xn); Uw, m, mp, d = wedge(T, Uw); drop += d
        Up = fit(N, w, xn, read(N, Up, xo))
    Lw = (mp * cross(xn_, Uw)).sum(); Lwp = (w * cross(xn, read(N, Uw, xn))).sum(); Lp = (w * cross(xn, read(N, Up, xn))).sum()
    ew = np.sqrt((w * ((read(N, Uw, xn) - u0) ** 2).sum(1)).sum() / (2 * K0)); ep = np.sqrt((w * ((read(N, Up, xn) - u0) ** 2).sum(1)).sum() / (2 * K0))
    Kw = .5 * (mp * (Uw ** 2).sum(1)).sum(); Kp = .5 * (w * (read(N, Up, xn) ** 2).sum(1)).sum()
    m0 = np.asarray(table(N, w, X, X).sum(1)).ravel(); K0n = .5 * (m0 * ((Uc + om * perp(xn_ - c0)) ** 2).sum(1)).sum(); L0n = (m0 * cross(xn_, Uc + om * perp(xn_ - c0))).sum()
    P(f"flight N {N:3d} steps {steps:4d}: W ang.mom (nodes) {Lw / L0n - 1:+.3e} (read at points {Lwp / L0 - 1:+.3e}) energy {Kw / K0n - 1 :+.2e} dropped {drop / K0n:.2e} err {ew:.3e} | P ang.mom {Lp / L0 - 1:+.3e} energy {Kp / K0 - 1:+.2e} err {ep:.3e}")


def spin(N, turns=10, per=200, dens=4, rule='W'):
    """test 13: drift + spin, exact rotation of the points; after each transport the field is projected on rigid motions in the rule's own measure."""
    om = 2 * np.pi; c0 = np.array([.3, .4]); Uc = np.array([.037, .021]); X, w = disc(c0, .2, 1. / (N * dens)); dt = 1. / per; xn_ = nodes(N)
    def place(t):
        th = om * t; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return c0 + Uc * t + (X - c0) @ R.T
    Om = om; V = Uc.copy(); out = []
    for k in range(turns * per):
        xo = place(k * dt); xn = place((k + 1) * dt); co = c0 + Uc * k * dt; cn = c0 + Uc * (k + 1) * dt
        if rule == 'W':
            T = table(N, w, xo, xn); U = V + Om * perp(xn_ - co); Us, m, mp, d = wedge(T, U)
            # weighted least squares on V + Om perp(x - cn), weight mp
            r = perp(xn_ - cn); Bm = np.zeros((2 * N * N, 3)); Bm[0::2, 0] = 1; Bm[1::2, 1] = 1; Bm[0::2, 2] = r[:, 0]; Bm[1::2, 2] = r[:, 1]
            W2 = np.repeat(mp, 2); sol = np.linalg.solve(Bm.T @ (W2[:, None] * Bm), Bm.T @ (W2 * Us.ravel()))
        else:
            cq = V + Om * perp(xo - co); r = perp(xn - cn); Bm = np.zeros((2 * len(w), 3)); Bm[0::2, 0] = 1; Bm[1::2, 1] = 1; Bm[0::2, 2] = r[:, 0]; Bm[1::2, 2] = r[:, 1]
            W2 = np.repeat(w, 2); sol = np.linalg.solve(Bm.T @ (W2[:, None] * Bm), Bm.T @ (W2 * cq.ravel()))
        V = sol[:2]; Om = sol[2]
        if (k + 1) % per == 0: out.append(Om / om)
    th = om * dt; spl = np.cos(th) ** (turns * per)
    P(f"spin {rule} N {N:3d} {per} steps a turn: spin left after 1, 5, 10 turns {out[0]:.6f} {out[4]:.6f} {out[-1]:.6f}; the splitting alone cos(spin dt)^steps {spl:.6f}; ratio to it {out[-1] / spl:.6f}; drift speed error {np.abs(V - Uc).max():.2e}")


def crule(turns=10, per=200):
    """present rule on a rigid field, exact in space: u = A x, dA/dt = -A A - tr(A) A / 2 by the midpoint rule, then the skew part."""
    om = 2 * np.pi; dt = 1. / per; J = np.array([[0, -1.], [1, 0]]); Om = om
    for k in range(turns * per):
        A = Om * J; An = A.copy()
        for _ in range(100):
            Ab = (A + An) / 2; An = A - dt * (Ab @ Ab + np.trace(Ab) * Ab / 2)
        Om = (An[1, 0] - An[0, 1]) / 2
    P(f"spin C (rigid field, exact in space) {per} steps a turn: left after {turns} turns {Om / om:.6f}; cos^steps {np.cos(om * dt) ** (turns * per):.6f}")


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'flight': flight(int(a[1]), int(a[2]))
    elif a[0] == 'spin': spin(int(a[1]), per=int(a[2]), rule=a[3])
    elif a[0] == 'crule': crule(per=int(a[1]))

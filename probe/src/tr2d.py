"""2-D box: mass-flux-consistent transport of nodal momentum on bilinear hats, material points.

B = sum_q m_q phi(x_q old) phi(x_q new)^T ; G = B - B^T ; Cayley map in sqrt(m) u.
Comparison: plain point transfer (velocity read at the points, mass and momentum summed back).
"""
import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

C = np.array([0.5, 0.5])


def weights(x, N):
    h = 1.0 / N
    P = len(x)
    c = np.clip(np.floor(x / h).astype(int), 0, N - 1)
    t = x / h - c
    rows, cols, vals = [], [], []
    for dx in (0, 1):
        for dy in (0, 1):
            rows.append(np.arange(P))
            cols.append((c[:, 0] + dx) * (N + 1) + c[:, 1] + dy)
            vals.append((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(P, (N + 1) ** 2))


def field(x):
    d = x - C
    r2 = np.sum(d * d, axis=1)
    tp = np.where(r2 < 0.45 ** 2, (1 - r2 / 0.45 ** 2) ** 2, 0.0)
    u = np.empty_like(x)
    u[:, 0] = (-2.0 * d[:, 1] - 1.0 * d[:, 0]) * tp
    u[:, 1] = (2.0 * d[:, 0] - 1.0 * d[:, 1]) * tp
    return u


def cgne(A, rhs):
    x = np.zeros_like(rhs)
    r = A.T @ rhs
    p = r.copy()
    r0 = np.linalg.norm(r)
    its = 0
    while np.linalg.norm(r) > 1e-13 * r0 and its < 500:
        Hp = A.T @ (A @ p)
        al = (r @ r) / (p @ Hp)
        x += al * p
        rn = r - al * Hp
        p = rn + (rn @ rn) / (r @ r) * p
        r = rn
        its += 1
    return x, its


def snorm(S):
    v = np.random.default_rng(1).standard_normal(S.shape[0])
    for _ in range(200):
        v = S.T @ (S @ v)
        n = np.linalg.norm(v)
        if n == 0:
            return 0.0
        v /= n
    return np.sqrt(np.linalg.norm(S.T @ (S @ v)))


def run(N, jump, dtf):
    h = 1.0 / N
    g = (np.arange(4 * N) + 0.5) / (4 * N)
    xq = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    r = np.sqrt(np.sum((xq - C) ** 2, axis=1))
    rho = np.where(r < 0.2, 2.0, 1.0) if jump else 1.0 + np.exp(-(r / 0.12) ** 2)
    mq = rho * (h / 4) ** 2
    gn = np.arange(N + 1) * h
    xn = np.stack(np.meshgrid(gn, gn, indexing="ij"), -1).reshape(-1, 2)
    u = field(xn)
    up = u.copy()
    xp = xq.copy()
    dt = 0.01 * dtf
    steps = int(round(0.25 / dt))
    W = weights(xq, N)
    Wp = W
    m = W.T @ mq
    mp = m.copy()

    def L(mm, uu):
        return np.sum(mm * ((xn[:, 0] - 0.5) * uu[:, 1] - (xn[:, 1] - 0.5) * uu[:, 0]))

    L0, K0s = L(m, u), 0.5 * np.sum(m[:, None] * u * u)
    w = dict(dK=0.0, dP=0.0, dM=0.0, its=0, S=0.0)
    I = sp.identity(len(m), format="csr")
    for n in range(steps):
        # wedge rule
        xq2 = xq + dt * (W @ u)
        W2 = weights(xq2, N)
        B = (W.T @ sp.diags(mq) @ W2).tocsr()
        mo, mn = W.T @ mq, W2.T @ mq
        a, b = np.sqrt(mo), np.sqrt(mn)
        ci = sp.diags(1.0 / (a + b))
        S = (ci @ (B - B.T) @ ci).tocsr()
        A = (I + S).tocsc()
        lu = spl.splu(A)
        w0 = a[:, None] * u
        y = np.stack([lu.solve(np.sqrt(2.0) * w0[:, k]) for k in (0, 1)], 1)
        if n % 6 == 0:
            _, its = cgne(A.tocsr(), np.sqrt(2.0) * w0[:, 0])
            w["its"], w["S"] = max(w["its"], its), max(w["S"], snorm(S))
        un = (np.sqrt(2.0) * y - w0) / b[:, None]
        K0, K1 = 0.5 * np.sum(mo[:, None] * u * u), 0.5 * np.sum(mn[:, None] * un * un)
        sc = np.sum(mo * np.sqrt(np.sum(u * u, 1)))
        w["dK"] = max(w["dK"], abs(K1 - K0) / K0)
        w["dP"] = max(w["dP"], np.max(np.abs(mn @ un - mo @ u)) / sc)
        w["dM"] = max(w["dM"], abs(mn.sum() - mq.sum()) / mq.sum())
        xq, W, u, m = xq2, W2, un, mn
        # plain point transfer, its own state
        vq = Wp @ up
        xp = xp + dt * vq
        Wp = weights(xp, N)
        mp = Wp.T @ mq
        up = (Wp.T @ (mq[:, None] * vq)) / mp[:, None]
    Kp = 0.5 * np.sum(mp[:, None] * up * up)
    print("2d N %3d %s dt %.4f steps %d  wedge: dK %.1e dP %.1e mass %.1e  dL/L %+.3e  K end/start %.12f  CG %d |S| %.3f  least node mass/h^2 %.3f"
          "  | point transfer: K end/start %.5f dL/L %+.3e"
          % (N, "jump" if jump else "smooth", dt, steps, w["dK"], w["dP"], w["dM"], (L(m, u) - L0) / L0,
             0.5 * np.sum(m[:, None] * u * u) / K0s, w["its"], w["S"], m.min() / h ** 2, Kp / K0s, (L(mp, up) - L0) / L0))


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))

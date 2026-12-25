"""Control: node velocities as vectors in the world frame, backward Euler with the true energy."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from mesh import geom


def run(X, T, s, w, dt, n, k=1.0):
    g, A, m = geom(X, T); N, nc = len(X), len(T); ii, jj, vv = [], [], []
    for a in range(2):
        for b in range(2):
            for l in range(3): ii.append(4 * np.arange(nc) + 2 * a + b); jj.append(2 * T[:, l] + a); vv.append(g[:, l, b])
    G = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (4 * nc, 2 * N)); mm = np.repeat(m, 2)
    P = np.array([[0, 0, 0, 1.], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0]]); jr = lambda r: np.stack([-r[:, 1], r[:, 0]], 1).ravel()
    X = X - (m[:, None] * X).sum(0) / m.sum(); x = X.ravel().copy(); v = w * jr(X); L = [float(mm @ (jr(x.reshape(-1, 2)) * v))]; bad = 0; res = 0
    c, sn = np.cos(w * dt), np.sin(w * dt)
    for i in range(n):
        lw = L[-1] / float(mm @ x ** 2); c, sn = np.cos(lw * dt), np.sin(lw * dt)
        y = (x.reshape(-1, 2) @ np.array([[c, sn], [-sn, c]])).ravel()
        for it in range(40):
            F = (G @ y).reshape(-1, 4); J = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]; C = F @ P; u = -1 / J + k * (J - 1); w2 = 1 / J ** 2 + k
            gr = mm * (y - x - dt * v) / dt ** 2 * s + G.T @ (A[:, None] * (F + u[:, None] * C)).ravel()
            H = A[:, None, None] * (np.eye(4) + w2[:, None, None] * C[:, :, None] * C[:, None, :] + u[:, None, None] * P)
            d = spl.spsolve((sp.diags(mm / dt ** 2 * s) + G.T @ sp.block_diag(H) @ G).tocsc(), -gr); y = y + d
            if np.abs(d).max() < 1e-11: break
        bad += it == 39; v = (y - x) / dt; x = y; L.append(float(mm @ (jr(x.reshape(-1, 2)) * v)))
    return np.array(L), bad

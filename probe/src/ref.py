"""Reference: velocity Verlet in the world frame, same mesh, true energy; declared rigid parts as rigid bodies."""
import numpy as np
import scipy.sparse as sp


def verlet(X, T, part, soft, x, v, dt, n, every, k=1.0, lin=False):
    """soft as in form.Body; parts with zero softness are rigid. Returns saved places (list) and energies."""
    from mesh import geom
    g, A, m = geom(X, T); cs = np.asarray(soft, float)[part + 1]; nc = len(T); N = len(X)
    ii, jj, vv = [], [], []
    for a in range(2):
        for b in range(2):
            for l in range(3):
                ii.append(4 * np.arange(nc) + 2 * a + b); jj.append(2 * T[:, l] + a); vv.append(g[:, l, b])
    G = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (4 * nc, 2 * N))
    on = cs > 0; G = G[np.repeat(on, 4)]; GT = G.T.tocsr(); As = (A[on] / cs[on])
    rig = [np.unique(T[part == p]) for p in range(part.max() + 1) if soft[p + 1] == 0]
    mm = m[:, None]
    def force(x):
        F = (G @ x.ravel()).reshape(-1, 4); J = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]
        c = np.stack([F[:, 3], -F[:, 2], -F[:, 1], F[:, 0]], 1); u = -1 / J + k * (J - 1)
        return -(GT @ (As[:, None] * (F + u[:, None] * c)).ravel()).reshape(-1, 2), float((As * ((F ** 2).sum(1) / 2 - 1 - np.log(J) + k * (J - 1) ** 2 / 2)).sum())
    jr = lambda r: np.stack([-r[:, 1], r[:, 0]], 1)
    x, v = x.copy(), v.copy(); S = []
    for nd in rig:
        M = m[nd].sum(); c = (mm[nd] * x[nd]).sum(0) / M; r = x[nd] - c; I = (mm[nd] * r ** 2).sum()
        S.append([nd, M, I, c, r, (mm[nd] * v[nd]).sum(0) / M, (mm[nd] * jr(r) * v[nd]).sum() / I])
    f, e = force(x); out = [x.copy()]; en = []
    def half(f):
        for q in S:
            q[5] = q[5] + dt / 2 * f[q[0]].sum(0) / q[1]; q[6] += dt / 2 * (jr(q[4]) * f[q[0]]).sum() / q[2]
    def full():
        for q in S: v[q[0]] = q[5] + q[6] * jr(q[4])
    full(); en.append(e + 0.5 * float((mm * v ** 2).sum()))
    for i in range(1, n + 1):
        v += dt / 2 * f / mm; half(f); x += dt * v
        for q in S:
            q[3] = q[3] + dt * q[5]; a = dt * q[6]; R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); q[4] = q[4] @ R.T; x[q[0]] = q[3] + q[4]
        f, e = force(x); v += dt / 2 * f / mm; half(f)
        if i % every == 0:
            full(); out.append(x.copy()); en.append(e + 0.5 * float((mm * v ** 2).sum()))
    return np.array(out), np.array(en)

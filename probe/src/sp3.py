"""3-D spectrum count. Periodic unit box, N^3 cells, vector potential A = wt * Phi, Phi three tricubic B-spline fields,
velocity = curl A, energy = integral of |grad velocity|^2 over the fluid. Two variants: no body (wt = 1) and one sphere
(radius a, wt = q^2, q = (r^2 - a^2) / (2 a): zero on the sphere with slope 1; points inside the sphere are not integrated).
Output: eigenvalues of the diagonally scaled matrix (dense), as counts under thresholds and quantiles."""
import sys, json, numpy as np, scipy.linalg as sla


def bsp(t):
    v = np.array([(1 - t)**3 / 6, (3 * t**3 - 6 * t**2 + 4) / 6, (-3 * t**3 + 3 * t**2 + 3 * t + 1) / 6, t**3 / 6])
    d = np.array([-(1 - t)**2 / 2, (9 * t**2 - 12 * t) / 6, (-9 * t**2 + 6 * t + 3) / 6, t**2 / 2])
    dd = np.array([(1 - t), (18 * t - 12) / 6, (-18 * t + 6) / 6, t])
    return v, d, dd


def run(N, body, a=0.3, ng=5, c=(0.513, 0.507, 0.521)):
    h = 1.0 / N
    gx, gw = np.polynomial.legendre.leggauss(ng); t = 0.5 * (gx + 1); w1 = 0.5 * gw
    b, db, ddb = bsp(t); db = db / h; ddb = ddb / h**2            # (4, ng)
    T3 = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    W3 = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel() * h**3
    q = np.stack(np.meshgrid(np.arange(ng), np.arange(ng), np.arange(ng), indexing="ij"), -1).reshape(-1, 3)
    f = np.stack(np.meshgrid(np.arange(4), np.arange(4), np.arange(4), indexing="ij"), -1).reshape(-1, 3)   # (64, 3)
    B = [b, b, b]; D = [db, db, db]; DD = [ddb, ddb, ddb]
    # per quadrature point (np) and local function (64): value, gradient (3), Hessian (3, 3)
    val = B[0][f[:, 0]][:, q[:, 0]] * B[1][f[:, 1]][:, q[:, 1]] * B[2][f[:, 2]][:, q[:, 2]]           # (64, np)
    grad = np.zeros((3,) + val.shape); hess = np.zeros((3, 3) + val.shape)
    for i in range(3):
        fac = [B[0], B[1], B[2]]; fac[i] = D[i]
        grad[i] = fac[0][f[:, 0]][:, q[:, 0]] * fac[1][f[:, 1]][:, q[:, 1]] * fac[2][f[:, 2]][:, q[:, 2]]
        for j in range(3):
            fac = [B[0], B[1], B[2]]
            if i == j:
                fac[i] = DD[i]
            else:
                fac[i] = D[i]; fac[j] = D[j]
            hess[i, j] = fac[0][f[:, 0]][:, q[:, 0]] * fac[1][f[:, 1]][:, q[:, 1]] * fac[2][f[:, 2]][:, q[:, 2]]
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1; eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    n = 3 * N**3
    K = np.zeros((n, n))
    cc = np.array(c)
    for ci in range(N):
        for cj in range(N):
            for ck in range(N):
                X = (np.array([ci, cj, ck]) + T3) * h                                            # (np, 3)
                if body:
                    dx = X - cc; r2 = (dx**2).sum(1); keep = r2 > a * a
                    if not keep.any():
                        continue
                    qq = (r2 - a * a) / (2 * a); gq = dx / a                                   # grad q; Hess q = I / a
                    w0 = qq**2; gwt = 2 * qq[:, None] * gq
                    hw = 2 * gq[:, :, None] * gq[:, None, :] + (2 * qq / a)[:, None, None] * np.eye(3)[None]
                    # Hessian of wt * N: (i, j, 64, np)
                    H = (hw.transpose(1, 2, 0)[:, :, None, :] * val[None, None] + w0[None, None, None, :] * hess
                         + gwt.T[:, None, None, :] * grad[None, :, :, :] + gwt.T[None, :, None, :] * grad[:, None, :, :])
                    wq = np.where(keep, W3, 0.0)
                else:
                    H = hess; wq = W3
                # rows (l, i): d_l u_i = eps_ijk d_l d_j A_k ; columns (k, local function)
                G = np.einsum("ijk,ljfp->lipkf", eps, H).reshape(9 * len(wq), 3 * 64) * np.repeat(np.sqrt(wq), 1)[None].repeat(9, 0).reshape(-1, 1)
                idx = (((ci - 1 + f[:, 0]) % N) * N + ((cj - 1 + f[:, 1]) % N)) * N + ((ck - 1 + f[:, 2]) % N)
                cols = (np.arange(3)[:, None] * N**3 + idx[None, :]).ravel()
                K[np.ix_(cols, cols)] += G.T @ G
    dg = np.diag(K).copy()
    act = dg > 0
    K = K[np.ix_(act, act)]; d = 1 / np.sqrt(dg[act])
    ev = sla.eigvalsh(K * d[:, None] * d[None, :])
    top = ev[-1]; m = len(ev)
    out = {"N": N, "body": body, "unknowns": int(m), "top": float(top)}
    for thr in (1e-3, 1e-5, 1e-7, 1e-9, 1e-11, 1e-13):
        out["share_under_%g" % thr] = float((ev < thr * top).mean())
    for qn in (0.01, 0.1, 0.25, 0.33, 0.5):
        out["quantile_%g" % qn] = float(ev[int(qn * m)] / top)
    out["least"] = float(ev[0] / top); out["least_nonzero"] = float(ev[ev > 1e-13 * top][0] / top)
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]); body = sys.argv[2] == "body"
    o = run(N, body)
    print(json.dumps(o))
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(json.dumps(o) + "\n")

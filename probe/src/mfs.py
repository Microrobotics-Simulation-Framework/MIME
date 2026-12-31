"""Outside reference: slow flow round one egg or ball above a no-slip plane, by point forces INSIDE the body (each with the plane's exact image), fitted to told speeds on the skin.
Every field used is an exact solution, so the only error is the miss of the speed on the skin; the force's error is under (mean traction) x (miss)."""
import numpy as np, sys, json
from at3 import told_speed, octa, Body
I = np.eye(3)
def blake(x, y):
    """speeds at x [n,3] by unit forces at y [m,3]: [n,3,m,3] (8 pi taken out)"""
    h = y[:, 2]; r = x[:, None] - y; R = r.copy(); R[..., 2] = x[:, None, 2] + h; ir = 1 / np.linalg.norm(r, axis=2); iR = 1 / np.linalg.norm(R, axis=2)
    G = np.einsum('nm,ij->nimj', ir - iR, I) + np.einsum('nmi,nmj,nm->nimj', r, r, ir ** 3) - np.einsum('nmi,nmj,nm->nimj', R, R, iR ** 3)
    D = np.zeros_like(G); iR3 = iR ** 3; iR5 = iR ** 5
    for k in range(3):
        for i in range(3):
            v = h * ((i == k) * iR3 - 3 * R[..., i] * R[..., k] * iR5) + (i == 2) * R[..., k] * iR3 - ((i == k) * R[..., 2] + (k == 2) * R[..., i]) * iR3 + 3 * R[..., i] * R[..., 2] * R[..., k] * iR5
            D[:, i, :, k] = (1 if k < 2 else -1) * 2 * h * v
    return G + D
def spots(b, e, gap, hm, k1, k2):
    dl = (2 * gap) ** .5; P = []; A = []; Hh = []
    V, F = octa(2); V = V @ np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]; st = [V[f] for f in F]
    while st:
        v = st.pop(); u = v / np.linalg.norm(v, axis=1)[:, None]; m = u.sum(0); m /= np.linalg.norm(m); p = m * b.ray(m[None])[0]; h = max(np.linalg.norm(u[i] - u[(i + 1) % 3]) for i in range(3)); th = np.arccos(np.clip(m @ e, -1, 1))
        if h > 1.4 * min(hm, max(k1 * dl, k2 * th)): q = [.5 * (v[i] + v[(i + 1) % 3]) for i in range(3)]; st += [np.array([v[0], q[0], q[2]]), np.array([q[0], v[1], q[1]]), np.array([q[2], q[1], v[2]]), np.array(q)]; continue
        P.append(p); ar = np.linalg.norm(np.cross(u[1] - u[0], u[2] - u[0])) / 2 * b.ray(m[None])[0] ** 2; A.append(ar); Hh.append(ar ** .5)
    return np.array(P), np.array(A), np.array(Hh)
def solve(b, e, gap, hm, k1, k2, dep=2.6, fine=1.6):
    P, A, h = spots(b, e, gap, hm, k1, k2); x, w, _ = spots(b, e, gap, hm / fine, k1 / fine, k2 / fine)
    n = P @ b.Q / b.a ** 2; n = n / np.linalg.norm(n, axis=1)[:, None] @ b.Q.T; kap = 1 / (b.a.min() ** 2 / b.a.max()); S = P - np.minimum(dep * h, .55 / kap)[:, None] * n + b.c; X = x + b.c
    G = blake(X, S).reshape(3 * len(X), -1); W = np.tile(np.sqrt(w)[:, None], (1, 3)).ravel(); sc = 1 / np.linalg.norm(G * W[:, None], axis=0); u = told_speed(X, b.c).transpose(0, 2, 1).reshape(3 * len(X), 9)
    q = np.linalg.lstsq(G * W[:, None] * sc, u * W[:, None], rcond=1e-13)[0] * sc[:, None]; f = q.reshape(len(S), 3, 9)
    # independent points: thirds of finer layout
    t, wt, _ = spots(b, e, gap, hm / fine / 1.3, k1 / fine / 1.3, k2 / fine / 1.3); T = t + b.c; miss = (blake(T, S).reshape(3 * len(T), -1) @ q - told_speed(T, b.c).transpose(0, 2, 1).reshape(3 * len(T), 9)).reshape(len(T), 3, 9)
    F = f.sum(0); M = np.cross((S - b.c)[:, :, None].repeat(9, 2), f, axis=1).sum(0); R = np.concatenate([F, M]).T * 8 * np.pi / (6 * np.pi)
    return R, len(S), len(X), np.abs(miss).max((0, 1)), (np.einsum('nik,n->k', miss ** 2, wt) / wt.sum()) ** .5
def egg(p):
    ax = np.array(p['ax'], float); q = np.array(p['q'], float); q /= np.linalg.norm(q); a, bb, c, d = q
    Q = np.array([[1-2*(c*c+d*d), 2*(bb*c-a*d), 2*(bb*d+a*c)], [2*(bb*c+a*d), 1-2*(bb*bb+d*d), 2*(c*d-a*bb)], [2*(bb*d-a*c), 2*(c*d+a*bb), 1-2*(bb*bb+c*c)]])
    e = Q.T @ [0, 0, -1.]; low = ax ** 2 * e / np.linalg.norm(ax * e); return Body([0, 0, np.linalg.norm(ax * e) + p['gap']], ax=tuple(ax), Q=Q, n=2, layers=[]), Q @ low / np.linalg.norm(low)
if __name__ == '__main__':
    np.set_printoptions(linewidth=170, precision=6, suppress=True); p = json.loads(sys.argv[1]); b, e = egg(p); old = None
    for hm, k1, k2 in p['lev']:
        R, ns, nx, mx, rm = solve(b, e, p['gap'], hm, k1, k2, p.get('dep', 2.6)); print('forces', ns, 'points', nx, 'worst miss', mx.round(8), 'mean', rm.round(8)); print('symmetric to', abs(R[:6] - R[:6].T).max(), 'change', None if old is None else abs(R - old).max(0)); old = R
    print(R)
    if len(sys.argv) > 2: np.save(sys.argv[2], R)

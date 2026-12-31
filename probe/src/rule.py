"""rule.py: one step rule for a grid that rides and fades, in place of the carrying stage of two.py and of its birth rule. Sums, fade, lattices, core: two.py's, unchanged.
c = f V: f = the riding functions' weight (fade x wall weight), V = the body's rigid motion.
1. hand-over: old FIELD carried along the paths of c (size kept: exp(-int div c / 2); vectors turned by int f omega), projected on the new functions, wall at its old speed
2. transport at the new pose, functions frozen, centred: skew half of (u - c).grad, plus the turning term f omega x u
3. symmetric positive core, wall at its new speed.          Force = the wall's three reactions summed."""
import numpy as np, scipy.sparse as sp
from two import turn, factor, smooth, Box, split
def rot(a): return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
def local(s, c, x, y): return rot(c[2]).T @ np.array([x - c[0], y - c[1]])
def inring(s, c, x, y): u, v = local(s, c, x, y); return (abs(u) < s.R1[0]) & (abs(v) < s.R1[1]) if isinstance(s, Box) else np.hypot(u, v) < s.R + s.D
def weight(s, c, x, y):
    """f and its lab slopes (what two.py's rows multiply the riding functions with)"""
    u, v = local(s, c, x, y); z = 0 * u; Q = rot(c[2])
    if isinstance(s, Box):
        def one(q, b): a, d, _ = smooth((abs(q) - b) / s.Bw); return a, np.sign(q) * d / s.Bw
        (a, a1), (b, b1) = one(u, s.b0[0]), one(v, s.b0[1]); W, g = a * b, Q @ np.array([a1 * b, a * b1])
        ex, ey = np.sign(u) * np.maximum(abs(u) - s.box[0], 0), np.sign(v) * np.maximum(abs(v) - s.box[1], 0); d = np.maximum(np.hypot(ex, ey), 1e-300); D = (d, [*(Q @ np.array([ex / d, ey / d])), z, z, z])
    else: r = np.hypot(u, v); n = Q @ np.array([u / r, v / r]); W, W1, _ = smooth((r - s.band[0]) / s.band[1]); g = W1 / s.band[1] * n; D = (np.maximum(r - s.R, 0), [n[0], n[1], z, z, z])
    if s.films(c): G, dG, _, _ = s.wall_weight(x, y, c, D); g = np.array([g[0] * G + W * dG[0], g[1] * G + W * dG[1]]); W = W * G
    return W, g
def back(s, at, rate, t0, t1, x, y, n=4):
    """old places of the points (x, y): path of c from t1 back to t0, in the body's own frame (nought where f = 1). -> places, int div c, int f omega"""
    c = at(t1); S = np.array([*local(s, c, x, y), 0 * x, 0 * x]); h = -(t1 - t0) / n
    def g(t, S):
        c, q = at(t), rate(t); Q = rot(c[2]); X = Q @ S[:2]; V = np.array([q[0] - q[2] * X[1], q[1] + q[2] * X[0]]); f, df = weight(s, c, X[0] + c[0], X[1] + c[1]); return np.array([*((f - 1) * (Q.T @ V)), df[0] * V[0] + df[1] * V[1], f * q[2]])
    for k in range(n): t = t1 + k * h; k1 = g(t, S); k2 = g(t + h / 2, S + h / 2 * k1); k3 = g(t + h / 2, S + h / 2 * k2); k4 = g(t + h, S + h * k3); S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    c = at(t0); X = rot(c[2]) @ S[:2]; return X[0] + c[0], X[1] + c[1], -S[2], -S[3]
def field(s, c, z, x, y):
    """the flow of coefficients z at pose c, at any points"""
    k = inring(s, c, x, y); a, b = np.flatnonzero(k), np.flatnonzero(~k); X, Y = x[a], y[a]; u = np.zeros((2, len(x))); ring = (X, Y, 0 * X)
    if not isinstance(s, Box): ring += (np.hypot(X - c[0], Y - c[1]), np.arctan2(Y - c[1], X - c[0]))
    s.points = lambda c: (ring, (x[b], y[b], 0 * x[b])); R = s.rows(c); del s.points
    for j, (i, F, w) in zip((a, b), R): u[0, j], u[1, j] = (z[i] * F[1]).sum(1), -(z[i] * F[0]).sum(1)
    return u
def oldlines(s, at, rate, t0, t1, which):
    """cut the new pose's pieces also along the images of the OLD pose's break lines (which: faces = the box's four double-knot lines; all = its whole lattice and the room's lines), by a chord a cell; -> the cutter two.py calls"""
    c0, c1 = at(t0), at(t1); E = []; Q0, Q1 = rot(c0[2]), rot(c1[2]); fwd = lambda x, y: np.where(np.isfinite(z := np.array(back(s, at, rate, t1, t0, x, y)[:2])), z, [x, y]).T; a, b = s.box; near = lambda v, h: abs(abs(v) - h) < 1e-9
    for ax, (S, O, h) in enumerate(((s.P, s.T, a), (s.T, s.P, b))):
        for v in S.b[near(S.b, h)] if which == 'faces' else S.b: U = np.array([0 * O.b + v, O.b][::1 - 2 * ax]); X = Q0 @ U; E.append(('ring', 1 - ax, O.b, fwd(X[0] + c0[0], X[1] + c0[1])))
    if which == 'all':
        for ax, (S, O) in enumerate(((s.X, s.Y), (s.Y, s.X))):
            w = np.linspace(O.b[0], O.b[-1], 2 * len(O.b) - 1)
            for v in S.b:
                if abs(v - c0[ax]) < s.ell + max(s.box): X = np.array([0 * w + v, w][::1 - 2 * ax]); E.append(('room', 1 - ax, w, fwd(*X)))
    def go(P, n):
        for kind, ax, b, X in E:
            live = np.arange(P.shape[1])[None] < n[:, None]; m = (P * live[..., None]).sum(1) / n[:, None]; m = m if kind == 'room' else (m - c1[:2]) @ Q1; k = np.clip(np.searchsorted(b, m[:, ax]) - 1, 0, len(b) - 2); p, d = X[k], X[k + 1] - X[k]; d = np.stack([-d[:, 1], d[:, 0]], 1) / np.linalg.norm(d, axis=1)[:, None]
            g = ((P - p[:, None]) * d[:, None]).sum(-1); hit = (g.min(1) < -1e-9) & (g.max(1) > 1e-9)
            if not hit.any(): continue
            parts = [(P[~hit], n[~hit])] + [q[:2] for q in split(P[hit], n[hit], p[hit][:, None], d[hit][:, None])]; w = max(q[0].shape[1] for q in parts); P = np.concatenate([np.concatenate([q[0], np.repeat(q[0][:, -1:], w - q[0].shape[1], 1)], 1) for q in parts]); n = np.concatenate([q[1] for q in parts])
        return P, n
    return go
def march(s, dt, T, pose, rate, fault=None, old='no', **k):
    P = lambda t: np.array(pose(t), float); V = lambda t: np.array(rate(t), float); c = P(0.); x = np.zeros(s.N); q = V(0.); act = set(s.lists(c)[0]); M0 = s.mats(c)[0]; dot = lambda M, a: a @ (M @ a) / 2; out = []; x[:3] = turn(q, -c[2])
    mk = lambda d, i: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (i.shape[0], s.N))
    def go(A, b, f, told, sym=True): y = np.zeros(s.N); y[:3] = told; y[f] = factor(A[f][:, f], sym)((b - A @ y)[f]); return y, (A @ y - b)[:3]
    for n in range(1, round(T / dt) + 1):
        t = n * dt; c1 = P(t); q0, q1 = turn(q, -c1[2]), turn(V(t), -c1[2]); new = s.lists(c1)[0]; f = new[3:]; s.images = oldlines(s, P, V, t - dt, t, old) if old != 'no' and n > 1 else None; R = s.rows(c1); s.images = None; npt = sum(s.npt); XY = list(s.xy); M = K = 0; r = np.zeros(s.N); Ec = 0.; carried = []
        for (i, F, w), (px, py) in zip(R, XY):
            fx, fy, xx, xy, yy = F[:5]; W = w[:, None]; Bx, By = mk(fx, i), mk(fy, i); M = M + s.rho * (mk(W * fx, i).T @ Bx + mk(W * fy, i).T @ By); K = K + s.nu * (mk(W * (xx - yy), i).T @ mk(xx - yy, i) + 4 * mk(W * xy, i).T @ mk(xy, i))
            ox, oy, dv, an = back(s, P, V, t - dt, t, px, py); u = field(s, c, x, ox, oy); C, S = np.cos(an), np.sin(an); u = np.exp(-dv / 2 * (fault != 'nosize')) * np.array([C * u[0] - S * u[1], S * u[0] + C * u[1]]); carried.append(u)
            r += np.bincount(i.ravel(), (s.rho * W * (fy * u[0][:, None] - fx * u[1][:, None])).ravel(), s.N); Ec += s.rho * (w @ (u**2).sum(0)) / 2
        M, K = M.tocsr(), K.tocsr(); z, R1 = go(M, r, f, q0); l1 = 0.; N = J = 0
        for (i, F, w), (px, py), uo in zip(R, XY, carried):
            fx, fy, xx, xy, yy = F[:5]; W = s.rho * w[:, None]; u, v = (z[i] * fy).sum(1), -(z[i] * fx).sum(1); l1 += s.rho * (w @ ((u - uo[0])**2 + (v - uo[1])**2)) / 2; g = np.where(inring(s, c1, px, py), weight(s, c1, px, py)[0], 0.); a, b = (u - g * (q[0] - q[2] * (py - c1[1])))[:, None], (v - g * (q[1] + q[2] * (px - c1[0])))[:, None]
            wx, wy = mk(W * fx, i).T, mk(W * fy, i).T; N = N + wy @ mk(a * xy + b * yy, i) + wx @ mk(a * xx + b * xy, i); o = q[2] * g[:, None] * (fault != 'noturn'); J = J + wy @ mk(o * fx, i) - wx @ mk(o * fy, i)
        S = (dt / 2 * ((N - N.T) / 2 if fault != 'skew' else N) + dt / 2 * J).tocsr(); y, R2 = go((M + S).tocsr(), M @ z - S @ z, f, q0, False); x1, R3 = go((M + dt * K).tocsr(), M @ y, f, q1)
        E0, E1, D, l2, W0, W1 = dot(M0, x), dot(M, x1), dt * x1 @ (K @ x1), dot(M, x1 - y), (R1 + R2) @ q0, R3 @ q1; nw = set(new)
        out.append(dict(t=t, F=turn(R1 + R2 + R3, c1[2]) / dt, q=V(t), c=c1, E=E1, W=W0 + W1, D=D, handed=dot(M, y) - W0, loss=l1 + l2, loss1=l1, loss2=l2, sums=Ec - E0, book=E1 - E0 + D + l1 + l2 - W0 - W1 - (Ec - E0), n=len(new), born=len(nw - act), dropped=len(act - nw), pts=npt))
        x, c, act, M0, q = x1, c1, nw, M, V(t)
    return out

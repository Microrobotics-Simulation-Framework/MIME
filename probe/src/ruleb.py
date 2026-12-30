"""ruleb.py: the one step rule for several bodies on multi.py (several grids, films between them); told straight motions. c = sum over bodies of weight x that body's motion
1. old field carried along the paths of c, size kept, projected on the new functions  2. centred skew transport relative to c at the new pose  3. symmetric positive core"""
import numpy as np, scipy.sparse as sp
from multi import mul, comp, one_minus, fade, film, gather, lin, flow, Re
def frame(s, C, V, X):
    """c and div c at the points: the weights are those of multi.py's rows"""
    px, py = X[:, 0], X[:, 1]; T = [b.dist(c, px, py) for b, c in zip(s.B, C)]; P = T + [w.dist(None, px, py) for w in s.W]; Ls = [(b.L, b.B) for b in s.B] + [(w.L, w.B) for w in s.W]; f = [comp(D, *(lambda a, b, c: (a, b / B, c / B**2))(*fade((D[0] - (L - B)) / B))) for D, (L, B) in zip(P, Ls)]; c = np.zeros((len(X), 2)); d = np.zeros(len(X))
    for i in range(len(T)):
        if not abs(V[i]).any(): continue
        k = np.flatnonzero(T[i][0] < s.B[i].L); W = [v[k] for v in f[i]]; pi = [v[k] for v in T[i]]
        for j in range(len(P)):
            if j != i: pj = [v[k] for v in P[j]]; S = [np.maximum(pi[0] + pj[0], 1e-300)] + [a + b for a, b in zip(pi[1:], pj[1:])]; t = mul(pi, comp(S, 1 / S[0], -1 / S[0]**2, 0 * S[0])); W = mul(W, one_minus(mul([v[k] for v in f[j]], comp(t, *film(np.clip(t[0], 0, 1))))))
        vx, vy = V[i][0] - V[i][2] * (py[k] - C[i][1]), V[i][1] + V[i][2] * (px[k] - C[i][0]); c[k, 0] += W[0] * vx; c[k, 1] += W[0] * vy; d[k] += W[1] * vx + W[2] * vy
    return c, d
def march(s, dt, T, pose, rate, say=None, fault=None, n_=64, **kw):
    P, V = (lambda t: np.array(pose(t), float)), (lambda t: np.array(rate(t), float)); c = P(0.); q = V(0.); x = np.zeros(s.N); x[s.told] = q.ravel(); M0 = s.assemble(c, False)[0]; act = s.on(M0); out = []; dot = lambda M, a: a @ (M @ a) / 2; assert abs(V(T)[:, 2]).max() == 0
    for n in range(1, round(T / dt) + 1):
        t = n * dt; c1 = P(t); q1 = V(t); X, w = s.points(c1); R = s.rows(c1, X, w); M, K = s.mass(R); new = s.on(M); f = np.setdiff1d(new, s.told); Y = X.copy(); L = np.zeros(len(X)); h = dt / n_; s.sunk = 0.
        for m in range(n_):          # path of c back in time, only where it moves
            z = t - m * h; k1, d1 = frame(s, P(z), V(z), Y); k2, d2 = frame(s, P(z - h / 2), V(z - h / 2), Y - h / 2 * k1); k3, d3 = frame(s, P(z - h / 2), V(z - h / 2), Y - h / 2 * k2); k4, d4 = frame(s, P(z - h), V(z - h), Y - h * k3); Y = Y - h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); L += h / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        u = flow(s, c, Y, x) * np.exp(-L / 2)[:, None]; r = np.zeros(s.N); told = np.zeros(s.N); told[s.told] = q.ravel(); e1 = told.copy(); e1[s.told] = q1.ravel(); Ec = s.rho * (w @ (u**2).sum(1)) / 2
        for idx, F, w_, ptr, k, _ in R: np.add.at(r, idx.ravel(), (s.rho * w_[:, None] * (F[1] * u[k, :1] - F[0] * u[k, 1:])).ravel() * (idx.ravel() >= 0))
        A = sp.csr_matrix(M); z, R1 = lin(A, r, f, told); N = np.zeros((s.N, s.N)); cc = frame(s, c1, q, X)[0]
        for idx, F, w_, ptr, k, _ in R: g = np.where(idx >= 0, z[idx], 0); a, b = ((g * F[1]).sum(1) - cc[k, 0])[:, None], (-(g * F[0]).sum(1) - cc[k, 1])[:, None]; gather(N, idx, ptr, np.ascontiguousarray(F[:2]), np.stack([a * F[2] + b * F[3], a * F[3] + b * F[4]]), s.rho * w_)
        S = sp.csr_matrix(dt / 2 * ((N - N.T) / 2 if fault != 'skew' else N)); y, R2 = lin(sp.csr_matrix(A + S), A @ z - S @ z, f, told, False); x1, R3 = lin(sp.csr_matrix(A + dt * sp.csr_matrix(K)), A @ y, f, e1)
        R1, R2, R3 = R1[s.told], R2[s.told], R3[s.told]; E0, E1, D, W0, W1, l2 = dot(M0, x), dot(M, x1), dt * x1 @ (K @ x1), (R1 + R2) @ q.ravel(), R3 @ q1.ravel(), dot(M, x1 - y); l1 = Ec - dot(M, z) + R1 @ q.ravel(); o_, new_ = set(act), set(new)
        out.append(dict(t=t, F=((R1 + R2 + R3) / dt).reshape(s.nbod, 3), q=q1, c=c1, E=E1, W=W0 + W1, D=D, false=E1 - E0 + D - W0 - W1, loss1=l1, loss2=l2, sums=Ec - E0, book=E1 - E0 + D + l1 + l2 - W0 - W1 - (Ec - E0), n=len(new), born=len(new_ - o_), dropped=len(o_ - new_), pts=len(w), per_point=s.per_point, sunk=s.sunk))
        if say: say(out[-1])
        x, c, act, M0, q = x1, c1, new, M, q1
        if not np.isfinite(E1): break
    return out

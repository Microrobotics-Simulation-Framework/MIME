"""bie.py in 80-bit arithmetic: matrix and residuals in long double, factorisation in double, refined until the change stops.  For long thin films, whose
pressure is 1e9 and more times the wall stress.  Curves are closed to 80 bits first (common end points; arcs rebuilt from their ends and radius)."""
import numpy as np, bie
from scipy.linalg import lu_factor, lu_solve
D, Z = np.longdouble, np.clongdouble; P = 16; PI = D('3.14159265358979323846264338327950288')
def gauss(n):
    x = np.polynomial.legendre.leggauss(n)[0].astype(D)
    for _ in range(4):
        a, b = np.ones(n, D), x.copy()
        for k in range(1, n): a, b = b, ((2 * k + 1) * x * b - k * a) / D(k + 1)
        d = n * (x * b - a) / (x * x - 1); x = x - b / d
    a, b = np.ones(n, D), x.copy()
    for k in range(1, n): a, b = b, ((2 * k + 1) * x * b - k * a) / D(k + 1)
    d = n * (x * b - a) / (x * x - 1); return x, 2 / ((1 - x * x) * d * d)
T, WG = gauss(P)
def inv(A):
    n = len(A); M = np.concatenate([A.astype(Z), np.eye(n, dtype=Z)], 1)
    for i in range(n): p = i + np.argmax(abs(M[i:, i])); M[[i, p]] = M[[p, i]]; M[i] = M[i] / M[i, i]; f = M[:, i].copy(); f[i] = 0; M -= f[:, None] * M[i]
    return M[:, n:]
def ends(s): 
    if s[0] == 'l': return [Z(D(q[0]) + 1j * D(q[1])) for q in s[1:3]]
    c = D(s[1][0]) + 1j * D(s[1][1]); return [Z(c + D(s[2]) * np.exp(1j * Z(D(a)))) for a in s[3:5]]
NF = 48; TF, WF = gauss(NF)
def legv(t): V = [np.ones(len(t), D), t]; [V.append(((2 * k + 1) * t * V[k] - k * V[k - 1]) / D(k + 1)) for k in range(1, P - 1)]; return np.stack(V, 1)
UP = legv(TF) @ inv(legv(T)).real                                          # from the panel's nodes to 48 nodes
def halves(S):
    """no arc over a quarter turn (a half circle is not fixed by its ends and radius)"""
    o = []
    for s in S: n = 1 if s[0] == 'l' else int(np.ceil(abs(s[4] - s[3]) / 1.7)); o += [s] if n == 1 else [('a', s[1], s[2], s[3] + (s[4] - s[3]) * k / n, s[3] + (s[4] - s[3]) * (k + 1) / n) for k in range(n)]
    return o
def close(S):
    """segments as ('l', A, B) or ('a', C, r, a0, da) in 80 bits with common ends"""
    n = len(S); E = [ends(s) for s in S]; V = [(E[i][0] + E[i - 1][1]) / 2 for i in range(n)]; o = []
    for i, s in enumerate(S):
        A, B = V[i], V[(i + 1) % n]
        if s[0] == 'l': o.append(('l', A, B)); continue
        r = D(s[2]); d = B - A; h = np.sqrt(r * r - abs(d)**2 / 4); g = 1 if s[4] > s[3] else -1; big = abs(s[4] - s[3]) > np.pi; C = (A + B) / 2 + 1j * d / abs(d) * h * g * (-1 if big else 1); a0 = np.log((A - C) / r).imag; e = (B - C) / (A - C); da = np.log(e / abs(e)).imag
        if big: da += -2 * PI * np.sign(da)
        o.append(('a', C, r, a0, da))
    return o
class Pan:
    def __init__(p, s, t0, t1, c):
        t0, t1 = D(t0), D(t1); p.c, p.kind = c, s[0]; t = t0 + (t1 - t0) * (T + 1) / 2; tf = t0 + (t1 - t0) * (TF + 1) / 2
        if s[0] == 'l': A, B = s[1:]; f = lambda t: A + (B - A) * t; p.tan = np.full(P, (B - A) / abs(B - A)); p.L = abs(B - A) * (t1 - t0)
        else: C, r, a0, da = s[1:]; p.C, p.r = C, r; f = lambda t: C + r * np.exp(1j * (a0 + da * t).astype(Z) if isinstance(t, np.ndarray) else 1j * Z(a0 + da * t)); p.tan = 1j * np.sign(da) * np.exp(1j * (a0 + da * t).astype(Z)); p.L = r * abs(da) * (t1 - t0)
        p.z, p.zf, p.a, p.b = f(t), f(tf), f(t0), f(t1); p.w = p.L * WG / 2; p.wf = p.L * WF / 2
def near(p, z):
    c, h = (p.a + p.b) / 2, (p.b - p.a) / 2; w, x = (p.z - c) / h, (z - c) / h; n = len(z); lo = np.log(-1 - x); j0 = np.log(1 - x) - lo; j0 = j0.real + 1j * ((j0.imag + PI) % (2 * PI) - PI)
    if p.kind == 'a': up = w[P // 2].imag; l = (np.sign(x.imag) == np.sign(up)) & (abs(z - p.C) - p.r < -1e-17 * p.r); j0 = np.where(l, j0 - 2j * PI * np.sign(up), j0)
    J = np.empty((n, P + 1), Z); J[:, 0] = j0
    for k in range(1, P + 1): J[:, k] = x * J[:, k - 1] + D(1 - (-1)**k) / k
    k = np.arange(P); hi = lo + j0; sg = np.array([(-1)**(i + 1) for i in k]); I = (hi[:, None] - sg * lo[:, None] - J[:, 1:]) / (k + 1).astype(D); V = inv(w[:, None] ** k); sd = abs(h) / (p.tan * abs(h) / h)
    return ((I @ V) * sd).real + np.log(abs(h)) * p.w, -np.conj(h) / h * (np.conj(x)[:, None] - np.conj(w)[None]) * ((J[:, :P] @ V) * sd)
def solve(pan, cen):
    z = np.concatenate([p.z for p in pan]); N = len(z); nb = len(cen); M = np.empty((2 * N, 2 * N), D)
    for i, p in enumerate(pan):
        s = slice(i * P, i * P + P); s2 = slice(N + i * P, N + i * P + P); r = z[:, None] - p.z[None]; r[s] = 1; A1 = -np.log(abs(r)) * p.w; A2 = np.conj(r) / r * p.w; x = abs(z - (p.a + p.b) / 2) / (max(abs(p.b - p.a), .6 * p.L) / 2); q = x < 1.3; q[s] = True; m = (x < 3.3) & ~q; rf = z[m][:, None] - p.zf[None]; lg, ca = near(p, z[q]); A1[q] = -lg; A2[q] = ca; A1[m] = -(np.log(abs(rf)) * p.wf) @ UP; A2[m] = (np.conj(rf) / rf * p.wf) @ UP; A1 = (A1 + p.w / 2) / (4 * PI); A2 = np.conj(A2) / (8 * PI)
        M[:N, s] = A1 + A2.real; M[:N, s2] = A2.imag; M[N:, s] = A2.imag; M[N:, s2] = A1 - A2.real
    w = np.concatenate([p.w for p in pan]); n = -1j * np.concatenate([p.tan for p in pan]); c = np.repeat([p.c for p in pan], P); W = np.r_[w, w]
    U = np.zeros((2 * N, 3 * nb), D); nn = []
    for k in range(nb + 1): m = c == k; v = np.r_[n.real * m, n.imag * m]; nn.append(v / np.sqrt(np.sum(w[m])))
    for b, q in enumerate(cen): m = c == b; U[:N, 3 * b] = m; U[N:, 3 * b + 1] = m; U[:N, 3 * b + 2] = -(z.imag - D(q[1])) * m; U[N:, 3 * b + 2] = (z.real - D(q[0])) * m
    nn = np.array(nn); Md = M.astype(float, order='F'); Md += nn.T.astype(float) @ (nn * W).astype(float); f = lu_factor(Md, overwrite_a=True, check_finite=False); X = np.zeros_like(U); h = []; blk = range(0, 2 * N, 1000)
    for it in range(12):
        r = np.concatenate([U[k:k + 1000] - M[k:k + 1000] @ X for k in blk]) - nn.T @ (nn @ (W[:, None] * X)); d = lu_solve(f, r.astype(float)); X = X + d; R = U.T @ (W[:, None] * X); q = np.diag(R); h.append(float(np.max(abs(U.T @ (W[:, None] * d)).diagonal() / abs(q))))
        if h[-1] < 1e-11 or it > 3 and h[-1] > .3 * h[-2]: break
    return R.astype(float), h, X
def two(curves, cen, nmax=7650, fac=1., rounds=5, tol=1e-9):
    """panels split where the density's last three Legendre numbers are not small, until the values stop; error: the last round's change, the last correction, the asymmetry"""
    curves = [halves(S) for S in curves]; Q = [close(S) for S in curves]; ix = {id(s): (c, i) for c, S in enumerate(curves) for i, s in enumerate(S)}; pan = bie.start(curves, fac=fac, arc=.2, levels=16, joints=sum(len(S) for S in curves) < 40); o = []; LV = np.linalg.inv(np.polynomial.legendre.legvander(T.astype(float), P - 1))
    if len(pan) * P > nmax: raise ValueError(f'too many nodes {len(pan) * P}')
    for it in range(rounds):
        R, h, X = solve([Pan(Q[c][i], p.t0, p.t1, c) for p in pan for c, i in [ix[id(p.s)]]], cen); o.append((R, h, len(pan) * P)); d = np.diag(R)
        if it and np.max(abs(np.diag(o[-2][0]) / d - 1)) < 1e-9: break
        f = X.astype(float).reshape(2, len(pan), P, -1); co = np.einsum('kq,dpqm->dpkm', LV, f); L = np.array([float(p.L) for p in pan]); tot = (np.sqrt((f**2).sum(0)).mean(1) * L[:, None]).sum(0); e = (np.sqrt((co[:, :, -3:]**2).sum((0, 2))) * L[:, None] / tot).max(1); bad = e > tol
        if bad.sum() < .15 * len(pan): bad = e >= np.quantile(e, .85)
        room = nmax // P - len(pan)
        if room < 8: break
        if bad.sum() > room: bad = e >= np.sort(e)[-room]
        pan = [q for p, b in zip(pan, bad) for q in (p.cut() if b else [p])]
    R, h, n = o[-1]; d = np.diag(R); s = 1 / np.sqrt(abs(d)); c = abs(np.diag(o[-2][0]) / d - 1) if len(o) > 1 else np.ones(len(d)); e = np.maximum(np.maximum(c, h[-1]), abs(s[:, None] * (R - R.T) * s).max(1)); return dict(R=(.5 * (R + R.T)).tolist(), err=e.tolist(), nodes=[q[2] for q in o], vals=[np.diag(q[0]).tolist() for q in o], hist=h, q=80)
if __name__ == '__main__':
    import time; from bie import circ, box, poly; t = time.time(); np.set_printoptions(precision=14)
    print('concentric', [(np.diag(np.array(two([circ((0, 0), 1.), circ((0, 0), k)], [(0, 0)])['R'])) / [ex, ex, 4 * np.pi * k * k / (k * k - 1)] - 1).tolist() for k in (2.5, 1.001) for ex in [float(4 * np.pi / (np.log(D(k)) - (D(k)**2 - 1) / (D(k)**2 + 1)))]], time.time() - t, flush=True)
    for k in (1.01, 1.001, 1.0003): R, i = bie.resistance([circ((0, 0), 1.), circ((0, 0), k)], [(0, 0)], rounds=2); print('  in double', k, np.diag(R) / float(4 * np.pi / (np.log(D(k)) - (D(k)**2 - 1) / (D(k)**2 + 1))) - 1); r = two([circ((0, 0), 1.), circ((0, 0), k)], [(0, 0)]); print('  in 80 bits', np.diag(np.array(r['R'])) / float(4 * np.pi / (np.log(D(k)) - (D(k)**2 - 1) / (D(k)**2 + 1))) - 1, r['err'], r['hist'], r['nodes'], time.time() - t, flush=True)

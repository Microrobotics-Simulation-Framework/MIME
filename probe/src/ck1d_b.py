"""1-D check: sliver dependence of a rigid-plus-scaled-deformation split, for two continuations of the
deformation functions outside the body (A: the hat itself; L: the face value times the body's lift)."""
import numpy as np
from numpy.polynomial.legendre import leggauss

Lx, N, xb = 3.0, 100, 2.207
rf, rs, eta, dt = 1.0, 2.0, 1.0, 0.1
h = Lx / N
nodes = np.linspace(0, Lx, N + 1)

def hats(x):
    x = np.atleast_1d(x)
    return np.maximum(0, 1 - np.abs(x[:, None] - nodes[None, :]) / h)

def build(xa, form):
    brk = np.unique(np.concatenate([nodes, [xa, xb]]))
    g, gw = leggauss(8)
    X = np.concatenate([(a + b) / 2 + (b - a) / 2 * g for a, b in zip(brk[:-1], brk[1:])])
    W = np.concatenate([(b - a) / 2 * gw for a, b in zip(brk[:-1], brk[1:])])
    inb = (X > xa) & (X < xb); rho = np.where(inb, rs, rf)
    PH = hats(X)
    DPH = np.where(np.abs(X[:, None] - nodes[None, :]) < h, -np.sign(X[:, None] - nodes[None, :]) / h, 0.0)
    left = X < xa
    db = np.where(left, xa - X, X - xb); ddb = np.where(left, -1.0, 1.0)
    P = 1 / db + 1 / X + 1 / (Lx - X); dP = -ddb / db**2 - 1 / X**2 + 1 / (Lx - X)**2
    q = (1 / db) / P; dq = (-ddb / db**2) / P - (1 / db) * dP / P**2
    w = 1 / (1 + h * P); dw = -h * dP / (1 + h * P)**2
    q = np.where(inb, 1.0, q); dq = np.where(inb, 0.0, dq); w = np.where(inb, 0.0, w); dw = np.where(inb, 0.0, dw)
    fl = [i for i in range(N + 1) if (nodes[i] - h < xa) or (nodes[i] + h > xb)]
    bd = [j for j in range(N + 1) if (nodes[j] + h > xa) and (nodes[j] - h < xb)]
    if form == "A":
        bv = [PH[:, j] for j in bd]; bdv = [DPH[:, j] for j in bd]
    else:
        fa, fb = hats(xa)[0], hats(xb)[0]
        bv = [np.where(inb, PH[:, j], q * np.where(left, fa[j], fb[j])) for j in bd]
        bdv = [np.where(inb, DPH[:, j], dq * np.where(left, fa[j], fb[j])) for j in bd]
    BV = np.column_stack([q] + [w * PH[:, i] for i in fl] + bv)
    BD = np.column_stack([dq] + [dw * PH[:, i] + w * DPH[:, i] for i in fl] + bdv)
    nf = 1 + len(fl)
    mg = (W * rho * inb) @ BV[:, nf:]
    Z = np.linalg.svd(mg[None, :])[2][1:].T
    G = np.zeros((BV.shape[1], nf + Z.shape[1])); G[:nf, :nf] = np.eye(nf); G[nf:, nf:] = Z
    BV, BD = BV @ G, BD @ G
    MV = BV.T @ (BV * (W * rho)[:, None]) + BD.T @ (BD * (W * dt * eta * (~inb))[:, None])
    K = BD.T @ (BD * (W * dt * dt * inb)[:, None])
    f = np.where(inb, 1 + 3 * np.sin(2 * np.pi * X / Lx), 0.5)
    r0 = BV.T @ (W * dt * f)
    return MV, K, r0, nf

def solve(MV, K, r0, nf, eps):
    s = np.ones(len(r0)); s[nf:] = np.sqrt(eps)
    H = MV * s[:, None] * s[None, :]; H[nf:, nf:] += K[nf:, nf:]
    x = np.linalg.solve(H, s * r0)
    D = np.zeros_like(H); D[:nf, :nf] = H[:nf, :nf]; D[nf:, nf:] = H[nf:, nf:]
    Lc = np.linalg.cholesky(D); Hp = np.linalg.solve(Lc, np.linalg.solve(Lc, H).T)
    ev = np.linalg.eigvalsh((Hp + Hp.T) / 2)
    Hb = H[nf:, nf:]; d = 1 / np.sqrt(np.diag(Hb)); eb = np.linalg.eigvalsh(Hb * d[:, None] * d[None, :])
    return x[0], np.abs(x[nf:]).max(), ev[-1] / ev[0], max(ev[-1] - 1, 1 - ev[0]), eb[-1] / eb[0]

for form in ("A", "L"):
    print(f"== form {form} ==")
    for sl in (0.5, 0.233333, 0.1, 1e-2, 1e-3, 1e-4, 1e-6):
        MV, K, r0, nf = build(1.02 - sl * h, form)
        U0, b0, c0, t0, k0 = solve(MV, K, r0, nf, 0.0)
        U8, b8, c8, t8, k8 = solve(MV, K, r0, nf, 1e-8)
        U4, b4, c4, t4, k4 = solve(MV, K, r0, nf, 1e-4)
        U1, b1, c1, t1, k1 = solve(MV, K, r0, nf, 1.0)
        U12, b12, c12, t12, k12 = solve(MV, K, r0, nf, 1e-12)
        print(f"s {sl:8.1e}  U0 {U0:.12f}  max|b| at 0: {b0:.1e}  c(1e-8) {abs(U8 - U0) / (1e-8 * abs(U0)):10.4e}  c(1e-4) {abs(U4 - U0) / (1e-4 * abs(U0)):10.4e}"
              f"  (U(1)-U0)/U0 {(U1 - U0) / U0:+.4f}  t(1e-8) {t8 / 1e-4:10.4e}  cond vs blocks at 1, 1e-4, 1e-12: {c1:8.3f} {c4:8.4f} {c12:.7f}"
              f"  cond def block at 1, 1e-12: {k1:9.3e} {k12:9.3e}")

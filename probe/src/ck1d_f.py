"""1-D check of a rigid-plus-scaled-deformation split against the plain displacement form; deformation continued outside by the lift.
Line [0,Lx], hats on a uniform lattice, a body on [xa,xb], viscous medium outside. One quadratic potential a step."""
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss

Lx, N, xa, xb = 3.0, 100, 1.013, 2.207
rf, rs, eta, dt = 1.0, 2.0, 1.0, 0.1
h = Lx / N
EPS = [1.0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0.0]

# quadrature: segments between nodes and faces, 8 Gauss points each
brk = np.unique(np.concatenate([np.linspace(0, Lx, N + 1), [xa, xb]]))
g, gw = leggauss(8)
X = np.concatenate([(a + b) / 2 + (b - a) / 2 * g for a, b in zip(brk[:-1], brk[1:])])
W = np.concatenate([(b - a) / 2 * gw for a, b in zip(brk[:-1], brk[1:])])
inb = (X > xa) & (X < xb)
rho = np.where(inb, rs, rf)
nodes = np.linspace(0, Lx, N + 1)
PH = np.maximum(0, 1 - np.abs(X[:, None] - nodes[None, :]) / h)          # hats
DPH = np.where(np.abs(X[:, None] - nodes[None, :]) < h, -np.sign(X[:, None] - nodes[None, :]) / h, 0.0)

def lift_weight():
    db = np.where(X < xa, xa - X, X - xb); ddb = np.where(X < xa, -1.0, 1.0)
    P = 1 / db + 1 / X + 1 / (Lx - X)
    dP = -ddb / db**2 - 1 / X**2 + 1 / (Lx - X)**2
    q = (1 / db) / P; dq = (-ddb / db**2) / P - (1 / db) * dP / P**2
    w = 1 / (1 + h * P); dw = -h * dP / (1 + h * P)**2
    q = np.where(inb, 1.0, q); dq = np.where(inb, 0.0, dq)
    w = np.where(inb, 0.0, w); dw = np.where(inb, 0.0, dw)
    return q, dq, w, dw
q, dq, w, dw = lift_weight()

fl = [i for i in range(N + 1) if (nodes[i] - h < xa) or (nodes[i] + h > xb)]      # hats meeting the fluid
bd = [j for j in range(N + 1) if (nodes[j] + h > xa) and (nodes[j] - h < xb)]     # hats meeting the body
# split basis: columns [U | a | b]
left = X < xa
fa = np.maximum(0, 1 - np.abs(xa - nodes) / h); fb = np.maximum(0, 1 - np.abs(xb - nodes) / h)   # hats' values on the two faces
BV = np.column_stack([q] + [w * PH[:, i] for i in fl] + [np.where(inb, PH[:, j], q * np.where(left, fa[j], fb[j])) for j in bd])
BD = np.column_stack([dq] + [dw * PH[:, i] + w * DPH[:, i] for i in fl] + [np.where(inb, DPH[:, j], dq * np.where(left, fa[j], fb[j])) for j in bd])
nf, nb = 1 + len(fl), len(bd)
# gauge: int_body rho b = 0, by an orthonormal basis of its null space
mg = (W * rho * inb) @ BV[:, nf:]
Z = np.linalg.svd(mg[None, :])[2][1:].T
# plain basis: interior hats
it = list(range(1, N))
PV, PD = PH[:, it], DPH[:, it]

def mats(BV, BD, T):
    BV, BD, Wt = BV.astype(T), BD.astype(T), W.astype(T)
    M = BV.T @ (BV * (Wt * rho.astype(T))[:, None])
    V = BD.T @ (BD * (Wt * (dt * eta * (~inb)).astype(T))[:, None])
    K = BD.T @ (BD * (Wt * (dt * dt * inb).astype(T))[:, None])
    return M, V, K

def split_sys(eps, T, ustar, zeta, f, gauge=True, nob=False):
    """Returns H, rhs, and the map from unknowns to (value, derivative) columns scaled."""
    Zm = Z if gauge else np.eye(nb)
    G = np.zeros((nf + nb, nf + Zm.shape[1])); G[:nf, :nf] = np.eye(nf); G[nf:, nf:] = Zm
    if nob: G = G[:, :nf]
    s = np.ones(G.shape[1]); s[nf:] = np.sqrt(eps)
    Bv, Bd = (BV @ G).astype(T), (BD @ G).astype(T)
    M, V, K = mats(Bv, Bd, T)
    sT = s.astype(T)
    H = (M + V) * sT[:, None] * sT[None, :]
    H[nf:, nf:] += K[nf:, nf:]                      # elastic block: no eps in it
    Wt = W.astype(T)
    r = sT * (Bv.T @ (Wt * (rho * ustar + dt * f).astype(T))) 
    r[nf:] -= Bd[:, nf:].T @ (Wt * (dt * inb * zeta).astype(T))
    return H, r, Bv * sT[None, :], Bd, s

def plain_sys(eps, T, ustar, strain, f):
    M, V, K = mats(PV, PD, T)
    H = M + V + K / T(eps)
    Wt = W.astype(T)
    r = PV.astype(T).T @ (Wt * (rho * ustar + dt * f).astype(T)) - PD.astype(T).T @ (Wt * (dt * inb * strain).astype(T)) / T(eps)
    return H, r

def cond_sym(A):
    e = np.linalg.eigvalsh(A.astype(np.float64)); return e[-1] / e[0], e

def dscale(A):
    d = 1 / np.sqrt(np.diag(A)); return A * d[:, None] * d[None, :]

def pcg(A, b, apply_prec, tol, maxit):
    x = np.zeros_like(b); r = b.copy(); z = apply_prec(r); p = z.copy(); rz = r @ z; n0 = np.linalg.norm(b)
    if n0 == 0: return x, 0, True
    for k in range(1, maxit + 1):
        Ap = A @ p; al = rz / (p @ Ap); x = x + al * p; r = r - al * Ap
        if not np.isfinite(r).all(): return x, k, False
        if np.linalg.norm(r) <= tol * n0: return x, k, True
        z = apply_prec(r); rz2 = r @ z; p = z + (rz2 / rz) * p; rz = rz2
    return x, maxit, False

fload = np.where(inb, 1 + 3 * np.sin(2 * np.pi * X / Lx), 0.5)
zero = np.zeros_like(X)
print("== single step, loads; split form ==")
out = {}
for T in (np.float64, np.float32):
    Hr, rr, _, _, _ = split_sys(0.0, T, zero, zero, fload, nob=True)
    Urig = np.linalg.solve(Hr, rr)[0]
    tol = 1e-10 if T is np.float64 else 1e-5
    _, kr, _ = pcg(Hr, rr, lambda v, d=np.diag(Hr): v / d, tol, 20 * len(rr))
    print(f"[{T.__name__}] rigid form: U = {Urig!r}, diagonal CG count {kr}")
    for eps in EPS:
        H, r, Bv, Bd, s = split_sys(eps, T, zero, zero, fload)
        x = np.linalg.solve(H, r); U = x[0]
        out[(T.__name__, eps)] = U
        D = np.zeros_like(H); D[:nf, :nf] = H[:nf, :nf]; D[nf:, nf:] = H[nf:, nf:]
        Lc = np.linalg.cholesky(D.astype(np.float64))
        Hp = np.linalg.solve(Lc, np.linalg.solve(Lc, H.astype(np.float64)).T)
        cj, ev = cond_sym((Hp + Hp.T) / 2)
        cb, _ = cond_sym(dscale(H[nf:, nf:].astype(np.float64)))
        cf, _ = cond_sym(dscale(H[:nf, :nf].astype(np.float64)))
        Di = np.linalg.inv(D.astype(np.float64)).astype(T)
        _, k1, ok1 = pcg(H, r, lambda v: Di @ v, tol, 20 * len(r))
        xj, k2, ok2 = pcg(H, r, lambda v, d=np.diag(H): v / d, tol, 20 * len(r))
        bmax = np.abs(x[nf:]).max()
        line = (f"eps {eps:7.0e}  U-Urig rel {abs(U - Urig) / abs(Urig):9.2e}  max|b| {bmax:9.2e}  cond(H vs blocks) {cj:.6f} (-1: {max(ev[-1]-1,1-ev[0]):8.1e})"
                f"  cond(def block) {cb:9.3e}  cond(rigid block) {cf:9.3e}  CG blocks {k1}{'' if ok1 else '!'}  CG diag {k2}{'' if ok2 else '!'}")
        if eps == 0.0: line += f"  bits equal to rigid: {U == Urig}  (diff {float(U) - float(Urig):.1e})"
        print(line)
    if T is np.float32:
        print("float32 against float64, split: " + "  ".join(f"{eps:.0e}:{abs(out[('float32', eps)] - out[('float64', eps)]) / abs(out[('float64', eps)]):.1e}" for eps in EPS))

print("== second control: split with no gauge ==")
for eps in (1.0, 1e-6, 1e-12, 0.0):
    H = split_sys(eps, np.float64, zero, zero, fload, gauge=False)[0]
    print(f"eps {eps:7.0e}  cond(def block, scaled) {cond_sym(dscale(H[nf:, nf:]))[0]:9.3e}   cond(whole, scaled) {cond_sym(dscale(H))[0]:9.3e}")

print("== unsplit control ==")
bm = (W * inb) / (W * inb).sum()
ref = {}
for T in (np.float64, np.float32):
    tol = 1e-10 if T is np.float64 else 1e-5
    for eps in EPS[:-1]:
        H, r = plain_sys(eps, T, zero, zero, fload)
        with np.errstate(all="ignore"):
            try: x = np.linalg.solve(H, r)
            except np.linalg.LinAlgError: x = np.full(len(r), np.nan, T)
            ub = bm @ (PV @ x.astype(np.float64))
            strain = np.abs((PD @ x.astype(np.float64))[inb]).max()
            if T is np.float64: ref[eps] = ub
            c = cond_sym(dscale(H.astype(np.float64)))[0]
            xj, k, ok = pcg(H, r, lambda v, d=np.diag(H): v / d, tol, 20 * len(r))
            ubj = bm @ (PV @ xj.astype(np.float64))
        print(f"[{T.__name__}] eps {eps:7.0e}  cond(scaled) {c:9.3e}  body mean vel {ub:.9e}  rel to own float64 {abs(ub - ref[eps]) / abs(ref[eps]):8.1e}"
              f"  max strain rate in body {strain:8.1e}  CG diag {k}{'' if ok else '!'} (CG answer rel {abs(ubj - ref[eps]) / abs(ref[eps]):8.1e})")

print("== 200 free steps from a non-rigid pulse: energy ==")
pulse = np.where(inb, 1 + np.sin(3 * np.pi * (X - xa) / (xb - xa)), 0.0)
for eps in (1.0, 1e-4, 1e-8, 1e-12, 0.0):
    u, zeta = pulse.copy(), zero.copy(); E = []; Us = []
    for n in range(200):
        H, r, Bv, Bd, s = split_sys(eps, np.float64, u, zeta, zero)
        x = np.linalg.solve(H, r)
        u = Bv @ x; zeta = zeta + dt * inb * (Bd[:, nf:] @ x[nf:]); Us.append(x[0])
        E.append(0.5 * (W * rho * u * u).sum() + 0.5 * (W * inb * zeta * zeta).sum())
    E0 = 0.5 * (W * rho * pulse * pulse).sum(); E = np.array([E0] + E); d = np.diff(E)
    print(f"eps {eps:7.0e}  rises over 1e-13 E0: {(d > 1e-13 * E0).sum()} of 200  largest step change {d.max() / E0:+.2e}  E1/E0 {E[1] / E0:.6f}  E200/E0 {E[-1] / E0:.3e}  U after 1, 10 steps {Us[0]:.9f} {Us[9]:.9f}")

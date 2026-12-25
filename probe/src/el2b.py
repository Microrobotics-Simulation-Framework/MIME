"""2-D elastic mesh in vacuum, node velocities as unknowns, backward Euler, x += dt v.
Law W = mu |F|^2 / 2 + U(J).  Force variants:
  mid   : mu F_mid + U'(J1) cof(F_mid)          (discrete gradient in 2-D)
  start : mu F1 + U'(J0 + cof F0 : dF) cof(F0)  (a convex minimisation; control)
Checks: det identity, asymmetry of the tangent, energy per step, angular momentum.
"""
import sys
import numpy as np
from scipy.spatial import Delaunay

PP = 0.5 * np.array([[1, 0, 0, 1], [0, 1, -1, 0], [0, -1, 1, 0], [1, 0, 0, 1.]])   # p = G P G / 2
QQ = 0.5 * np.array([[1, 0, 0, -1], [0, 1, 1, 0], [0, 1, 1, 0], [-1, 0, 0, 1.]])  # q = G Q G / 2 ; det = p - q
C4 = np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0.]])  # F(4) -> cof F(4)


def cof(F):
    return C4 @ F


def det(F):
    return F[0] * F[3] - F[1] * F[2]


def laws(kind, mu, kap):
    if kind == "quad":
        return (lambda J: -mu * (J - 1) + kap * (J - 1) ** 2 / 2,
                lambda J: -mu + kap * (J - 1), lambda J: kap + 0 * J)
    return (lambda J: -mu * np.log(J) + kap * (J - 1) ** 2 / 2,
            lambda J: -mu / J + kap * (J - 1), lambda J: mu / J ** 2 + kap)


def identity_checks(rng):
    r2 = 0.0
    for _ in range(1000):
        F0, F1 = rng.normal(size=4), rng.normal(size=4)
        r2 = max(r2, abs(det(F1) - det(F0) - cof((F0 + F1) / 2) @ (F1 - F0)))
    r3 = 0.0; r3s = 0.0
    def cof3(F):
        return np.linalg.det(F) * np.linalg.inv(F).T
    for _ in range(1000):
        F0, F1 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
        d = F1 - F0; Fm = (F0 + F1) / 2
        miss = np.linalg.det(F1) - np.linalg.det(F0) - np.sum(cof3(Fm) * d)
        r3 = max(r3, abs(miss - np.linalg.det(d) / 4))
        simp = (cof3(F0) + 4 * cof3(Fm) + cof3(F1)) / 6
        r3s = max(r3s, abs(np.linalg.det(F1) - np.linalg.det(F0) - np.sum(simp * d)))
    print("A1 2-D identity residual %.2e ; 3-D (miss - det(dF)/4) %.2e ; 3-D Simpson cofactor residual %.2e" % (r2, r3, r3s))


def asym_check():
    kap = 1.0
    for th, st in [(0.0, 1.1), (0.1, 1.1), (0.5, 1.1), (0.5, 1.0), (1.0, 1.1), (0.5, 2.0)]:
        F0 = np.array([1, 0, 0, 1.])
        c, s = np.cos(th), np.sin(th)
        F1 = st * np.array([c, -s, s, c])
        Fm = (F0 + F1) / 2
        T = kap * np.outer(cof(Fm), cof(F1))
        A = (T - T.T) / 2; S = (T + T.T) / 2
        print("A2 rotation %.1f stretch %.1f : |antisym| / |sym| of the U'' term = %.3f" % (th, st, np.linalg.norm(A) / np.linalg.norm(S)))


class Mesh:
    def __init__(self, rings=3):
        P = [(0.0, 0.0)]
        for k in range(1, rings + 1):
            n = 6 * k
            for j in range(n):
                a = 2 * np.pi * j / n + 0.1 * k
                P.append((k / rings * np.cos(a), k / rings * np.sin(a)))
        self.X = np.array(P)
        self.T = Delaunay(self.X).simplices
        n = len(self.X)
        self.B = []; self.A = []
        m = np.zeros(n)
        for t in self.T:
            x = self.X[t]
            D = np.array([[1, x[0, 0], x[0, 1]], [1, x[1, 0], x[1, 1]], [1, x[2, 0], x[2, 1]]])
            G = np.linalg.inv(D)[1:, :]          # G[k, a] = d N_a / d X_k
            A = abs(np.linalg.det(D)) / 2
            B = np.zeros((4, 6))                 # F(i, k) = sum_a x_a,i G[k, a]; flat index 2 i + k
            for a in range(3):
                for i in range(2):
                    for k in range(2):
                        B[2 * i + k, 2 * a + i] = G[k, a]
            self.B.append(B); self.A.append(A); m[t] += A / 3
        self.m = np.repeat(m, 2)
        self.dof = [np.array([2 * a + i for a in t for i in range(2)]) for t in self.T]


def run(kind, variant, Nper, steps=300, turns_steps=60, rho=1.0, start="spin"):
    me = Mesh(); n = len(me.X)
    dt = 1.0; om = 2 * np.pi / turns_steps
    mu = rho * (3.0 / (Nper * dt)) ** 2; kap = 4 * mu
    U, dU, ddU = laws(kind, mu, kap)
    Js = 1 + mu / kap if kind == "quad" else (1 + np.sqrt(1 + 4 * mu / kap)) / 2      # least point of U
    dUd = lambda J: dU(J) if J < Js else 0.0
    ddUd = lambda J: ddU(J) if J < Js else 0.0
    dUi = lambda J: dU(J) if J >= Js else 0.0
    ddUi = lambda J: ddU(J) if J >= Js else 0.0
    m = me.m * rho
    x = me.X.flatten().copy()
    v = np.zeros(2 * n); v[0::2] = -om * me.X[:, 1]; v[1::2] = om * me.X[:, 0]
    if start == "pulse":
        g = 0.3 * np.sqrt(mu / rho)
        v[0::2] = g * me.X[:, 0] + 0.5 * g * me.X[:, 1]; v[1::2] = -g * me.X[:, 1]

    def energy(x, v):
        W = 0.0; Jmin = 1e9
        for B, A, d in zip(me.B, me.A, me.dof):
            F = B @ x[d]; J = det(F); Jmin = min(Jmin, J)
            W += A * (mu * (F @ F - 2) / 2 + U(J))
        return 0.5 * v @ (m * v), W, Jmin

    def angmom(x, v):
        X2 = x.reshape(-1, 2); V2 = v.reshape(-1, 2); mm = m[0::2]
        c = (mm[:, None] * X2).sum(0) / mm.sum()
        return np.sum(mm * ((X2[:, 0] - c[0]) * V2[:, 1] - (X2[:, 1] - c[1]) * V2[:, 0]))

    K0, W0, _ = energy(x, v); E0 = K0 + W0; L0 = angmom(x, v)
    Eprev = E0; rises = 0; maxrise = 0.0; maxas = 0.0; minsym = 1e9; nneg = 0; fail = None; Lturn = None; itmax = 0
    for s in range(steps):
        vn = v.copy()
        for it in range(60):
            R = m * (vn - v) / dt; Kt = np.diag(m / dt)
            xn = x + dt * vn
            for B, A, d in zip(me.B, me.A, me.dof):
                F0 = B @ x[d]; F1 = B @ xn[d]
                if variant == "mid":
                    Fm = (F0 + F1) / 2; J1 = det(F1)
                    g = mu * Fm + dU(J1) * cof(Fm)
                    dg = mu / 2 * np.eye(4) + ddU(J1) * np.outer(cof(Fm), cof(F1)) + dU(J1) * C4 / 2
                elif variant == "mm":
                    ad = 0.5 * F0 @ PP @ F0 + (PP @ F0) @ (F1 - F0) - 0.5 * F1 @ QQ @ F1
                    ai = 0.5 * F1 @ PP @ F1 - 0.5 * F0 @ QQ @ F0 - (QQ @ F0) @ (F1 - F0)
                    gd = PP @ F0 - QQ @ F1; gi = PP @ F1 - QQ @ F0
                    dd, di = dUd(ad), dUi(ai)
                    g = mu * F1 + dd * gd + di * gi
                    dg = mu * np.eye(4) + ddUd(ad) * np.outer(gd, gd) - dd * QQ + ddUi(ai) * np.outer(gi, gi) + di * PP
                else:
                    c0 = cof(F0); Jl = det(F0) + c0 @ (F1 - F0)
                    g = mu * F1 + dU(Jl) * c0
                    dg = mu * np.eye(4) + ddU(Jl) * np.outer(c0, c0)
                R[d] += A * B.T @ g
                Kt[np.ix_(d, d)] += A * dt * B.T @ dg @ B
            nr = np.linalg.norm(R)
            dv = np.linalg.solve(Kt, -R)
            if it > 0 and np.linalg.norm(dv) < 1e-13 * (np.linalg.norm(vn) + 1e-300):
                break
            # plain Newton with a halving of the move if an element would turn over (barrier law only)
            a = 1.0
            if kind == "ln":
                for _ in range(40):
                    xt = x + dt * (vn + a * dv)
                    if variant == "mm":
                        lo = min(0.5 * (B @ x[d]) @ PP @ (B @ x[d]) + (PP @ (B @ x[d])) @ (B @ xt[d] - B @ x[d])
                                 - 0.5 * (B @ xt[d]) @ QQ @ (B @ xt[d]) for B, d in zip(me.B, me.dof))
                    elif variant == "start":
                        lo = min(det(B @ x[d]) + cof(B @ x[d]) @ (B @ xt[d] - B @ x[d]) for B, d in zip(me.B, me.dof))
                    else:
                        lo = min(det(B @ xt[d]) for B, d in zip(me.B, me.dof))
                    if lo > 0:
                        break
                    a /= 2
            vn = vn + a * dv
        itmax = max(itmax, it)
        if not np.all(np.isfinite(vn)) or it >= 59:
            fail = "Newton not converged at step %d (residual %.1e)" % (s, nr); break
        As = (Kt - Kt.T) / 2; Ss = (Kt + Kt.T) / 2
        maxas = max(maxas, np.linalg.norm(As) / np.linalg.norm(Ss))
        ev = np.linalg.eigvalsh(Ss)[0] / (m.min() / dt)
        minsym = min(minsym, ev); nneg += ev < 0
        v = vn; x = x + dt * v
        K, W, Jmin = energy(x, v); E = K + W
        if E - Eprev > 1e-12 * E0:
            rises += 1; maxrise = max(maxrise, (E - Eprev) / E0)
        Eprev = E
        if s + 1 == turns_steps:
            Lturn = angmom(x, v) / L0
    Lend = angmom(x, v) / L0
    print(start + " law %-4s force %-5s elastic period %6.1f steps: rising steps %3d (largest %.1e), E_end/E0 %.4f, L after 1 turn %s, L end %.4f, "
          "tangent |antisym|/|sym| max %.2e, least eigenvalue of sym part / (m/dt) %.2e (negative on %d steps), Newton its max %d, Jmin end %.3f %s"
          % (kind, variant, Nper, rises, maxrise, Eprev / E0, "%.4f" % Lturn if Lturn else "-", Lend, maxas, minsym, nneg, itmax, Jmin, fail or ""))


if __name__ == "__main__":
    start, steps = sys.argv[1], int(sys.argv[2])
    for kind in ("quad", "ln"):
        for N in (10, 1):
            for variant in ("mm", "mid", "start"):
                run(kind, variant, N, steps=steps, start=start)

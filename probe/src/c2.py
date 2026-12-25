"""Free elastic body in vacuum, body frame with mean axes: unknowns spin omega and shape rate b.
Step: Coriolis turn of b (outside), one convex solve, shape update, spin re-read by angular momentum.
Reports energy, angular momentum, spin, symmetry and least eigenvalue of the solve's tangent.
"""
import sys
import numpy as np
from el2b import Mesh, laws, PP, QQ, det

Jm = np.array([[0.0, -1.0], [1.0, 0.0]])


def nullbasis(m, r):
    """columns: basis of rates b with sum m b = 0 and sum m (J r) . b = 0, orthonormal in the mass"""
    n = len(m) // 2
    Rg = np.zeros((2 * n, 3)); Rg[0::2, 0] = 1; Rg[1::2, 1] = 1
    r2 = r.reshape(-1, 2); Rg[0::2, 2] = -r2[:, 1]; Rg[1::2, 2] = r2[:, 0]
    sq = np.sqrt(m)
    Qf, _ = np.linalg.qr(sq[:, None] * Rg, mode="complete")
    return Qf[:, 3:] / sq[:, None]


def run(shape, ratio, spt, turns=5, kind="ln", tau0=0.0, pred=False, rho=1.0):
    me = Mesh(); n = len(me.X)
    sx, sy = (1.0, 1.0) if shape == "disc" else (1.5, 0.7)
    # rest shape scaled: rebuild the element matrices on the scaled mesh
    me.X = me.X * np.array([sx, sy]); Bs = []; As = []; mm = np.zeros(n)
    for t in me.T:
        x = me.X[t]
        D = np.array([[1, x[0, 0], x[0, 1]], [1, x[1, 0], x[1, 1]], [1, x[2, 0], x[2, 1]]])
        G = np.linalg.inv(D)[1:, :]; A = abs(np.linalg.det(D)) / 2
        B = np.zeros((4, 6))
        for a in range(3):
            for i in range(2):
                for k in range(2):
                    B[2 * i + k, 2 * a + i] = G[k, a]
        Bs.append(B); As.append(A); mm[t] += A / 3
    m = np.repeat(mm, 2) * rho
    Xc = (mm[:, None] * me.X).sum(0) / mm.sum()
    X = (me.X - Xc).flatten()
    Rrim = max(sx, sy)
    om0 = 1.0; dt = 2 * np.pi / (om0 * spt)
    cs = om0 * Rrim / ratio; mu = rho * cs ** 2; kap = 4 * mu
    U, dU, ddU = laws(kind, mu, kap)
    Js = 1 + mu / kap if kind == "quad" else (1 + np.sqrt(1 + 4 * mu / kap)) / 2
    dUd = lambda J: dU(J) if J < Js else 0.0
    ddUd = lambda J: ddU(J) if J < Js else 0.0
    dUi = lambda J: dU(J) if J >= Js else 0.0
    ddUi = lambda J: ddU(J) if J >= Js else 0.0
    W0 = sum(A * (U(1.0)) for A in As)

    def Wel(r):
        return sum(A * (mu * ((B @ r[d]) @ (B @ r[d]) - 2) / 2 + U(det(B @ r[d]))) for B, A, d in zip(Bs, As, me.dof)) - W0

    def inertia(r):
        return m @ (r * r)

    z = np.zeros(2 * n); om = om0; b = np.zeros(2 * n)
    I00 = inertia(X); E0 = 0.5 * I00 * om ** 2; L0 = I00 * om
    Eprev = E0; rises = 0; maxrise = 0.0; asym = 0.0; mineig = 1e99; Lerr = 0.0; t = 0.0; tau_last = 0.0; itmax = 0; note = ""; defect = 0.0
    for s in range(int(turns * spt)):
        r0 = X + z; I0 = inertia(r0)
        Zb = nullbasis(m, r0)
        be = Zb.T @ (m * b)
        # (1) Coriolis turn of b, outside the solve
        Jb = np.empty_like(Zb); Jb[0::2] = -Zb[1::2]; Jb[1::2] = Zb[0::2]
        Sr = 2 * om * Zb.T @ (m[:, None] * Jb)
        Sr = 0.5 * (Sr - Sr.T)
        nb = Zb.shape[1]
        bes = np.linalg.solve(np.eye(nb) + 0.5 * dt * Sr, (np.eye(nb) - 0.5 * dt * Sr) @ be)
        # (2) the convex solve
        tau = tau0 * I00 * om0 ** 2 * np.cos(0.7 * om0 * (t + dt))
        om1 = om + dt * tau / I0
        omR = om + dt * tau_last / I0 if pred else om
        R = 0.5 * I0 * omR ** 2
        gI = 2 * m * r0
        bn = bes.copy()
        ndl = 1e300
        for it in range(80):
            bb = Zb @ bn; r1 = r0 + dt * bb
            Il = I0 + gI @ (dt * bb)
            Rf = m * (bb - Zb @ bes) / dt - R * I0 / Il ** 2 * gI
            Kt = np.diag(m / dt) + dt * 2 * R * I0 / Il ** 3 * np.outer(gI, gI)
            for B, A, d in zip(Bs, As, me.dof):
                F0 = B @ r0[d]; F1 = B @ r1[d]
                ad = 0.5 * F0 @ PP @ F0 + (PP @ F0) @ (F1 - F0) - 0.5 * F1 @ QQ @ F1
                ai = 0.5 * F1 @ PP @ F1 - 0.5 * F0 @ QQ @ F0 - (QQ @ F0) @ (F1 - F0)
                gd = PP @ F0 - QQ @ F1; gi = PP @ F1 - QQ @ F0
                dd, di = dUd(ad), dUi(ai)
                g = mu * F1 + dd * gd + di * gi
                dg = mu * np.eye(4) + ddUd(ad) * np.outer(gd, gd) - dd * QQ + ddUi(ai) * np.outer(gi, gi) + di * PP
                Rf[d] += A * B.T @ g
                Kt[np.ix_(d, d)] += A * dt * B.T @ dg @ B
            Kr = Zb.T @ Kt @ Zb
            db = np.linalg.solve(Kr, -(Zb.T @ Rf))
            a = 1.0
            for _ in range(60):
                bt = Zb @ (bn + a * db); rt = r0 + dt * bt
                ok = I0 + gI @ (dt * bt) > 0
                if ok and kind == "ln":
                    ok = min(0.5 * (B @ r0[d]) @ PP @ (B @ r0[d]) + (PP @ (B @ r0[d])) @ (B @ rt[d] - B @ r0[d])
                             - 0.5 * (B @ rt[d]) @ QQ @ (B @ rt[d]) for B, d in zip(Bs, me.dof)) > 0
                if ok:
                    break
                a /= 2
            bn = bn + a * db
            nd = np.linalg.norm(db)
            if a == 1.0 and (nd <= 1e-11 * np.linalg.norm(bn) or (it > 2 and nd >= 0.5 * ndl)):   # converged, or at rounding
                break
            ndl = nd
        itmax = max(itmax, it)
        asym = max(asym, np.abs(Kr - Kr.T).max() / np.abs(Kr).max())
        mineig = min(mineig, np.linalg.eigvalsh(0.5 * (Kr + Kr.T))[0] * dt)     # in units of the mass term (1 / dt)
        # (3) shape update, spin re-read by angular momentum
        b = Zb @ bn; z = z + dt * b; I1 = inertia(X + z)
        om = om1 * I0 / I1
        t += dt; tau_last = tau
        E = 0.5 * I1 * om ** 2 + 0.5 * b @ (m * b) + Wel(X + z)
        work = tau * om1 * dt
        dfc = 0.5 * I0 * (om1 ** 2 - omR ** 2) * (I0 / I1 - 1) / E0     # the lag's own term in the energy line
        defect = max(defect, dfc)
        if E - Eprev - work > 1e-12 * E0:
            rises += 1; maxrise = max(maxrise, (E - Eprev - work) / E0)
        Eprev = E
        if tau0 == 0.0:
            Lerr = max(Lerr, abs(I1 * om / L0 - 1))
        if not np.isfinite(E):
            note = "NOT FINITE at step %d" % s; break
    print("C %-7s law %s ratio %.0e steps/turn %4d torque %.2g pred %d | rising steps %4d (largest %.2e) | lag term max %.2e | L error %.1e | spin end/start %.8f | I end/start %.6f | E end/E0 %.6f | "
          "tangent asym %.1e least eig x dt / m %.3e | Newton its max %d %s"
          % (shape, kind, ratio, spt, tau0, pred, rises, maxrise, defect, Lerr, om / om0, inertia(X + z) / I00, Eprev / E0, asym, mineig / m.min(), itmax, note), flush=True)


if __name__ == "__main__":
    shape, what = sys.argv[1], sys.argv[2]
    if what == "free":
        ratio = float(sys.argv[3])
        for spt in (15, 30, 60, 120, 240):
            run(shape, ratio, spt)
    if what == "torque":
        t0 = float(sys.argv[3])
        for pred in (False, True):
            for spt in (30, 60, 120, 240, 480):
                run(shape, 0.5, spt, turns=2, tau0=t0, pred=pred)
    if what == "quad":
        for ratio in (0.5, 1e-2):
            for spt in (15, 60, 240):
                run(shape, ratio, spt, kind="quad")

"""1-D model of one form for a soft bar in a fluid on a ring (own code).
Fluid lives only outside the bar: u = sum a_j hat_j(x) W(x) + S_r(x) v_R + S_l(x) v_L,
W = 1 - S_r - S_l, shares S linear from 1 on a face to 0 at distance d.
Step: one symmetric positive definite solve (bar node velocities + fluid coefficients).
Old field for the next step: (i) skew transport, Cayley, on the old region with velocity u - w,
(ii) carry by the map x -> x + dt w(x), times 1 / sqrt(slope of the map).
w = any piecewise linear extension of the two face velocities:
   carry = "lift"  : width dc (default d),    carry = "wide" : linear between the two faces.
Loads are integrated on pieces cut at every kink of old and new functions.
"""
import sys
import numpy as np

GX, GW = np.polynomial.legendre.leggauss(4)


class Geo:
    def __init__(self, xr, xe, h, d):
        self.xr, self.xe, self.h, self.d = xr, xe, h, d      # fluid = [xr, xe]
        assert xe - xr > 2 * d, "fluid shorter than two lift widths"
        j0 = int(np.floor(xr / h + 1e-14)); j1 = int(np.ceil(xe / h - 1e-14))
        self.js = np.array([j for j in range(j0, j1 + 1) if (j + 1) * h > xr and (j - 1) * h < xe])
        self.nb = len(self.js) + 2
        self.brk = np.unique(np.concatenate([[xr, xe, xr + d, xe - d], self.js[(self.js * h > xr) & (self.js * h < xe)] * h]))

    def S(self, x):
        Sr = np.clip(1 - (x - self.xr) / self.d, 0, None); Sl = np.clip(1 - (self.xe - x) / self.d, 0, None)
        dSr = np.where(x - self.xr < self.d, -1 / self.d, 0.0); dSl = np.where(self.xe - x < self.d, 1 / self.d, 0.0)
        return Sr, Sl, dSr, dSl

    def basis(self, x):
        """values and derivatives of all functions at points x (not on kinks): columns hats*W, S_r, S_l"""
        Sr, Sl, dSr, dSl = self.S(x)
        W = 1 - Sr - Sl; dW = -dSr - dSl
        t = x[:, None] / self.h - self.js[None, :]
        H = np.clip(1 - np.abs(t), 0, None); dH = np.where(np.abs(t) < 1, -np.sign(t) / self.h, 0.0)
        P = np.empty((len(x), self.nb)); D = np.empty_like(P)
        P[:, :-2] = H * W[:, None]; D[:, :-2] = dH * W[:, None] + H * dW[:, None]
        P[:, -2] = Sr; P[:, -1] = Sl; D[:, -2] = dSr; D[:, -1] = dSl
        return P, D


def quad(brk):
    a, b = brk[:-1], brk[1:]
    keep = b - a > 0
    a, b = a[keep], b[keep]
    x = ((a + b) / 2)[:, None] + ((b - a) / 2)[:, None] * GX[None, :]
    w = ((b - a) / 2)[:, None] * GW[None, :]
    return x.ravel(), w.ravel()


def wfun(g, x, vR, vL, carry, dc):
    """extension of the face velocities, and its slope"""
    if carry == "wide":
        s = (vL - vR) / (g.xe - g.xr)
        return vR + s * (x - g.xr), s + 0 * x
    Sr = np.clip(1 - (x - g.xr) / dc, 0, None); Sl = np.clip(1 - (g.xe - x) / dc, 0, None)
    dSr = np.where(x - g.xr < dc, -1 / dc, 0.0); dSl = np.where(g.xe - x < dc, 1 / dc, 0.0)
    return Sr * vR + Sl * vL, dSr * vR + dSl * vL


def run(tag, h=1.0, d=2.0, dt=0.1, steps=300, Lb=24.0, bar=(3.17, 8.47), ns=4, k=50.0, rho=1.0, rhos=2.0, nu=0.0,
        start="uniform", V=1.0, carry="lift", dc=None, sqrtf=True, quiet=False):
    dc = d if dc is None else dc
    N = int(round(Lb / h))
    X = np.linspace(bar[0], bar[1], ns + 1); l0 = np.diff(X)
    Ms = np.zeros(ns + 1); Ms[:-1] += rhos * l0 / 2; Ms[1:] += rhos * l0 / 2
    K = np.zeros((ns + 1, ns + 1))
    for e in range(ns):
        K[e:e + 2, e:e + 2] += k / l0[e] * np.array([[1, -1], [-1, 1]])
    x = X.copy()
    if start == "uniform":
        v = np.full(ns + 1, V)
    else:
        rng = np.random.default_rng(int(start))
        v = 0.5 * V * rng.normal(size=ns + 1) + V
        x = x + 0.05 * rng.normal(size=ns + 1) * l0.min()
    extra = [] if carry == "wide" else [dc]

    def setup(g):
        brk = np.unique(np.concatenate([g.brk] + [[g.xr + e, g.xe - e] for e in extra]))
        xq, wq = quad(brk); P, D = g.basis(xq)
        return brk, xq, wq, P, D

    g = Geo(x[-1], x[0] + Lb, h, d)
    knots, xq, wq, P, D = setup(g)
    c = np.full(g.nb, V)
    if start != "uniform":
        c[:-2] = V * (0.3 + 0.5 * np.sin(2 * np.pi * g.js * h / Lb + 1.0)); c[-2] = v[-1]; c[-1] = v[0]
    Mf = P.T @ (wq[:, None] * P)

    def energy(c, Mf, v, x):
        return 0.5 * v @ (Ms * v) + 0.5 * rho * c @ Mf @ c + 0.5 * (x - X) @ K @ (x - X)

    E0 = energy(c, Mf, v, x); Eprev = E0
    mom0 = rho * wq @ (P @ c) + Ms @ v
    out = dict(rises=0, maxrise=0.0, ho_t=0.0, ho_c=0.0, fold=None, births=0, minJ=1e9)
    dev1 = None; dev = float("nan"); moms = []
    for s in range(steps):
        # ---- (i) transport on the old region with velocity u - w
        w, dw = wfun(g, xq, v[-1], v[0], carry, dc)
        cv = P @ c - w; dcv = D @ c - dw
        Nm = P.T @ ((wq * cv)[:, None] * D) + 0.5 * P.T @ ((wq * dcv)[:, None] * P)
        out["skew"] = max(out.get("skew", 0.0), np.abs(Nm + Nm.T).max() / (np.abs(Nm).max() + 1e-300))
        Nm = 0.5 * (Nm - Nm.T)
        sc = 1 / np.sqrt(np.diag(Mf))
        A = (Mf + 0.5 * dt * Nm) * sc[:, None] * sc[None, :]
        cs = sc * np.linalg.solve(A, sc * ((Mf - 0.5 * dt * Nm) @ c))
        Kf_old = 0.5 * rho * c @ Mf @ c; Kf_t = 0.5 * rho * cs @ Mf @ cs
        out["ho_t"] = max(out["ho_t"], abs(Kf_t - Kf_old) / E0)
        # ---- (ii) carry to the new region
        wk, _ = wfun(g, knots, v[-1], v[0], carry, dc)
        yk = knots + dt * wk
        slopes = np.diff(yk) / np.diff(knots)
        out["minJ"] = min(out["minJ"], slopes.min())
        if slopes.min() <= 0:
            out["fold"] = s; break
        xn = x + dt * v
        gn = Geo(xn[-1], xn[0] + Lb, h, d)
        out["births"] += len(set(gn.js % N) - set(g.js % N))
        assert abs(yk[0] - gn.xr) < 1e-11 and abs(yk[-1] - gn.xe) < 1e-11
        yk[0], yk[-1] = gn.xr, gn.xe
        kn_new = np.unique(np.concatenate([gn.brk] + [[gn.xr + e, gn.xe - e] for e in extra]))
        yq, wy = quad(np.unique(np.concatenate([kn_new, yk])))
        xo = np.interp(yq, yk, knots)
        Jq = slopes[np.clip(np.searchsorted(yk, yq) - 1, 0, len(slopes) - 1)]
        Po, _ = g.basis(xo)
        uss = (Po @ cs) / (np.sqrt(Jq) if sqrtf else 1.0)
        Kf_c = 0.5 * rho * wy @ uss ** 2
        out["ho_c"] = max(out["ho_c"], abs(Kf_c - Kf_t) / E0)
        Pn, Dn = gn.basis(yq)
        load = Pn.T @ (wy * uss)
        # ---- the solve on the new region
        Mn = Pn.T @ (wy[:, None] * Pn); Kn = Dn.T @ (wy[:, None] * Dn)
        nf = gn.nb - 2; nz = nf + ns + 1
        T = np.zeros((gn.nb, nz)); T[:nf, :nf] = np.eye(nf); T[nf, nz - 1] = 1; T[nf + 1, nf] = 1   # S_r <- v[ns], S_l <- v[0]
        Hs = T.T @ (rho / dt * Mn + dt * nu * Kn) @ T
        Hs[nf:, nf:] += np.diag(Ms) / dt + dt * K
        rhs = T.T @ (rho / dt * load); rhs[nf:] += Ms * v / dt - K @ (xn - X)
        sc = 1 / np.sqrt(np.diag(Hs))
        z = sc * np.linalg.solve(Hs * sc[:, None] * sc[None, :], sc * rhs)
        # energy before the solve, on the new region: the carried field's own energy (not its fit)
        Ebefore = 0.5 * v @ (Ms * v) + Kf_c + 0.5 * (xn - X) @ K @ (xn - X)
        g, c, v, x, Mf, xq, wq, P, D, knots = gn, T @ z, z[nf:], xn, Mn, yq, wy, Pn, Dn, kn_new
        # the potential in the solve is taken at x + dt v: energy of the state is with the place the NEXT move reaches
        E = 0.5 * v @ (Ms * v) + 0.5 * rho * c @ Mf @ c + 0.5 * (x + dt * v - X) @ K @ (x + dt * v - X)
        if E - Ebefore > 1e-12 * E0:
            out["rises"] += 1; out["maxrise"] = max(out["maxrise"], (E - Ebefore) / E0)
        Eprev = E
        dev = max(np.abs(P @ c - V).max(), np.abs(v - V).max()) / abs(V)
        moms.append((rho * wq @ (P @ c) + Ms @ v) / mom0 - 1)
        if s == 0:
            dev1 = dev
    out.update(dev1=dev1, dev=dev if out["fold"] is None else float("nan"), Eend=Eprev / E0,
               mom1=moms[0] if moms else float("nan"), mom=moms[-1] if moms else float("nan"))
    if not quiet:
        print("%-20s h %.3g d %.3g dc %.3g dt %.4g a %.4f carry %-4s sqrt %d nu %.3g k %.3g start %-7s | rises %d (%.1e) handover transport %.1e carry %.1e skew %.0e | "
              "E_end/E0 %.6f | off uniform: 1 step %.3e, end %.3e | momentum: 1 step %+.3e, end %+.3e | births %d least slope %.3f %s"
              % (tag, h, d, dc, dt, dt * V / d, carry, sqrtf, nu, k, start, out["rises"], out["maxrise"], out["ho_t"], out["ho_c"], out.get("skew", 0),
                 out["Eend"], out["dev1"] if dev1 is not None else float("nan"), out["dev"], out["mom1"], out["mom"], out["births"], out["minJ"],
                 "TURNED OVER at step %d" % out["fold"] if out["fold"] is not None else ""), flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "B0":      # the control: general starts, energy never rises; and the detector control without the factor
        i = 0
        for h in (1.0, 0.5):
            for dt in (0.4, 0.1, 0.025):
                for (k, nu, rhos, ns) in ((50.0, 0.0, 2.0, 4), (0.5, 0.01, 0.5, 7), (5.0, 0.05, 1.0, 2)):
                    for d in (2 * h, 1 * h, 0.6 * h):
                        i += 1
                        V = min(1.0, 0.3 * d / dt)
                        run("B0", h=h, d=d, dt=dt, k=k, nu=nu, rhos=rhos, ns=ns, start=str(i), V=V)
                        run("K-B no factor", h=h, d=d, dt=dt, k=k, nu=nu, rhos=rhos, ns=ns, start=str(i), V=V, sqrtf=False)
    if what == "B1":
        for a in (0.0125, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.2):
            run("B1 uniform", dt=a * 2.0, d=2.0)
        for a in (0.05, 0.2, 0.8):
            run("B1 soft bar", dt=a * 2.0, d=2.0, k=0.5)
            run("B1 viscous", dt=a * 2.0, d=2.0, nu=0.05)
        for dt in (0.1, 0.4):
            run("B2 h 1, d 2h", h=1.0, d=2.0, dt=dt)
            run("B2 h 1/2, d 2h", h=0.5, d=1.0, dt=dt)
            run("B2 h 1/4, d 2h", h=0.25, d=0.5, dt=dt)
            run("B2 h 1/2, d fixed", h=0.5, d=2.0, dt=dt)
            run("B2 h 1/4, d fixed", h=0.25, d=2.0, dt=dt)
        for dt in (0.1, 0.4, 1.6, 3.0):
            run("B5 wide carry", dt=dt, d=2.0, carry="wide")
            run("B5 carry width 6", dt=dt, d=2.0, dc=6.0)
        run("B5 wide, d 0.6", dt=1.6, d=0.6, carry="wide")
    if what == "B6":      # general starts with the wide carry: does the energy line survive a carry that is not the space's lift
        i = 0
        for h in (1.0, 0.5):
            for dt in (0.4, 0.1):
                for (k, nu, rhos, ns) in ((50.0, 0.0, 2.0, 4), (0.5, 0.01, 0.5, 7)):
                    for d in (2 * h, 0.6 * h):
                        i += 1
                        run("B6 wide", h=h, d=d, dt=dt, k=k, nu=nu, rhos=rhos, ns=ns, start=str(i), V=1.0, carry="wide")

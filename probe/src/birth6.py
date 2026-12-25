# birth6.py: unsteady Stokes on a fixed Q2 lattice in a closed box with rows that change in time.
# Rows 1, x, y (net flux and its two moments) on every cell but a covered cell C (no rows) and a far cell F (no row 1).
# A birth: from t* on, one more row, the net flux of a corner triangle of C that grows at unit speed.
# Rules: be, mid, bdf2, c2, s2, all built on one implicit solve:
#   M (U - ub) / a + K U + B(t)' lam = f(t),  B(t) U = 0.
import sys, json
import numpy as np

G = 1 - np.sqrt(0.5)


def q2(t):
    return (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1),
            np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1))


class Model:
    def __init__(s, n=6, rho=1.0, mu=0.01, C=(2, 3), F=(5, 0)):
        s.n, s.h, s.rho, s.mu, s.C = n, 1.0 / n, rho, mu, C
        W = 2 * n + 1; s.W = W
        inner = np.zeros((W, W), bool); inner[1:-1, 1:-1] = True
        s.nid = -np.ones(W * W, int); s.nid[inner.T.ravel()] = np.arange(inner.sum())
        s.nn = int(inner.sum()); s.nd = 2 * s.nn
        gx, gw = np.polynomial.legendre.leggauss(4); gx = (gx + 1) / 2; gw = gw / 2
        s.gx, s.gw = gx, gw
        M = np.zeros((s.nd, s.nd)); K = np.zeros((s.nd, s.nd)); rows = []
        X = np.zeros(s.nn); Y = np.zeros(s.nn)
        for a in range(W):
            for b in range(W):
                if s.nid[a + W * b] >= 0:
                    X[s.nid[a + W * b]] = a * s.h / 2; Y[s.nid[a + W * b]] = b * s.h / 2
        s.X, s.Y = X, Y
        for i in range(n):
            for j in range(n):
                S, T = np.meshgrid(gx, gx, indexing="ij"); S = S.ravel(); T = T.ravel(); w = np.outer(gw, gw).ravel() * s.h ** 2
                N, Nx, Ny, ids = s.shape(i, j, i * s.h + S * s.h, j * s.h + T * s.h)
                m = (N * w[:, None]).T @ N; k = (Nx * w[:, None]).T @ Nx + (Ny * w[:, None]).T @ Ny
                for c in range(2):
                    idx = [(2 * q + c) for q in ids]
                    ok = [q >= 0 for q in ids]
                    for p_, ip in enumerate(idx):
                        if not ok[p_]:
                            continue
                        for r_, ir in enumerate(idx):
                            if ok[r_]:
                                M[ip, ir] += rho * m[p_, r_]; K[ip, ir] += mu * k[p_, r_]
                for kind, q in (("1", np.ones_like(S)), ("x", S - 0.5), ("y", T - 0.5)):
                    if (i, j) == C or ((i, j) == F and kind == "1"):
                        continue
                    row = np.zeros(s.nd)
                    for p_, idn in enumerate(ids):
                        if idn >= 0:
                            row[2 * idn] += (w * q * Nx[:, p_]).sum(); row[2 * idn + 1] += (w * q * Ny[:, p_]).sum()
                    rows.append(row / np.linalg.norm(row))
        s.M, s.K, s.B0 = M, K, np.array(rows)
        g = np.zeros(s.nd); g[0::2] = 1.0 - 2 * (Y - 0.5); g[1::2] = 0.3 + 2 * (X - 0.5)
        s.fg = M @ g
        psi = np.zeros(s.nd); xc, yc = C[0] * s.h, C[1] * s.h
        psi[0::2] = ((X > xc - s.h - 1e-9) & (X < xc + 2 * s.h + 1e-9) & (Y > yc - s.h - 1e-9) & (Y < yc + 2 * s.h + 1e-9)) * 1.0
        s.pm = M @ psi

    def shape(s, i, j, x, y):
        NX, DX = q2((x - i * s.h) / s.h); NY, DY = q2((y - j * s.h) / s.h)
        N = np.stack([NX[:, a] * NY[:, b] for b in range(3) for a in range(3)], 1)
        Nx = np.stack([DX[:, a] * NY[:, b] for b in range(3) for a in range(3)], 1) / s.h
        Ny = np.stack([NX[:, a] * DY[:, b] for b in range(3) for a in range(3)], 1) / s.h
        ids = [s.nid[(2 * i + a) + s.W * (2 * j + b)] for b in range(3) for a in range(3)]
        return N, Nx, Ny, ids

    def newrow(s, size):
        """net flux of the corner triangle of C with legs `size`, as a row of unit length"""
        i, j = s.C
        A_, B_ = np.meshgrid(s.gx, s.gx, indexing="ij"); A_ = A_.ravel(); B_ = B_.ravel()
        w = np.outer(s.gw, s.gw).ravel() * size ** 2 * (1 - A_)
        N, Nx, Ny, ids = s.shape(i, j, i * s.h + size * A_, j * s.h + size * (1 - A_) * B_)
        row = np.zeros(s.nd)
        for p_, idn in enumerate(ids):
            if idn >= 0:
                row[2 * idn] += (w * Nx[:, p_]).sum(); row[2 * idn + 1] += (w * Ny[:, p_]).sum()
        return row / np.linalg.norm(row)


class Run:
    def __init__(s, mod, tb=None, td=np.inf, toff=np.inf):
        s.m, s.tb, s.td, s.toff = mod, tb, td, toff; s.tend = None

    def amp(s, t):
        if t >= s.toff:
            return 0.0
        return 0.5 * (1 - np.cos(np.pi * t / 0.1)) if t < 0.1 else 1.0

    def rows(s, t):
        te = s.tend if s.tend is not None else t      # tend set: the row set is the one alive at the step's end
        if s.tb is not None and s.tb < te < s.td:
            return np.vstack([s.m.B0, s.m.newrow(min(max(t - s.tb, 1e-6 * s.m.h), 0.8 * s.m.h))[None, :]])
        return s.m.B0

    def solve(s, ub, a, t, massonly=False):
        m = s.m; B = s.rows(t); nb = len(B)
        A = m.M / a + (0 if massonly else m.K)
        KK = np.block([[A, B.T], [B, np.zeros((nb, nb))]])
        rhs = np.concatenate([m.M @ ub / a + (0 if massonly else s.amp(t) * m.fg), np.zeros(nb)])
        z = np.linalg.solve(KK, rhs)
        return z[:m.nd], z[m.nd:]

    def step(s, rule, u, uo, t, dt):
        """returns the new state, (time, multipliers) of the last implicit stage, and the rule's own rates (one a solve)"""
        if rule == "be" or (rule == "bdf2" and uo is None):
            U, lam = s.solve(u, dt, t + dt); return U, (t + dt, lam), [(U - u) / dt]
        if rule == "bdf2":
            U, lam = s.solve((4 * u - uo) / 3, 2 * dt / 3, t + dt); return U, (t + dt, lam), [(3 * U - 4 * u + uo) / (2 * dt)]
        if rule == "mid":
            U, lam = s.solve(u, dt / 2, t + dt / 2); return 2 * U - u, (t + dt / 2, lam), [(U - u) / (dt / 2)]
        a21, c2 = ((1 - 2 * G), 1 - G) if rule in ("c2", "c2e") else ((1 - G), 1.0)
        if rule == "c2e":
            s.tend = t + dt
        U1, _ = s.solve(u, G * dt, t + G * dt); k1 = (U1 - u) / (G * dt)
        ub = u + a21 * dt * k1
        U2, lam = s.solve(ub, G * dt, t + c2 * dt); k2 = (U2 - ub) / (G * dt)
        s.tend = None
        if rule == "s2":
            return U2, (t + dt, lam), [k1, k2]
        return u + 0.5 * dt * (k1 + k2), (t + c2 * dt, lam), [k1, k2]

    def go(s, rule, dt, T, keep=False):
        m = s.m; u = np.zeros(m.nd); uo = None; n = int(round(T / dt))
        P = [0.0]; E = [0.0]; LAM = []; US = [u] if keep else None; R = []
        for i in range(n):
            u1, (tl, lam), ks = s.step(rule, u, uo, i * dt, dt); R.append([m.pm @ k for k in ks])
            uo, u = u, u1
            P.append(m.pm @ u); E.append(0.5 * u @ m.M @ u); LAM.append((tl, lam[7]))
            if keep:
                US.append(u)
        return dict(u=u, P=np.array(P), E=np.array(E), LAM=LAM, US=US, R=np.array(R))


RULES = ["be", "mid", "bdf2", "c2", "s2"]
DTS = [0.004, 0.002, 0.001, 0.0005]
TB = 0.152


def births(phi):
    mod = Model()
    print("== birth at t* = 0.152 + %.2f dt; D_k dt / I0 for k = 0..6 (k = 0 the birth step); I0 = BE's D_0 dt at the smallest dt ==" % phi)
    res = {}; own = {}
    for r in RULES:
        for dt in DTS:
            tb = TB + phi * dt
            a = Run(mod, tb=tb).go(r, dt, 0.184); b = Run(mod).go(r, dt, 0.184)
            D = (np.diff(a["P"]) - np.diff(b["P"]))          # x dt already
            k0 = int(round(TB / dt))
            res[(r, dt)] = D[k0:k0 + 7]
            own[(r, dt)] = (a["R"] - b["R"])[k0:k0 + 4] * dt
            assert abs(D[:k0]).max() < 1e-12
    I0 = res[("be", DTS[-1])][0]
    print("I0 = %.4e; BE's D_0 dt at the four dt over I0: %s" % (I0, " ".join("%.3f" % (res[("be", d)][0] / I0) for d in DTS)))
    for r in RULES:
        for dt in DTS:
            print("%5s dt %.4f: " % (r, dt) + " ".join("%+8.4f" % q for q in res[(r, dt)] / I0))
        for dt in DTS:
            print("      own rates (one a solve), steps k 0..3, dt %.4f: " % dt + " | ".join(" ".join("%+8.4f" % q for q in row) for row in own[(r, dt)] / I0))
        late = [abs(res[(r, d)][1:6]).max() / abs(I0) for d in DTS]
        print("      largest of k 1..5: " + " ".join("%.4f" % q for q in late) + "  ratios " + " ".join("%.2f" % (late[i] / late[i + 1]) for i in range(3)))


def energy():
    mod = Model()
    print("== free decay (forcing off from t 0.14) with a birth at 0.152 + phi dt: steps after 0.14 with kinetic energy up over 1e-13 of it; largest rise; for bdf2 also the two-level energy ==")
    for phi in (0.0, 0.45):
        for r in RULES:
            out = []
            for dt in DTS:
                a = Run(mod, tb=TB + phi * dt, toff=0.14 - 1e-12).go(r, dt, 0.184, keep=True)
                k0 = int(round(0.14 / dt)); E = a["E"][k0:]; d = np.diff(E) / E[:-1]
                s_ = "%d (%.1e)" % ((d > 1e-13).sum(), d.max())
                if r == "bdf2":
                    U = a["US"][k0:]; ge = np.array([0.25 * (U[i + 1] @ mod.M @ U[i + 1] + (2 * U[i + 1] - U[i]) @ mod.M @ (2 * U[i + 1] - U[i])) for i in range(len(U) - 1)])
                    gd = np.diff(ge) / ge[:-1]; s_ += " two-level %d (%.1e)" % ((gd > 1e-13).sum(), gd.max())
                out.append(s_)
            print("phi %.2f %5s: " % (phi, r) + " | ".join(out))
    print("== blink: the row lives only inside one step, from lo to hi of it (forcing off from 0.14); energy change of that step less the twin's, in units of the missed part's energy ==")
    for lo, hi in ((0.1, 0.45), (0.4, 0.6), (0.1, 0.9)):
        for dt in (0.002, 0.0005):
            line = []
            for r in RULES:
                k0 = int(round(TB / dt))
                ra = Run(mod, tb=TB + lo * dt, td=TB + hi * dt, toff=0.14 - 1e-12); a = ra.go(r, dt, TB + 3 * dt, keep=True)
                b = Run(mod, toff=0.14 - 1e-12).go(r, dt, TB + 3 * dt)
                u0 = a["US"][k0]
                rp = Run(mod, tb=TB + lo * dt, toff=0.14 - 1e-12)
                Uj, _ = rp.solve(u0, 1.0, TB + 0.5 * (lo + hi) * dt, massonly=True); J = u0 - Uj; EJ = 0.5 * J @ mod.M @ J
                dE = (a["E"][k0 + 1] - a["E"][k0]) - (b["E"][k0 + 1] - b["E"][k0])
                dE2 = (a["E"][k0 + 2] - a["E"][k0]) - (b["E"][k0 + 2] - b["E"][k0])
                line.append("%s %+.3f (two steps %+.3f)" % (r, dE / EJ, dE2 / EJ))
            print("blink %.2f..%.2f dt %.4f, missed energy over kinetic %.2e: " % (lo, hi, dt, EJ / a["E"][k0]) + "; ".join(line))


def orders(mu):
    mod = Model(mu=mu); T = 0.148
    ref = Run(mod).go("bdf2", 0.0000625, T + 0.001)
    tl = np.array([q[0] for q in ref["LAM"]]); ll = np.array([q[1] for q in ref["LAM"]])
    ur = Run(mod).go("bdf2", 0.0000625, T)["u"]; nr = np.sqrt(ur @ mod.M @ ur)
    ref2 = Run(mod).go("c2", 0.000125, T)["u"]
    print("== orders before any birth, t 0.148, mu %g; reference BDF2 at dt 0.0000625 (C2 at 0.000125 differs from it by %.1e of the field) ==" % (mu, np.sqrt((ref2 - ur) @ mod.M @ (ref2 - ur)) / nr))
    for r in RULES:
        eu, el = [], []
        for dt in DTS:
            a = Run(mod).go(r, dt, T)
            e = a["u"] - ur; eu.append(np.sqrt(e @ mod.M @ e) / nr)
            t_, l_ = a["LAM"][-1]; lr = np.interp(t_, tl, ll); el.append(abs(l_ - lr) / abs(lr))
        od = lambda q: " ".join("%5.2f" % np.log2(q[i] / q[i + 1]) for i in range(3))
        print("%5s field: " % r + " ".join("%8.1e" % q for q in eu) + " orders " + od(eu) + " | row multiplier: " + " ".join("%8.1e" % q for q in el) + " orders " + od(el))


if __name__ == "__main__":
    if len(sys.argv) > 3:
        RULES = sys.argv[3:]
    if sys.argv[1] == "births":
        births(float(sys.argv[2]))
    elif sys.argv[1] == "energy":
        energy()
    else:
        orders(float(sys.argv[2]))

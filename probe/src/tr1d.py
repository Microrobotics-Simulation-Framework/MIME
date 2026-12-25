"""1-D ring: mass-flux-consistent transport of nodal momentum on a fixed lattice of hats.

A material mesh (piecewise affine map) moves through the lattice.  B_ij is the mixed mass
matrix between old and new places; G = B - B^T is the mass moved between nodes; the momentum
is carried by a Cayley map in the variable sqrt(m) u.  A second rule (skew form at unit
density, consistent mass, implicit midpoint, then the new density) is the comparison.
"""
import sys
import numpy as np

GP = np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)])  # 2-point Gauss on [0, 1]


def hat2(x, c, h, N):
    """the two hats of lattice cell c at place x: (left node, weight), (right node, weight)"""
    t = x / h - c
    return (c % N, 1.0 - t), ((c + 1) % N, t)


def cuts(xa, xb, h):
    """parameters s in (0, 1) where xa + s (xb - xa) meets a lattice node"""
    lo, hi = (xa, xb) if xa <= xb else (xb, xa)
    k = np.arange(np.floor(lo / h) + 1, np.ceil(hi / h))
    if len(k) == 0 or xb == xa:
        return []
    s = (k * h - xa) / (xb - xa)
    return [v for v in s if 0.0 < v < 1.0]


def mixed(xo, xn, me, h, N):
    """B_ij = sum_e m_e int_0^1 phi_i(x_old(s)) phi_j(x_new(s)) ds, exact by pieces"""
    B = np.zeros((N, N))
    for e in range(len(me)):
        ao, bo, an, bn = xo[e], xo[e + 1], xn[e], xn[e + 1]
        s = sorted(set([0.0, 1.0] + cuts(ao, bo, h) + cuts(an, bn, h)))
        for s0, s1 in zip(s[:-1], s[1:]):
            sm = 0.5 * (s0 + s1)
            co = int(np.floor((ao + sm * (bo - ao)) / h))
            cn = int(np.floor((an + sm * (bn - an)) / h))
            for g in GP:
                sg = s0 + g * (s1 - s0)
                wq = 0.5 * (s1 - s0) * me[e]
                ho = hat2(ao + sg * (bo - ao), co, h, N)
                hn = hat2(an + sg * (bn - an), cn, h, N)
                for i, wi in ho:
                    for j, wj in hn:
                        B[i, j] += wq * wi * wj
    return B


def pieces(x, h):
    """(element, s0, s1, cell) of every element-in-cell piece of one configuration"""
    out = []
    for e in range(len(x) - 1):
        s = sorted(set([0.0, 1.0] + cuts(x[e], x[e + 1], h)))
        for s0, s1 in zip(s[:-1], s[1:]):
            c = int(np.floor((x[e] + 0.5 * (s0 + s1) * (x[e + 1] - x[e])) / h))
            out.append((e, s0, s1, c))
    return out


def geomass(x, me, h, N):
    """node masses of one configuration, computed apart from B"""
    m = np.zeros(N)
    for e, s0, s1, c in pieces(x, h):
        sm = 0.5 * (s0 + s1)
        for i, wi in hat2(x[e] + sm * (x[e + 1] - x[e]), c, h, N):
            m[i] += me[e] * (s1 - s0) * wi
    return m


def read(u, x, h, N):
    c = np.floor(x / h).astype(int)
    t = x / h - c
    return (1 - t) * u[c % N] + t * u[(c + 1) % N]


def cayley(G, a, b, u, cg=False):
    """w_new = (I - S)(I + S)^-1 (a u), S = G / (c c'); returns u_new, energy left on emptied nodes, CG count, |S|"""
    c = a + b
    act = c > 0
    ci = np.where(act, 1.0 / np.where(act, c, 1.0), 0.0)
    S = G * ci[:, None] * ci[None, :]
    w0 = a * u
    A = np.eye(len(u)) + S
    y = np.linalg.solve(A, np.sqrt(2.0) * w0)
    w1 = np.sqrt(2.0) * y - w0
    alive = b > 0
    lost = 0.5 * np.sum(w1[~alive] ** 2)
    un = np.where(alive, w1 / np.where(alive, b, 1.0), 0.0)
    its, nrm = 0, 0.0
    if cg:
        nrm = np.linalg.norm(S, 2)
        rhs = A.T @ (np.sqrt(2.0) * w0)
        H = A.T @ A
        xk = np.zeros_like(rhs)
        r = rhs.copy()
        p = r.copy()
        r0 = np.linalg.norm(rhs)
        while np.linalg.norm(r) > 1e-13 * r0 and its < 500:
            Hp = H @ p
            al = (r @ r) / (p @ Hp)
            xk += al * p
            rn = r - al * Hp
            p = rn + (rn @ rn) / (r @ r) * p
            r = rn
            its += 1
    return un, lost, its, nrm


def galerkin_flux(x, me, u, h, N, dt):
    """G0_ij = dt int rho u_h (phi_i phi_j' - phi_j phi_i') dx over the pieces of one configuration"""
    G = np.zeros((N, N))
    for e, s0, s1, c in pieces(x, h):
        L = x[e + 1] - x[e]
        rho = me[e] / L
        iL, iR = c % N, (c + 1) % N
        d = {iL: -1.0 / h, iR: 1.0 / h}
        for g in GP:
            xq = x[e] + (s0 + g * (s1 - s0)) * L
            wq = 0.5 * (s1 - s0) * L * rho * dt
            t = xq / h - c
            uq = (1 - t) * u[iL] + t * u[iR]
            ph = {iL: 1 - t, iR: t}
            for i in (iL, iR):
                for j in (iL, iR):
                    G[i, j] += wq * uq * (ph[i] * d[j] - ph[j] * d[i])
    return G


def lattice_flux(m, u, h, N, dt):
    """the same flux with the density a lattice field (no mesh)"""
    G = np.zeros((N, N))
    rho = m / h
    for c in range(N):
        iL, iR = c, (c + 1) % N
        d = {iL: -1.0 / h, iR: 1.0 / h}
        for g in GP:
            uq = (1 - g) * u[iL] + g * u[iR]
            rq = (1 - g) * rho[iL] + g * rho[iR]
            ph = {iL: 1 - g, iR: g}
            for i in (iL, iR):
                for j in (iL, iR):
                    G[i, j] += 0.5 * h * dt * rq * uq * (ph[i] * d[j] - ph[j] * d[i])
    return G


# ---- the comparison rule: skew form at unit density, consistent mass, implicit midpoint ----
def skew_mats(u, h, N):
    T = np.zeros((N, N))
    for c in range(N):
        L, R = c, (c + 1) % N
        p, q = u[L] / 3 + u[R] / 6, u[L] / 6 + u[R] / 3
        T[L, L] -= p
        T[L, R] += p
        T[R, L] -= q
        T[R, R] += q
    return 0.5 * (T - T.T)


def cmass(h, N):
    M = np.zeros((N, N))
    for c in range(N):
        L, R = c, (c + 1) % N
        M[L, L] += h / 3
        M[R, R] += h / 3
        M[L, R] += h / 6
        M[R, L] += h / 6
    return M


def present_step(u, h, N, dt, Mc):
    un = u.copy()
    for _ in range(60):
        Nm = skew_mats(0.5 * (u + un), h, N)
        nx = np.linalg.solve(Mc + 0.5 * dt * Nm, (Mc - 0.5 * dt * Nm) @ u)
        if np.max(np.abs(nx - un)) < 1e-15:
            un = nx
            break
        un = nx
    return un


def energy_h(x, me, u, h, N):
    """(1/2) int rho u_h^2 on pieces, and the element means of u_h^2"""
    K = 0.0
    mean2 = np.zeros(len(me))
    for e, s0, s1, c in pieces(x, h):
        L = x[e + 1] - x[e]
        for g in GP:
            xq = x[e] + (s0 + g * (s1 - s0)) * L
            t = xq / h - c
            uq = (1 - t) * u[c % N] + t * u[(c + 1) % N]
            mean2[e] += 0.5 * (s1 - s0) * uq * uq
    K = 0.5 * np.sum(me * mean2)
    return K, mean2


def u0f(x, A=0.2):
    return 0.3 + A * np.sin(2 * np.pi * x) + 0.25 * A * np.cos(4 * np.pi * x + 0.7)


def du0max(A=0.2):
    xs = np.linspace(0, 1, 20001)
    return np.max(np.abs(2 * np.pi * A * np.cos(2 * np.pi * xs) - np.pi * A * np.sin(4 * np.pi * xs + 0.7)))


JUMP = 2.0


def ring_mesh(M, off=0.0137):
    X = off + np.arange(M + 1) / M
    me = np.where(np.arange(M) < M // 2, JUMP, 1.0) / M
    return X, me


def rewrap(x):
    """keep the first mesh node in [0, 1)"""
    return x - np.floor(x[0])


def run_wedge(N, M, steps, swing=False, seed=0, plant=False, variant=False, verbose=False, cgcount=True):
    h = 1.0 / N
    x, me = ring_mesh(M)
    u = u0f(np.arange(N) * h)
    dt = 0.02 / du0max()
    rng = np.random.default_rng(seed)
    m = geomass(x, me, h, N)
    worst = dict(dK=0.0, dP=0.0, dm=0.0, dM=0.0, its=0, S=0.0, rise=0.0, Jmin=9.0, Jmax=0.0)
    for n in range(steps):
        xn = x + dt * read(u, x, h, N)
        xn[-1] = xn[0] + 1.0
        if swing:
            for k in range(1, M, 2):
                xn[k] = xn[k - 1] + (xn[k + 1] - xn[k - 1]) * rng.uniform(0.25, 0.75)
        if np.min(np.diff(xn)) <= 0:
            print("  mesh folded at step", n)
            break
        J = np.diff(xn) / np.diff(x)
        worst["Jmin"], worst["Jmax"] = min(worst["Jmin"], J.min()), max(worst["Jmax"], J.max())
        B = mixed(x, xn, me, h, N)
        mo, mn = B.sum(1), B.sum(0)
        mg = geomass(xn, me, h, N)
        if variant:
            G = galerkin_flux(x, me, u, h, N, dt)
            mo, mn = m, mg
        else:
            G = B - B.T
            if plant:
                i = int(rng.integers(N))
                j = (i + N // 2) % N
                G[i, j] += 1e-6 * mo[i]
                G[j, i] -= 1e-6 * mo[i]
        un, lost, its, nrm = cayley(G, np.sqrt(mo), np.sqrt(mn), u, cg=cgcount)
        K0, K1 = 0.5 * np.sum(mo * u * u), 0.5 * np.sum(mn * un * un)
        P0, P1 = np.sum(mo * u), np.sum(mn * un)
        worst["dK"] = max(worst["dK"], abs(K1 - K0) / K0)
        worst["rise"] = max(worst["rise"], (K1 - K0) / K0)
        worst["dP"] = max(worst["dP"], abs(P1 - P0) / np.sum(mo * np.abs(u)))
        worst["dm"] = max(worst["dm"], np.max(np.abs(mn - mg)) / mg.max(), np.max(np.abs(mo - m)) / m.max())
        worst["dM"] = max(worst["dM"], abs(mn.sum() - me.sum()) / me.sum())
        worst["its"], worst["S"] = max(worst["its"], its), max(worst["S"], nrm)
        if verbose:
            print("   step %2d dK/K %+.2e dP %+.2e" % (n, (K1 - K0) / K0, (P1 - P0) / np.sum(mo * np.abs(u))))
        x, u, m = rewrap(xn), un, mg
    return worst


def run_control(N, M, steps, strain=0.02):
    """the comparison rule, and the wedge rule from the same start"""
    h = 1.0 / N
    x, me = ring_mesh(M)
    u = u0f(np.arange(N) * h)
    dt = strain / du0max()
    Mc = cmass(h, N)
    rows, tot = [], 0.0
    for n in range(steps):
        xn = x + dt * read(u, x, h, N)
        xn[-1] = xn[0] + 1.0
        K0, mean2 = energy_h(x, me, u, h, N)
        un = present_step(u, h, N, dt, Mc)
        own = abs(un @ Mc @ un - u @ Mc @ u) / (u @ Mc @ u)
        K1, _ = energy_h(xn, me, un, h, N)
        F1 = np.sum(0.5 * me * mean2 * (np.diff(x) / np.diff(xn) - 1.0))
        strain = np.sum(0.5 * me * mean2 * (np.diff(xn) / np.diff(x) - 1.0)) / K0
        rows.append((n, (K1 - K0) / K0, F1 / (K1 - K0), own, strain))
        tot += abs(K1 - K0) / K0
        x, u = rewrap(xn), un
    return rows, tot


def run_bar(N, M, crossings=3.0):
    """a free bar in vacuum, moved by a prescribed smooth field; nodes are born and die"""
    h = 1.0 / N
    X = 0.1037 + 0.4 * np.arange(M + 1) / M
    me = np.where(np.arange(M) < M // 2, 2.0, 1.0) * 0.4 / M
    x = X.copy()
    m = geomass(x, me, h, N)

    def vel(xx, t):
        return 0.5 + 0.1 * np.sin(2 * np.pi * (xx - 0.5 * t))

    u = np.where(m > 0, vel(np.arange(N) * h, 0.0), 0.0)
    dt = 0.4 * h / 0.6
    steps = int(crossings * 0.4 / 0.5 / dt)
    w = dict(dP=0.0, dm=0.0, dM=0.0, rise=-9.0, lost=0.0, born=0, died=0, its=0, S=0.0, umax=0.0)
    K00 = 0.5 * np.sum(m * u * u)
    t = 0.0
    for n in range(steps):
        xn = x + dt * vel(x + 0.5 * dt * vel(x, t), t + 0.5 * dt)
        B = mixed(x, xn, me, h, N)
        mo, mn = B.sum(1), B.sum(0)
        mg = geomass(xn, me, h, N)
        w["born"] += int(np.sum((mo == 0) & (mn > 0)))
        w["died"] += int(np.sum((mo > 0) & (mn == 0)))
        un, lost, its, nrm = cayley(B - B.T, np.sqrt(mo), np.sqrt(mn), u, cg=True)
        K0, K1 = 0.5 * np.sum(mo * u * u), 0.5 * np.sum(mn * un * un)
        P0, P1 = np.sum(mo * u), np.sum(mn * un)
        w["rise"] = max(w["rise"], (K1 - K0) / K0)
        w["lost"] += lost / K00
        w["dP"] = max(w["dP"], abs(P1 - P0) / np.sum(mo * np.abs(u)))
        w["dm"] = max(w["dm"], np.max(np.abs(mn - mg)) / mg.max())
        w["dM"] = max(w["dM"], abs(mn.sum() - me.sum()) / me.sum())
        w["its"], w["S"] = max(w["its"], its), max(w["S"], nrm)
        w["umax"] = max(w["umax"], np.max(np.abs(un)))
        x, u, t = xn, un, t + dt
    w["Kend"] = 0.5 * np.sum(mn * u * u) / K00
    w["steps"] = steps
    return w


def exact_u(xi, T):
    X = xi - T * u0f(xi)
    for _ in range(60):
        f = X + T * u0f(X) - xi
        df = 1 + T * (2 * np.pi * 0.2 * np.cos(2 * np.pi * X) - np.pi * 0.2 * np.sin(4 * np.pi * X + 0.7))
        X = X - f / df
    return u0f(X)


def run_acc(N, T=0.3):
    """mesh on the exact free paths; error of the lattice velocity at T, both rules"""
    M, h = N, 1.0 / N
    X, me = ring_mesh(M)
    v = u0f(X[:-1])
    v = np.append(v, v[0])
    steps = int(round(T / (0.4 * h)))
    dt = T / steps
    uw = u0f(np.arange(N) * h)
    up = uw.copy()
    Mc = cmass(h, N)
    x = X.copy()
    for n in range(steps):
        xn = x + dt * v
        B = mixed(x, xn, me, h, N)
        uw, _, _, _ = cayley(B - B.T, np.sqrt(B.sum(1)), np.sqrt(B.sum(0)), uw)
        up = present_step(up, h, N, dt, Mc)
        x = xn
    m = B.sum(0)
    ue = exact_u((np.arange(N) * h), T)
    nr = np.sqrt(np.sum(m * ue ** 2))
    return np.sqrt(np.sum(m * (uw - ue) ** 2)) / nr, np.sqrt(np.sum(m * (up - ue) ** 2)) / nr


def donor_flux(m, u, h, N, dt):
    """implicit donor-cell mass step: returns G (antisymmetric) and the new masses, positive for any dt"""
    uf = 0.5 * (u + np.roll(u, -1))  # face between i and i + 1
    up, um = np.maximum(uf, 0.0) * dt / h, np.minimum(uf, 0.0) * dt / h
    A = np.eye(N)
    for i in range(N):
        j = (i + 1) % N
        A[i, i] += up[i]
        A[i, j] += um[i]
        A[j, i] -= up[i]
        A[j, j] -= um[i]
    mn = np.linalg.solve(A, m)
    G = np.zeros((N, N))
    for i in range(N):
        j = (i + 1) % N
        f = up[i] * mn[i] + um[i] * mn[j]
        G[i, j] += f
        G[j, i] -= f
    return G, mn


def run_gas(N, steps, donor=False):
    h = 1.0 / N
    xs = np.arange(N) * h
    m = h * (1.5 + 0.5 * np.tanh(40 * (0.25 - np.abs(xs - 0.5))))  # density 1 to 2
    u = u0f(xs)
    dt = 0.02 / du0max()
    w = dict(dK=0.0, dP=0.0, dM=0.0, mmin=9.0, its=0, S=0.0)
    M0 = m.sum()
    for n in range(steps):
        if donor:
            G, mn = donor_flux(m, u, h, N, dt)
            w["dM"] = max(w["dM"], np.max(np.abs(m - G.sum(1) - mn)) / m.max())
        else:
            G = lattice_flux(m, u, h, N, dt)
            mn = m - G.sum(1)
        w["mmin"] = min(w["mmin"], mn.min() / h)
        if mn.min() <= 0:
            print("  a node mass went negative at step", n)
            break
        un, _, its, nrm = cayley(G, np.sqrt(m), np.sqrt(mn), u, cg=True)
        K0, K1 = 0.5 * np.sum(m * u * u), 0.5 * np.sum(mn * un * un)
        w["dK"] = max(w["dK"], abs(K1 - K0) / K0)
        w["dP"] = max(w["dP"], abs(np.sum(mn * un) - np.sum(m * u)) / np.sum(m * np.abs(u)))
        w["dM"] = max(w["dM"], abs(mn.sum() - M0) / M0)
        w["its"], w["S"] = max(w["its"], its), max(w["S"], nrm)
        m, u = mn, un
    return w


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "line1":
        for N, M in ((64, 64), (64, 128), (128, 32), (256, 64)):
            w = run_wedge(N, M, 40)
            print("line1 N %3d M %3d  dK %.1e dP %.1e node-mass %.1e total-mass %.1e  CG %d |S| %.3f  J %.2f..%.2f"
                  % (N, M, w["dK"], w["dP"], w["dm"], w["dM"], w["its"], w["S"], w["Jmin"], w["Jmax"]))
    if what == "line2":
        for N in (256, 512):
            rows, tot = run_control(N, N, 10)
            for r in rows:
                print("line2 N %d step %d  dK/K %+.4e  F1/dK %.4f  own-energy %.1e  energy-weighted strain %+.4e" % ((N,) + r))
            w = run_wedge(N, N, 10, cgcount=False)
            print("line2 N %d  sum|dK|/K present %.3e ; wedge worst dK %.1e dP %.1e" % (N, tot, w["dK"], w["dP"]))
    if what == "line3":
        for N, M in ((64, 64), (64, 128), (128, 32)):
            w = run_wedge(N, M, 40, swing=True, seed=N + M)
            print("line3 N %3d M %3d  dK %.1e dP %.1e node-mass %.1e total-mass %.1e  CG %d |S| %.3f  J %.2f..%.2f"
                  % (N, M, w["dK"], w["dP"], w["dm"], w["dM"], w["its"], w["S"], w["Jmin"], w["Jmax"]))
    if what == "line4":
        for N, M in ((64, 32), (128, 64), (256, 128)):
            w = run_bar(N, M)
            print("line4 N %3d M %3d steps %d  dP %.1e node-mass %.1e total %.1e  largest rise %+.1e  lost at emptied nodes %.2e  "
                  "K end/start %.6f  born %d died %d  CG %d |S| %.3f  max|u| %.3f"
                  % (N, M, w["steps"], w["dP"], w["dm"], w["dM"], w["rise"], w["lost"], w["Kend"], w["born"], w["died"],
                     w["its"], w["S"], w["umax"]))
    if what == "line5":
        prev = None
        for N in (64, 128, 256, 512):
            ew, ep = run_acc(N)
            print("line5 N %3d  wedge %.3e  present %.3e" % (N, ew, ep) +
                  ("" if prev is None else "  ratios %.2f %.2f" % (prev[0] / ew, prev[1] / ep)))
            prev = (ew, ep)
    if what == "line6":
        for N, M in ((64, 64), (128, 32)):
            w = run_wedge(N, M, 40, variant=True)
            print("line6 N %3d M %3d  dK %.1e dP %.1e  CG %d |S| %.3f" % (N, M, w["dK"], w["dP"], w["its"], w["S"]))
    if what == "line8":
        for N in (64, 256):
            w = run_gas(N, 40)
            print("line8 N %3d  dK %.1e dP %.1e total-mass %.1e  least density %.3f  CG %d |S| %.3f"
                  % (N, w["dK"], w["dP"], w["dM"], w["mmin"], w["its"], w["S"]))
    if what == "plant":
        hit = 0
        vals = []
        for seed in range(20):
            w = run_wedge(64, 64, 5, plant=True, seed=seed, cgcount=False)
            hit += w["dP"] > 1e-9
            vals.append(w["dP"])
        print("plant: momentum defect over 1e-9 in %d of 20 seeds; least %.1e largest %.1e" % (hit, min(vals), max(vals)))
    if what == "ctl2":
        for st in (0.02, 0.005, 0.00125):
            rows, tot = run_control(256, 256, 3, strain=st)
            for r in rows:
                print("ctl2 strain/step %.5f step %d  dK/K %+.4e  F1/dK %.5f" % ((st,) + r[:3]))
    if what == "acc2":
        JUMP = 1.0
        prev = None
        for N in (64, 128, 256, 512):
            ew, ep = run_acc(N)
            print("acc2 no jump N %3d  wedge %.3e  present %.3e" % (N, ew, ep) +
                  ("" if prev is None else "  ratios %.2f %.2f" % (prev[0] / ew, prev[1] / ep)))
            prev = (ew, ep)
    if what == "gas2":
        for N in (64, 256):
            w = run_gas(N, 40, donor=True)
            print("gas2 donor N %3d  dK %.1e dP %.1e mass-defect %.1e  least density %.3f  CG %d |S| %.3f"
                  % (N, w["dK"], w["dP"], w["dM"], w["mmin"], w["its"], w["S"]))

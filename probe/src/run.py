"""arms: ramp, march, real, born, energy, digits.  writes out/<tag>.json"""
import sys, json, os
import numpy as np
import bc


def newborn_free(p, key=(0, -1)):
    k = p.cells[key].idx
    return [3 * k, 3 * k + 1, 3 * k + 2]


class Ramp:
    def __init__(self, h, H, alpha=0.35):
        self.h = h; self.dom = bc.Domain(H, alpha); self.n0 = self.dom.edges[0][0]; self.poses = {}; self.alpha = alpha

    def y(self, d, theta, iota, want_j=False):
        if d not in self.poses:
            self.poses[d] = bc.Pose(self.dom, self.h, d * self.h * self.n0)
        p = self.poses[d]
        ic = iota / self.h ** 2
        if self.alpha == 0.35:
            fr = newborn_free(p)
        else:
            q = bc.Pose(self.dom, self.h, -d * self.h * self.n0)
            fr = [3 * p.cells[k].idx + a for k in p.clist if k not in q.cells for a in range(3)]
        key = (d, iota)
        tv = np.zeros(3 * p.nc) + theta
        tv[fr] = 0.0
        efree = p.F @ p.solve(ic, theta, free=fr)[0]
        j0 = p.F @ p.solve(ic, tv)[0] - efree
        j = p.F @ p.solve(ic, theta)[0] - efree
        return (j / j0, j0) if want_j else j / j0

    def dhalf(self, theta, iota):
        lo, hi = 1e-7, 0.45
        if self.y(hi, theta, iota) < 0.5:
            return None
        for _ in range(22):
            mid = np.sqrt(lo * hi)
            if self.y(mid, theta, iota) < 0.5:
                lo = mid
            else:
                hi = mid
        return float(np.sqrt(lo * hi))


def amb(p, P0):
    """steady state plus a uniform pressure of P0 times the flow's rms pressure"""
    u, l = p.solve()
    pf = np.sqrt((l @ l) / (p.z @ p.z))
    return u, l + P0 * pf * p.z


def kick(o, nb=None):
    E = np.array([r["E"] for r in o])
    dE = np.diff(E)
    born = [r["n"] for r in o if r["born"] or r["died"]]
    n1 = born[0] if born else None
    base = float(np.mean(dE[1:n1 - 2])) if n1 and n1 > 4 else 0.0
    d = dE - base
    i0 = (n1 - 2) if n1 else 0
    return dict(kick=float(np.abs(d[i0:]).max()), total=float(d[i0:].sum()), base=base, events=born,
                dE=[float(v) for v in d[max(i0 - 1, 0):max(i0 - 1, 0) + 40]])


def do_march(h, H, theta, iota, nu, N, born0=False, ownbox=True, alpha=0.35, P0=0.0):
    dom = bc.Domain(H, alpha); n0 = dom.edges[0][0]
    post = int(max(12, np.ceil(2.5 * (3 * N * N) ** (1 / 3)))) if N else 12
    if alpha != 0.35:
        post = int(max(12, np.ceil(3.0 * (4 * N ** 3) ** (1 / 4))))
    post = min(post, 1500)
    o = bc.march(h, -6.5 * nu * h * n0, n0, nu, 7 + post, theta, iota, born0=born0, H=H, ownbox=ownbox, alpha=alpha, init=(lambda p: amb(p, P0)) if P0 else None)
    k = kick(o); k["steps"] = 7 + post
    return k


def main():
    mode = sys.argv[1]; tag = sys.argv[2]
    os.makedirs("out", exist_ok=True)
    res = []
    if mode == "ramp":
        h = float(sys.argv[3]); H = float(sys.argv[4])
        thetas = [float(v) for v in sys.argv[5].split(",")]
        iotas = [float(v) for v in sys.argv[6].split(",")]
        R = Ramp(h, H)
        grid = [1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3]
        for io in iotas:
            for th in thetas:
                ys = []; j0s = []
                for d in grid:
                    yy, j0 = R.y(d, th, io, True); ys.append(float(yy)); j0s.append(float(j0))
                res.append(dict(h=h, H=H, theta=th, iota=io, grid=grid, y=ys, j0=j0s, dhalf=R.dhalf(th, io)))
                print(res[-1]["theta"], io, res[-1]["dhalf"], flush=True)
    elif mode == "ramp2":
        h = 0.125; al = float(sys.argv[3])
        R = Ramp(h, h, al)
        grid = [1e-6, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3]
        for th in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
            ys = []; j0s = []
            for d in grid:
                yy, j0 = R.y(d, th, 0.0, True); ys.append(float(yy)); j0s.append(float(j0))
            dh = R.dhalf(th, 0.0)
            res.append(dict(alpha=al, theta=th, grid=grid, y=ys, j0=j0s, dhalf=dh))
            print(th, dh, flush=True)
            if th in (1e-4, 1e-6) and dh:
                for N in (0.3, 1.0, 3.0, 10.0, 30.0):
                    nu = dh / N
                    if nu > 0.2:
                        continue
                    a = do_march(h, h, th, 0.0, nu, N, alpha=al); c = do_march(h, h, 0.0, 0.0, nu, N, alpha=al)
                    res.append(dict(alpha=al, theta=th, dhalf=dh, N=N, nu=nu, k=a, c=c, R=a["kick"] / c["kick"]))
                    print("  ", N, nu, res[-1]["R"], flush=True)
    elif mode == "march":
        h = float(sys.argv[3]); H = float(sys.argv[4]); th = float(sys.argv[5]); io = float(sys.argv[6])
        Ns = [float(v) for v in sys.argv[7].split(",")]
        dh = Ramp(h, H).dhalf(th, io)
        for N in Ns:
            nu = dh / N
            if nu > 0.2:
                continue
            a = do_march(h, H, th, io, nu, N); c = do_march(h, H, 0.0, io, nu, N)
            res.append(dict(h=h, H=H, theta=th, iota=io, dhalf=dh, N=N, nu=nu, k=a, c=c, R=a["kick"] / c["kick"]))
            print(N, nu, res[-1]["R"], a["total"] / c["total"], flush=True)
    elif mode == "real":
        # K, mu, rho, cell, U, dt in SI
        h = 0.125
        K, mu, rho, cell, U = [float(v) for v in sys.argv[3:8]]
        G = float(sys.argv[9]) if len(sys.argv) > 9 else 0.0
        R = Ramp(h, h)
        for dt in [float(v) for v in sys.argv[8].split(",")]:
            m = mu + G * dt
            th = m / (K * dt); io = rho * cell ** 2 / (m * dt); nu = U * dt / cell
            dh = R.dhalf(th, io)
            N = dh / nu if dh else 1e9
            if nu > 0.25:
                res.append(dict(dt=dt, theta=th, iota=io, nu=nu, dhalf=dh, N=N, skipped="nu over 0.25"))
                continue
            a = do_march(h, h, th, io, nu, min(N, 3000)); c = do_march(h, h, 0.0, io, nu, 0)
            res.append(dict(K=K, mu=m, rho=rho, cell=cell, U=U, dt=dt, theta=th, iota=io, nu=nu, dhalf=dh, N=N,
                            k=a, c=c, R=a["kick"] / c["kick"]))
            print(dt, th, io, nu, dh, N, res[-1]["R"], flush=True)
    elif mode == "born":
        h = 0.125
        for io in (0.0, 100.0):
            for th in (1e-6, 1e-3):
                dh = Ramp(h, h).dhalf(th, io)
                for N in (0.3, 1.0, 3.0):
                    nu = dh / N
                    a = do_march(h, h, th, io, nu, N); b = do_march(h, h, th, io, nu, N, born0=True)
                    c = do_march(h, h, 0.0, io, nu, N)
                    res.append(dict(theta=th, iota=io, N=N, nu=nu, proj=a, zero=b, c=c))
                    print(io, th, N, a["kick"] / c["kick"], b["kick"] / c["kick"], flush=True)
    elif mode == "gauge":
        h = 0.125
        th, io, nu = [float(v) for v in sys.argv[3:6]]
        c = do_march(h, h, 0.0, io, nu, 3)
        for P0 in (0.0, 1e2, 1e4, 1e6, 1e8):
            a = do_march(h, h, th, io, nu, 3, P0=P0); b = do_march(h, h, th, io, nu, 3, born0=True, P0=P0)
            res.append(dict(theta=th, iota=io, nu=nu, P0=P0, proj=a, zero=b, c=c))
            print(P0, a["kick"] / c["kick"], b["kick"] / c["kick"], flush=True)
    elif mode == "death":
        h = 0.125; th = float(sys.argv[3]); io = float(sys.argv[4])
        dom = bc.Domain(h); n0 = dom.edges[0][0]
        dh = Ramp(h, h).dhalf(th, io)
        for N in [float(v) for v in sys.argv[5].split(",")]:
            nu = dh / N
            pre = int(np.ceil(8 * N)) + 6
            post = int(max(12, np.ceil(2.5 * (3 * N * N) ** (1 / 3))))
            row = dict(theta=th, iota=io, dhalf=dh, N=N, nu=nu)
            for sgn, lab in ((-1, "death"), (1, "birth")):
                for name, theta, kw in (("control", 0.0, {}), ("transported", th, {}), ("masskept", th, dict(keepmass=True))):
                    o = bc.march(h, -sgn * (pre + 0.5) * nu * h * n0, sgn * n0, nu, pre + post, theta, io, **kw)
                    dE = np.diff([r["E"] for r in o]); d = dE - dE[1:4].mean()
                    row[lab + "_" + name] = dict(kick=float(np.abs(d[3:]).max()), total=float(d[3:].sum()),
                                                 events=[r["n"] for r in o if r["born"] or r["died"]],
                                                 near=[float(v) for v in d[max(pre - 12, 0):pre + 8]])
                print(lab, N, row[lab + "_transported"]["kick"] / row[lab + "_control"]["kick"], row[lab + "_masskept"]["kick"] / row[lab + "_control"]["kick"], flush=True)
            res.append(row)
    elif mode == "energy":
        h = 0.125
        dom = bc.Domain(h); n0 = dom.edges[0][0]
        rng = np.random.default_rng(int(sys.argv[3]))

        def init(p):
            u, l = p.solve()
            return u * 1.0, l + rng.standard_normal(len(l)) * np.abs(l).max()
        for nu in (0.0, 0.03, 0.11):
            for th, io in ((1e-3, 1e3), (1e-2, 1e2), (1e-6, 1e2), (1e-4, 1e5)):
                o = bc.march(h, np.array([0.011, 0.007]), n0, nu, 100, th, io, force=False, init=init)
                e = np.array([o[0]["en0"]] + [r["en1"] for r in o])
                # energy after the transfer to the next lattice is en0 of the next step
                rises = int(np.sum(e[1:] > e[:-1] * (1 + 1e-12)))
                ev = sum(len(r["born"]) + len(r["died"]) for r in o)
                res.append(dict(nu=nu, theta=th, iota=io, rises=rises, e0=float(e[0]), e_end=float(e[-1]),
                                worst=float(np.max(e[1:] / e[:-1])), events=ev, e=[float(v) for v in e[:30]]))
                print(nu, th, io, rises, e[0], e[-1], ev, flush=True)
    elif mode == "digits":
        h = float(sys.argv[3])
        dom = bc.Domain(0.125); n0 = dom.edges[0][0]
        for d in (1e-3, -0.3):
            p = bc.Pose(dom, h, d * h * n0)
            E0 = p.F @ p.solve()[0]
            for th in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
                u, l = p.solve(theta=th); Em = p.F @ u
                ru = p.F - p.A @ u - p.D.T @ l; rl = -(p.D @ u - th * l)
                u1, l1 = p.solve(theta=th, form="one"); E1 = p.F @ u1
                um, lm = p.solve(theta=th, dtype=np.float32); Em32 = p.F @ um
                try:
                    u132, _ = p.solve(theta=th, form="one", dtype=np.float32); E132 = float(p.F @ u132)
                except Exception as ex:
                    E132 = None
                Kp = p.A + p.D.T @ p.D / th
                du = 1 / np.sqrt(np.diag(Kp)); Ks = Kp * du[:, None] * du[None, :]
                ev = np.linalg.eigvalsh(Ks)
                # plain conjugate gradients on the scaled one-matrix form
                b = p.F * du; x = np.zeros_like(b); r = b.copy(); q = r.copy(); rr = r @ r; it = 0; b2 = b @ b
                while rr > 1e-16 * b2 and it < 30000:
                    Aq = Ks @ q; al = rr / (q @ Aq); x += al * q; r -= al * Aq
                    rn = r @ r; q = r + (rn / rr) * q; rr = rn; it += 1
                res.append(dict(h=h, delta=d, theta=th, E0=float(E0), Em=float(Em), E1=float(E1), Em32=float(Em32), E132=E132,
                                resid=float(max(np.abs(ru).max() / np.abs(p.F).max(), np.abs(rl).max())),
                                cond=float(ev[-1] / ev[0]), cg=it, Ecg=float(p.F @ (x * du))))
                print(d, th, (Em - E0) / E0, (E1 - Em) / Em, (Em32 - Em) / Em, E132, ev[-1] / ev[0], it, flush=True)
    json.dump(res, open("out/%s.json" % tag, "w"))


main()

"""test 10: elastic bar thrown through vacuum; implicit step with each transport; control = mesh with its own velocity."""
import sys
import numpy as np
from att1d import *
P = lambda *a: print(*a, flush=True)
GP = np.array([-0.8611363116, -0.3399810436, 0.3399810436, 0.8611363116]) / 2 + .5
GW = np.array([0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451]) / 2
A0, B0, LB = .2, .5, .3
v0 = lambda X: .5 + .2 * np.cos(np.pi * (X - A0) / LB)


class Bar:
    def __init__(s, Ne, sub=1):
        s.X = np.linspace(A0, B0, Ne + 1); l0 = LB / Ne; n = Ne + 1
        s.K = np.zeros((n, n)); s.M = np.zeros((n, n))
        for e in range(Ne):
            s.K[e:e + 2, e:e + 2] += np.array([[1, -1], [-1, 1]]) / l0
            s.M[e:e + 2, e:e + 2] += np.array([[2, 1], [1, 2]]) * l0 / 6
        xi1 = ((np.arange(sub)[:, None] + GP[None, :]) / sub).ravel(); w1 = np.tile(GW / sub, sub)
        s.w = np.tile(w1 * l0, Ne); s.el = np.repeat(np.arange(Ne), 4 * sub); s.xi = np.tile(xi1, Ne)
        s.mode = np.cos(np.pi * (s.X - A0) / LB)

    def pts(s, x): return x[s.el] * (1 - s.xi) + x[s.el + 1] * s.xi
    def V(s, x): d = x - s.X; return .5 * d @ s.K @ d
    def amp(s, v): return (s.mode @ s.M @ v) / (s.mode @ s.M @ s.mode)


def Smat(lat, x):
    i, v = lat.basis(x); S = np.zeros((len(x), lat.ndt))
    for a in range(i.shape[1]): np.add.at(S, (np.arange(len(x)), i[:, a]), v[:, a])
    return S


def run(N, ratio, cfl, tend=1.2, rule='W', sub=1, touch=False):
    Ne = max(2, int(round(LB * N * ratio))); bar = Bar(Ne, sub); lat = lat_uniform(N); dt = cfl / N; nst = int(round(tend / dt))
    x = bar.X.copy(); u = lat.nodal(v0); rise = -1e9; fold = False; wild = 0; drop = 0.
    if rule == 'M':
        v = v0(bar.X); E0 = .5 * v @ bar.M @ v + bar.V(x); E = E0
        for k in range(nst):
            v = np.linalg.solve(bar.M + dt * dt * bar.K, bar.M @ v - dt * bar.K @ (x - bar.X)); x = x + dt * v
            En = .5 * v @ bar.M @ v + bar.V(x); rise = max(rise, En - E); E = En
        return dict(loss=1 - E / E0, rise=rise / E0, amp=bar.amp(v), com=(bar.M @ x).sum() / LB, mom=(bar.M @ v).sum() / (.5 * LB) - 1, fold=fold)
    if rule == 'W':
        m = nodemass(lat, bar.w, bar.pts(x)); E0 = None
        for k in range(nst):
            Sf = Smat(lat, x); act = (m > 0) | (touch & (Sf.sum(0) > 0)); S = Sf[:, act]
            E = .5 * (m * u * u).sum() + bar.V(x); E0 = E0 or E; P0 = (m * u).sum() if k == 0 else P0
            ut = np.zeros_like(u)
            ut[act] = np.linalg.lstsq(np.diag(m[act]) + dt * dt * S.T @ bar.K @ S, m[act] * u[act] - dt * S.T @ bar.K @ (x - bar.X), rcond=1e-14)[0]
            xn = x + dt * S @ ut[act]; fold |= np.diff(xn).min() <= 0
            T = table(lat, bar.w, bar.pts(x), bar.pts(xn)); info = {}
            u = wedge(T - T.T, T.sum(1), T.sum(0), ut, info); m = T.sum(0); x = xn; drop += info['drop']
            En = .5 * (m * u * u).sum() + bar.V(x); rise = max(rise, En - E)
            big = m > 0
            j = np.argmax(np.abs(u) * big); 
            if abs(u[j]) > wild: wild = abs(u[j]); wm = m[j] * N
        vm = Smat(lat, x) @ u
        return dict(loss=1 - En / E0, rise=rise / E0, amp=bar.amp(vm), com=(bar.M @ x).sum() / LB, mom=(m * u).sum() / P0 - 1, fold=fold, wild=wild, wildm=wm, drop=drop / E0)
    if rule == 'P':
        E0 = None
        for k in range(nst):
            xq = bar.pts(x); c = lat.read(u, xq); cm = Smat(lat, x) @ u; xn = x + dt * cm; fold |= np.diff(xn).min() <= 0
            E = .5 * (bar.w * c * c).sum() + bar.V(xn); E0 = E0 or E; P0 = (bar.w * c).sum() if k == 0 else P0
            Sn = Smat(lat, xn); Q = Smat(lat, bar.pts(xn)); Aq = Q.T @ (bar.w[:, None] * Q)
            u = np.linalg.lstsq(Aq + dt * dt * Sn.T @ bar.K @ Sn, Q.T @ (bar.w * c) - dt * Sn.T @ bar.K @ (xn - bar.X), rcond=1e-12)[0]
            x = xn; cn = Q @ u; En = .5 * (bar.w * cn * cn).sum() + bar.V(x + dt * Sn @ u); rise = max(rise, En - E)
            wild = max(wild, np.abs(u).max())
        return dict(loss=1 - En / E0, rise=rise / E0, amp=bar.amp(Sn @ u), com=(bar.M @ x).sum() / LB, mom=(bar.w * cn).sum() / P0 - 1, fold=fold, wild=wild)


if __name__ == '__main__':
    if sys.argv[1] == 'rep':
        P("# repairs: P with 16 points a mesh cell (sub 4); W with every node the mesh reads kept in the solve (touch)")
        for N in (32, 64):
            for ratio in (1., .5):
                for cfl in (.25, .0625):
                    o = run(N, ratio, cfl, rule='M'); P(f"N {N:3d} ratio {ratio} step {cfl:6.4f} M      : loss {o['loss']:.4e} amp {o['amp']:+.5f}")
                    for nm, kw in (('W touch', dict(rule='W', touch=True)), ('W sub4 touch', dict(rule='W', sub=4, touch=True)), ('P sub4', dict(rule='P', sub=4)), ('P sub16', dict(rule='P', sub=16))):
                        o = run(N, ratio, cfl, **kw)
                        P(f"N {N:3d} ratio {ratio} step {cfl:6.4f} {nm:12s}: loss {o['loss']:.4e} rise {o['rise']:+.1e} amp {o['amp']:+.5f} mom {o['mom']:+.1e} fold {o['fold']} wild {o['wild']:.2f}" + (f" drop {o['drop']:.2e}" if 'drop' in o else ""))
        sys.exit()
    P("# N, mesh cells per lattice cell, step (cells of sound a step); rule: loss of energy, largest rise a step, mode amplitude, centre, momentum change, fold, [largest node speed (field <= .7), its mass / (rho h), dropped at ended nodes]")
    for N in [int(a) for a in sys.argv[1:]]:
        for ratio in (1., 2., .5):
            for cfl in (.25, .0625):
                if N == 128 and (ratio != 1. or cfl < .2): continue
                for rule in 'MWP':
                    o = run(N, ratio, cfl, rule=rule)
                    P(f"N {N:3d} ratio {ratio} step {cfl:6.4f} {rule}: loss {o['loss']:.4e} rise {o['rise']:+.1e} amp {o['amp']:+.5f} centre {o['com']:.5f} mom {o['mom']:+.1e} fold {o['fold']}" + (f" wild {o['wild']:.2f}" if 'wild' in o else "") + (f" at mass {o['wildm']:.1e} drop {o['drop']:.2e}" if rule == 'W' else ""))

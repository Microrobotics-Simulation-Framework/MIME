"""test 11: a bar (points) and a constant-density fluid with no points sharing the nodes, on the ring."""
import numpy as np
from att1d import *
P = lambda *a: print(*a, flush=True)
A0, LB, UB = .2, .3, .3
ub = lambda X: UB + .1 * np.sin(TAU * (X - A0) / LB); dub = lambda X: .1 * TAU / LB * np.cos(TAU * (X - A0) / LB)
def field(x):
    x = np.mod(x - A0, 1.) ; return np.where(x < LB, UB + .1 * np.sin(TAU * x / LB), UB + .05 * np.sin(TAU * (x - LB) / (1 - LB)))
def fluid(t, n):
    a = A0 + LB + UB * t; X = a + (1 - LB) * (np.arange(n) + .5) / n; return X, np.full(n, (1 - LB) / n)
for corrected in (False, True):
    P("# fluid table from re-seeded points, row sums corrected by prefix sums" if corrected else "# fluid table from re-seeded points alone (new mass = moved points; next step re-reads the geometric mass)")
    for N in (32, 64, 128):
        for dt in (.5 / N, .125 / N):
            lat = lat_uniform(N); bar = Flight(ub, dub, lambda X: 2. + 0 * X, a=A0, b=A0 + LB, n=8 * N)
            u = lat.nodal(field); nst = int(round(.4 / dt)); jump = []; wm = we = 0; nS = 0; mn = 1e9
            for k in range(nst):
                xf, wf = fluid(k * dt, 16 * N); xfn = xf + dt * lat.read(u, xf)
                T = table(lat, bar.w, bar.x(k * dt), bar.x((k + 1) * dt)) + table(lat, wf, xf, xfn)
                m = T.sum(1); xg, wg = fluid((k + 1) * dt, 16 * N)
                mgeo = nodemass(lat, bar.w, bar.x((k + 1) * dt)) + nodemass(lat, wg, xg)
                G = T - T.T
                if corrected:
                    r = (m - mgeo) - G.sum(1); g = np.cumsum(r); g -= g.mean(); I = np.arange(N); Rr = (I + 1) % N
                    G[I, Rr] += g; G[Rr, I] -= g; mp = mgeo
                else: mp = T.sum(0)
                info = {}; us = wedge(G, m, mp, u, info)
                K = .5 * (m * u * u).sum(); wm = max(wm, abs((mp * us).sum() - (m * u).sum()) / (m * abs(u)).sum()); we = max(we, abs(.5 * (mp * us * us).sum() - K) / K)
                jump.append((.5 * ((mgeo - mp) * us * us).sum() / K, ((mgeo - mp) * us).sum() / (m * u).sum())); nS = max(nS, info['normS']); mn = min(mn, mgeo.min() * N)
                u = us
            j = np.array(jump)
            P(f"N {N:3d} dt {dt:.5f}: transport momentum {wm:.1e} energy {we:.1e} | hand-over a step: energy largest {np.abs(j[:, 0]).max():.2e}, steps up {int((j[:, 0] > 1e-13).sum())} down {int((j[:, 0] < -1e-13).sum())} of {nst}, sum {j[:, 0].sum():+.2e}; momentum sum {j[:, 1].sum():+.2e} | norm S {nS:.3f} least node mass/(rho h) {mn:.3f}")
def field2(x):
    x = np.mod(x - A0, 1.); return np.where(x < LB, UB + .1 * np.sin(TAU * x / LB), UB)
P("# fluid at rest against the bar ends (uniform), so nothing in the fluid changes volume\n# the present rule on the same ring: energy of the FLUID part (density 1 on the moving complement of the bar), per run to t = .4")
for N in (32, 64, 128):
    for dt in (.5 / N, .125 / N):
        lat = lat_uniform(N); u = lat.nodal(field2); nst = int(round(.4 / dt)); ch = []
        for k in range(nst):
            xf, wf = fluid(k * dt, 64 * N); Kb = .5 * (wf * lat.read(u, xf) ** 2).sum()
            u, M = skew_cn(u, 1 / N, dt)
            xg, wg = fluid((k + 1) * dt, 64 * N); ch.append((.5 * (wg * lat.read(u, xg) ** 2).sum() - Kb) / Kb)
        ch = np.array(ch)
        P(f"N {N:3d} dt {dt:.5f}: fluid energy change over the run {ch.sum():+.3e}, largest step {np.abs(ch).max():.2e}, steps up {int((ch > 0).sum())} of {nst}")

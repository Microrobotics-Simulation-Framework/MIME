"""levels that leave or enter at once, and fading, without rows and load: what the old field loses.  args: out"""
import sys, json, numpy as np
from lev1d import Line, theta_of
rec = []
rg = np.random.default_rng(11)
for N in (8, 16, 32, 64):
    ln = Line(N); n = ln.n; H = 1.0 / N
    one = np.zeros(n); one[:N] = 1.0                        # the constant
    for case in range(5):
        a = rg.standard_normal(4); ph = rg.random(4) * 2 * np.pi
        fx = sum(a[m] * np.sin(2 * np.pi * (m + 1) * ln.x + ph[m]) for m in range(4)) + 0.7
        u0 = np.linalg.solve(ln.M, ln.V @ (ln.w * fx))      # a smooth field in the all-split space
        mom0 = one @ ln.M @ u0; E0 = 0.5 * u0 @ ln.M @ u0
        ki = np.arange(2 * N)
        # (a) leave at once, by the step itself (mu = 0, dt anything): the mass projection
        o = ln.step(0.0, np.zeros(N), 'hard', uold=u0, rho=1.0, dt=1.0, mu=0.0, rows=False); u1 = o['u'] - 0.0
        u1 = np.zeros(n); u1[ki] = np.linalg.solve(ln.M[np.ix_(ki, ki)], (ln.M @ u0)[ki])
        d = u0 - u1
        # (b) control: nodal put-back (keep hats, the bubble from the cell's mid value)
        u2 = np.zeros(n); u2[:N] = u0[:N]
        mid = 0.5 * (u0[:N] + np.roll(u0[:N], -1)) + u0[N:2 * N] + u0[2 * N:3 * N]      # value at the cell's middle
        u2[N:2 * N] = mid - 0.5 * (u0[:N] + np.roll(u0[:N], -1))
        # (c) enter at once: the coarse field read into the split space
        ua = np.linalg.solve(ln.M, ln.M @ u1)
        r = dict(N=N, case=case, dmom_proj=float((one @ ln.M @ u1 - mom0) / abs(mom0)), dE_proj=float((0.5 * u1 @ ln.M @ u1 - E0) / E0), pred_dE=float(-0.5 * d @ ln.M @ d / E0),
                 dmom_nodal=float((one @ ln.M @ u2 - mom0) / abs(mom0)), dE_nodal=float((0.5 * u2 @ ln.M @ u2 - E0) / E0), enter_change=float(np.abs(ua - u1).max()),
                 row_par=float(np.abs(ln.Bp @ (u1 - u0)).max() / np.abs(ln.Bp @ u0).max()), row_par_nodal=float(np.abs(ln.Bp @ (u2 - u0)).max() / np.abs(ln.Bp @ u0).max()))
        # (d) fading out and in over 40 steps with the damping rule, mu = 0 and mu = 1e-3: energy per step
        for mu in (0.0, 1e-3):
            for kin in (0, 1):
                u = u0.copy(); th = np.ones(N); Emax = -1.0; E = E0; mm = 0.0
                for i in range(1, 81):
                    t = 1 - i / 40 if i <= 40 else (i - 40) / 40
                    tn = np.full(N, max(t, 0.0))
                    u = ln.step(0.0, tn, 'fade', uold=u, rho=1.0, dt=1e-3, mu=mu, rows=False, thold=th, kin=bool(kin))['u']
                    En = 0.5 * u @ ln.M @ u; Emax = max(Emax, (En - E) / E0); E = En; th = tn
                    mm = max(mm, abs(one @ ln.M @ u - mom0) / abs(mom0))
                r['fade_mu%g_kin%d' % (mu, kin)] = (float(Emax), float(mm), float(E / E0))
        rec.append(r)
        print(N, case, ' '.join('%s %s' % (k, ('%.2e' % v) if isinstance(v, float) else ['%.1e' % q for q in v]) for k, v in r.items() if k not in ('N', 'case')), flush=True)
json.dump(rec, open(sys.argv[1], 'w'))

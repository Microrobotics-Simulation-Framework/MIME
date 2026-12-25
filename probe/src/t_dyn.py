"""path with inertia (implicit Euler).  args: N mu R2cells out.  Prints one line an arm and a step size."""
import sys, json, numpy as np
from lev1d import Line, theta_of
N = int(sys.argv[1]); mu = float(sys.argv[2]); R2c = float(sys.argv[3]); H = 1.0 / N; rho = 1.0; v = 1.0
KS = [int(k) for k in sys.argv[5].split(',')] if len(sys.argv) > 5 else [5, 20, 80, 320, 1280]
ln = Line(N)
ARMS = (('fixed', 'all', 'hard', 1, 0), ('snap', 'snap', 'hard', 1, 0), ('weight', 'ramp', 'hard', 1, 0), ('fade W=1', 'ramp', 'fade', 1, 0), ('fade W=1/4', 'ramp', 'fade', .25, 0),
        ('fadeK W=1', 'ramp', 'fade', 1, 1), ('fadeK W=1/4', 'ramp', 'fade', .25, 1), ('smoothK W=1', 'smooth', 'fade', 1, 1), ('smoothK W=1/4', 'smooth', 'fade', .25, 1))
rec = []
ONLY = sys.argv[6].split(',') if len(sys.argv) > 6 else None
for arm, kind, mode, Wc, kin in ARMS:
    if ONLY and arm.split()[0] not in ONLY:
        continue
    for k in KS:
        dt = H / v / k; nst = int(round(3.2 * k)); X0 = 0.40
        th = theta_of(X0, N, R2c * H, Wc * H, kind)
        u = ln.step(X0, th, mode, mu=mu)['u']          # start: the pose's own steady answer
        # run-in of 1.5 cells before the window, so the start's transient is not read as an event
        nin = int(round(1.5 * k)); X0 = X0 - nin * dt * v
        th = theta_of(X0, N, R2c * H, Wc * H, kind); u = ln.step(X0, th, mode, mu=mu)['u']
        R, F, E, rp, rd, P = [], [], [], 0.0, 0.0, []
        for i in range(1, nin + nst + 1):
            X = X0 + i * dt * v
            tn = theta_of(X, N, R2c * H, Wc * H, kind)
            o = ln.step(X, tn, mode, uold=u, rho=rho, dt=dt, mu=mu, thold=th, kin=bool(kin))
            if i > nin:
                R.append(rho * (o['psi'] @ (o['u'] - u)) / dt); F.append(o['F']); E.append(0.5 * rho * o['u'] @ ln.M @ o['u'])
                rp = max(rp, o['rowp']); rd = max(rd, o['rowd']); P.append(ln.Bp.sum(0) @ o['u'] - o['gp'].sum())
            u = o['u']; th = tn
        R = np.array(R); F = np.array(F)
        r = dict(arm=arm, k=k, dt=dt, mu=mu, N=N, R2c=R2c, Rscale=float(np.abs(R).max()), d1R=float(np.abs(np.diff(R)).max()), d2R=float(np.abs(np.diff(R, 2)).max()),
                 Fmean=float(np.abs(F).mean()), d1F=float(np.abs(np.diff(F)).max()), d2F=float(np.abs(np.diff(F, 2)).max()), rowp=float(rp), rowd=float(rd), mom=float(np.abs(P).max()))
        rec.append(r)
        print('%-14s k %5d  |R| %.3e  d1R %.3e d2R %.3e   F %.4e d1F %.2e d2F %.2e  rows %.0e %.0e mom %.0e' % (arm, k, r['Rscale'], r['d1R'], r['d2R'], r['Fmean'], r['d1F'], r['d2F'], rp, rd, r['mom']), flush=True)
json.dump(rec, open(sys.argv[4], 'w'))

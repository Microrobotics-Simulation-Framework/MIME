"""1-D toy: periodic line of hat functions (a momentum density u(x, t), rho u_t = mu u_xx + f), no rows.
One cell carries a detail (the mid-node hat) that enters or leaves with a strength theta(t).
wall=True: node 0 is a wall with a given smooth speed and R = its reaction (the split cell touches it).
wall=False: fully periodic; R = rate of the momentum weighted with a smooth lattice function; momentum = 1' M x is checked there.
methods: snap | fade | kdiag | ktrue ; ramps: lin | c1 | flat ; same step as toy2d.
"""
import sys, json, math
import numpy as np

def ramp(kind, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    if kind == 'lin': return x
    if kind == 'c1': return x * x * (3 - 2 * x)
    f = lambda z: math.exp(-1 / z) if z > 0 else 0.0
    return f(x) / (f(x) + f(1 - x))

def build(N=8, cell=0):
    h = 1.0 / N; n = N + 1; M = np.zeros((n, n)); A = np.zeros((n, n))
    g = (np.array([-1, 1]) / math.sqrt(3) + 1) / 2
    for c in range(N):
        for half in (0, 1):
            for q in g:
                s = (half + q) / 2; w = h / 4
                ids = [c, (c + 1) % N]; val = [1 - s, s]; dv = [-1 / h, 1 / h]
                if c == cell: ids.append(N); val.append(1 - abs(2 * s - 1)); dv.append(-2 * np.sign(2 * s - 1) / h)
                I = np.array(ids); val = np.array(val); dv = np.array(dv)
                M[np.ix_(I, I)] += w * np.outer(val, val); A[np.ix_(I, I)] += w * np.outer(dv, dv)
    return h, M, A

def run(method, kind, direction, Re, n, N=8, rho=1.0, U0=1.0, t0=-1.0, t1=2.5, band=1.0, forced=True, wall=True):
    h, M, A = build(N); nd = N + 1; d = N
    mu = rho * U0 * h / Re; Tc = h / U0; dt = Tc / n
    xs = np.arange(N) * h
    L = np.zeros(nd); L[:N] = np.sin(2 * np.pi * xs) + 0.5 * np.cos(4 * np.pi * xs)
    one = np.zeros(nd); one[:N] = 1
    def theta(t):
        if method == 'ref0': return 0.0
        if method == 'ref1': return 1.0
        x = (1.0 if t > 0.5 * band else 0.0) if method == 'snap' else ramp(kind, t / band)
        return x if direction > 0 else 1 - x
    def load(t):   # a smooth travelling body force, nodal, with a mean (so the momentum changes)
        f = np.zeros(nd)
        if forced:
            f[:N] = 0.3 + np.cos(2 * np.pi * (xs - 0.3 * t * Tc * U0 / h * h)) * (1 + 0.5 * math.sin(2 * math.pi * t / 4))
            f[d] = 0.0
        return M @ f * 0 + np.concatenate([(M[:N, :N] @ f[:N]), [M[d, :N] @ f[:N]]])
    rng = np.random.default_rng(1)
    x = np.zeros(nd); x[:N] = 1 + np.sin(2 * np.pi * xs + 1) + 0.3 * np.sin(6 * np.pi * xs)
    if wall: x[0] = (1 + 0.5 * math.sin(2 * math.pi * t0 / 4)) if forced else 0.0
    th_o = theta(t0); x[d] = 0.4 if th_o > 0 else 0.0
    fr = np.arange(1 if wall else 0, nd)
    Sb = 1.0 / np.linalg.inv(M[np.ix_(fr, fr)])[-1, -1]          # inverse of the detail's true compliance (no rows here)
    nst = int(round((t1 - t0) * n)); R = np.empty(nst); P = np.empty(nst + 1); E = np.empty(nst + 1); imp = 0.0
    P[0] = one @ M @ x; E[0] = 0.5 * rho * x @ M @ x
    for k in range(nst):
        t = t0 + (k + 1) / n; th_n = theta(t); f = load(t)
        G = np.zeros((nd, nd)); act = np.ones(nd, bool)
        if wall: act[0] = False                # node 0 is a wall moving with a given smooth speed; its reaction is read
        if th_n <= 0: act[d] = False
        elif th_n < 1 and method != 'snap':
            G[d, d] += mu * (1 / th_n - 1) * A[d, d]
            if method in ('kdiag', 'ktrue') and th_n < th_o:
                G[d, d] += rho / dt * (th_o / th_n - 1) * (M[d, d] if method == 'kdiag' else Sb)
        K = rho / dt * M + mu * A + G
        xn = np.zeros(nd); ia = np.where(act)[0]
        if wall: xn[0] = (1 + 0.5 * math.sin(2 * math.pi * t / 4)) if forced else 0.0
        xn[ia] = np.linalg.solve(K[np.ix_(ia, ia)], (rho / dt * M @ x + f - K @ xn)[ia])
        r = rho / dt * M @ (xn - x) + mu * A @ xn + G @ xn - f
        R[k] = r[0] if wall else rho / dt * (L @ M @ (xn - x)); imp += dt * (one @ f)
        x = xn; th_o = th_n; P[k + 1] = rho * (one @ M @ x) - imp; E[k + 1] = 0.5 * rho * x @ M @ x
    return dict(R=R, P=P, E=E, dt=dt)

if __name__ == '__main__':
    import os; os.makedirs('out', exist_ok=True); out = []
    ns = [16, 64, 256, 1024, 4096, 16384]
    for method, kind in (('snap', 'lin'), ('fade', 'lin'), ('kdiag', 'lin'), ('ktrue', 'lin'), ('ktrue', 'c1'), ('kdiag', 'flat')):
        for direction in (1, -1):
            for Re in (0.1, 1.0, 10.0, 100.0, 1000.0):
                for n in ns:
                    ref = run('ref0' if direction > 0 else 'ref1', kind, direction, Re, n)
                    r = run(method, kind, direction, Re, n)
                    D = r['R'] - ref['R']; t = -1 + (np.arange(len(D)) + 1) / n; w = (t > -0.25) & (t < 1.25)
                    fd = run(method, kind, direction, Re, n, forced=False)
                    pr = run(method, kind, direction, Re, min(n, 1024), wall=False); r['P'] = pr['P']
                    o = dict(method=method, ramp=kind, dir=direction, Re=Re, n=n, spike=float(np.abs(np.diff(D))[w[1:]].max()),
                             smooth=float(np.abs(np.diff(ref['R']))[w[1:]].max()),
                             mom_drift=float(np.abs(r['P'] - r['P'][0]).max() / abs(r['P'][0])),
                             energy_rise=float(np.diff(fd['E']).max() / fd['E'][0]))
                    out.append(o); print(json.dumps(o), flush=True)
    json.dump(out, open('out/toy1d.json', 'w'))

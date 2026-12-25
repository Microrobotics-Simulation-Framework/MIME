"""Control: the same block with node velocities as unknowns (no body frame), backward Euler,
elastic force mu F(mid-step) + U'(J1) cof(F at mid-step), J the cube mean of det F. Newton with the full (non-symmetric) tangent."""
import sys, json
import numpy as np
from sol3 import mesh, cofm, EPS3, AX


def run(eps, kap, W0, dt, n, out_every=None):
    M = mesh()
    X, D, vol, m, cube, volc, w = M['X'], M['D'], M['vol'], M['m'], M['cube'], M['volc'], M['w']
    nn, nt, nc = M['n'], M['nt'], M['nc']
    m3 = np.repeat(m, 3)
    mu, ka = 1.0 / eps, kap / eps
    U = lambda J: -mu * np.log(J) + 0.5 * ka * (J - 1) ** 2
    U1 = lambda J: -mu / J + ka * (J - 1)
    U2 = lambda J: mu / J ** 2 + ka
    cm = lambda q: np.bincount(cube, weights=w * q, minlength=nc)
    F_ = lambda x: (D @ x.reshape(-1)).reshape(nt, 3, 3)
    x = X.copy(); v = np.cross(np.array(W0, float), X)
    energy = lambda x, v: 0.5 * (m3 * v.reshape(-1) ** 2).sum() + 0.5 * mu * (vol * ((F_(x) ** 2).sum((1, 2)) - 3)).sum() + (volc * U(cm(np.linalg.det(F_(x))))).sum()
    angm = lambda x, v: (m[:, None] * np.cross(x, v)).sum(0)
    E0, l0 = energy(x, v), angm(x, v)
    neg = 0; rise = 0.0; asy = 0.0; emin = np.inf; fails = 0; pmax = 0
    hist = []
    for i in range(n):
        F0 = F_(x); v1 = v.copy(); Eb = energy(x, v)
        for it in range(60):
            x1 = x + dt * v1
            F1 = F_(x1); Fm = 0.5 * (F0 + F1)
            J1 = cm(np.linalg.det(F1))
            cfm, cf1 = cofm(Fm), cofm(F1)
            S = vol[:, None, None] * mu * Fm + (volc * U1(J1))[cube][:, None, None] * w[:, None, None] * cfm
            r = m3 * (v1 - v).reshape(-1) / dt + D.T @ S.reshape(-1)
            K9 = np.zeros((9 * nt, 9 * nt))
            Hd = np.einsum('ikm,jln,tmn->tijkl', EPS3, EPS3, Fm).reshape(nt, 9, 9)
            for t in range(nt):
                K9[9 * t:9 * t + 9, 9 * t:9 * t + 9] = 0.5 * vol[t] * mu * np.eye(9) + vol[t] * U1(J1[cube[t]]) * 0.5 * Hd[t]
            a = (w[:, None, None] * cfm).reshape(-1); b = (w[:, None, None] * cf1).reshape(-1)
            for c in range(nc):
                sel = np.repeat(cube == c, 9)
                idx = np.flatnonzero(sel)
                K9[np.ix_(idx, idx)] += volc[c] * U2(J1[c]) * np.outer(a[idx], b[idx])
            T = np.diag(m3) / dt + dt * D.T @ K9 @ D
            rn = np.linalg.norm(r)
            if it == 0:
                r0n = rn + np.linalg.norm(D.T @ (vol[:, None, None] * mu * F1).reshape(-1))
            if rn <= 1e-11 * r0n:
                break
            v1 = v1 + np.linalg.solve(T, -r).reshape(nn, 3)
        else:
            fails += 1
        pmax = max(pmax, it)
        Ts = 0.5 * (T + T.T); Ta = 0.5 * (T - T.T)
        ev = np.linalg.eigvalsh(Ts)
        neg += int(ev[0] < 0); emin = min(emin, ev[0] / ev[-1]); asy = max(asy, np.linalg.norm(Ta) / np.linalg.norm(Ts))
        x, v = x + dt * v1, v1
        rise = max(rise, (energy(x, v) - Eb) / E0)
        if out_every and (i + 1) % out_every == 0:
            hist.append(float(np.linalg.norm(angm(x, v)) / np.linalg.norm(l0)))
    return dict(eps=eps, kap=kap, dt=dt, steps=n, neg=neg, rise=rise, asym=asy, emin=emin, fails=fails, pmax=pmax,
                spin=float(np.linalg.norm(angm(x, v)) / np.linalg.norm(l0)), hist=hist, E=energy(x, v) / E0, x=x.tolist())


if __name__ == '__main__':
    out, what = sys.argv[1], sys.argv[2]
    res = []
    if what == 'spin':     # ctl3.py OUT spin eps
        eps = float(sys.argv[3])
        for ax in ['x', 'y', 'z']:
            r = run(eps, 1.0, AX[ax], 2 * np.pi / 60, 120, out_every=60); r['ax'] = ax; r.pop('x'); res.append(r)
            print('control eps %g axis %s: steps with a negative eigenvalue of the symmetric part %d of %d; least eig / largest %.2e; antisym / sym %.2e; largest energy rise a step %.2e; spin kept after 1, 2 turns %s; Newton fails %d (most passes %d)' % (
                eps, ax, r['neg'], r['steps'], r['emin'], r['asym'], r['rise'], r['hist'], r['fails'], r['pmax']), flush=True)
            json.dump(res, open(out, 'w'))
    if what == 'ref':      # ctl3.py OUT ref : soft body, generic spin, to t = 2, places of the nodes
        W0 = np.array(AX['gen']); W0 /= np.linalg.norm(W0)
        for k in range(6):
            dt = 0.1 / 2 ** k
            r = run(1.0, 1.0, W0, dt, int(round(2.0 / dt))); res.append(r)
            print('node form dt %g: fails %d neg %d rise %.1e spin %.6f E %.6f' % (dt, r['fails'], r['neg'], r['rise'], r['spin'], r['E']), flush=True)
            json.dump(res, open(out, 'w'))

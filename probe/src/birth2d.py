"""A piece that opens from nothing and closes again, in time (2-D box of rowkick / toy2d).
In one cell the strip [x0, x0 + eps(t)] x [y0, y0 + h] is a piece with two hard rows of its own
(integral of the divergence, and the same times the coordinate along the strip), from the
moment it opens.  eps(t) = E sin(pi t / T), 0 < t < T.  Carriers (normal component only):
  none : lattice functions only
  cell : two functions of fixed, cell-sized width (control: their size does not go with the piece)
  even : one function across the strip's inner face, width eps
  both : that one and its odd partner
The old field is read as a function: the step uses the mass between the new and the old carriers.
"""
import sys, json, math
import numpy as np
from scipy.linalg import null_space
import rowkick

N = 6; CELL = (2, 4); H = 1.0 / N
GX, GW = rowkick.gl(4)

def carr(s, t, w, k):
    """values, d/dx, d/dy of the k carriers of width w at local point (s, t)"""
    z = s * H / w
    hz = max(0.0, 1 - abs(z - 1)); hzd = (-np.sign(z - 1) / w) if 0 < z < 2 else 0.0
    e = 4 * t * (1 - t); ed = 4 * (1 - 2 * t) / H
    v = [hz * e]; dx = [hzd * e]; dy = [hz * ed]
    if k == 2:
        o = e * (2 * t - 1); od = ed * (2 * t - 1) + e * 2 / H
        v.append(hz * o); dx.append(hzd * o); dy.append(hz * od)
    return v[:k], dx[:k], dy[:k]

def cellmats(eps, w_new, w_old, k):
    """local matrices of the cell: x-component functions = 4 lattice + k new carriers + k old carriers"""
    nf = 4 + 2 * k
    Mx = np.zeros((nf, nf)); Ax = np.zeros((nf, nf)); Bn = np.zeros((2, 8 + k))
    cuts = {0.0, 0.5, 1.0, eps / H}
    for w in (w_new, w_old):
        if w: cuts |= {min(w / H, 1.0), min(2 * w / H, 1.0)}
    cuts = sorted(c for c in cuts if 0 <= c <= 1)
    for a in range(len(cuts) - 1):
        if cuts[a + 1] - cuts[a] < 1e-15: continue
        for b0, b1 in ((0.0, 0.5), (0.5, 1.0)):
            for qx, wx in zip(GX, GW):
                for qy, wy in zip(GX, GW):
                    s = cuts[a] + (cuts[a + 1] - cuts[a]) * qx; t = b0 + (b1 - b0) * qy
                    wq = wx * wy * (cuts[a + 1] - cuts[a]) * (b1 - b0) * H * H
                    v = [(1-s)*(1-t), s*(1-t), (1-s)*t, s*t]; dx = [-(1-t)/H, (1-t)/H, -t/H, t/H]; dy = [-(1-s)/H, -s/H, (1-s)/H, s/H]
                    vy, dyy = list(v), list(dy)
                    if k:
                        for wd in (w_new, w_old):
                            if wd: cv, cdx, cdy = carr(s, t, wd, k)
                            else: cv, cdx, cdy = [0.0] * k, [0.0] * k, [0.0] * k
                            v += cv; dx += cdx; dy += cdy
                    v = np.array(v); dx = np.array(dx); dy = np.array(dy)
                    Mx += wq * np.outer(v, v); Ax += wq * (np.outer(dx, dx) + np.outer(dy, dy))
                    if s * H < eps:
                        for m, f in ((0, 1.0), (1, 2 * t - 1)):
                            Bn[m, 0:8:2] += wq * f * dx[:4]; Bn[m, 1:8:2] += wq * f * np.array(dyy)
                            if k: Bn[m, 8:] += wq * f * dx[4:4 + k]
    return Mx, Ax, Bn

class Rig:
    def __init__(s):
        d = rowkick.build(0.1 * H, 'none'); s.M0, s.A0, s.Bc, s.fr, s.L, s.nn = d['M'], d['A'], d['Bc'], d['fr'], d['L'], d['nn']
        nd = 2 * s.nn; s.nd = nd
        Z = null_space(s.Bc[:, s.fr], rcond=1e-11); s.Zc = np.zeros((nd, Z.shape[1])); s.Zc[s.fr] = Z
        s.Lh = s.L.copy(); s.Lh[s.fr] += np.linalg.lstsq(s.Bc[:, s.fr], -s.Bc @ s.L, rcond=None)[0]
        nid = lambda i, j: i + (N + 1) * j; ci, cj = CELL
        nodes = [nid(ci, cj), nid(ci + 1, cj), nid(ci, cj + 1), nid(ci + 1, cj + 1)]
        s.ix = np.array([2 * n for n in nodes]); s.i8 = np.array([2 * n + c for n in nodes for c in range(2)])

    def run(s, carriers, Re, n, event=True, E=0.3, T=2.0, rho=1.0, U0=1.0, amp=0.5, t0=-1.0, t1=3.0):
        k = {'none': 0, 'cell': 2, 'even': 1, 'both': 2}[carriers]
        mu = rho * U0 * H / Re; Tc = H / U0; dt = Tc / n
        Uf = lambda t: U0 * (1 + amp * math.sin(2 * math.pi * t / 4))
        epsf = lambda t: E * H * math.sin(math.pi * t / T) if (event and 0 < t < T) else 0.0
        wid = (lambda e: 0.5 * H) if carriers == 'cell' else (lambda e: e)
        M0, A0, Zc, Lh = s.M0, s.A0, s.Zc, s.Lh; nz = Zc.shape[1]
        K00 = Zc.T @ (rho / dt * M0 + mu * A0) @ Zc
        x = Zc @ np.linalg.solve(Zc.T @ A0 @ Zc, -Zc.T @ A0 @ Lh * Uf(t0)) + Uf(t0) * Lh
        c = np.zeros(k); w_old = 0.0; Mcn_old = np.zeros((4, k))
        nst = int(round((t1 - t0) * n)); F = np.empty(nst); En = np.empty(nst)
        for st in range(nst):
            t = t0 + (st + 1) / n; U = Uf(t); eps = epsf(t); xl = U * Lh
            base = rho / dt * M0 @ (x - xl) - mu * A0 @ xl
            if k: base[s.ix] += rho / dt * Mcn_old @ c
            if eps <= 0.0:
                y = np.linalg.solve(K00, Zc.T @ base); xn = Zc @ y + xl; cn = np.zeros(k)
                r = rho / dt * M0 @ (xn - x) + mu * A0 @ xn
                if k: r[s.ix] -= rho / dt * Mcn_old @ c
                w_old = 0.0; Mcn_old = np.zeros((4, k)); Mnn = np.zeros((k, k))
            else:
                w = wid(eps); Mx, Ax, Bn = cellmats(eps, w, w_old, k)
                Mcn = Mx[:4, 4:4 + k]; Mnn = Mx[4:4 + k, 4:4 + k]; Mno = Mx[4:4 + k, 4 + k:]; Acn = Ax[:4, 4:4 + k]; Ann = Ax[4:4 + k, 4:4 + k]
                Kc = np.zeros((s.nd, k)); Kc[s.ix] = rho / dt * Mcn + mu * Acn
                Bfull = np.zeros((2, s.nd)); Bfull[:, s.i8] = Bn[:, :8]
                KK = np.zeros((nz + k + 2, nz + k + 2))
                KK[:nz, :nz] = K00; KK[:nz, nz:nz + k] = Zc.T @ Kc; KK[nz:nz + k, :nz] = (Zc.T @ Kc).T
                KK[nz:nz + k, nz:nz + k] = rho / dt * Mnn + mu * Ann
                Nr = np.hstack([Bfull @ Zc, Bn[:, 8:]]); KK[nz + k:, :nz + k] = Nr; KK[:nz + k, nz + k:] = Nr.T
                rc = rho / dt * (Mcn.T @ (x - xl)[s.ix] + Mno @ c) - mu * Acn.T @ xl[s.ix]
                sol = np.linalg.solve(KK, np.concatenate([Zc.T @ base, rc, -Bfull @ xl]))
                xn = Zc @ sol[:nz] + xl; cn = sol[nz:nz + k]; lam = sol[nz + k:]
                assert abs(Bfull @ xn + Bn[:, 8:] @ cn).max() < 1e-9
                r = rho / dt * M0 @ (xn - x) + mu * A0 @ xn + Bfull.T @ lam
                if k:
                    r[s.ix] += rho / dt * (Mcn @ cn - Mcn_old @ c) + mu * Acn @ cn
                w_old = w; Mcn_old = Mcn
            F[st] = Lh @ r
            x = xn; c = cn
            En[st] = 0.5 * rho * (x @ M0 @ x + (2 * x[s.ix] @ Mcn_old @ c + c @ Mnn @ c if k else 0.0))
        return dict(F=F, E=En, dt=dt, t0=t0)

if __name__ == '__main__':
    R = Rig(); carriers = sys.argv[1]; Res = [float(v) for v in sys.argv[2].split(',')]; ns = [int(v) for v in sys.argv[3].split(',')]
    import os; os.makedirs('out', exist_ok=True); out = []
    for Re in Res:
        for n in ns:
            ref = R.run('none', Re, n, event=False); r = R.run(carriers, Re, n)
            D = r['F'] - ref['F']; t = -1 + (np.arange(len(D)) + 1) / n; dD = np.abs(np.diff(D)); dR = np.abs(np.diff(ref['F']))
            wb = ((t > -0.25) & (t < 0.5))[1:]; wm = ((t > 0.5) & (t < 1.5))[1:]; wd = ((t > 1.5) & (t < 2.25))[1:]
            o = dict(carriers=carriers, Re=Re, n=n, birth=float(dD[wb].max()), mid=float(dD[wm].max()), death=float(dD[wd].max()),
                     smooth=float(dR.max()), Fmean=float(np.abs(ref['F']).mean()))
            if len(sys.argv) > 4:      # lid at rest is not offered here; energy is read as the largest rise a step with the lid moving: not a test
                pass
            out.append(o); print(json.dumps(o), flush=True)
    json.dump(out, open('out/birth_%s.json' % carriers, 'w'))

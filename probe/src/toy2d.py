"""2-D toy: lid-driven box, bilinear vector velocity on N x N cells, one row (integral of the
divergence) a cell.  One cell is split: two bubble unknowns (the centre node) and three extra
rows (differences of the four children's divergence integrals).  The split enters or leaves
with a strength theta(t).  Backward Euler, no transport, dense algebra.
Force = reaction on the lid, read with a lift that satisfies the hard rows.

methods: snap | fade | kdiag | ktrue      ramps: lin | c1 | flat
"""
import sys, json, math
import numpy as np
from scipy.linalg import null_space, cho_factor, cho_solve

def build(N=6, cell=(2, 4)):
    h = 1.0 / N
    nn = (N + 1) ** 2
    nid = lambda i, j: i + (N + 1) * j
    g = np.array([-1, 1]) / math.sqrt(3)
    ndof = 2 * nn + 2                      # nodes (x then y interleaved) + bubble x, y
    M = np.zeros((ndof, ndof)); A = np.zeros((ndof, ndof))
    Bc = np.zeros((N * N, ndof)); Bch = np.zeros((4, ndof))
    hat = lambda s: (1 - abs(2 * s - 1), -2 * np.sign(2 * s - 1) if s != 0.5 else 0.0)
    for ci in range(N):
        for cj in range(N):
            for a in range(2):
                for b in range(2):       # child (a, b): half cell
                    for gx in g:
                        for gy in g:
                            s = (a + 0.5 + 0.5 * gx) / 2; t = (b + 0.5 + 0.5 * gy) / 2
                            w = (h / 2) ** 2 / 4
                            ids = []; val = []; dx = []; dy = []
                            for (p, q, f, fx, fy) in ((0, 0, (1-s)*(1-t), -(1-t), -(1-s)), (1, 0, s*(1-t), (1-t), -s),
                                                      (0, 1, (1-s)*t, -t, (1-s)), (1, 1, s*t, t, s)):
                                ids.append(nid(ci + p, cj + q)); val.append(f); dx.append(fx / h); dy.append(fy / h)
                            if (ci, cj) == cell:
                                hs, hsd = hat(s); ht, htd = hat(t)
                                ids.append(nn); val.append(hs * ht); dx.append(hsd * ht / h); dy.append(hs * htd / h)
                            ids = np.array(ids); val = np.array(val); dx = np.array(dx); dy = np.array(dy)
                            for c in range(2):
                                I = 2 * ids + c
                                M[np.ix_(I, I)] += w * np.outer(val, val)
                                A[np.ix_(I, I)] += w * (np.outer(dx, dx) + np.outer(dy, dy))
                            Bc[ci + N * cj, 2 * ids] += w * dx; Bc[ci + N * cj, 2 * ids + 1] += w * dy
                            if (ci, cj) == cell:
                                Bch[a + 2 * b, 2 * ids] += w * dx; Bch[a + 2 * b, 2 * ids + 1] += w * dy
    # soft rows: three differences of the children (their sum is the parent's row)
    C3 = np.array([[1, -1, 1, -1], [1, 1, -1, -1]]) / 2.0   # the third pattern (1,-1,-1,1) is identically zero in this space
    Bs = C3 @ Bch
    fixed = np.zeros(ndof, bool); L = np.zeros(ndof)
    for i in range(N + 1):
        for j in range(N + 1):
            if i in (0, N) or j in (0, N):
                fixed[2 * nid(i, j)] = fixed[2 * nid(i, j) + 1] = True
            if j == N:
                L[2 * nid(i, j)] = math.sin(math.pi * i / N) ** 2
    free = ~fixed
    return dict(N=N, h=h, M=M, A=A, Bc=Bc, Bs=Bs, free=free, L=L, nn=nn, ndof=ndof)

def ramp(kind, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    if kind == 'lin': return x
    if kind == 'c1': return x * x * (3 - 2 * x)
    if kind == 'flat':
        f = lambda z: math.exp(-1 / z) if z > 0.002 else 0.0     # under exp(-500) the toy reads 0 (double precision, not a rule)
        return f(x) / (f(x) + f(1 - x))
    raise ValueError(kind)

class Toy:
    def __init__(s, N=6, cell=(2, 4)):
        d = build(N, cell); s.__dict__.update(d)
        fr = np.where(s.free)[0]; s.fr = fr
        s.bub = np.array([2 * s.nn, 2 * s.nn + 1])
        nb = np.array([k for k in fr if k < 2 * s.nn])      # free dofs without the bubble
        # bases (columns in the full dof vector) of the fields with zero boundary data that meet the hard rows
        def basis(dofs, rows):
            Z = null_space(rows[:, dofs], rcond=1e-11); F = np.zeros((s.ndof, Z.shape[1])); F[dofs] = Z; return F
        s.Zc = basis(nb, s.Bc)                               # coarse space
        s.Zf = np.zeros((s.ndof, s.Zc.shape[1] + 2))         # split space, soft rows free: bubbles first, then the coarse basis
        s.Zf[s.bub[0], 0] = s.Zf[s.bub[1], 1] = 1; s.Zf[:, 2:] = s.Zc   # (the bubble has no part in a parent's row)
        assert abs(s.Bc @ s.Zf).max() < 1e-12 and s.Zf.shape[1] == basis(fr, s.Bc).shape[1]
        s.Zh = basis(fr, np.vstack([s.Bc, s.Bs]))            # split space, all rows hard
        # lift meeting the hard rows (coarse, no bubble): L + least-norm coarse correction
        x = np.linalg.lstsq(s.Bc[:, nb], -s.Bc @ s.L, rcond=None)[0]
        s.Lh = s.L.copy(); s.Lh[nb] += x
        assert abs(s.Bc @ s.Lh).max() < 1e-12
        Ball = np.vstack([s.Bc, s.Bs])                      # lift for the phase with all rows hard
        x = np.linalg.lstsq(Ball[:, fr], -Ball @ s.L, rcond=None)[0]
        s.Lhh = s.L.copy(); s.Lhh[fr] += x
        assert abs(Ball @ s.Lhh).max() < 1e-12
        Mi = s.Zf @ np.linalg.solve(s.Zf.T @ s.M @ s.Zf, s.Zf.T)      # constrained inverse mass
        E = np.zeros((2, s.ndof)); E[0, s.bub[0]] = E[1, s.bub[1]] = 1; s.E = E
        s.S_rows = s.Bs @ Mi @ s.Bs.T                     # true (constrained) compliance of the soft rows
        s.S_rows_diag = np.diag(np.diag(s.Bs[:, fr] @ np.linalg.solve(s.M[np.ix_(fr, fr)], s.Bs[:, fr].T)))
        s.S_bub = E @ Mi @ E.T
        Mih = s.Zh @ np.linalg.solve(s.Zh.T @ s.M @ s.Zh, s.Zh.T)   # rows hard (a leaving split starts so)
        s.S_bub_h = E @ Mih @ E.T
        s.Mdd = s.M[np.ix_(s.bub, s.bub)]

    def steady(s, Z, U, mu):
        Lp = s.Lhh if Z is s.Zh else s.Lh
        y = np.linalg.solve(Z.T @ s.A @ Z, -Z.T @ s.A @ Lp * U)
        return Z @ y + U * Lp

    def run(s, method, kind, direction, Re, n, band=1.0, rho=1.0, U0=1.0, amp=0.5, k0=10.0, kfac=1.0,
            free_decay=False, t0=-1.0, t1=2.5):
        """time unit: one cell crossing h / U0; n steps a crossing; the ramp lasts `band` crossings from t = 0.
        direction +1: split enters (theta 0 -> 1); -1: leaves; 0: no event (reference, theta as at the start: use method 'ref0'/'ref1')."""
        h = s.h; mu = rho * U0 * h / Re; Tc = h / U0; dt = Tc / n
        Uf = (lambda t: 0.0) if free_decay else (lambda t: U0 * (1 + amp * math.sin(2 * math.pi * t / 4)))
        def theta(t):
            if method == 'ref0': return 0.0
            if method == 'ref1': return 1.0
            if method == 'snap':
                x = 1.0 if t > 0.5 * band else 0.0
            else:
                x = ramp(kind, t / band)
            return x if direction > 0 else 1.0 - x
        th = theta(t0)
        x = s.steady(s.Zc if th == 0 else s.Zh, U0 if free_decay else Uf(t0), mu)
        if free_decay: x = x - U0 * s.Lh * 0 ; 
        M, A = s.M, s.A
        nst = int(round((t1 - t0) * n)); F = np.empty(nst); En = np.empty(nst + 1); th_o = th
        Lh = s.Lh; cache = {}
        Ubc_old = U0 if free_decay else Uf(t0)
        if free_decay:
            # keep the steady field as initial data but hold the lid at rest from now on: a decaying flow
            x = x - Ubc_old * (s.Lhh if th == 1 else Lh); Ubc_old = 0.0
            # make it admissible in the starting space (mass projection)
            Z0 = s.Zc if th == 0 else s.Zh
            x = Z0 @ np.linalg.solve(Z0.T @ M @ Z0, Z0.T @ M @ x)
        En[0] = 0.5 * rho * x @ M @ x
        bS = s.Bs
        for k in range(nst):
            t = t0 + (k + 1) / n; U = Uf(t); th_n = theta(t)
            G = np.zeros_like(M)                         # extra symmetric positive terms of this step
            Krow = None                                  # stiffness of the soft rows (2 x 2)
            if th_n <= 0.0: Z = s.Zc; key = 'c'
            elif th_n >= 1.0: Z = s.Zh; key = 'h'
            else:
                Z = s.Zf; key = None
                if method in ('fade', 'kdiag', 'ktrue'):
                    G[np.ix_(s.bub, s.bub)] += mu * (1 / th_n - 1) * A[np.ix_(s.bub, s.bub)]
                    Krow = (mu * k0 / h ** 2) * th_n / (1 - th_n) * np.eye(2)
                if method in ('kdiag', 'ktrue'):
                    if th_n > th_o:      # strengthening: the rows' misfit follows 1 - theta
                        gam = kfac * (th_n - th_o) / (1 - th_n)
                        Si = np.linalg.inv(s.S_rows if method == 'ktrue' else s.S_rows_diag)
                        Krow = Krow + (rho / dt) * gam * Si
                    elif th_n < th_o:    # weakening: the bubble follows theta
                        gam = kfac * (th_o / th_n - 1)
                        P = np.linalg.inv(s.S_bub) if method == 'ktrue' else s.Mdd
                        G[np.ix_(s.bub, s.bub)] += (rho / dt) * gam * P
            Lp = s.Lhh if Z is s.Zh else Lh          # a lift admissible in this step's space
            xl = U * Lp
            rhs = Z.T @ (rho / dt * M @ (x - xl) - mu * A @ xl - G @ xl)
            if Krow is not None and th_n > 0.5:
                # the same equations with the rows' multipliers as unknowns (well conditioned as the rows harden)
                K0 = Z.T @ (rho / dt * M + mu * A + G) @ Z; Nr = bS @ Z; nz = K0.shape[0]
                KK = np.block([[K0, Nr.T], [Nr, -np.linalg.inv(Krow)]])
                sol = np.linalg.solve(KK, np.concatenate([rhs, -bS @ xl]))
                xn = Z @ sol[:nz] + xl
                r = rho / dt * M @ (xn - x) + mu * A @ xn + G @ xn + bS.T @ sol[nz:]
            else:
                if Krow is not None: G = G + bS.T @ Krow @ bS; rhs = rhs - Z.T @ (bS.T @ (Krow @ (bS @ xl)))
                if key and key in cache: Kf = cache[key]
                else:
                    Kf = cho_factor(Z.T @ (rho / dt * M + mu * A + G) @ Z, lower=True)
                    if key: cache[key] = Kf
                xn = Z @ cho_solve(Kf, rhs) + xl
                r = rho / dt * M @ (xn - x) + mu * A @ xn + G @ xn
            F[k] = Lp @ r
            x = xn; th_o = th_n; En[k + 1] = 0.5 * rho * x @ M @ x
        return dict(F=F, E=En, dt=dt, n=n, t0=t0, mu=mu)

def measure(T, method, kind, direction, Re, n, **kw):
    ref = T.run('ref0' if direction > 0 else 'ref1', kind, direction, Re, n, **kw)
    r = T.run(method, kind, direction, Re, n, **kw)
    D = r['F'] - ref['F']
    # window: around the event only
    t = r['t0'] + (np.arange(len(D)) + 1) / n
    band = kw.get('band', 1.0)
    w = (t > -0.25) & (t < band + 0.25)
    dD = np.abs(np.diff(D))[w[1:]]; dR = np.abs(np.diff(ref['F']))[w[1:]]
    return dict(method=method, ramp=kind, dir=direction, Re=Re, n=n, band=band, kfac=kw.get('kfac', 1.0),
                spike=float(dD.max()), smooth=float(dR.max()), Fmean=float(np.abs(ref['F'][w]).mean()),
                rate=float(dD.max() / r['dt']), smooth_rate=float(dR.max() / r['dt']))

if __name__ == '__main__':
    T = Toy()
    if sys.argv[1] == 'schur':
        ev = np.linalg.eigvals(np.linalg.solve(T.S_rows_diag, T.S_rows)).real
        print('rows: eigenvalues of true compliance over diagonal one', np.sort(ev))
        ev = np.linalg.eigvals(T.Mdd @ T.S_bub).real
        print('bubble: eigenvalues of Mdd * true compliance', np.sort(ev))
        print('dims coarse, split-soft, split-hard', T.Zc.shape[1], T.Zf.shape[1], T.Zh.shape[1])
    elif sys.argv[1] == 'arm':
        # arm method ramp dir Re-list n-list [band] [kfac]
        method, kind, direction = sys.argv[2], sys.argv[3], int(sys.argv[4])
        Res = [float(v) for v in sys.argv[5].split(',')]
        ns = [int(v) for v in sys.argv[6].split(',')]
        band = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
        kfac = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
        import os; os.makedirs('out', exist_ok=True)
        out = []
        for Re in Res:
            for n in ns:
                o = measure(T, method, kind, direction, Re, n, band=band, kfac=kfac, t1=band + 1.5)
                out.append(o); print(json.dumps(o), flush=True)
        json.dump(out, open('out/%s_%s_%d_%g_%g.json' % (method, kind, direction, band, kfac), 'w'))
    elif sys.argv[1] == 'energy':
        import os; os.makedirs('out', exist_ok=True); out = []
        for method, kind in (('snap', 'lin'), ('fade', 'lin'), ('kdiag', 'lin'), ('ktrue', 'lin'), ('ktrue', 'c1'), ('kdiag', 'flat')):
            for direction in (1, -1):
                for Re in (0.1, 10.0, 1000.0):
                    for n in (16, 256):
                        r = T.run(method, kind, direction, Re, n, free_decay=True)
                        dE = np.diff(r['E'])
                        o = dict(method=method, ramp=kind, dir=direction, Re=Re, n=n, E0=float(r['E'][0]), E1=float(r['E'][-1]),
                                 max_rise_rel=float(dE.max() / r['E'][0]))
                        out.append(o); print(json.dumps(o), flush=True)
        json.dump(out, open('out/energy.json', 'w'))

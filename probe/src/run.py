"""arms: squeeze n | settle n s case | births n | march n.  Prints one line a result, key=value."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
import vol2d as v
CX, CY, R, MU, RHO = 0.513, 0.4931, 0.2, 1.0, 1.0
SRS = [1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]

def out(**k): print(json.dumps(k), flush=True)

def pinch(cx, cy):
    sg = 0.5 * R; a = 0.5 * R
    g = lambda x, y, x0, y0: np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sg * sg))
    fx = lambda x, y: -g(x, y, cx + a, cy + 0.2 * R) + g(x, y, cx - a, cy)
    fy = lambda x, y: 0.3 * g(x, y, cx + a, cy + 0.2 * R)
    return fx, fy

def system(m, beta, dt, rho_d=RHO, mu_d=MU):
    Mass, Visc = m.mats(RHO, rho_d, MU, mu_d); S = m.scale(beta)
    H = (S @ (Mass / dt + 2 * Visc) @ S + dt * m.K).tocsr()
    return H, S, Mass

def blockprec(Hs, npsi):
    lu = spl.splu(Hs[:npsi, :npsi].tocsc()); nz = Hs.shape[0] - npsi
    if nz:
        import scipy.linalg as la
        c = la.cho_factor(Hs[npsi:, npsi:].toarray())
        return lambda r: np.concatenate([lu.solve(r[:npsi]), la.cho_solve(c, r[npsi:])])
    return lambda r: lu.solve(r)

def squeeze(n, s=10.0):
    dt = RHO * R * R / (MU * s)
    mT = v.Model(n, CX, CY, R, 'T'); mV = v.Model(n, CX, CY, R, 'V'); fx, fy = pinch(CX, CY)
    lT = mT.load_box(fx, fy); lT[mT.npsi:] = mT.load_disc(fx, fy)[mT.npsi:]
    lV = mV.load_box(fx, fy); lV[mV.npsi:] = mV.load_disc(fx, fy)[mV.npsi:]
    out(arm='squeeze', n=n, npsi=mT.npsi, nphi=mT.nz, nvec=mV.nz, dt=dt)
    # incompressible reference: psi only
    H0, _, Mass = system(mT, 0.0, dt); A0 = H0[:mT.npsi, :mT.npsi].tocsc(); q0 = spl.splu(A0).solve(lT[:mT.npsi])
    Hs, d = v.jac(A0.tocsr()); _, k0 = v.pcg(Hs, d * lT[:mT.npsi])
    J0 = lT[:mT.npsi] @ q0
    # beta = 0 in the full system
    Hs, d = v.jac(H0); b = d * (mT.scale(0.0) @ lT); x, k = v.pcg(Hs, b, tol=1e-13); q = d * x
    out(test='beta0', steps_psi_only=k0, phi_max_abs=float(abs(q[mT.npsi:]).max()), phi_all_exact_zero=bool(np.all(q[mT.npsi:] == 0.0)),
        psi_rel_diff=float(abs(q[:mT.npsi] - q0).max() / abs(q0).max()), J0=J0)
    for Sr in SRS:
        beta = dt / (MU * Sr); res = dict(test='sr', Sr=Sr)
        for name, m, l in (('T', mT, lT), ('V', mV, lV)):
            H, S, Mass = system(m, beta, dt); b = S @ l
            q = spl.splu(H.tocsc()).solve(b); p = S @ q
            res[name + '_J'] = float(l @ p); res[name + '_divnorm'] = float(np.sqrt(beta * (q @ (m.K @ q))))
            if name == 'T':
                dp = p.copy(); dp[:m.npsi] -= q0
                res['T_du'] = float(np.sqrt(dp @ (Mass @ dp)) / np.sqrt(q0 @ (Mass[:m.npsi, :m.npsi] @ q0)))
            Hs, d = v.jac(H); bs = d * b
            x, k = v.pcg(Hs, bs); res[name + '_jac'] = k
            res[name + '_jac_err'] = float(abs(d * x - q).max() / abs(q).max())
            x, k = v.pcg(Hs, bs, blockprec(Hs, m.npsi)); res[name + '_blk'] = k
            if n <= 16:
                ev = np.linalg.eigvalsh(Hs.toarray()); res[name + '_eigmin'] = float(ev[0]); res[name + '_eigmax'] = float(ev[-1])
        # control P: V unscaled (plain penalty), preconditioner = blocks of the velocity operator only (knows no beta)
        Mass, Visc = mV.mats(); A = (Mass / dt + 2 * Visc).tocsr(); Hp = (A + (dt / beta) * mV.K).tocsr()
        res['P_blind'] = v.pcg(Hp, lV, blockprec(A, mV.npsi))[1]
        res['P_noprec'] = v.pcg(Hp, lV, maxit=20000)[1]
        out(**res)

CASES = dict(smooth=(1, 1, 'smooth'), loadjump=(1, 1, 'jump'), heavy=(10, 1, 'jump'), light=(0.1, 1, 'jump'),
             heavy1000=(1000, 1, 'jump'), visc=(10, 10, 'jump'))

def settle(n, s, case):
    rho_d, mu_d, kind = CASES[case]; dt = RHO * R * R / (MU * s)
    m = v.Model(n, CX, CY, R, 'N'); Mass, Visc = m.mats(RHO, rho_d, MU, mu_d); H = (Mass / dt + 2 * Visc).tocsc()
    if kind == 'jump':
        l = m.load_disc(lambda x, y: 0 * x, lambda x, y: -1.0 + 0 * x)
    else:
        l = m.load_box(lambda x, y: 0 * x, lambda x, y: -np.exp(-((x - CX) ** 2 + (y - CY) ** 2) / (2 * (0.5 * R) ** 2)))
    q = spl.splu(H).solve(l)
    out(arm='settle', n=n, s=s, case=case, J=float(l @ q), area_err=float(m.wd.sum() - np.pi * R * R))

def births(n, s=10.0):
    dt = RHO * R * R / (MU * s); h = 1.0 / n; j = int(round((0.5 - R) * n)) - 1
    for Sr in (1.0, 1e3):
        beta = dt / (MU * Sr)
        for tag, x0 in (('birth', j * h + R), ('nobirth', j * h + R + 0.37 * h)):
            for dl in (1e-2, 1e-3, 1e-4, 1e-6, 1e-9):
                r = dict(test='births', Sr=Sr, where=tag, delta=dl)
                for sg in (+1, -1):
                    cx = x0 + sg * dl * h; m = v.Model(n, cx, CY, R, 'T'); fx, fy = pinch(cx, CY)
                    l = m.load_box(fx, fy); l[m.npsi:] = m.load_disc(fx, fy)[m.npsi:]
                    H, S, _ = system(m, beta, dt); b = S @ l; q = spl.splu(H.tocsc()).solve(b)
                    Hs, d = v.jac(H); k = v.pcg(Hs, d * b)[1]
                    r['J%+d' % sg] = float(b @ q); r['nphi%+d' % sg] = m.nz; r['steps%+d' % sg] = k
                r['dJ_rel'] = abs(r['J+1'] - r['J-1']) / abs(r['J+1']); out(**r)

def march(n, s=10.0):
    dt = RHO * R * R / (MU * s); m = v.Model(n, CX, CY, R, 'T'); fx, fy = pinch(CX, CY)
    l = m.load_box(fx, fy); l[m.npsi:] = m.load_disc(fx, fy)[m.npsi:]
    for Sr in (1e-3, 1.0, 1e3, 1e6):
        beta = dt / (MU * Sr); H, S, Mass = system(m, beta, dt); SMS = (S @ Mass @ S).tocsr(); lu = spl.splu(H.tocsc())
        Hx = (SMS / dt + S @ (2 * m.mats()[1]) @ S).tocsc(); lux = spl.splu(Hx)       # control: stored term explicit
        for ctl in (False, True):
            q = np.zeros(m.N); dd = np.zeros(m.N); E = []
            for k in range(40):
                rhs = (S @ l if k < 10 else 0) + SMS @ q / dt - m.K @ dd
                q = (lux if ctl else lu).solve(rhs); dd = dd + dt * q
                E.append(0.5 * q @ (SMS @ q) + 0.5 * dd @ (m.K @ dd))
            E = np.array(E); de = np.diff(E[9:])
            out(test='march', Sr=Sr, control=ctl, E_at_off=float(E[9]), E_end=float(E[-1]), ups=int((de > 0).sum()),
                max_up_rel=float(max(de.max(), 0) / E[9]))

if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'smoke':
        import t0
        squeeze(8); settle(8, 10.0, 'heavy'); settle(16, 10.0, 'heavy'); births(8); march(8)
    elif a == 'squeeze': squeeze(int(sys.argv[2]))
    elif a == 'settle':
        for case in CASES:
            for s in (10.0, 1000.0): settle(int(sys.argv[2]), s, case)
    elif a == 'births': births(int(sys.argv[2]))
    elif a == 'march': march(int(sys.argv[2]))

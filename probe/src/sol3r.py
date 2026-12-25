"""Copy of sol3.py with a node load and, as an option, the own volume read again from the places at the start of each step."""
"""A free elastic block in 3-D written as rigid motion plus scaled deformation (place = c + Q (X + eps y)).
Step: (1) free turn of the body-frame angular momentum L with the shape frozen (top.top_step);
(2) Coriolis turn of the shape rate (Cayley, keeps its size); (3) one convex minimisation for the shape rate.
Elastic energy (true, times eps): mu/2 (|G|^2 - 3) + U(Theta), U = -mu ln Theta + kappa/2 (Theta - 1)^2, G = 1 + eps grad y,
Theta a cube's own volume number advanced by a cofactor fixed before the solve (forms V0: at the start, V1: predicted mid-step),
or (form M) the convex majorant built on det = (P+ - P-)/2, P+- = c|G|^3 +- det. All quantities are scaled so eps = 0 is allowed."""
import sys, json, itertools
import numpy as np
from top import top_step, hat, cay

CSTAR = 1.0 / 3.0   # the least c for which c|G|^3 +- det G are convex (conv.py)
EPS3 = np.zeros((3, 3, 3))
for i_, j_, k_ in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
    EPS3[i_, j_, k_] = 1.0; EPS3[i_, k_, j_] = -1.0


def mesh(nx=3, ny=2, nz=2, a=1.0, b=0.7, c=0.4, rho=1.0):
    xs = [np.linspace(0, L, n + 1) for L, n in ((a, nx), (b, ny), (c, nz))]
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    X = np.array([[xs[0][i], xs[1][j], xs[2][k]] for i in range(nx + 1) for j in range(ny + 1) for k in range(nz + 1)])
    tets, cube = [], []
    nc = 0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for p in itertools.permutations(range(3)):
                    o = [i, j, k]; v = [idx(*o)]
                    for q in p:
                        o[q] += 1; v.append(idx(*o))
                    tets.append(v); cube.append(nc)
                nc += 1
    tets = np.array(tets); cube = np.array(cube)
    nt, n = len(tets), len(X)
    g = np.zeros((nt, 4, 3)); vol = np.zeros(nt)
    for t in range(nt):
        P = np.hstack([np.ones((4, 1)), X[tets[t]]])
        g[t] = np.linalg.inv(P)[1:, :].T
        vol[t] = abs(np.linalg.det(P)) / 6
    m = np.zeros(n)
    for t in range(nt):
        m[tets[t]] += rho * vol[t] / 4
    X = X - (m[:, None] * X).sum(0) / m.sum()
    D = np.zeros((nt * 9, 3 * n))
    for t in range(nt):
        for aa in range(4):
            for i in range(3):
                for j in range(3):
                    D[9 * t + 3 * i + j, 3 * tets[t, aa] + i] = g[t, aa, j]
    volc = np.bincount(cube, weights=vol)
    return dict(X=X, D=D, vol=vol, m=m, cube=cube, volc=volc, w=vol / volc[cube], n=n, nt=nt, nc=nc)


def cofm(H):
    return 0.5 * np.einsum('ikm,jln,tkl,tmn->tij', EPS3.astype(H.dtype), EPS3.astype(H.dtype), H, H)


def inv2(H):
    tr = np.einsum('tii->t', H)
    return 0.5 * (tr * tr - np.einsum('tij,tji->t', H, H))


def psi(th, eps, mu, kap):
    x = eps * th
    ser = sum(((-1) ** k) * x ** k / (k + 2) for k in range(12))
    with np.errstate(all='ignore'):
        dire = np.where(np.abs(x) > 0.1, (x - np.log1p(x)) / np.where(x == 0, 1, x * x), ser)
    return mu * dire * th * th + 0.5 * kap * th * th


class Body:
    def __init__(s, eps, kap, form, dtype=np.float64, mu=1.0, cst=CSTAR):
        M = mesh()
        f = dtype
        s.f, s.eps, s.mu, s.form, s.cst = f, f(eps), f(mu), form, f(cst)
        s.inf = np.isinf(kap); s.kap = f(0.0 if s.inf else kap)
        s.X = M['X'].astype(f); s.D = M['D'].astype(f); s.vol = M['vol'].astype(f); s.m = M['m'].astype(f)
        s.cube = M['cube']; s.volc = M['volc'].astype(f); s.w = M['w'].astype(f); s.n, s.nt, s.nc = M['n'], M['nt'], M['nc']
        s.m3 = np.repeat(s.m, 3)
        s.IX = s.inertia0()
        s.y = np.zeros((s.n, 3), f); s.be = np.zeros((s.n, 3), f)
        s.th = np.zeros(s.nc, f); s.d = np.zeros(s.nc, f)
        s.Q = np.eye(3, dtype=f); s.L = np.zeros(3, f)
        s.DtD = (s.D.T * np.repeat(s.vol * s.mu, 9)) @ s.D

    def inertia0(s):
        X, m = s.X, s.m
        return (m * (X * X).sum(1)).sum() * np.eye(3, dtype=s.f) - np.einsum('a,ai,aj->ij', m, X, X)

    def Ip(s, y):
        X, m, e = s.X, s.m, s.eps
        sc = (m * (2 * (X * y).sum(1) + e * (y * y).sum(1))).sum()
        A = np.einsum('a,ai,aj->ij', m, X, y)
        return sc * np.eye(3, dtype=s.f) - (A + A.T + e * np.einsum('a,ai,aj->ij', m, y, y))

    def Hs(s, y):
        return (s.D @ y.reshape(-1)).reshape(s.nt, 3, 3)

    def cmean(s, q):
        return np.bincount(s.cube, weights=s.w * q, minlength=s.nc).astype(s.f)

    def eel(s, y, th, d):
        """scaled elastic energy (with Theta) and the same with det G in Theta's place, and the defect"""
        H = s.Hs(y)
        if s.form == 'M':
            return s.eelM(H)[0], s.eelM(H)[0], np.zeros(s.nc, s.f)
        e0 = 0.5 * s.mu * (s.vol * (H * H).sum((1, 2))).sum()
        dtrue = s.cmean(inv2(H) + s.eps * np.linalg.det(H))
        dl = dtrue - d
        if s.form[0] == 'H':
            jt = s.cmean(np.einsum('tii->t', H)) + s.eps * dtrue
            em = e0 + (s.volc * s.mu * (psi(jt, s.eps, 1.0, 0.0) - dtrue)).sum()
            e = em + (s.volc * 0.5 * s.kap * th * th).sum()
            et = em + (0.0 if s.inf else (s.volc * 0.5 * s.kap * jt * jt).sum())
            return e, et, dl
        e = e0 + (s.volc * (-s.mu * d + psi(th, s.eps, s.mu, s.kap))).sum()
        kap = s.f(1e30) if s.inf else s.kap
        et = e0 + (s.volc * (-s.mu * dtrue + psi(th + s.eps * dl, s.eps, s.mu, kap))).sum() if not s.inf else e0 + (s.volc * (-s.mu * dtrue)).sum()
        return e, et, dl

    # ---- form M (naive arithmetic; used at eps of order 1 only)
    def Ufun(s, J):
        mu, k = s.mu, s.kap
        Js = 0.5 * (1 + np.sqrt(1 + 4 * mu / k))
        U = lambda x: -mu * np.log(x) + 0.5 * k * (x - 1) ** 2
        U1 = lambda x: -mu / x + k * (x - 1)
        U2 = lambda x: mu / x ** 2 + k
        return U, U1, U2, Js

    def eelM(s, H, lin=None):
        e = s.eps
        G = np.eye(3, dtype=s.f) + e * H
        J = s.cmean(np.linalg.det(G))
        U, U1, U2, Js = s.Ufun(J)
        return ((0.5 * s.mu * (s.vol * ((G * G).sum((1, 2)) - 3)).sum() + (s.volc * U(J)).sum()) / e ** 2,)

    def Ppm(s, G, sg):
        nG = np.sqrt((G * G).sum((1, 2)))
        P = s.cst * nG ** 3 + sg * np.linalg.det(G)
        dP = 3 * s.cst * nG[:, None, None] * G + sg * cofm(G)
        return P, dP, nG

    def hessP(s, G, sg):
        nG = np.sqrt((G * G).sum((1, 2)))
        g = G.reshape(-1, 9)
        Hn = 3 * s.cst * (nG[:, None, None] * np.eye(9, dtype=s.f) + g[:, :, None] * g[:, None, :] / nG[:, None, None])
        Hd = np.einsum('ikm,jln,tmn->tijkl', EPS3, EPS3, G).reshape(-1, 9, 9)
        return Hn + sg * Hd

    # ---- one step
    def step(s, dt):
        f, e, mu = s.f, s.eps, s.mu
        dt = f(dt)
        st = {}
        # (1) free turn, shape frozen
        I0 = s.IX + e * s.Ip(s.y)
        I0i = np.linalg.inv(I0)
        E0 = 0.5 * s.L @ I0i @ s.L
        if np.linalg.norm(s.L) > 0:
            L1, Q1, Wm, st['top'] = top_step(I0, s.L, s.Q, dt)
        else:
            L1, Q1, Wm, st['top'] = s.L, s.Q, np.zeros(3, f), 0
        st['turnE'] = abs(float(0.5 * L1 @ I0i @ L1 - E0)) / (float(E0) + 1e-300)
        s.L, s.Q = L1, Q1
        Lcf = s.L          # the momentum used in the centrifugal term of the solve
        tau = getattr(s, 'tau', None)
        if tau is not None:
            Lst = s.L
            s.L = (Lst + dt * tau.astype(f)).astype(f)     # a given torque in the body frame, taken with the new spin (backward Euler)
            st['rigE'] = float(-0.5 * dt * dt * tau @ I0i @ tau)
            Lcf = Lst if s.lag else s.L
        r0 = s.X + e * s.y
        # constraints: no shift, no turn (about the present shape), in the mass
        C = np.zeros((6, 3 * s.n), f)
        for i in range(3):
            C[i, i::3] = s.m
        for a in range(s.n):
            C[3:, 3 * a:3 * a + 3] = s.m[a] * hat(r0[a])
        # (2) Coriolis turn in mass-weighted coordinates
        sq = np.sqrt(s.m3)
        b0 = s.be.reshape(-1)
        if np.any(b0 != 0) and np.any(Wm != 0) and not getattr(s, 'nocor', False):
            Zu = nullsp(C / sq)
            Om = np.kron(np.eye(s.n, dtype=f), -2 * hat(Wm))
            S = Zu.T @ Om @ Zu
            q = Zu.T @ (sq * b0)
            k = len(q)
            q1 = np.linalg.solve(np.eye(k, dtype=f) - 0.5 * dt * S, (np.eye(k, dtype=f) + 0.5 * dt * S) @ q)
            bs = (Zu @ q1) / sq
            st['corE'] = abs(float(q1 @ q1 - q @ q)) / float(q @ q)
        else:
            bs = b0.copy(); st['corE'] = 0.0
        # (3) the solve
        if getattr(s, 'reset', False):      # own volume read again from the places at the start of the step
            H_ = s.Hs(s.y); dt_ = s.cmean(inv2(H_) + e * np.linalg.det(H_))
            s.d = dt_; s.th = s.cmean(np.einsum('tii->t', H_)) + e * dt_
        fl = getattr(s, 'fl', None)
        H0 = s.Hs(s.y)
        eye = np.eye(3, dtype=f)
        if s.form in ('V0', 'V1', 'H0', 'H1'):
            Hh = H0 if s.form[1] == '0' else H0 + 0.5 * dt * (s.D @ bs).reshape(s.nt, 3, 3)
            B = np.einsum('tii->t', Hh)[:, None, None] * eye - np.transpose(Hh, (0, 2, 1)) + e * cofm(Hh)
            rowsA = np.zeros((s.nc, 3 * s.n), f); rowsB = np.zeros((s.nc, 3 * s.n), f)
            WA = (s.w[:, None, None] * (eye + e * B)).reshape(-1)
            WB = (s.w[:, None, None] * B).reshape(-1)
            for c in range(s.nc):
                sel = np.repeat(s.cube == c, 9)
                rowsA[c] = s.D[sel].T @ WA[sel]
                rowsB[c] = s.D[sel].T @ WB[sel]
        if s.form[0] == 'H':
            B0 = np.einsum('tii->t', H0)[:, None, None] * eye - np.transpose(H0, (0, 2, 1)) + e * cofm(H0)
            WB0 = (s.w[:, None, None] * B0).reshape(-1); WT = (s.w[:, None, None] * (eye + 0 * B0)).reshape(-1)
            rowsB0 = np.zeros((s.nc, 3 * s.n), f); rowsT = np.zeros((s.nc, 3 * s.n), f)
            sels = [np.repeat(s.cube == c, 9) for c in range(s.nc)]
            for c in range(s.nc):
                rowsB0[c] = s.D[sels[c]].T @ WB0[sels[c]]; rowsT[c] = s.D[sels[c]].T @ WT[sels[c]]
            Hd = 0.5 * np.einsum('ikm,jln,tmn->tijkl', EPS3, EPS3, (eye + e * H0).astype(np.float64)).reshape(s.nt, 9, 9)
            lam, vec = np.linalg.eigh(Hd)
            Qm = np.einsum('tik,tk,tjk->tij', vec, np.maximum(-lam, 0), vec).astype(f)   # the part of det's quadratic term that lowers it
            k0c = s.cmean(inv2(H0) + e * np.linalg.det(H0)); t0c = s.cmean(np.einsum('tii->t', H0))
            r3 = f(np.sqrt(3.0))
        if s.form == 'M':
            G0 = eye + e * H0
            Pp0, dPp0, _ = s.Ppm(G0, 1.0); Pm0, dPm0, _ = s.Ppm(G0, -1.0)
            U, U1, U2, Js = s.Ufun(None)
        Cc = np.vstack([C, rowsA]) if s.inf else C
        Z = nullsp(Cc)
        bp = np.zeros(3 * s.n, f)
        if s.inf and getattr(s, 'reset', False):
            bp = np.linalg.lstsq(Cc, np.concatenate([np.zeros(6, f), -s.th / dt]), rcond=None)[0].astype(f)
            bp = bp - Z @ (Z.T @ bp)
        Ipy0 = s.Ip(s.y)
        # D(r0)[beta] W as a matrix: V (3 x 3n)
        def cfparts(be):
            b = be.reshape(s.n, 3)
            sc = (s.m * 2 * (r0 * b).sum(1)).sum()
            A = np.einsum('a,ai,aj->ij', s.m, r0, b)
            Mm = Ipy0 + dt * (sc * eye - A - A.T)
            Il = s.IX + e * Mm
            return Mm, Il

        def phi(be, need=1):
            b = be.reshape(s.n, 3)
            Mm, Il = cfparts(be)
            try:
                np.linalg.cholesky(Il.astype(np.float64))
            except np.linalg.LinAlgError:
                return None
            Wl = np.linalg.solve(Il, Lcf); WX = np.linalg.solve(s.IX, Lcf)
            cf = -0.5 * WX @ Mm @ Wl
            db = be - bs
            kin = 0.5 * e * (s.m3 * db * db).sum()
            H1 = H0 + dt * (s.D @ be).reshape(s.nt, 3, 3)
            parts = [abs(float(cf)), float(kin)]
            if s.form[0] == 'H':
                th1 = s.th + dt * rowsA @ be if not s.inf else s.th
                dh = (dt * (s.D @ be)).reshape(s.nt, 9)
                qm = np.einsum('ti,tij,tj->t', dh, Qm, dh); nd = np.sqrt((dh * dh).sum(1))
                k1 = k0c + dt * rowsB0 @ be - s.cmean(qm) - e * s.cmean(nd ** 3) / (3 * r3)
                j1 = t0c + dt * rowsT @ be + e * k1
                if np.any(1 + e * j1 <= 0):
                    return None
                el = 0.5 * mu * (s.vol * (H1 * H1).sum((1, 2))).sum() + (s.volc * mu * (psi(j1, e, 1.0, 0.0) - k1)).sum() + (s.volc * 0.5 * s.kap * th1 * th1).sum()
            elif s.form in ('V0', 'V1'):
                th1 = s.th + dt * rowsA @ be if not s.inf else s.th
                d1 = s.d + dt * rowsB @ be
                if np.any(1 + e * th1 <= 0):
                    return None
                el = 0.5 * mu * (s.vol * (H1 * H1).sum((1, 2))).sum() + (s.volc * (-mu * d1 + psi(th1, e, mu, s.kap))).sum()
            else:
                G1 = eye + e * H1
                Pp1, dPp1, _ = s.Ppm(G1, 1.0); Pm1, dPm1, _ = s.Ppm(G1, -1.0)
                dG = G1 - G0
                Jlo = s.cmean(0.5 * (Pp0 + (dPp0 * dG).sum((1, 2)) - Pm1))
                Jup = s.cmean(0.5 * (Pp1 - Pm0 - (dPm0 * dG).sum((1, 2))))
                if np.any(Jlo <= 0):
                    return None
                Uf = np.where(Jlo < Js, U(Jlo), U(Js)); Ur = np.where(Jup > Js, U(Jup) - U(Js), 0)
                el = (0.5 * mu * (s.vol * ((G1 * G1).sum((1, 2)) - 3)).sum() + (s.volc * (Uf + Ur)).sum()) / e ** 2
            val = cf + kin + el - (0 if fl is None else dt * fl @ be)
            if need == 0:
                return val
            gcf = dt * s.m[:, None] * np.cross(Wl, np.cross(Wl, r0))
            V = np.zeros((3, 3 * s.n), f)
            for a in range(s.n):
                V[:, 3 * a:3 * a + 3] = dt * s.m[a] * (2 * np.outer(Wl, r0[a]) - np.outer(r0[a], Wl) - (r0[a] @ Wl) * eye)
            Hm = e * V.T @ np.linalg.solve(Il, V) + np.diag(e * s.m3)
            gk = e * s.m3 * db
            if s.form[0] == 'H':
                p1 = j1 / (1 + e * j1); p2 = 1 / (1 + e * j1) ** 2; ck = e * p1 - 1          # ck < 0
                st_ = s.w[:, None] * (2 * np.einsum('tij,tj->ti', Qm, dh) + e * nd[:, None] * dh / r3)
                gel = dt * (s.D.T @ (s.vol[:, None, None] * mu * H1).reshape(-1)) + dt * (s.volc * mu * p1) @ rowsT \
                    + dt * (s.volc * mu * ck) @ rowsB0 - dt * (s.D.T @ ((s.volc * mu * ck)[s.cube][:, None] * st_).reshape(-1))
                K9 = np.zeros((9 * s.nt, 9 * s.nt), f)
                ndi = np.where(nd > 0, 1 / np.where(nd > 0, nd, 1), 0)
                for t in range(s.nt):
                    blk = 2 * Qm[t] + e * (nd[t] * np.eye(9, dtype=f) + ndi[t] * np.outer(dh[t], dh[t])) / r3
                    K9[9 * t:9 * t + 9, 9 * t:9 * t + 9] = -(s.volc * mu * ck)[s.cube[t]] * s.w[t] * blk
                vv = np.zeros((s.nc, 3 * s.n), f)
                for c in range(s.nc):
                    vv[c] = rowsT[c] + e * (rowsB0[c] - s.D[sels[c]].T @ st_.reshape(-1)[sels[c]])
                Hm = Hm + dt * dt * s.DtD + dt * dt * (s.D.T @ K9 @ s.D) + dt * dt * (vv.T * (s.volc * mu * p2)) @ vv
                if not s.inf:
                    gel = gel + dt * (s.volc * s.kap * th1) @ rowsA
                    Hm = Hm + dt * dt * (rowsA.T * (s.volc * s.kap)) @ rowsA
            elif s.form in ('V0', 'V1'):
                gel = dt * (s.D.T @ (s.vol[:, None, None] * mu * H1).reshape(-1) + (s.volc * -mu) @ rowsB)
                Hm = Hm + dt * dt * s.DtD
                if not s.inf:
                    p1 = mu * th1 / (1 + e * th1) + s.kap * th1
                    p2 = mu / (1 + e * th1) ** 2 + s.kap
                    gel = gel + dt * (s.volc * p1) @ rowsA
                    Hm = Hm + dt * dt * (rowsA.T * (s.volc * p2)) @ rowsA
            else:
                a1 = np.where(Jlo < Js, U1(Jlo), 0); a2 = np.where(Jlo < Js, U2(Jlo), 0)
                c1 = np.where(Jup > Js, U1(Jup), 0); c2 = np.where(Jup > Js, U2(Jup), 0)
                dlo = 0.5 * s.w[:, None, None] * (dPp0 - dPm1); dup = 0.5 * s.w[:, None, None] * (dPp1 - dPm0)
                SG = s.vol[:, None, None] * mu * G1 + (s.volc * a1)[s.cube][:, None, None] * dlo + (s.volc * c1)[s.cube][:, None, None] * dup
                gel = dt * e * (s.D.T @ SG.reshape(-1)) / e ** 2
                hP = -0.5 * s.w[:, None, None] * s.hessP(G1, -1.0) * (s.volc * a1)[s.cube][:, None, None] \
                    + 0.5 * s.w[:, None, None] * s.hessP(G1, 1.0) * (s.volc * c1)[s.cube][:, None, None]
                K9 = np.zeros((9 * s.nt, 9 * s.nt), f)
                for t in range(s.nt):
                    K9[9 * t:9 * t + 9, 9 * t:9 * t + 9] = hP[t]
                Hel = s.D.T @ K9 @ s.D
                rl = np.zeros((s.nc, 3 * s.n), f); ru = np.zeros((s.nc, 3 * s.n), f)
                for c in range(s.nc):
                    sel = np.repeat(s.cube == c, 9)
                    rl[c] = s.D[sel].T @ dlo.reshape(-1)[sel]; ru[c] = s.D[sel].T @ dup.reshape(-1)[sel]
                Hel = Hel + (rl.T * (s.volc * a2)) @ rl + (ru.T * (s.volc * c2)) @ ru
                Hm = Hm + dt * dt * s.DtD + dt * dt * Hel
            if fl is not None:
                gel = gel - dt * fl
            g = gcf.reshape(-1) + gk + gel
            gs = np.linalg.norm(Z.T @ gcf.reshape(-1)) + np.linalg.norm(Z.T @ gk) + np.linalg.norm(Z.T @ gel)
            return val, g, Hm, gs

        epsm = np.finfo(f).eps
        be = bp + Z @ (Z.T @ (bs - bp))
        r = phi(be)
        if r is None:
            be = bp.copy(); r = phi(be)
        npass = 0; conv = False
        for it in range(40):
            val, g, Hm, gs = r
            K = Z.T @ Hm @ Z
            rg = Z.T @ g
            if np.linalg.norm(rg) <= 64 * epsm * gs:
                conv = True; break
            dq = np.linalg.solve(K, -rg); npass += 1
            t = 1.0; ok = False
            for ls in range(40):
                r1 = phi(be + t * (Z @ dq))
                if r1 is not None and r1[0] <= val + 1e-4 * t * float(rg @ dq) + 64 * epsm * abs(val):
                    ok = True; break
                t *= 0.5
            if not ok:
                break
            be = be + t * (Z @ dq); r = r1
            if np.linalg.norm(dq) * t <= 16 * epsm * np.linalg.norm(Z.T @ be):
                conv = True; break
        val, g, Hm, gs = r
        K = (Z.T @ Hm @ Z).astype(np.float64)
        st['asym'] = float(np.abs(K - K.T).max() / np.abs(K).max())
        ev = np.linalg.eigvalsh(0.5 * (K + K.T))
        st['emin'], st['emax'] = float(ev[0]), float(ev[-1])
        st['pass'], st['conv'] = npass, conv
        st['res'] = float(np.linalg.norm(Z.T @ g) / (gs + 1e-300))
        # ledger of the solve (scaled, no cancellation against the rigid energy)
        e0, et0, _ = s.eel(s.y, s.th, s.d)
        y1 = s.y + dt * be.reshape(s.n, 3)
        if s.form != 'M':
            th1 = s.th + dt * rowsA @ be if not s.inf else s.th
            d1 = s.d + dt * rowsB @ be
        else:
            th1, d1 = s.th, s.d
        e1, et1, dl = s.eel(y1, th1, d1)
        I1 = s.IX + e * s.Ip(y1)
        W0 = I0i @ s.L; W1 = np.linalg.solve(I1, s.L)
        dcf = -0.5 * W0 @ (s.Ip(y1) - Ipy0) @ W1
        k1 = 0.5 * e * (s.m3 * be * be).sum(); k0 = 0.5 * e * (s.m3 * bs * bs).sum()
        sc = abs(float(dcf)) + float(k1) + float(k0) + abs(float(e1)) + abs(float(e0)) + 1e-300
        wk = 0.0 if fl is None else float(dt * fl @ be)
        st['dE'] = float(dcf + k1 - k0 + e1 - e0) - wk; st['dEtrue'] = float(dcf + k1 - k0 + et1 - et0) - wk; st['sc'] = sc
        st['defect'] = float(np.abs(dl).max()) * float(e) ** 2; st['defs'] = float(np.abs(dl).max())
        st['etot'] = float(0.5 * e * (s.m3 * be * be).sum() + e1 - 0.5 * np.linalg.solve(s.IX, s.L) @ s.Ip(y1) @ W1)
        s.y, s.be, s.th, s.d = y1, be.reshape(s.n, 3), th1, d1
        return st


def nullsp(C):
    """orthonormal basis of the null space of C (rows), in C's precision"""
    Qf, R = np.linalg.qr(C.T, mode='complete')
    return np.ascontiguousarray(Qf[:, C.shape[0]:])


def shape(b):
    """a bending load on the nodes without net force or torque"""
    v = np.zeros((b.n, 3)); v[:, 2] = b.X[:, 0] ** 2
    C = np.zeros((6, 3 * b.n))
    for i in range(3):
        C[i, i::3] = 1
    for a in range(b.n):
        C[3:, 3 * a:3 * a + 3] = hat(b.X[a].astype(float))
    Z = nullsp(C)
    return np.repeat(b.m.astype(float), 3) * 0 + Z @ (Z.T @ v.reshape(-1))


def localturn(b):
    """largest size of the antisymmetric part of the place gradient less the body's turn"""
    H = b.Hs(b.y).astype(float) * float(b.eps)
    return float(np.sqrt(((H - np.transpose(H, (0, 2, 1))) ** 2).sum((1, 2)) / 8).max())


def run(eps, kap, form, reset, dtype, spin, amp, dt, T, per=5.0):
    f = np.float32 if dtype == 'f32' else np.float64
    b = Body(eps, kap, form, f); b.reset = reset
    W = np.array([0.6, 0.5, 0.62]); W = spin * W / np.linalg.norm(W)
    b.L = (b.IX @ W.astype(f)).astype(f); l0 = (b.Q @ b.L).astype(float)
    F = shape(b) * amp
    n = int(round(T / dt)); o = dict(emin=1e99, dE=-1e99, dEtrue=-1e99, rawtrue=-1e99, passmax=0, nconv=0, asym=0, dl=0, turn=0, stepdef=0)
    vol = []; Eraw = 0.0
    for i in range(n):
        if amp:
            b.fl = (F * np.sin(2 * np.pi * (i + 1) * dt / per)).astype(f)
        st = b.step(dt)
        o['emin'] = min(o['emin'], st['emin']); o['asym'] = max(o['asym'], st['asym']); o['dE'] = max(o['dE'], st['dE'] / st['sc']); o['dEtrue'] = max(o['dEtrue'], st['dEtrue'] / st['sc'])
        o['rawtrue'] = max(o['rawtrue'], st['dEtrue']); Eraw += st['dEtrue']
        o['passmax'] = max(o['passmax'], st['pass']); o['nconv'] += int(not st['conv']); o['turn'] = max(o['turn'], localturn(b)); o['stepdef'] = max(o['stepdef'], st['defect'])
        if spin:
            o['dl'] = max(o['dl'], float(np.linalg.norm((b.Q @ b.L).astype(float) - l0) / np.linalg.norm(l0)))
        if abs((i + 1) * dt / per - round((i + 1) * dt / per)) < 1e-9:
            H = b.Hs(b.y).astype(float); G = np.eye(3) + float(b.eps) * H
            J = np.bincount(b.cube, weights=b.w.astype(float) * np.linalg.det(G), minlength=b.nc)
            vol.append([float((J - 1).mean()), float(np.abs(J - 1).max()), float((J - 1 - float(b.eps) * b.th).mean()) if not b.inf else float((J - 1).mean())])
    IX = b.IX.astype(float); L = IX @ W; Q = np.eye(3)
    for i in range(n):
        if spin: L, Q, _, _ = top_step(IX, L, Q, dt)
    o.update(eps=eps, kap=kap, form=form, reset=reset, dtype=dtype, spin=spin, amp=amp, dt=dt, vol=vol, sumtrue=Eraw, ynorm=float(np.sqrt((b.m3 * b.y.reshape(-1) ** 2).sum())), dQ=float(np.linalg.norm(b.Q.astype(float) - Q)))
    return o


if __name__ == '__main__':
    # sol3r.py OUT what form kap,kap [amp]
    out, what, form = sys.argv[1:4]; kl = [float(x) for x in sys.argv[4].split(',')]
    amp = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    res = []
    if what == 'shake':
        cases = [(1.0, k, r, 'f64', 0.0, amp, 0.2 / 2 ** j, 40.0) for k in kl for r in (False, True) for j in range(4)]
    elif what == 'spin':
        cases = [(e, k, True, d, 1.0, 0.0, 0.4 / 2 ** j, 10.0) for d in ('f64', 'f32') for k in kl for e in (10.0, 1.0, 1e-4, 1e-9, 0.0) for j in range(5)]
    else:
        cases = [(1.0, kl[0], r, 'f64', 0.0, amp, 0.2, 10.0) for r in (False, True)]
    for eps, k, r, d, sp, a, dt, T in cases:
        try:
            with np.errstate(over='ignore', invalid='ignore'):
                o = run(eps, k, form, r, d, sp, a, dt, T)
        except Exception as ex:
            print('FAILED', eps, k, form, r, d, sp, dt, repr(ex)[:70], flush=True); res.append(dict(eps=eps, kap=k, form=form, reset=r, dtype=d, dt=dt, fail=repr(ex)[:70])); continue
        res.append(o); v = o['vol']
        print('%s%s %s eps %-5g kap %-6g spin %g dt %-6g | emin %.2e pass %d noconv %d dE %+.1e true %+.1e sum %+.2e | step defect %.2e turn %.3f ynorm %.3e dQ %.3e angmom %.0e | mean volume off after periods: %s ; largest cube at end %.2e' % (
            form, ' reread' if r else ' carried', d, eps, k, sp, dt, o['emin'], o['passmax'], o['nconv'], o['dE'], o['dEtrue'], o['sumtrue'], o['stepdef'], o['turn'], o['ynorm'], o['dQ'], o['dl'], ' '.join('%+.2e' % x[0] for x in v), v[-1][1] if v else 0), flush=True)
        json.dump(res, open(out, 'w'))

"""Turning deformable bodies in vacuum, 2-D. Turning forces outside, one convex solve inside.

Forms: M  one frame, shape orthogonal in the mass to rigid motions (node unknowns scaled by the stiffest cell touching)
       W  one frame, rigid columns + node unknowns orthogonal to rigid motions weighted by 1 / root(softness)
       T  one mean frame for the whole; each declared part carries a relative rigid frame and its own shape
Laws:  N   2 q(G) + V(det G), V least at 1, split there       F  |G|^2/2 + U(det G) split at U's least point
       lin constant stiffness in the body's frame    X  the true energy itself (diagnostic: not convex, may stop loudly)
True energy density (over the softness): |G|^2/2 - 1 - ln det G + k (det G - 1)^2 / 2.
All shapes are stored divided by root(softness): zero softness is a value like any other.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.linalg import cho_factor, cho_solve

J2 = np.array([[0.0, -1.0], [1.0, 0.0]])


def jr(r):
    return np.stack([-r[:, 1], r[:, 0]], axis=1)


def phi(x):
    """(x - ln(1+x)) / x^2, series near 0 (same function, to rounding)."""
    x = np.asarray(x); small = np.abs(x) < 0.03
    y = np.where(small, 1.0, x).astype(x.dtype)
    big = (y - np.log1p(y)) / y ** 2
    ser = sum((-1) ** n * x ** n / (n + 2) for n in range(12))
    return np.where(small, ser, big)


def pq(K):
    """conformal and anti-conformal squares of (cells, 4) rows K = [11, 12, 21, 22]."""
    return ((K[:, 0] + K[:, 3]) ** 2 + (K[:, 2] - K[:, 1]) ** 2) / 4, ((K[:, 0] - K[:, 3]) ** 2 + (K[:, 1] + K[:, 2]) ** 2) / 4


TR = np.array([1.0, 0, 0, 1.0])
PM = np.array([[1, 0, 0, 1], [0, 1, -1, 0], [0, -1, 1, 0], [1, 0, 0, 1.0]]) / 4   # p = K.PM.K
QM = np.array([[1, 0, 0, -1], [0, 1, 1, 0], [0, 1, 1, 0], [-1, 0, 0, 1.0]]) / 4   # q = K.QM.K


class Law:
    def __init__(s, kind, k, soft, A, dt):
        s.kind, s.k, s.s, s.A = kind, k, soft, A
        s.r = np.sqrt(soft); s.f = A.dtype.type
        s.xs = (np.sqrt(1 + 4 / k) - 1) / 2          # least point of U is at det = 1 + xs
        s.us = -np.log1p(s.xs) + k * s.xs ** 2 / 2

    def V(s, e):
        return e * e * (phi(s.r * e) + s.k / 2)

    def true(s, K):
        p, q = pq(K); t = K @ TR.astype(s.f)
        if s.kind == 'lin':
            return float((s.A * (2 * q + (1 + s.k) / 2 * t * t)).sum())
        return float((s.A * (2 * q + s.V(t + s.r * (p - q)))).sum())

    def start(s, K0):
        s.K0 = K0; s.p0, s.q0 = pq(K0); s.Kp = 2 * K0 @ PM.astype(s.f); s.Kq = 2 * K0 @ QM.astype(s.f)

    def major(s, K, der=True):
        """value; gradient (cells,4); Hessian (cells,4,4), of the convex majorant."""
        f = s.f; Pm, Qm, Tr = PM.astype(f), QM.astype(f), TR.astype(f)
        p, q = pq(K); t = K @ Tr; A = s.A
        if s.kind == 'lin':
            val = float((A * (2 * q + (1 + s.k) / 2 * t * t)).sum())
            if not der: return val
            return val, A[:, None] * (4 * K @ Qm + (1 + s.k) * t[:, None] * Tr), A[:, None, None] * (4 * Qm + (1 + s.k) * np.outer(Tr, Tr)).astype(f)
        d = K - s.K0
        lo = t + s.r * (s.p0 + (s.Kp * d).sum(1) - q)
        up = t + s.r * (p - s.q0 - (s.Kq * d).sum(1))
        xl, xu = s.r * lo, s.r * up
        if xl.min() <= -1 or xu.min() <= -1:
            return np.inf if not der else (np.inf, None, None)
        glo = Tr + s.r[:, None] * (s.Kp - 2 * K @ Qm); gup = Tr + s.r[:, None] * (2 * K @ Pm - s.Kq)
        d1 = lambda e, x: e / (1 + x) + s.k * e
        d2 = lambda x: 1 / (1 + x) ** 2 + s.k
        if s.kind == 'X':
            e = t + s.r * (p - q); x = s.r * e; val = float((A * (2 * q + s.V(e))).sum())
            if not der: return val if x.min() > -1 else np.inf
            a = d1(e, x); ge = Tr + s.r[:, None] * 2 * (K @ Pm - K @ Qm)
            H = 4 * Qm + (1 / (1 + x) ** 2 + s.k)[:, None, None] * ge[:, :, None] * ge[:, None, :] + (a * s.r)[:, None, None] * 2 * (Pm - Qm)
            return val, A[:, None] * (4 * K @ Qm + a[:, None] * ge), (A[:, None, None] * H).astype(f)
        if s.kind == 'N':
            L, U = lo <= 0, up > 0                         # lo <= up: at least one side always has its curvature
            vl, vu = np.where(L, s.V(lo), 0), np.where(U, s.V(up), 0)
            al, au = np.where(L, d1(lo, xl), 0), np.where(U, d1(up, xu), 0)
            cl, cu = np.where(L, d2(xl), 0), np.where(U, d2(xu), 0)
            H0 = 4 * Qm; val = 2 * q; g = 4 * K @ Qm
        else:                                              # F: literal split of U at its least point
            L, U = xl < s.xs, xu > s.xs
            rr = np.where(s.r > 0, s.r, 1)
            vl = np.where(L, s.V(lo), (s.us + xl) / rr ** 2); vu = np.where(U, s.V(up) - (xu + s.us) / rr ** 2, 0)
            al = np.where(L, d1(lo, xl), 1 / rr); au = np.where(U, d1(up, xu) - 1 / rr, 0)
            cl, cu = np.where(L, d2(xl), 0), np.where(U, d2(xu), 0)
            H0 = 4 * Qm + 2 * Pm; val = 2 * q + pq(d)[0]; g = 4 * K @ Qm + 2 * d @ Pm
        val = float((A * (val + vl + vu)).sum())
        if not der: return val
        g = g + al[:, None] * glo + au[:, None] * gup
        H = H0 + cl[:, None, None] * glo[:, :, None] * glo[:, None, :] + cu[:, None, None] * gup[:, :, None] * gup[:, None, :] \
            - (al * s.r)[:, None, None] * 2 * Qm + (au * s.r)[:, None, None] * 2 * Pm
        return val, A[:, None] * g, (A[:, None, None] * H).astype(f)


class Body:
    def __init__(s, X, T, part, soft, form='T', law='N', k=1.0, dt=0.01, passes=60, arm='mid', dtype=np.float64, coriolis=True):
        """part: cell -> -1 (surrounding) or 0.. (declared parts); soft: [surrounding, part 0, part 1, ..]"""
        from mesh import geom
        g, A, m = geom(X, T); s.N, s.T, s.form, s.dt, s.passes, s.arm, s.cor = len(X), T, form, dt, passes, arm, coriolis
        s.f = f = dtype
        X = X - (m[:, None] * X).sum(0) / m.sum()
        s.X, s.m, s.A = X.astype(f), m.astype(f), A.astype(f)
        soft = np.asarray(soft, float); s.soft = soft; cs = soft[part + 1]; s.cs = cs; s.part = part
        s.law = Law(law, k, cs.astype(f), s.A, dt); s.law.r = np.sqrt(cs).astype(f)
        nc = len(T); s.nc = nc
        # plain gradient operator, rows (cell, a, b) = d r_a / d x_b, columns 2 node + a
        ii, jj, vv = [], [], []
        for a in range(2):
            for b in range(2):
                for l in range(3):
                    ii.append(4 * np.arange(nc) + 2 * a + b); jj.append(2 * T[:, l] + a); vv.append(g[:, l, b])
        s.Grad = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (4 * nc, 2 * s.N))
        s.r = s.X.copy(); s.angle = 0.0; s.L = 0.0; s.kids = []
        big = soft.max(); sr = np.sqrt(soft)
        if form in 'MW':
            sn = np.full(s.N, np.inf); np.minimum.at(sn, T.ravel(), np.repeat(cs, 3)); s.sn = np.sqrt(sn)
            # K_c = grad z / root(s_c); z_i = root(s_i) y_i; 0/0 only between equally stiff: 1 by the data
            G = s.Grad.tocoo(); c = G.row // 4; nd = G.col // 2
            rat = np.array([1.0 if sn[j] == cs[i] else np.sqrt(sn[j] / cs[i]) for i, j in zip(c, nd)])
            s.Bn = sp.csr_matrix((G.data * rat, (G.row, G.col)), G.shape)
            s.K = np.zeros((nc, 4), f); s.q = np.zeros((s.N, 2), f)
            smin = sn.min(); s.w = np.array([1.0 if v == smin else np.sqrt(smin / v) for v in sn]); s.s0 = np.sqrt(big)
            s.rel = np.array([1.0 if v == sn.max() else np.sqrt(v / sn.max()) for v in sn])
        else:
            s.s0 = sr[0]; own = np.full(s.N, -1)
            for p in range(len(soft) - 1):
                nd = np.unique(T[part == p]); own[nd] = p
                M = m[nd].sum(); C = (m[nd, None] * X[nd]).sum(0) / M
                s.kids.append(dict(nd=nd, M=M, C=C, rho0=(X[nd] - C).astype(f), rho=(X[nd] - C).astype(f), d=np.zeros(2, f), th=0.0, sp=sr[p + 1],
                                   ratio=1.0 if soft[p + 1] == soft[0] else np.sqrt(soft[p + 1] / soft[0]), z=np.zeros((len(nd), 2), f),
                                   u=np.zeros(2, f), om=0.0, zd=np.zeros((len(nd), 2), f), cells=np.where(part == p)[0]))
            s.own = own; s.free = np.where(own < 0)[0]; s.y = np.zeros((s.N, 2), f); s.b = np.zeros((s.N, 2), f)
            s.root = np.where(part < 0)[0]
            # layout
            n = 2 * len(s.free); s.nf = n
            for c in s.kids:
                c['o'] = n; n += 3 + 2 * len(c['nd'])
            s.n = n; s.sig = np.zeros(n)
            s.sig[:s.nf] = sr[0]
            for c in s.kids:
                s.sig[c['o']:c['o'] + 3] = sr[0]; s.sig[c['o'] + 3:c['o'] + 3 + 2 * len(c['nd'])] = c['sp']
            s.sig = s.sig.astype(f)
        s.log = dict(newton=0, passes=0, maxpass=0, mineig=np.inf)
        s.om = 0.0

    # ---- state helpers
    def I(s):
        return float((s.m[:, None] * s.r ** 2).sum())

    def Ip(s, c):
        return float((s.m[c['nd'], None] * c['rho'] ** 2).sum())

    def strains(s):
        if s.form in 'MW': return s.K
        K = (s.Grad @ s.y.ravel().astype(float)).reshape(-1, 4)
        for c in s.kids:
            z = np.zeros((s.N, 2)); z[c['nd']] = c['z']
            K[c['cells']] = (s.Grad @ z.ravel()).reshape(-1, 4)[c['cells']]
        return K.astype(s.f)

    def place(s):
        """form T: node places in the mean frame and scaled displacements from the stored scaled numbers"""
        s0 = s.s0; s.r[s.free] = s.X[s.free] + s0 * s.y[s.free]
        for c in s.kids:
            th = s0 * c['th']; h = th / 2; sh = np.sinc(h / np.pi)
            si, co1 = c['th'] * np.sinc(th / np.pi), -s0 * c['th'] ** 2 / 2 * sh ** 2      # sin/s0, (cos-1)/s0
            c['R'] = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], s.f)
            c['rho'] = c['rho0'] + c['sp'] * c['z']
            c['a'] = c['rho'] @ c['R'].T
            s.y[c['nd']] = (c['d'] + co1 * c['rho'] + si * jr(c['rho']) + c['ratio'] * c['z']).astype(s.f)
            c['c'] = c['C'] + s0 * c['d']
            s.r[c['nd']] = c['c'] + c['a']

    def rate(s):
        """shape rate at the nodes, mean frame"""
        if s.form in 'MW': return s.q
        b = s.b.copy()
        for c in s.kids:
            b[c['nd']] = c['u'] + c['om'] * jr(c['a']) + c['zd'] @ c['R'].T
        return b

    def set(s, v):
        """take node velocities (any); removes the mean velocity; spin by momentum; the rest is the shape rate"""
        m = s.m[:, None]; v = v - (m * v).sum(0) / s.m.sum()
        if s.form == 'T': s.place()
        s.L = float((m * jr(s.r) * v).sum()); om = s.L / s.I(); b = v - om * jr(s.r)
        if s.form in 'MW': s.q = b.astype(s.f)
        else:
            s.b[s.free] = b[s.free]
            for c in s.kids:
                mc = s.m[c['nd'], None]; bb = b[c['nd']]
                c['u'] = ((mc * bb).sum(0) / c['M']).astype(s.f); c['om'] = float((mc * jr(c['a']) * bb).sum()) / s.Ip(c)
                rest = (bb - c['u'] - c['om'] * jr(c['a'])) @ c['R']
                c['zd'] = (rest if c['sp'] > 0 else 0 * rest).astype(s.f)
        s.om = om

    def energy(s):
        """spin, shape rate, elastic"""
        k = 0.5 * s.L ** 2 / s.I(); m = s.m[:, None]
        if s.form in 'MW': r = 0.5 * float((m * s.q ** 2).sum())
        else:
            r = 0.5 * float((m * s.b ** 2)[s.free].sum())
            for c in s.kids:
                r += 0.5 * (c['M'] * float((c['u'] ** 2).sum()) + s.Ip(c) * c['om'] ** 2 + float((s.m[c['nd'], None] * c['zd'] ** 2).sum()))
        return k, r, s.law.true(s.strains())

    def world(s):
        """node places and velocities in the world, from the stored state"""
        if s.form == 'T': s.place()
        a = s.angle; Q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return s.r @ Q.T, (s.L / s.I() * jr(s.r) + s.rate()) @ Q.T

    # ---- outside: the turn of the shape rate by the old spin(s), size kept
    def turn(s, om):
        dt = s.dt; f = s.f
        if s.form in 'MW':
            g = np.repeat(s.m, 2); ndof = 2 * s.N; q0 = s.q.ravel()
            bl = 2 * om * np.ones(s.N); node = np.arange(s.N)
            C = np.zeros((3, ndof)); C[0, ::2] = s.m; C[1, 1::2] = s.m; C[2] = (s.m[:, None] * jr(s.r)).ravel()
            extra = []
        else:
            g, q0, C = s.metric(), s.pack(), s.rows()
            nn = s.nf // 2; bl = np.full(s.n, 0.0)
            extra = []
        if not s.cor: return q0
        n = len(q0); w = np.sqrt(g)
        if s.form in 'MW':
            S = sp.kron(sp.diags(bl), J2)
        else:
            blocks = [sp.kron(2 * om * sp.eye(nn), J2)] if nn else []
            for c in s.kids:
                ln = len(c['nd']); mc = s.m[c['nd']]; B = sp.lil_matrix((3 + 2 * ln, 3 + 2 * ln))
                B[0, 1], B[1, 0] = -2 * om, 2 * om
                # 2 om sum m a . (R zd) couples the part's spin with its shape
                h = -(2 * om * np.sqrt(mc)[:, None] * c['rho']).ravel() / np.sqrt(s.Ip(c)) * -1
                B[2, 3:] = h; B[3:, 2] = -h[:, None]
                B[3:, 3:] = sp.kron(2 * (om + c['om']) * sp.eye(ln), J2)
                blocks.append(B)
            S = sp.block_diag(blocks)
        # sign: rate = -S q in mass-scaled numbers
        p0 = w * q0; Cw = C / w
        lu = spl.splu((sp.eye(n) + dt / 2 * S).tocsc()); rhs = p0 - dt / 2 * (S @ p0)
        x = lu.solve(np.asarray(rhs, float)); Y = lu.solve(Cw.T.astype(float))
        lam = np.linalg.solve(Cw @ Y, Cw @ x)
        return ((x - Y @ lam) / w).astype(f)

    # ---- form T: packing
    def pack(s):
        q = np.zeros(s.n, s.f); q[:s.nf] = s.b[s.free].ravel()
        for c in s.kids:
            o = c['o']; q[o:o + 2] = c['u']; q[o + 2] = c['om']; q[o + 3:o + 3 + 2 * len(c['nd'])] = c['zd'].ravel()
        return q

    def metric(s):
        g = np.zeros(s.n, s.f); g[:s.nf] = np.repeat(s.m[s.free], 2)
        for c in s.kids:
            o = c['o']; g[o:o + 2] = c['M']; g[o + 2] = s.Ip(c); g[o + 3:o + 3 + 2 * len(c['nd'])] = np.repeat(s.m[c['nd']], 2)
        return g

    def rows(s):
        """3 rows for the whole (no shape unknown of a part in them), 3 for each part"""
        C = np.zeros((3 + 3 * len(s.kids), s.n), s.f); mf = s.m[s.free]
        C[0, 0:s.nf:2] = mf; C[1, 1:s.nf:2] = mf; C[2, :s.nf] = (mf[:, None] * jr(s.r[s.free])).ravel()
        for i, c in enumerate(s.kids):
            o = c['o']; e = o + 3 + 2 * len(c['nd']); mc = s.m[c['nd']]
            C[0, o] = C[1, o + 1] = c['M']; C[2, o:o + 2] = c['M'] * jr(np.array([c['c']]))[0]; C[2, o + 2] = s.Ip(c)
            C[3 + 3 * i, o + 3:e:2] = mc; C[4 + 3 * i, o + 4:e:2] = mc; C[5 + 3 * i, o + 3:e] = (mc[:, None] * jr(c['rho'])).ravel()
        return C

    # ---- inside
    def step(s, relax=False):
        dt, f = s.dt, s.f
        I0 = s.I(); om = s.L / I0; s.om = om
        if s.form == 'T': s.place()
        K0 = s.strains(); s.law.start(K0)
        qs = s.turn(om) if not relax else None
        R2 = 0.5 * s.L ** 2; m = s.m
        if s.form in 'MW':
            D = sp.diags(np.repeat(s.sn, 2)).tocsr(); B = s.Bn; rl = 2 * np.repeat(m, 2) * s.r.ravel()
            Cm = np.zeros((3, 2 * s.N)); Cm[0, ::2] = m; Cm[1, 1::2] = m; Cm[2] = (m[:, None] * jr(s.r)).ravel()
            if s.form == 'W':
                Nr = np.zeros((2 * s.N, 3)); Nr[::2, 0] = 1; Nr[1::2, 1] = 1; Nr[:, 2] = jr(s.r).ravel()
                D = sp.hstack([sp.csr_matrix(s.s0 * Nr), D]).tocsr()
                G3 = (s.Grad @ Nr).reshape(-1, 4, 3) * (s.s0 / np.where(s.law.r > 0, s.law.r, np.nan))[:, None, None]
                B = sp.hstack([sp.csr_matrix(G3.reshape(-1, 3)), B]).tocsr()
                C = np.vstack([Cm @ D / s.s0, np.hstack([np.zeros((3, 3)), (Nr * np.repeat(s.w, 2)[:, None]).T])])
            else: C = Cm * np.repeat(s.rel, 2)
            Mm = sp.diags(np.repeat(m, 2)); Gh = (D.T @ Mm @ D).toarray(); pi = D.T @ (np.repeat(m, 2) * qs) if not relax else np.zeros(D.shape[1])
            ell = D.T @ rl; kid = []; npass = 1
        else:
            C = s.rows(); g = s.metric(); sig = s.sig; Gh = np.diag(sig * g * sig); pi = sig * g * qs if not relax else np.zeros(s.n)
            ell = np.zeros(s.n); ell[:s.nf] = 2 * s.s0 * (m[s.free, None] * s.r[s.free]).ravel(); kid = []
            for c in s.kids:
                o = c['o']; e = o + 3 + 2 * len(c['nd']); ell[o:o + 2] = 2 * s.s0 * c['M'] * c['c']
                l = np.zeros(s.n); l[o + 3:e] = 2 * c['sp'] * (m[c['nd'], None] * c['rho']).ravel(); ell += l
                kid.append((l, s.Ip(c))); c['Lp'] = s.Ip(c) * (0 if relax else qs[o + 2])
                c['guess'] = (0.0 if relax else c['om'] / s.s0 if s.s0 > 0 else 0.0, 0 * c['zd'])
            npass = s.passes
        if relax: Gh = Gh * 0
        n = len(pi); q = np.zeros(n); old = None; e0 = None
        C = C / np.sqrt((C ** 2).sum(1))[:, None]
        for ip in range(npass):
            if s.form == 'T': B = s.arms()
            if ip and not np.isfinite(s.law.major((K0 + dt * (B @ q).reshape(-1, 4)).astype(f), False)): q = 0 * q     # last pass's answer not allowed with the new arms: start from rest, always allowed
            q, nit = s.newton(q, B, K0, Gh, pi, ell, I0, R2, C, kid)
            s.log['newton'] += nit
            if s.form != 'T' or not s.kids: break
            for c in s.kids:
                o = c['o']; c['guess'] = (q[o + 2], q[o + 3:o + 3 + 2 * len(c['nd'])].reshape(-1, 2))
                c['Lp'] = s.Ip(c) * s.s0 * q[o + 2]
            if old is not None and dt * np.abs(B @ (q - old)).max() <= (1e-13 if f == np.float64 else 3e-6) * (np.abs(K0).max() + dt * np.abs(B @ q).max()): break
            old = q
        s.log['passes'] += ip + 1; s.log['maxpass'] = max(s.log['maxpass'], ip + 1)
        # after the solve
        s.angle += dt * om if not relax else 0
        if s.form in 'MW':
            b = (D @ q).reshape(-1, 2).astype(f); s.K = (K0 + dt * (B @ q).reshape(-1, 4)).astype(f); s.r = (s.r + dt * b).astype(f); s.q = b
        else:
            s.y[s.free] += (dt * q[:s.nf].reshape(-1, 2)).astype(f); s.b[s.free] = s.s0 * q[:s.nf].reshape(-1, 2)
            for c in s.kids:
                o = c['o']; Ia = s.Ip(c); wh = q[o + 2]; x = dt * s.s0 * wh / 2
                c['d'] = c['d'] + (dt * q[o:o + 2]).astype(f); c['th'] = c['th'] + dt * wh * (np.arctan(x) / x if x != 0 else 1.0)
                zq = q[o + 3:o + 3 + 2 * len(c['nd'])].reshape(-1, 2); c['z'] = c['z'] + (dt * zq).astype(f); c['zd'] = (c['sp'] * zq).astype(f)
                c['u'] = (s.s0 * q[o:o + 2]).astype(f); c['rho'] = c['rho0'] + c['sp'] * c['z']; c['om'] = s.s0 * wh * Ia / s.Ip(c)
            s.place(); s.log['tie'] = max(s.log.get('tie', 0), float(np.abs(s.strains() - K0 - dt * (B @ q).reshape(-1, 4)).max()))
        if relax:
            if s.form in 'MW': s.q = 0 * s.q
            else:
                s.b *= 0
                for c in s.kids: c['u'] = 0 * c['u']; c['om'] = 0.0; c['zd'] = 0 * c['zd']
        return q

    def arms(s):
        """strain rates of all cells from the scaled unknowns; arms at mid-step from the last pass (or at the start)"""
        dt = s.dt; ii, jj, vv = [], [], []
        def put(i, j, v): ii.append(np.ravel(i)); jj.append(np.ravel(j)); vv.append(np.ravel(v))
        nf = len(s.free); put(np.stack([2 * s.free, 2 * s.free + 1], 1), np.arange(2 * nf), np.ones(2 * nf))
        zi, zj, zv = [], [], []
        for c in s.kids:
            o = c['o']; nd = c['nd']; ln = len(nd); w, zq = c['guess']
            if s.arm == 'mid':
                x = dt * s.s0 * w / 2; R1 = np.array([[1 - x * x, -2 * x], [2 * x, 1 - x * x]]) / (1 + x * x) @ c['R']
                Rm = (c['R'] + R1) / 2; rm = c['rho'] + dt * c['sp'] * zq / 2
            else: Rm, rm = c['R'].astype(float), c['rho']
            a = jr(rm @ Rm.T)
            put(2 * nd, np.full(ln, o), np.ones(ln)); put(2 * nd + 1, np.full(ln, o + 1), np.ones(ln))
            put(np.stack([2 * nd, 2 * nd + 1], 1), np.full(2 * ln, o + 2), a)
            for p in range(2):
                for r in range(2): put(2 * nd + p, o + 3 + 2 * np.arange(ln) + r, np.full(ln, c['ratio'] * Rm[p, r]))
            zi.append(np.stack([2 * nd, 2 * nd + 1], 1).ravel()); zj.append(o + 3 + np.arange(2 * ln)); zv.append(np.ones(2 * ln))
        P = sp.csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (2 * s.N, s.n))
        B = sp.lil_matrix((4 * s.nc, s.n)); on = np.repeat(s.part < 0, 4)
        B = sp.diags(on * 1.0) @ (s.Grad @ P)
        if zi:
            for p, c in enumerate(s.kids):
                Z = sp.csr_matrix((zv[p], (zi[p], zj[p])), (2 * s.N, s.n)); B = B + sp.diags(np.repeat(s.part == p, 4) * 1.0) @ (s.Grad @ Z)
        return B.tocsr()

    def newton(s, q, B, K0, Gh, pi, ell, I0, R2, C, kid):
        dt, f = s.dt, s.f; law = s.law; nc = s.nc; B = B.astype(f); BT = B.T.tocsr()
        Gh = Gh.astype(f); pi = np.asarray(pi, f); ell = np.asarray(ell, f); C = C.astype(f); q = q.astype(f)
        rr, cc = np.meshgrid(np.arange(4), np.arange(4), indexing='ij'); base = 4 * np.arange(nc)[:, None, None]
        row, col = (base + rr).ravel(), (base + cc).ravel()
        def F(x, der):
            K = K0 + dt * (B @ x).reshape(-1, 4); il = I0 + dt * float(ell @ x)
            if il <= 0: return np.inf if not der else None
            e = law.major(K, der); Gx = Gh @ x
            v = (e[0] if der else e) + float(x @ Gx) / 2 - float(pi @ x) + R2 / il
            for (l, i0), c in zip(kid, s.kids):
                ip = i0 + dt * float(l @ x)
                if ip <= 0: return np.inf
                v += 0.5 * c['Lp'] ** 2 / ip
            if not der: return v
            g = Gx - pi + dt * (BT @ e[1].ravel()) - R2 * dt / il ** 2 * ell
            W = sp.csr_matrix((e[2].ravel(), (row, col)), (4 * nc, 4 * nc))
            H = Gh + (dt * dt) * (BT @ W @ B).toarray() + 2 * R2 * dt * dt / il ** 3 * np.outer(ell, ell)
            for (l, i0), c in zip(kid, s.kids):
                ip = i0 + dt * float(l @ x); r2 = 0.5 * c['Lp'] ** 2
                g = g - r2 * dt / ip ** 2 * l; H += 2 * r2 * dt * dt / ip ** 3 * np.outer(l, l)
            return v, g, H
        eps = np.finfo(f).eps; aB = abs(BT)
        for it in range(1, 80):
            v, g, H = F(q, True); K = K0 + dt * (B @ q).reshape(-1, 4)
            noise = eps * (dt * (aB @ np.abs(law.major(K)[1]).ravel()) + np.abs(Gh @ q) + np.abs(pi) + R2 * dt / I0 ** 2 * np.abs(ell))
            al = f(np.trace(H) / len(q)); Ha = H + al * (C.T @ C)
            cf = cho_factor(Ha.astype(f), check_finite=False)          # fails loudly if not positive on the allowed space
            x = -cho_solve(cf, g); Y = cho_solve(cf, C.T); d = (x - Y @ np.linalg.solve(C @ Y, C @ x)).astype(f)
            s.H, s.C = H, C
            dec = float(d @ (H @ d)); siz = float(q @ (H @ q)) + dec
            t = 1.0
            while True:
                w = F(q + f(t) * d, False)
                if w <= v - 1e-4 * t * dec + 40 * eps * (abs(v) + R2 / I0) or t < 1e-9: break
                t /= 2
            q = q + f(t) * d
            if dec <= (1e-16 if f == np.float64 else 1e-8) * siz + 1e3 * float((noise ** 2 / np.diag(H)).sum()) or siz == 0: break
        s.lastdec = dec
        return q, it

    def spectrum(s):
        """least and largest eigenvalue of the last inner matrix on its allowed space, plain and after diagonal scaling"""
        Q = np.linalg.qr(s.C.T.astype(float), mode='complete')[0][:, len(s.C):]; H = s.H.astype(float)
        e = np.linalg.eigvalsh(Q.T @ H @ Q); d = 1 / np.sqrt(np.diag(H)); Hs = H * np.outer(d, d)
        Q = np.linalg.qr((s.C * 1.0 / d).T, mode='complete')[0][:, len(s.C):]
        es = np.linalg.eigvalsh(Q.T @ Hs @ Q)
        return e[0], e[-1], es[0], es[-1], float(np.abs(H - H.T).max() / np.abs(H).max())

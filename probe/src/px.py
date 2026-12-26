"""Plane elastic bodies, seven-node triangles, mean-slope time rule with a last-change term; dense matrices, own code.
Unknown x1 of a step from (x0, v0) and the last changes (P strain, Q rate):
 mean rate u = (x1-x0)/h = (v0+v1)/2 + g (v1-v0-Q'),   M (v1-v0)/h + mean slope of the energy + g curvature (change - P) + drag u = load
'pass' = solve with the symmetric positive part (mass, material stiffness at the mean shape); 'full' = all of the derivative."""
import numpy as np
GT, GW = np.polynomial.legendre.leggauss(12); GT = (GT + 1) / 2; GW = GW / 2
I2 = np.eye(2)
def tri7(p):
    x, y = p.T; l = 1 - x - y; o = np.ones_like(x); z = 0 * x
    N = [l*(2*l-1), x*(2*x-1), y*(2*y-1), 4*l*x, 4*x*y, 4*y*l]; Dx = [1-4*l, 4*x-1, z, 4*(l-x), 4*y, -4*y]; Dy = [1-4*l, z, 4*y-1, -4*x, 4*x, 4*(l-y)]
    b, bx, by = 27*l*x*y, 27*y*(l-x), 27*x*(l-y); m = [-1/9]*3 + [4/9]*3
    N = [n - b*c for n, c in zip(N, m)] + [b]; Dx = [n - bx*c for n, c in zip(Dx, m)] + [bx]; Dy = [n - by*c for n, c in zip(Dy, m)] + [by]
    return np.stack(N, 1), np.stack([np.stack(Dx, 1), np.stack(Dy, 1)], 2)
R7 = np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5], [1/3, 1/3]]); W7 = np.array([1/20]*3 + [2/15]*3 + [9/20])
def grid(L, t, nx, ny, x0=0., y0=0.):
    gx, gy = np.meshgrid(np.linspace(0, L, nx+1) + x0, np.linspace(-t/2, t/2, ny+1) + y0, indexing='ij'); X = np.stack([gx.ravel(), gy.ravel()], 1); m = ny+1; T = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = i*m+j, (i+1)*m+j, (i+1)*m+j+1, i*m+j+1; T += [[a, b, c], [a, c, d]] if (i+j) % 2 else [[a, b, d], [b, c, d]]
    return X, np.array(T)
def join(parts):
    "corner nodes at the same place become one node: two parts that share one node are hinged there"
    X = []; T = []; tag = []; key = {}
    for k, (x, t) in enumerate(parts):
        mp = []
        for p in x:
            q = (round(p[0]*1e6), round(p[1]*1e6))
            if q not in key: key[q] = len(X); X.append(p)
            mp.append(key[q])
        T.append(np.array(mp)[t]); tag += [k]*len(t)
    return np.array(X), np.concatenate(T), np.array(tag)
class Body:
    def __init__(s, X, T, G, lam, rho, drag=0., wall=0., el=.1):
        E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); u, i = np.unique(E, axis=0, return_inverse=True); i = i.ravel(); nc = len(X); s.nc = nc
        X = np.concatenate([X, X[u].mean(1), X[T].mean(1)]); T = np.c_[T, nc + i.reshape(-1, 3), nc + len(u) + np.arange(len(T))]; s.X, s.T, s.N = X, T, len(X); ne = len(T); s.n = 2*s.N
        G, lam, rho = [np.broadcast_to(np.asarray(a, float), (ne,)) for a in (G, lam, rho)]; s.G = G; s.K1 = el*G; s.lam = lam - s.K1
        q, w = np.polynomial.legendre.leggauss(5); q = (q+1)/2; w = w/2; a, b = np.repeat(q, 5), np.tile(q, 5); p = np.stack([a, b*(1-a)], 1); w = 2*np.repeat(w, 5)*np.tile(w, 5)*(1-a)
        area = .5*np.linalg.det(np.stack([X[T[:, 1]]-X[T[:, 0]], X[T[:, 2]]-X[T[:, 0]]], 1)); assert area.min() > 0; s.area = area
        N, _ = tri7(p); m = np.einsum('q,qa,qb->ab', w, N, N); m1 = np.zeros((s.N, s.N)); np.add.at(m1, (T[:, :, None], T[:, None, :]), (area*rho)[:, None, None]*m); v1 = np.zeros((s.N, s.N)); np.add.at(v1, (T[:, :, None], T[:, None, :]), area[:, None, None]*m)
        s.M = np.kron(m1, I2); s.mn = m1.sum(1); s.C = drag*np.kron(v1, I2); s.wn = wall*np.maximum(v1.sum(1), 0)
        _, D = tri7(R7); F = np.einsum('cai,qaj->cqij', X[T], D); s.g = np.einsum('qaj,cqji->cqai', D, np.linalg.inv(F)); s.W = area[:, None]*W7
        nq = 7; s.B = np.zeros((ne, nq, 4, 14))
        for ii in range(2):
            for jj in range(2): s.B[:, :, 2*ii+jj, ii::2] = s.g[:, :, :, jj]
        c = R7 - 1/3; V = np.linalg.cholesky(np.einsum('q,qa,qb->ab', W7, c, c)); ph = c @ np.linalg.inv(V).T; th = 2*np.pi*np.arange(3)/3
        s.fit = W7[None]*(1 + np.sqrt(2)*(np.cos(th)[:, None]*ph[:, 0] + np.sin(th)[:, None]*ph[:, 1]))
        s.dof = np.stack([2*T, 2*T+1], 2).reshape(ne, 14); s.ix = (s.dof[:, :, None]*s.n + s.dof[:, None, :]).ravel(); s.load = np.zeros(s.n); s.fix = np.zeros(s.n, bool); s.ub = np.zeros(s.n)
        s.h0 = np.sqrt(2*area); s.size0 = np.ptp(X, 0).max()
    def F(s, x): return np.einsum('cai,cqaj->cqij', x.reshape(-1, 2)[s.T], s.g)
    def jmin(s, x):
        J = np.linalg.det(s.F(x)); m = min(J.min(), (J @ s.fit.T).min())
        if s.wn.any(): m = min(m, x[1::2].min()/.05)
        return m
    def energy(s, x):
        F = s.F(x); J = np.linalg.det(F)
        if s.jmin(x) <= 0: return np.inf
        e = s.G[:, None]*.5*((F**2).sum((2, 3)) - 2 - 2*np.log(J)) + s.K1[:, None]*(J - 1 - np.log(J)); Jb = J @ s.fit.T; w = float((s.W*e).sum() + (s.area*s.lam/3) @ (Jb - 1 - np.log(Jb)).sum(1)) - float(s.load @ (x - s.X.ravel()))
        if s.wn.any(): w += float(s.wn @ (1/x[1::2]))
        return w
    def curv(s, x):
        F = s.F(x); C = F.transpose(0, 1, 3, 2) @ F; q = np.linalg.det(F); t = np.sqrt(C[..., 0, 0] + C[..., 1, 1] + 2*q); R = (C + q[..., None, None]*I2)/t[..., None, None]; return np.linalg.inv(R), 1/q, 1/(q @ s.fit.T)
    def change(s, x0, x1, cv):
        F0, F1 = s.F(x0), s.F(x1); dC = F1.transpose(0, 1, 3, 2) @ F1 - F0.transpose(0, 1, 3, 2) @ F0; dJ = np.linalg.det(F1) - np.linalg.det(F0); return np.sqrt(s.G/2)[:, None, None, None]*(cv[0] @ dC @ cv[0]), np.sqrt(s.K1)[:, None]*cv[1]*dJ, np.sqrt(np.maximum(s.lam, 0))[:, None]*cv[2]*(dJ @ s.fit.T)
    def store(s, P): return .5*float((s.W*((P[0]**2).sum((2, 3)) + P[1]**2)).sum() + ((s.area/3)[:, None]*P[2]**2).sum())
    def zero(s): ne = len(s.T); return np.zeros((ne, 7, 2, 2)), np.zeros((ne, 7)), np.zeros((ne, 3))
    def force(s, x0, x1, g=0., cv=None, P=None, want='pass'):
        "mean slope; want: '' force only, 'pass' + symmetric positive part, 'full' + whole derivative for x1, 'both'"
        F0, F1 = s.F(x0), s.F(x1); Fm = (F0+F1)/2; tr = lambda A: A.transpose(0, 1, 3, 2); C0, C1 = tr(F0) @ F0, tr(F1) @ F1; J0, J1 = np.linalg.det(F0), np.linalg.det(F1); Jb0, Jb1 = J0 @ s.fit.T, J1 @ s.fit.T
        U = np.linalg.inv(np.linalg.cholesky(C0)); X = U @ (C1 - C0) @ tr(U); z, V = np.linalg.eigh(.5*(X + tr(X))); z = np.maximum(z, -1 + 1e-14); PP = tr(U) @ V; l1 = np.where(abs(z) < 1e-8, 1 - z/2, np.log1p(z)/np.where(z == 0, 1, z)); mC = (PP*l1[..., None, :]) @ tr(PP); G = s.G[:, None, None, None]; S = G/2*(I2 - mC)
        def ln(a, b): r = (b-a)/a; return np.where(abs(r) < 1e-8, 1 - r/2, np.log1p(r)/np.where(r == 0, 1, r))/a
        qp = s.K1[:, None]*(1 - ln(J0, J1)); qb = s.lam[:, None]*(1 - ln(Jb0, Jb1))
        if g: Ci = cv[0] @ cv[0]; Z = np.sqrt(s.G/2)[:, None, None, None]*(cv[0] @ (C1-C0) @ cv[0]); S = S + g*np.sqrt(G/2)*(cv[0] @ (Z - P[0]) @ cv[0]); qp = qp + g*np.sqrt(s.K1)[:, None]*cv[1]*(np.sqrt(s.K1)[:, None]*cv[1]*(J1-J0) - P[1]); r = np.sqrt(np.maximum(s.lam, 0))[:, None]*cv[2]; qb = qb + g*r*(r*(Jb1-Jb0) - P[2])
        q = qp + (qb*(s.area/3)[:, None]) @ s.fit/s.W; cof = lambda F: np.stack([np.stack([F[..., 1, 1], -F[..., 1, 0]], -1), np.stack([-F[..., 0, 1], F[..., 0, 0]], -1)], -2); cm = cof(Fm); Pk = 2*Fm @ S + q[..., None, None]*cm
        f = np.bincount(s.dof.ravel(), np.einsum('cq,cqk,cqkm->cm', s.W, Pk.reshape(*Pk.shape[:2], 4), s.B).ravel(), s.n)
        K = []; wall = s.wn.any()
        if wall: a, b = x0[1::2], x1[1::2]; f[1::2] -= s.wn/(a*b)
        if want:
            zz = 1/(1 + GT*z[..., None]); w = np.einsum('t,cqit,cqjt->cqij', GT*GW, zz, zz)
            def D(E):          # E (c,q,2,2,m) symmetric strain columns -> stress columns
                Y = np.einsum('cqki,cqklm,cqlj->cqijm', PP, E, PP, optimize=True)*w[..., None]; Y = np.einsum('cqik,cqklm,cqjl->cqijm', PP, Y, PP, optimize=True)*(G/2)[..., None]
                if g: Y = Y + g*(G/2)[..., None]*np.einsum('cqik,cqklm,cqlj->cqijm', Ci, E, Ci, optimize=True)
                return Y
            B4 = s.B.reshape(*s.B.shape[:2], 2, 2, 14); strain = lambda F: (lambda A: A + A.transpose(0, 1, 3, 2, 4))(np.einsum('cqki,cqkjm->cqijm', F, B4)); vec = lambda F: np.einsum('cqk,cqkm->cqm', cof(F).reshape(*F.shape[:2], 4), s.B); Em, bm = strain(Fm), vec(Fm); gm = np.einsum('kq,cqm->ckm', s.fit, bm); gv = g*s.K1[:, None]*cv[1]**2 if g else 0.; gb = g*np.maximum(s.lam, 0)[:, None]*cv[2]**2 if g else 0.
            def asm(Ke): return np.bincount(s.ix, Ke.ravel(), s.n**2).reshape(s.n, s.n)
            if want in ('pass', 'both'):
                Ke = np.einsum('cq,cqijm,cqijn->cmn', s.W, Em, D(Em), optimize=True) + np.einsum('cq,cqm,cqn->cmn', s.W*(s.K1[:, None]*.5/(J0*J1) + gv), bm, bm, optimize=True) + np.einsum('ck,ckm,ckn->cmn', (s.area/3)[:, None]*(s.lam[:, None]*.5/(Jb0*Jb1) + gb), gm, gm, optimize=True); A = asm(Ke)
                if wall: i = np.arange(1, s.n, 2); A[i, i] += s.wn/(a*b*b)
                K.append(A)
            if want in ('full', 'both'):
                E1, b1 = strain(F1), vec(F1); g1 = np.einsum('kq,cqm->ckm', s.fit, b1); t2 = lambda a, b: (GT*GW/(a[..., None] + GT*(b-a)[..., None])**2).sum(-1)
                Ke = np.einsum('cq,cqijm,cqijn->cmn', s.W, Em, D(E1), optimize=True) + np.einsum('cq,cqm,cqn->cmn', s.W*(s.K1[:, None]*t2(J0, J1) + gv), bm, b1, optimize=True) + np.einsum('ck,ckm,ckn->cmn', (s.area/3)[:, None]*(s.lam[:, None]*t2(Jb0, Jb1) + gb), gm, g1, optimize=True)
                Ke += np.einsum('cq,cqkim,cqij,cqkjn->cmn', s.W, B4, S, B4, optimize=True); cb = np.stack([np.stack([B4[:, :, 1, 1], -B4[:, :, 1, 0]], 2), np.stack([-B4[:, :, 0, 1], B4[:, :, 0, 0]], 2)], 2); Ke += .5*np.einsum('cq,cqijm,cqijn->cmn', s.W*q, B4, cb, optimize=True); A = asm(Ke)
                if wall: i = np.arange(1, s.n, 2); A[i, i] += s.wn/(a*b*b)
                K.append(A)
        return (f, *K)
class Run:
    g = 1/16
    def __init__(s, S, h, v):
        s.S, s.h = S, h; s.x = S.X.ravel().copy(); s.v = v.ravel().copy(); s.v[S.fix] = S.ub[S.fix]; s.P = S.zero(); s.Q = 0*s.x; s.t = 0.; s.free = ~S.fix; s.top = 0.
    def copy(s): o = object.__new__(Run); o.__dict__.update(s.__dict__); return o
    def setstep(s, h): z = min(1., h/s.h); s.P = tuple(z*a for a in s.P); s.Q = z*s.Q; s.h = h
    def parts(s): return .5*float(s.v @ s.S.M @ s.v), s.S.energy(s.x), s.g*(s.S.store(s.P) + .5*float(s.Q @ s.S.M @ s.Q))
    def Qt(s):          # last change of the rate, turned with the body when nothing holds it
        if s.S.fix.any() or s.S.wn.any(): return s.Q
        m = s.S.mn; r = s.x.reshape(-1, 2); v = s.v.reshape(-1, 2); r = r - m @ r/m.sum(); a = np.stack([-r[:, 1], r[:, 0]], 1).ravel(); w = s.h*(a @ s.S.M @ s.v)/(a @ s.S.M @ a); c, q = np.cos(w), np.sin(w); return (s.Q.reshape(-1, 2) @ np.array([[c, q], [-q, c]])).ravel()
    def sys(s, x1, h, cv, Q, want):
        S = s.S; u = (x1 - s.x)/h; dv = (u - s.v + s.g*Q)/(.5 + s.g); out = S.force(s.x, x1, s.g, cv, s.P, want); R = S.M @ dv/h + out[0] - S.load + S.C @ u; A0 = S.M/(h*h*(.5 + s.g)) + S.C/h; return R, dv, [A0 + K for K in out[1:]]
    def start(s, h): x1 = s.x.copy(); x1[s.S.fix] += h*s.S.ub[s.S.fix]; return x1
    def scale(s, e=None): p = s.parts(); s.top = max(s.top, p[0] + abs(p[1]) + p[2], .5*float(s.v @ s.S.M @ s.v)); return max(s.top, 1e-300)
    def passes(s, mix=5, itmax=60, tol=1e-11, limit=0.05, x1=None):
        "returns (settled, count, x1, history)"
        S = s.S; h = s.h; cv = S.curv(s.x); Q = s.Qt(); own = x1 is None; f = s.free; E0 = s.scale(); H = []; hist = []; jo = S.jmin(s.x); x1 = s.x.copy() if own else x1
        for it in range(itmax):
            d = 0*x1; d[S.fix] = s.x[S.fix] + h*S.ub[S.fix] - x1[S.fix]
            try: R, dv, (A,) = s.sys(x1, h, cv, Q, 'pass'); Aff = A[np.ix_(f, f)]; d[f] = np.linalg.solve(Aff, -R[f] - A[np.ix_(f, S.fix)] @ d[S.fix])
            except np.linalg.LinAlgError: return False, it, x1, 'singular'
            m = (x1 + d - s.x)[f]; E = max(E0, m @ Aff @ m); e = np.sqrt(abs(d @ A @ d)/E)
            if not np.isfinite(e): return False, it, x1, 'nan'
            hist.append(e); xn = x1 + d
            if mix:
                H.append((xn, d)); H = H[-mix-1:]
                if len(H) > 1: w = np.sqrt(np.diag(A)); F_ = np.array([H[-1][1] - k[1] for k in H[:-1]]).T; Z = np.array([H[-1][0] - k[0] for k in H[:-1]]).T; xn = xn - Z @ np.linalg.lstsq(w[:, None]*F_, w*d, rcond=1e-10)[0]
            al = 1.
            while not S.jmin(x1 + al*(xn - x1)) >= limit*jo:
                al /= 2
                if al < 1e-6: return False, it, x1, 'inside out'
            if al < 1: H = []
            x1 = x1 + al*(xn - x1); jo = S.jmin(x1)
            if e < tol or np.abs(d).max() < 1e-14*s.S.size0 or (it > 6 and e < 100*tol and e > .3*hist[-2]): return True, it + 1, x1, hist
        return False, itmax, x1, 'count %.0e' % hist[-1]
    def newton(s, h, x1, cv, Q, itmax=25):
        "whole derivative; returns ok, x1, sign of its determinant relative to the kept part, at the root"
        S = s.S; f = s.free; E0 = s.scale(); last = np.inf; x1 = x1.copy(); x1[S.fix] = s.x[S.fix] + h*S.ub[S.fix]; J = None
        if S.jmin(x1) <= 0: return False, x1, None
        for it in range(itmax):
            
            try: R, dv, (J,) = s.sys(x1, h, cv, Q, 'full'); J = J[np.ix_(f, f)]; d = np.linalg.solve(J, -R[f])
            except np.linalg.LinAlgError: return False, x1, None
            m = (x1 - s.x)[f] + d; E = max(E0, abs(m @ J @ m)); e = abs(d @ R[f])/E
            if not np.isfinite(e): return False, x1, None
            al = 1.; full = 0*x1; full[f] = d; j = S.jmin(x1)
            while not S.jmin(x1 + al*full) >= .1*j:
                al /= 2
                if al < 1e-4: return False, x1, None
            x1 = x1 + al*full
            if al == 1 and (e < 1e-24 or (e < 1e-19 and e > .1*last)): return True, x1, np.linalg.slogdet(J)[0]
            last = e
        return False, x1, None
    def branch(s, n=12, h=None, depth=6):
        "follow the root from a step of nothing up to h; (reached 0..1, x1, 'ok' | 'pole' | 'lost')"
        h = h or s.h; cv = s.S.curv(s.x); Q = s.Qt(); a, x = 0., s.x.copy(); st = 1./n; pr = None
        while a < 1 - 1e-12:
            b = min(1., a + st); gs = x + (b-a)*h*(s.v if pr is None else pr); ok, y, sg = s.newton(b*h, gs if s.S.jmin(gs) > 0 else x, cv, Q)
            jump = ok and pr is not None and np.linalg.norm(y - gs) > .5*np.linalg.norm(y - x) + 1e-9*np.linalg.norm(y - s.x)
            if ok and sg > 0 and not jump:          # slope of the followed answer from a very small further step, not from the last interval
                k, z, _ = s.newton(b*(1 + 1e-5)*h, y, cv, Q); pr = (z - y)/(1e-5*b*h) if k else (y - x)/((b-a)*h); a, x = b, y; st = min(1.5*st, 1./n)
            else:
                st /= 2
                if st < 1./n/2**depth: return a, x, 'pole' if ok and sg <= 0 else 'lost'
        return 1., x, 'ok'
    def spectrum(s, x1):
        "eigenvalues of kept^-1 (kept - whole) at x1: +1 is a pole of the rule"
        R, dv, (A, J) = s.sys(x1, s.h, s.S.curv(s.x), s.Qt(), 'both'); f = np.ix_(s.free, s.free); L = np.linalg.cholesky(A[f]); Y = np.linalg.solve(L, (A - J)[f]); return np.linalg.eigvals(np.linalg.solve(L, Y.T).T)
    def old(s, h=None):
        "signed ends at the old shape: (apart, holds), and the vector of the first"
        h = h or s.h; R, dv, (A, J) = s.sys(s.x, h, s.S.curv(s.x), s.Qt(), 'both'); f = np.ix_(s.free, s.free); E = A[f] - J[f]; L = np.linalg.cholesky(A[f]); Y = np.linalg.solve(L, .5*(E + E.T)); w = np.linalg.eigvalsh(np.linalg.solve(L, Y.T)); return float(w[-1]), float(-w[0])
    def accept(s, x1):
        cv = s.S.curv(s.x); Q = s.Qt(); u = (x1 - s.x)/s.h; dv = (u - s.v + s.g*Q)/(.5 + s.g); s.P = s.S.change(s.x, x1, cv); s.x = x1; s.v = s.v + dv; s.Q = dv; s.t += s.h; s.v[s.S.fix] = s.S.ub[s.S.fix]; s.Q[s.S.fix] = 0
def exact(r, T, n):
    "the motion over T from the state of r, in n small steps of the same rule, no memory at the start; None if one fails"
    o = r.copy(); o.P = r.S.zero(); o.Q = 0*r.x; o.h = T/n
    for i in range(n):
        ok, c, x1, _ = o.passes()
        if not ok:
            a, x1, w = o.branch(2)
            if w != 'ok': return None
        o.accept(x1)
    return o

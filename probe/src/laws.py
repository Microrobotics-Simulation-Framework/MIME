"""Laws at points, each with a role, one step as a convex minimisation with rows, and a ledger that is read from the
state by the physics of each law (not from the matrices of the solve). wrong = a law entered in the wrong role on purpose."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from fem import *


class Newton:
    def __init__(s, mu=1.0): s.mu = mu
    def phi(s, g): return .5 * s.mu * g * g
    def mus(s, g): return s.mu + 0 * g                   # secant viscosity tau / g
    def dtau(s, g): return s.mu + 0 * g


class Carreau:
    def __init__(s, mu0=1.0, muinf=0.0, lam=1.0, n=0.5): s.a, s.b, s.l, s.n = mu0, muinf, lam, n
    def phi(s, g):
        q = (s.l * g) ** 2; m = (s.n + 1) / 2
        return .5 * s.b * g * g + (s.a - s.b) / (2 * m * s.l ** 2) * np.expm1(m * np.log1p(q))
    def mus(s, g): return s.b + (s.a - s.b) * (1 + (s.l * g) ** 2) ** ((s.n - 1) / 2)
    def dtau(s, g):
        q = (s.l * g) ** 2
        return s.b + (s.a - s.b) * (1 + q) ** ((s.n - 3) / 2) * (1 + s.n * q)


class Power:
    """tau = K g^n; dl > 0: g^2 + dl^2 in place of g^2 (a declared number)"""
    def __init__(s, n, K=1.0, dl=0.0): s.n, s.K, s.dl = n, K, dl
    def q(s, g): return np.maximum(g * g + s.dl ** 2, 1e-200)
    def phi(s, g): return s.K / (s.n + 1) * (s.q(g) ** ((s.n + 1) / 2) - s.dl ** (s.n + 1))
    def mus(s, g): return s.K * s.q(g) ** ((s.n - 1) / 2)
    def dtau(s, g): q = s.q(g); return s.K * q ** ((s.n - 3) / 2) * (s.n * g * g + s.dl ** 2) if s.dl else s.n * s.mus(g)


def trc(c): return c[0] + c[2]
def dtc(c): return c[0] * c[2] - c[1] ** 2
def lamin(c): return trc(c) / 2 - np.sqrt((c[0] - c[2]) ** 2 / 4 + c[1] ** 2)


class Poly:
    """spring energy G/2 (tr c - ln det c - 2), relaxation time lam; c = (cxx, cxy, cyy) at points"""
    def __init__(s, Gp, lam): s.G, s.lam = Gp, lam
    def W(s, c): return s.G / 2 * (trc(c) - np.log(dtc(c)) - 2)
    def relax(s, c): return s.G / (2 * s.lam) * (trc(c) - 4 + trc(c) / dtc(c))


def stretch(L, dt, c, lam):
    """A c A^T with A = I + dt L, then relaxation, implicit: always positive definite"""
    a, b, d, e = 1 + dt * L[0], dt * L[1], dt * L[2], 1 + dt * L[3]
    P = [a * c[0] + b * c[1], a * c[1] + b * c[2], d * c[0] + e * c[1], d * c[1] + e * c[2]]       # A c
    ct = np.stack([P[0] * a + P[1] * b, P[0] * d + P[1] * e, P[2] * d + P[3] * e]); r = dt / lam
    return P, ct, np.stack([ct[0] + r, ct[1], ct[2] + r]) / (1 + r)


class Model:
    """min over u (rows B u = 0): rho/2dt |u-un|^2 + phi(rate) + alpha/2 |u-U|^2 + spring - f.u  (+ skeleton m/2dt |U-Un|^2 - Fext.U)"""
    def __init__(s, G, rho=0.0, law=None, alpha=None, poly=None, m=None, f=None, Fext=(0, 0), wrong=None):
        s.G, s.rho, s.law, s.alpha, s.poly, s.m, s.wrong = G, rho, law, alpha, poly, m, wrong
        s.nd = G.S.shape[1]; s.W3 = np.tile(G.w, 3)
        s.f = np.zeros(s.nd) if f is None else f; s.Fext = np.array(Fext, float)
        s.M = mass(G, 1.0); s.sad = Saddle(G)
        s.Uu, s.Uv = G.Vu, G.Vv                          # velocity seen by the drag: u - U
        if m is not None and G.lift:
            s.Uu, s.Uv = G.R0
        elif m is not None:
            o = np.ones(G.nq); k = s.nd - 2
            s.Uu = G.Vu - sp.csr_matrix((o, (np.arange(G.nq), np.full(G.nq, k))), shape=G.Vu.shape)
            s.Uv = G.Vv - sp.csr_matrix((o, (np.arange(G.nq), np.full(G.nq, k + 1))), shape=G.Vv.shape)
        if alpha is not None:
            W = sp.diags(G.w * alpha); s.Dr = (s.Uu.T @ W @ s.Uu + s.Uv.T @ W @ s.Uv).tocsr()

    def rate(s, v):
        e = (s.G.S @ v).reshape(3, -1); return e, np.sqrt((e ** 2).sum(0))

    def grad(s, v, vn, dt, cs, hess=None, value=False):
        """gradient; hess 'newton' or 'secant' gives the matrix; value gives the functional"""
        G = s.G; g = -s.f.copy(); H = None; J = -s.f @ v
        H = sp.csr_matrix((s.nd, s.nd))
        if s.rho:
            q = s.M @ (v - vn); g += s.rho / dt * q; H = H + s.rho / dt * s.M; J += s.rho / 2 / dt * (v - vn) @ q
        if s.m is not None:
            U, Un = v[-2:], vn[-2:]
            g[-2:] += s.m / dt * (U - Un) - s.Fext; H = H + sp.csr_matrix(([s.m / dt] * 2, ([s.nd - 2, s.nd - 1],) * 2), shape=H.shape)
            J += s.m / 2 / dt * ((U - Un) ** 2).sum() - s.Fext @ U
        law = s.law
        if law is not None:
            z = v - vn if s.wrong == 'visc_as_storage' else v
            e, gd = s.rate(z); ms = law.mus(gd)
            g += G.S.T @ (s.W3 * (ms * e).ravel()); J += G.w @ law.phi(gd)
            if hess:
                n3 = np.arange(3 * G.nq).reshape(3, -1); D = [[None] * 3 for _ in range(3)]
                q = (law.dtau(gd) - ms) / np.maximum(gd ** 2, 1e-290) if hess == 'newton' else 0 * gd
                for i in range(3):
                    for j in range(3):
                        D[i][j] = sp.diags(G.w * ((i == j) * ms + q * e[i] * e[j]))
                H = H + G.S.T @ sp.bmat(D, format='csr') @ G.S
        if s.alpha is not None:
            z = v - vn if s.wrong == 'drag_as_storage' else v
            q = s.Dr @ z; g += q; H = H + s.Dr; J += .5 * z @ q
        if s.poly is not None:
            Ge = s.poly.G / (1 + dt / s.poly.lam); L = [l @ v for l in G.L]
            if s.wrong == 'spring_as_heat':
                eta = s.poly.G * s.poly.lam; K = visc(G, eta); g += K @ v; H = H + K; J += .5 * v @ (K @ v)
            else:
                P, ct, _ = stretch(L, dt, cs, s.poly.lam); I = (1, 0, 0, 1)
                for k in range(4):
                    g += G.L[k].T @ (G.w * Ge * (P[k] - I[k]))
                J += (G.w * Ge * (trc(ct) / 2 - 1 - dt * (L[0] + L[3]))).sum() / dt
                if hess:
                    for r in (0, 2):
                        T = sp.vstack([G.L[r], G.L[r + 1]]).tocsr(); w = G.w * Ge * dt
                        H = H + T.T @ sp.bmat([[sp.diags(w * cs[0]), sp.diags(w * cs[1])], [sp.diags(w * cs[1]), sp.diags(w * cs[2])]]).tocsr() @ T
        return (J, g, H.tocsr() if hess else None)

    def solve(s, v, vn, dt, cs=None, how='newton', tol=1e-12, itmax=200, watch=None):
        """v: start (holds the box data). Full steps for 'secant'; Newton with halving of the step until the functional falls"""
        G = s.G; hist = []; nls = 0
        for it in range(1, itmax + 1):
            J, g, H = s.grad(v, vn, dt, cs, how)
            dv, lam = s.sad.solve(H, -g, -(G.B @ v))
            dec = float(dv @ (H @ dv)); t = 1.0; ref = float(v @ (H @ v))
            if how == 'newton' and it > 1:
                sl = float(g @ dv)
                while t > 1e-10 and -sl > 1e-13 * abs(J):
                    J1 = s.grad(v + t * dv, vn, dt, cs)[0]
                    if J1 <= J + 1e-4 * t * sl + 1e-15 * abs(J):
                        break
                    t /= 2; nls += 1
            v = v + t * dv
            q = np.sqrt(dec / max(float(v @ (H @ v)), 1e-300)); hist.append(q)
            if watch: watch(it, v)
            if q < tol:
                break
        s.lam, s.hist, s.nls, s.H = lam, hist, nls, H
        s.stag = np.sqrt(float(dv @ (H @ dv)))
        return v

    def ledger(s, v, vn, dt, cs=None, c1=None, more=0.0, scale=0.0):
        """terms of one step as amounts of energy. The last entry: the defect over the sum of the sizes"""
        G = s.G; w = G.w; T = {}
        T['work'] = dt * (s.f @ v) + (dt * s.Fext @ v[-2:] if s.m is not None else 0)
        kin = lambda z: .5 * s.rho * float(w @ ((G.Vu @ z) ** 2 + (G.Vv @ z) ** 2)) + (.5 * s.m * (z[-2:] ** 2).sum() if s.m is not None else 0)
        T['dKin'] = kin(v) - kin(vn); T['num_kin'] = kin(v - vn)
        if s.law is not None:
            gd = s.rate(v)[1]; T['heat_visc'] = dt * float(w @ (s.law.mus(gd) * gd ** 2)); T['two_phi'] = dt * 2 * float(w @ s.law.phi(gd))
        if s.alpha is not None:
            T['heat_drag'] = dt * float((w * s.alpha) @ ((s.Uu @ v) ** 2 + (s.Uv @ v) ** 2))
        if s.poly is not None:
            p = s.poly; a = dt / p.lam; Ge = p.G / (1 + a); L = [l @ v for l in G.L]
            q = dt * dt * (cs[0] * (L[0] ** 2 + L[2] ** 2) + 2 * cs[1] * (L[0] * L[1] + L[2] * L[3]) + cs[2] * (L[1] ** 2 + L[3] ** 2))
            T['dSpring'] = float(w @ (p.W(c1) - p.W(cs))); T['heat_relax'] = dt * float(w @ p.relax(c1))
            n = Ge / 2 * q + Ge * a / 2 * (trc(cs) - 2) + p.G / 2 * np.log(dtc(c1) / dtc(cs)) - dt * p.relax(c1) - Ge * dt * (L[0] + L[3])
            T['num_spring'] = float(w @ n)
        rhs = sum(T[k] for k in T if k not in ('work', 'two_phi'))
        size = sum(abs(T[k]) for k in T if k != 'two_phi')
        T['defect'] = (T['work'] - rhs) / max(size, scale)
        if 'two_phi' in T:
            T['defect_two_phi'] = (T['work'] - rhs + T['heat_visc'] - T['two_phi']) / max(size, scale)
        return T


class Upwind:
    """conformation as one value a cell piece, carried by the face fluxes, implicit upwind: each new value is a
    weighted mean of old ones (row 1 makes the flux sums zero), so it stays positive for any step"""
    def __init__(s, G): s.G = G; s.V = np.bincount(G.pid, G.w)

    def __call__(s, cm, v, dt, cin=None):
        G = s.G; q = G.F @ v; b, a = G.pb, G.pa
        up, dn = np.where(q > 0, b, a), np.where(q > 0, a, b); fl = dt * np.abs(q)
        i = (up >= 0) & (dn >= 0); A = sp.csr_matrix((-fl[i], (dn[i], up[i])), shape=(G.npc,) * 2)
        o = up >= 0; diag = s.V + np.bincount(up[o], fl[o], G.npc)
        rhs = cm * s.V
        k = (up < 0) & (dn >= 0) & (fl > 0)
        if k.any() and cin is not None:
            for r in range(3):
                rhs[r] += np.bincount(dn[k], fl[k] * cin[r][k], G.npc)
        s.rowdef = float(np.abs(np.bincount(b[b >= 0], q[b >= 0], G.npc) - np.bincount(a[a >= 0], q[a >= 0], G.npc)).max())
        s.cfl = float((np.bincount(up[o], fl[o], G.npc) / s.V).max())
        lu = spl.splu((A + sp.diags(diag)).tocsc())
        return np.stack([lu.solve(rhs[r]) for r in range(3)])

    def mean(s, cq): return np.stack([np.bincount(s.G.pid, s.G.w * cq[r]) / s.V for r in range(3)])


def logc(c):
    t = trc(c) / 2; d = np.sqrt((c[0] - c[2]) ** 2 / 4 + c[1] ** 2); a, b = np.log(t + d), np.log(np.maximum(dtc(c), 1e-300) / (t + d))
    m, k = (a + b) / 2, np.where(d > 1e-14 * t, (a - b) / 2 / np.maximum(d, 1e-300), 1 / t)
    return np.stack([m + k * (c[0] - c[2]) / 2, k * c[1], m - k * (c[0] - c[2]) / 2])


def expc(l):
    m = (l[0] + l[2]) / 2; d = np.sqrt((l[0] - l[2]) ** 2 / 4 + l[1] ** 2); s = np.where(d > 1e-12, np.sinh(d) / np.maximum(d, 1e-300), 1.0)
    e = np.exp(m); return np.stack([e * (np.cosh(d) + s * (l[0] - l[2]) / 2), e * s * l[1], e * (np.cosh(d) - s * (l[0] - l[2]) / 2)])


class LogBack:
    """conformation at the points; the logarithm is fitted by a polynomial on each piece (1,x,y,xy,x2,y2 on a whole cell,
    1,x,y on a cut one) and read at the foot of the path x - dt u (two-stage). Positive by the exponential; not conservative"""
    def __init__(s, G):
        s.G = G; n = np.bincount(G.pid, G.w) / G.h ** 2; s.full = (n > 1 - 1e-9)
        s.xc, s.yc = (G.pcell // G.ny + .5) * G.h, (G.pcell % G.ny + .5) * G.h
        s.off = 6 * np.arange(G.npc); q = s.basis(G.x, G.y, G.pid)
        W = sp.diags(G.w); s.Q = q; Mm = (q.T @ W @ q).tocsc() + sp.diags(np.where(np.repeat(~s.full, 6) & (np.tile(np.arange(6), G.npc) > 2), 1.0, 0.0))
        s.fit = spl.splu(Mm.tocsc())

    def basis(s, x, y, p):
        X, Y = (x - s.xc[p]) / s.G.h, (y - s.yc[p]) / s.G.h; f = s.full[p] * 1.0
        V = np.stack([1 + 0 * X, X, Y, X * Y * f, X * X * f, Y * Y * f], 1)
        return sp.csr_matrix((V.ravel(), (np.repeat(np.arange(len(x)), 6), (s.off[p][:, None] + np.arange(6)).ravel())), shape=(len(x), 6 * s.G.npc))

    def __call__(s, c, v, dt, cin=None):
        G = s.G; u, w = G.Vu @ v, G.Vv @ v
        ux, uy, wx, wy = (l @ v for l in G.L)
        fx = G.x - dt * (u - dt / 2 * (u * ux + w * uy)); fy = G.y - dt * (w - dt / 2 * (u * wx + w * wy))
        i = np.floor(fx / G.h).astype(int); j = np.floor(fy / G.h).astype(int)
        ins = (i >= 0) & (i < G.nx) & (j >= 0) & (j < G.ny); p = np.where(ins, G.pc[np.clip(i, 0, G.nx - 1) * G.ny + np.clip(j, 0, G.ny - 1)], -1)
        stay = p < 0; p = np.where(stay, G.pid, p)
        l = logc(c); co = [s.fit.solve(G.Q_ @ l[r]) for r in range(3)] if hasattr(G, 'Q_') else [s.fit.solve(s.Q.T @ (G.w * l[r])) for r in range(3)]
        E = s.basis(np.where(stay & ins, G.x, fx), np.where(stay & ins, G.y, fy), p)
        out = expc(np.stack([E @ co[r] for r in range(3)]))
        if cin is not None and (~ins).any():
            out[:, ~ins] = cin(fx[~ins], fy[~ins])
        return out


def dual(M, v, itmax=60, tol=1e-10, vn=None, dt=1.0):
    """power law, steady: Newton on the pair (field, stress at points), rate = K^(-1/n) |s|^(1/n-1) s. The inner matrix
    weights are the inverse of the compliance's slope: symmetric positive definite; the stress is then updated, no halving"""
    G, law = M.G, M.law; n = law.n; e, g = M.rate(v); s = law.mus(g) * e; hist = []
    for it in range(itmax):
        a = np.maximum((s ** 2).sum(0), 1e-200); ch = law.K ** (-1 / n) * a ** ((1 / n - 1) / 2); q = s / np.sqrt(a)
        D = [[sp.diags(G.w / ch * ((i == j) - (1 - n) * q[i] * q[j])) for j in range(3)] for i in range(3)]
        H = (G.S.T @ sp.bmat(D, format='csr') @ G.S).tocsr(); g = G.S.T @ (M.W3 * ((1 - n) * s).ravel()) - M.f + H @ v
        if M.rho: H = H + M.rho / dt * M.M; g = g + M.rho / dt * (M.M @ (v - vn))
        dv, lam = M.sad.solve(H, -g, -(G.B @ v)); v = v + dv; e = (G.S @ v).reshape(3, -1)
        s = (e - (1 - n) * q * (q * e).sum(0)) / ch + (1 - n) * s
        hist.append(np.sqrt(float(dv @ (H @ dv)) / float(v @ (H @ v))))
        if hist[-1] < tol: break
    M.lam, M.hist, M.nls = lam, hist, 0
    gd = M.rate(v)[1]; M.sgap = float(np.sqrt((M.W3 * ((s - law.mus(gd) * e) ** 2).ravel()).sum() / (M.W3 * (s ** 2).ravel()).sum()))
    return v

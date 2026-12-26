"""Bar networks in 2 or 3 dimensions, lumped masses, optional wall of energy w / height, optional drag. Own code.
Energy of a bar K/2 (q - 1 - ln q), q = squared length over squared rest length.
Step rule under test: mean slope of the energy over the step, last-change term of weight g. Truth: three-stage Radau IIA for the exact equations, substeps doubled."""
import numpy as np, numba as nb
G = 1/16
@nb.njit(cache=True)
def dq(a, b):          # mean of 1/q between a and b, and minus its derivative for b
    r = (b - a)/a
    if abs(r) < 1e-4: return (1 - r/2 + r*r/3 - r**3/4)/a, (.5 - 2*r/3 + .75*r*r)/a**2
    l = np.log1p(r); return l/(b - a), (l - (b - a)/b)/(b - a)**2
@nb.njit(cache=True)
def asm(x0, x1, B, il, K, P, w, g, full, F, A):
    "internal force and derivative for x1: full 0 the symmetric positive part, 1 everything. x arrays (nodes, dim)"
    d = x0.shape[1]; F[:] = 0; A[:] = 0
    for e in range(len(B)):
        i, j = B[e]; q0 = 0.; q1 = 0.; gm = np.empty(d); g1 = np.empty(d)
        for k in range(d):
            a = x0[j, k] - x0[i, k]; b = x1[j, k] - x1[i, k]; q0 += a*a*il[e]; q1 += b*b*il[e]; gm[k] = (a + b)*il[e]; g1[k] = 2*b*il[e]
        m, t2 = dq(q0, q1); c0 = K[e]/2/q0**2; S = K[e]/2*(1 - m) + g*(c0*(q1 - q0) - np.sqrt(c0)*P[e]); D = K[e]/2*(t2 if full else .5/(q0*q1)) + g*c0
        for k in range(d):
            f = S*gm[k]; F[j*d+k] += f; F[i*d+k] -= f
            for l in range(d):
                v = D*gm[k]*(g1[l] if full else gm[l]) + (S*il[e] if full and k == l else 0.); A[j*d+k, j*d+l] += v; A[i*d+k, i*d+l] += v; A[i*d+k, j*d+l] -= v; A[j*d+k, i*d+l] -= v
    if w.any():
        for i in range(len(w)):
            a, b = x0[i, d-1], x1[i, d-1]; k = i*d + d - 1; F[k] -= w[i]/(a*b); A[k, k] += w[i]/(a*b*b)
@nb.njit(cache=True)
def low(x, B, il, w):
    m = 1e300; d = x.shape[1]
    for e in range(len(B)):
        q = 0.
        for k in range(d): q += (x[B[e, 1], k] - x[B[e, 0], k])**2*il[e]
        m = min(m, q)
    if w.any(): m = min(m, x[:, d-1].min()/.05)
    return m
@nb.njit(cache=True)
def solve_step(x0, v0, Q, P, h, B, il, K, w, m, c, load, free, E0, cap, tol, g, size):
    "passes with the positive part and mixing over 5; flag 1 settled, 0 count, -1 singular or not finite, -2 bar crushed"
    n = x0.size; d = x0.shape[1]; fr = np.flatnonzero(free); nf = len(fr); F = np.empty(n); A = np.empty((n, n)); x = x0.copy(); M0 = m/(h*h*(.5 + g)) + c*m/h
    hx = np.zeros((6, nf)); hd = np.zeros((6, nf)); nh = 0; last = 1e300; jo = low(x0, B, il, w); e = 1.
    for it in range(cap):
        asm(x0, x, B, il, K, P, w, g, 0, F, A); u = (x.ravel() - x0.ravel())/h; R = m*((u - v0 + g*Q)/(.5 + g))/h + F - load + c*m*u
        Af = np.empty((nf, nf))
        for i in range(nf):
            for j in range(nf): Af[i, j] = A[fr[i], fr[j]]
            Af[i, i] += M0[fr[i]]
        for i in range(nf):
            if not Af[i, i] > 0: return -1, it, x, last
        s = np.linalg.solve(Af, -R[fr]); x_ = x.ravel()[fr]; mv = x_ + s - x0.ravel()[fr]; E = max(E0, mv @ Af @ mv); e = np.sqrt(abs(s @ Af @ s)/E)
        if not np.isfinite(e): return -1, it, x, e
        xn = x_ + s
        if nh == 6: hx[:5] = hx[1:].copy(); hd[:5] = hd[1:].copy(); nh = 5
        hx[nh] = xn; hd[nh] = s; nh += 1
        if nh > 1:
            sw = np.sqrt(np.diag(Af)); Y = np.empty((nf, nh-1)); Z = np.empty((nf, nh-1))
            for k in range(nh-1): Y[:, k] = sw*(hd[nh-1] - hd[k]); Z[:, k] = hx[nh-1] - hx[k]
            xn = xn - Z @ np.linalg.lstsq(Y, sw*s, 1e-10)[0]
        al = 1.; y = x.copy()
        while True:
            for i in range(nf): y[fr[i]//d, fr[i] % d] = x_[i] + al*(xn[i] - x_[i])
            if low(y, B, il, w) >= .05*jo: break
            al /= 2
            if al < 1e-6: return -2, it, x, e
        if al < 1: nh = 0
        x = y; jo = low(x, B, il, w)
        if e < tol or np.abs(s).max() < 1e-14*size or (it > 6 and e < 100*tol and e > .3*last): return 1, it + 1, x, e
        last = e
    return (1 if e < 1e-8 else 0), cap, x, e
_A = np.array([[(88 - 7*6**.5)/360, (296 - 169*6**.5)/1800, (-2 + 3*6**.5)/225], [(296 + 169*6**.5)/1800, (88 + 7*6**.5)/360, (-2 - 3*6**.5)/225], [(16 - 6**.5)/36, (16 + 6**.5)/36, 1/9]])
RC = _A.sum(1); RI = np.linalg.inv(_A); RI2 = RI @ RI
@nb.njit(cache=True)
def grad(x, B, il, K, w, F, H):
    d = x.shape[1]; F[:] = 0; H[:] = 0
    for e in range(len(B)):
        i, j = B[e]; q = 0.; gg = np.empty(d)
        for k in range(d): a = x[j, k] - x[i, k]; q += a*a*il[e]; gg[k] = 2*a*il[e]
        S = K[e]/2*(1 - 1/q); D = K[e]/2/q**2
        for k in range(d):
            F[j*d+k] += S*gg[k]; F[i*d+k] -= S*gg[k]
            for l in range(d): v = D*gg[k]*gg[l] + (2*S*il[e] if k == l else 0.); H[j*d+k, j*d+l] += v; H[i*d+k, i*d+l] += v; H[i*d+k, j*d+l] -= v; H[j*d+k, i*d+l] -= v
    if w.any():
        for i in range(len(w)): k = i*d+d-1; y = x[i, d-1]; F[k] -= w[i]/y**2; H[k, k] += 2*w[i]/y**3
@nb.njit(cache=True)
def radau(x0, v0, T, n, B, il, K, w, m, c, L, free, RC, RI, RI2, size):
    "exact equations over T in n substeps; loads L (n, 3 stages, dofs); returns ok, x, v"
    d = x0.shape[1]; N = x0.size; fr = np.flatnonzero(free); nf = len(fr); h = T/n; x = x0.ravel().copy(); v = v0.copy(); F = np.empty(N); H = np.empty((N, N)); one = np.ones(3); dp = np.zeros(N); r1 = RI @ one
    r2 = RI2 @ one; rc = RI2 @ RC
    for it in range(n):
        X = np.empty((3, N))
        for i in range(3): X[i] = x + (RC[i]*h*v)*(m > 0)
        ok = False
        if w.any():
            for i in range(3):
                for k in range(d-1, N, d): X[i, k] = max(X[i, k], .3*x[k])
        for nt in range(25):
            R = np.empty(3*nf); J = np.zeros((3*nf, 3*nf))
            for i in range(3):
                grad(X[i].copy().reshape(x0.shape), B, il, K, w, F, H)
                acc = -(r2[i]*x)/(h*h) - rc[i]*v/h; vel = -r1[i]*x/h
                for j in range(3): acc = acc + RI2[i, j]*X[j]/(h*h); vel = vel + RI[i, j]*X[j]/h
                res = m*acc + c*m*vel + F - L[it, i]
                for a in range(nf):
                    p = fr[a]; R[i*nf+a] = res[p]
                    for b in range(nf): J[i*nf+a, i*nf+b] = H[p, fr[b]]
                    for j in range(3): J[i*nf+a, j*nf+a] += m[p]*(RI2[i, j]/(h*h) + c*RI[i, j]/h)
            s = np.linalg.solve(J, -R); big = np.abs(s).max()
            if not np.isfinite(big): return False, x, v
            al = 1. if big < .2*size else .2*size/big
            while True:
                Y = X.copy(); bad = False
                for i in range(3):
                    for a in range(nf): Y[i, fr[a]] += al*s[i*nf+a]
                    if low(Y[i].copy().reshape(x0.shape), B, il, w) < .05*low(X[i].copy().reshape(x0.shape), B, il, w): bad = True
                if not bad: break
                al /= 2
                if al < 1e-8: return False, x, v
            X = Y
            if al == 1 and big < 1e-12*size: ok = True; break
            if al == 1 and nt > 8 and big < 1e-10*size: ok = True; break
        if not ok: return False, x, v
        v = (RI[2, 0]*X[0] + RI[2, 1]*X[1] + RI[2, 2]*X[2] - r1[2]*x)/h; x = X[2].copy()
    return True, x, v
class Net:
    def __init__(s, X, B, EA, m, fix, w=None, c=0., load=None, when=None):
        s.X = np.ascontiguousarray(X, float); s.B = np.array(B, np.int64); s.dim = X.shape[1]; L2 = ((s.X[s.B[:, 1]] - s.X[s.B[:, 0]])**2).sum(1); s.il = 1/L2; s.K = np.broadcast_to(np.asarray(EA, float), (len(B),))*np.sqrt(L2)/2; s.m = np.repeat(np.asarray(m, float), s.dim)
        s.free = ~np.repeat(np.asarray(fix, bool), s.dim); s.w = np.zeros(len(X)) if w is None else w*1.; s.c = float(c); s.load = np.zeros(X.size) if load is None else np.asarray(load, float).ravel(); s.size = float(np.ptp(s.X, 0).max()); s.when = when or (lambda t: 1.); s.held = bool((~s.free).any() or s.w.any())
    def L(s, t): return s.load*s.when(t)
    def energy(s, x): q = ((x[s.B[:, 1]] - x[s.B[:, 0]])**2).sum(1)*s.il; return float((s.K/2*(q - 1 - np.log(q))).sum() + (s.w/x[:, -1]).sum() if s.w.any() else (s.K/2*(q - 1 - np.log(q))).sum())
    def KH(s, x): F = np.empty(x.size); H = np.empty((x.size,)*2); grad(x, s.B, s.il, s.K, s.w, F, H); return F, H
    def waves(s, x):
        "signed square roots of the generalised eigenvalues, massless nodes condensed out"
        H = s.KH(x)[1]; f = s.free; a = np.flatnonzero(f & (s.m > 0)); b = np.flatnonzero(f & (s.m == 0)); K = H[np.ix_(a, a)]
        if len(b): K = K - H[np.ix_(a, b)] @ np.linalg.solve(H[np.ix_(b, b)], H[np.ix_(b, a)])
        r = 1/np.sqrt(s.m[a]); l, V = np.linalg.eigh(r[:, None]*K*r); W = np.zeros((x.size, len(a))); W[a] = r[:, None]*V; return np.sign(l)*np.sqrt(abs(l)), W
    def rest(s, x, load, it=200):
        x = x.copy(); f = np.flatnonzero(s.free)
        for i in range(it):
            F, H = s.KH(x); d = np.linalg.solve(H[np.ix_(f, f)], (load - F)[f]); al = min(1, .05*s.size/abs(d).max()); y = x.ravel().copy(); y[f] += al*d; y = y.reshape(x.shape)
            while low(y, s.B, s.il, s.w) < .3*low(x, s.B, s.il, s.w): al /= 2; y = x.ravel().copy(); y[f] += al*d; y = y.reshape(x.shape)
            x = y
            if abs(d).max() < 1e-13*s.size: return x
        return None
class St:
    def __init__(s, S, x, v, h): s.S = S; s.x = x.copy(); s.v = v.ravel()*S.free; s.Q = 0*s.v; s.P = np.zeros(len(S.B)); s.h = h; s.t = 0.; s.top = 0.
    def copy(s): o = object.__new__(St); o.__dict__.update(s.__dict__); return o
    def scale(s): s.top = max(s.top, .5*float(s.v @ (s.S.m*s.v)) + (lambda q: float((s.S.K/2*(q - 1 - np.log(q))).sum()))(((s.x[s.S.B[:, 1]] - s.x[s.S.B[:, 0]])**2).sum(1)*s.S.il) + G/2*float(s.P @ s.P + s.Q @ (s.S.m*s.Q))); return max(s.top, 1e-300)
    def Qt(s):
        if s.S.held or s.S.dim == 3: return s.Q
        m = s.S.m[::2]; r = s.x - m @ s.x/m.sum(); a = np.stack([-r[:, 1], r[:, 0]], 1).ravel(); w = s.h*(a @ (s.S.m*s.v))/(a @ (s.S.m*a)); c, q = np.cos(w), np.sin(w); return (s.Q.reshape(-1, 2) @ np.array([[c, q], [-q, c]])).ravel()
def far(a, b): return float(np.sqrt(((a - b).reshape(a.shape)**2).sum(1)).max())
def truth(r, h, tol, nmax=4096, keep=None):
    "exact motion over h from place and rate of r; three doublings in a row within tol, or None"
    S = r.S; old = []; n = 16; tl = r.t
    while n <= nmax:
        L = np.array([[S.L(tl + (i + c)*h/n) for c in RC] for i in range(n)]); ok, x, v = radau(r.x, r.v, h, n, S.B, S.il, S.K, S.w, S.m, S.c, L, S.free, RC, RI, RI2, S.size); x = x.reshape(r.x.shape)
        old = old + [(x, v)] if ok else []
        if len(old) > 2 and max(far(old[-1][0], old[-2][0]), far(old[-2][0], old[-3][0])) < tol: return x, v, far(old[-1][0], old[-2][0]), n
        n *= 2
    return None, None, None, 0

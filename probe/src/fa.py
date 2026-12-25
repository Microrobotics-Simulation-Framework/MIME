"""Two-dimensional step from rest or from an old field: minimum of a quadratic energy over a space built from
stream functions (weight squared times cubic splines), surface numbers with a lift, and weight times grad(scalar).
Regions: 0 = outside, 1.. = closed curves given by Fourier coefficients. Dense solves."""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from numpy.polynomial.legendre import leggauss
# ---------- jets: value, x, y, xx, xy, yy (any trailing shape)
class J:
    __slots__ = ("a",)
    def __init__(s, *a): s.a = a
    def __add__(s, o): return J(*[p + q for p, q in zip(s.a, o.a)]) if isinstance(o, J) else J(s.a[0] + o, *s.a[1:])
    __radd__ = __add__
    def __neg__(s): return J(*[-p for p in s.a])
    def __sub__(s, o): return s + (-o)
    def __mul__(s, o):
        if not isinstance(o, J): return J(*[p * o for p in s.a])
        f, fx, fy, fxx, fxy, fyy = s.a; g, gx, gy, gxx, gxy, gyy = o.a
        return J(f*g, fx*g+f*gx, fy*g+f*gy, fxx*g+2*fx*gx+f*gxx, fxy*g+fx*gy+fy*gx+f*gxy, fyy*g+2*fy*gy+f*gyy)
    __rmul__ = __mul__
    def fn(s, F, F1, F2):
        f, x, y, xx, xy, yy = s.a
        return J(F, F1*x, F1*y, F2*x*x+F1*xx, F2*x*y+F1*xy, F2*y*y+F1*yy)
    def pw(s, p): f = s.a[0]; return s.fn(f**p, p*f**(p-1), p*(p-1)*f**(p-2))
    def ex(s): return J(*[p[:, None] for p in s.a])      # add a function axis
def lin(X, a, b, c):
    o = np.zeros(len(X)); return J(a*X[:, 0]+b*X[:, 1]+c, o+a, o+b, o, o, o)
# ---------- curves
class Curve:
    """z(t) = sum c_k exp(i k t), counter-clockwise"""
    def __init__(s, ks, cs):
        s.k = np.array(ks); s.c = np.array(cs, complex); s.disc = None
        t = np.arange(8192)*2*np.pi/8192; s.T = t; s.Z = s.z(t); d = s.z(t, 1)
        s.len = abs(d).mean()*2*np.pi; s.area = .5*np.mean((np.conj(s.Z)*d).imag)*2*np.pi
        s.cen = np.interp(0, [0], [0]) + s.c[list(s.k).index(0)] if 0 in s.k else 0j
    def z(s, t, d=0):
        if len(s.k) < 6: return np.exp(1j*np.multiply.outer(t, s.k)) @ (s.c*(1j*s.k)**d)
        K = int(abs(s.k).max()); a = np.zeros(2*K+1, complex); a[s.k+K] = s.c*(1j*s.k)**d; E = np.exp(1j*np.asarray(t)); r = np.full(E.shape, a[-1])
        for q in a[-2::-1]: r = r*E+q
        return r*np.conj(E)**K
    def near(s, X):
        from scipy.spatial import cKDTree
        if not hasattr(s, "tr"): s.tr = cKDTree(np.c_[s.Z.real, s.Z.imag])
        _, i = s.tr.query(X); t = s.T[i]; p = X[:, 0]+1j*X[:, 1]
        for _ in range(8):
            r = s.z(t)-p; d = s.z(t, 1); dd = s.z(t, 2)
            a = (r*np.conj(d)).real; b = abs(d)**2+(r*np.conj(dd)).real
            t = t-np.where(b > .1*abs(d)**2, a/np.where(b == 0, 1, b), 0)
        return t
    def inside(s, X):
        t = s.near(X); r = X[:, 0]+1j*X[:, 1]-s.z(t); return (r*np.conj(-1j*s.z(t, 1))).real < 0
def disc(x, y, R): c = Curve([0, 1], [x+1j*y, R]); c.disc = (x, y, R); return c
def rsq(x, y, a, ang=0.):   # square with rounded corners
    w = np.exp(1j*ang); return Curve([0, 1, -3], [x+1j*y, a*w, -a*w*.12])
def bean(x, y, a, ang=0., b=.33):
    w = np.exp(1j*ang); return Curve([0, 1, 2], [x+1j*y, a*w, a*b*w])
def ell(x, y, a, b, ang=0.):
    w = np.exp(1j*ang); return Curve([0, 1, -1], [x+1j*y, (a+b)/2*w, (a-b)/2*w])
# ---------- surface lifts
MK = 6; CK = 3*np.pi/8      # kernel r^-6; integral of (1+t^2)^-3
def modes(t, M, d=0):
    m = np.arange(1, M+1); e = np.cumprod(np.broadcast_to(np.exp(1j*t)[..., None], t.shape+(M,)), -1); c, s = e.real, e.imag; o = np.ones(t.shape+(1,))
    return np.concatenate([o, c, s], -1) if d == 0 else np.concatenate([0*o, -m*s, m*c], -1)
NQ = 60; MFIX = None      # MFIX: numbers of surface modes held fixed
def kernel_lift(cv, X, data, nq=None, ch=400):
    """distance d (jet) and lifts V, H (jets, function axis). data(t) -> g, g_t, h with trailing function axis; h along the outward normal."""
    gx, gw = leggauss(nq or NQ); outd = []; oV = []; oH = []
    for a in range(0, len(X), ch):
        x = X[a:a+ch]; p = x[:, 0]+1j*x[:, 1]; t0 = cv.near(x); sp0 = abs(cv.z(t0, 1)); dl = np.maximum(abs(p-cv.z(t0))/sp0, 1e-15)
        T = np.arcsinh(np.pi/dl)[:, None]
        tau = np.concatenate([(gx-1)/2*T, (gx+1)/2*T], 1); w = np.concatenate([gw, gw])[None]*T/2
        t = t0[:, None]+dl[:, None]*np.sinh(tau); w = w*dl[:, None]*np.cosh(tau)
        y = cv.z(t); yp = cv.z(t, 1); s = abs(yp); w = w*s; r = p[:, None]-y; rx, ry = r.real, r.imag; r2 = rx*rx+ry*ry
        sc = r2.min(1, keepdims=True); k = w*(sc/r2)**(MK/2)
        k1 = -MK*k/r2; k2 = MK*(MK+2)*k/r2**2
        D = k.sum(1); K = dict(x=k1*rx, y=k1*ry, xx=k2*rx*rx+k1, xy=k2*rx*ry, yy=k2*ry*ry+k1)
        Dj = J(D, *[K[q].sum(1) for q in ("x", "y", "xx", "xy", "yy")])
        outd.append((Dj*(1/(CK*sc[:, 0]**(MK/2)))).pw(-1/(MK-1)))
        g, gt, h = data(t); tx, ty = (yp.real/s**2)[..., None], (yp.imag/s**2)[..., None]
        nx, ny = (yp.imag/s)[..., None], (-yp.real/s)[..., None]
        for out, f, Fx, Fy in ((oV, g, gt*tx, gt*ty), (oH, 0., h*nx, h*ny)):
            TT = f+Fx*rx[..., None]+Fy*ry[..., None]
            E = lambda kk, q: np.einsum("ij,ijm->im", kk, q)/D[:, None]
            v0 = E(k, TT); TT = TT-v0[:, None]; v0 = v0+E(k, TT)
            vx = E(K["x"], TT)+E(k, Fx); vy = E(K["y"], TT)+E(k, Fy)
            Fx = Fx-vx[:, None]; Fy = Fy-vy[:, None]
            out.append((v0, vx, vy, E(K["xx"], TT)+2*E(K["x"], Fx), E(K["xy"], TT)+E(K["x"], Fy)+E(K["y"], Fx), E(K["yy"], TT)+2*E(K["y"], Fy)))
    cat = lambda L: J(*[np.concatenate([l[i] for l in L]) for i in range(6)])
    return cat([d.a for d in outd]), cat(oV), cat(oH)
def box_lift(X, F, nq=40, ch=500):
    """the same lift from the four box walls (outward normal) of the values and gradients of one function F (jet-valued)"""
    gx, gw = leggauss(nq); outd, oV, oH = [], [], []
    for a in range(0, len(X), ch):
        x = X[a:a+ch]; Rx, Ry, Wq, Tt, Yq = [], [], [], [], []; nrm = []
        for ax, pos, sg in ((0, 0., -1), (0, 1., 1), (1, 0., -1), (1, 1., 1)):
            t0 = np.clip(x[:, 1-ax], 0, 1); dl = np.maximum(abs(x[:, ax]-pos), 1e-15); A = np.arcsinh(t0/dl)[:, None]; B = np.arcsinh((1-t0)/dl)[:, None]
            tau = np.concatenate([(gx-1)/2*A, (gx+1)/2*B], 1); w = np.concatenate([gw*A/2, gw*B/2], 1)*dl[:, None]*np.cosh(tau); t = np.clip(t0[:, None]+dl[:, None]*np.sinh(tau), 0, 1)
            Y = [None, None]; Y[ax] = 0*t+pos; Y[1-ax] = t; Yq.append(np.stack(Y, -1)); Wq.append(w); n_ = np.zeros(2); n_[ax] = sg; nrm.append(np.broadcast_to(n_, t.shape+(2,)))
        Y = np.concatenate(Yq, 1); w = np.concatenate(Wq, 1); N = np.concatenate(nrm, 1); rx, ry = x[:, None, 0]-Y[..., 0], x[:, None, 1]-Y[..., 1]; r2 = rx*rx+ry*ry
        sc = r2.min(1, keepdims=True); k = w*(sc/r2)**(MK/2); k1 = -MK*k/r2; k2 = MK*(MK+2)*k/r2**2; D = k.sum(1)
        K = dict(x=k1*rx, y=k1*ry, xx=k2*rx*rx+k1, xy=k2*rx*ry, yy=k2*ry*ry+k1)
        outd.append((J(D, *[K[q].sum(1) for q in ("x", "y", "xx", "xy", "yy")])*(1/(CK*sc[:, 0]**(MK/2)))).pw(-1/(MK-1)).a)
        f = F(Y.reshape(-1, 2)); g, gx_, gy_ = [q.reshape(D.shape+(-1,)) for q in f.a[:3]]; h = gx_*N[..., 0]+gy_*N[..., 1]; Tx, Ty = gx_-h*N[..., 0], gy_-h*N[..., 1]
        for out, f0, Fx, Fy in ((oV, g, Tx, Ty), (oH, 0*g, h*N[..., 0], h*N[..., 1])):
            E = lambda kk, q: (kk*q).sum(1)/D; TT = f0+Fx*rx+Fy*ry; v0 = E(k, TT); TT = TT-v0[:, None]
            vx = E(K["x"], TT)+E(k, Fx); vy = E(K["y"], TT)+E(k, Fy); Fx = Fx-vx[:, None]; Fy = Fy-vy[:, None]
            out.append((v0, vx, vy, E(K["xx"], TT)+2*E(K["x"], Fx), E(K["xy"], TT)+E(K["x"], Fy)+E(K["y"], Fx), E(K["yy"], TT)+2*E(K["y"], Fy)))
    cat = lambda L: J(*[np.concatenate([l[i] for l in L]) for i in range(6)])
    return cat(outd), cat(oV), cat(oH)
def disc_lift(cv, X, M, inside):
    """closed formulas for a circle: polynomials inside, angle functions outside"""
    x0, y0, R = cv.disc; x = lin(X, 1, 0, -x0); y = lin(X, 0, 1, -y0); r2 = x*x+y*y; s = (r2+(-R*R))*(1/(2*R))
    if not inside:
        i = r2.pw(-.5); cx, sy = x*i, y*i
    else: s = -s; cx, sy = x*(1/R), y*(1/R)
    c = [lin(X, 0, 0, 1)]; q = [lin(X, 0, 0, 0)]
    for m in range(M): c.append(c[-1]*cx-q[-1]*sy); q.append(q[-1]*cx+c[-2]*sy)
    fs = c+q[1:]; ms = list(range(M+1))+list(range(1, M+1))
    V = [f*(s*(-m/R)*-1+1 if False else (s*(m/R)+1)) if inside else f for f, m in zip(fs, ms)]
    H = [f*s*(-1 if inside else 1) for f in fs]
    st = lambda L: J(*[np.stack([l.a[i] for l in L], 1) for i in range(6)])
    return s, st(V), st(H)
# ---------- splines
class Sp1:
    def __init__(s, n):
        from scipy.interpolate import BSpline, PPoly
        k = np.r_[[0]*3, np.arange(n+1), [n]*3]/n; s.n = n; s.C = np.zeros((n, 4, 4))
        for j in range(n+3):
            c = np.zeros(n+3); c[j] = 1; b = BSpline(k, c, 3)
            for i in range(max(0, j-3), min(n, j+1)):
                xm = i/n; s.C[i, j-i] = [b(xm+1e-14, nu=0) if 0 else b(xm+0., nu=q)/[1, 1, 2, 6][q] for q in range(4)]
    def ev(s, x):
        i = np.clip((x*s.n).astype(int), 0, s.n-1); h = (x-i/s.n)[:, None]; c = s.C[i]
        return i, c[..., 0]+h*(c[..., 1]+h*(c[..., 2]+h*c[..., 3])), c[..., 1]+h*(2*c[..., 2]+3*h*c[..., 3]), 2*c[..., 2]+6*h*c[..., 3]
def spl2(S, X):
    i, a, a1, a2 = S.ev(X[:, 0]); j, b, b1, b2 = S.ev(X[:, 1]); N = S.n+3
    f = lambda p, q: (p[:, :, None]*q[:, None, :]).reshape(len(X), 16)
    ix = ((i[:, None]+np.arange(4))[:, :, None]*N+(j[:, None]+np.arange(4))[:, None, :]).reshape(len(X), 16)
    return ix, J(f(a, b), f(a1, b), f(a, b1), f(a2, b), f(a1, b1), f(a, b2))
# ---------- integration: every cell cut at the curves, positive weights
def quad(n, curves, ng=6, ngc=10, xl=(), yl=()):
    XL = np.unique(np.r_[np.arange(n+1)/n, [x for x in xl if 0 < x < 1]]); YL = np.unique(np.r_[np.arange(n+1)/n, [y for y in yl if 0 < y < 1]])
    XL = XL[np.r_[True, np.diff(XL) > 1e-13]]; YL = YL[np.r_[True, np.diff(YL) > 1e-13]]
    g, w = leggauss(ng); g = (g+1)/2; w = w/2; gc, wc = leggauss(ngc); gc = (gc+1)/2; wc = wc/2
    P = [np.c_[c.Z.real, c.Z.imag] for c in curves]; nrm = [-1j*c.z(c.T, 1)/abs(c.z(c.T, 1)) for c in curves]
    touched = {}
    for q, c in enumerate(curves):
        Tf = np.arange(1 << 17)*2*np.pi/(1 << 17); Z = c.z(Tf)
        for i, j in set(zip(np.searchsorted(XL, Z.real, "right")-1, np.searchsorted(YL, Z.imag, "right")-1)): touched[(i, j)] = 1
    cr = [c.Z for c in curves]
    def crossings(c, ax, v):       # parameters where coordinate ax equals v
        f = (c.Z.real if ax == 0 else c.Z.imag)-v; f2 = np.roll(f, -1); i = np.nonzero((f < 0) != (f2 < 0))[0]
        a = c.T[i]; b = a+2*np.pi/len(c.T); fa = f[i]
        for _ in range(48):
            m = (a+b)/2; zz = c.z(m); fm = (zz.real if ax == 0 else zz.imag)-v; L = (fm < 0) == (fa < 0); a = np.where(L, m, a); b = np.where(L, b, m)
        zz = c.z((a+b)/2); return zz.imag if ax == 0 else zz.real
    pts = {r: [] for r in range(len(curves)+1)}
    def region(x, y):
        for q, c in enumerate(curves):
            if c.inside(np.array([[x, y]]))[0]: return q+1
        return 0
    def cell(x0, x1, y0, y1, dep):
        mn = [1., 1.]; any_ = False; m = .02*max(x1-x0, y1-y0)
        for Z, N in zip(cr, nrm):
            k = (Z.real > x0-m) & (Z.real < x1+m) & (Z.imag > y0-m) & (Z.imag < y1+m)
            if k.any(): any_ = True; mn = [min(mn[0], abs(N.real[k]).min()), min(mn[1], abs(N.imag[k]).min())]
        ax = 0 if mn[1] >= mn[0] else 1        # slice at constant coordinate ax, integrate across the other
        if max(mn) < .35 and dep < 7:
            xm, ym = (x0+x1)/2, (y0+y1)/2
            for a, b, e, f in ((x0, xm, y0, ym), (xm, x1, y0, ym), (x0, xm, ym, y1), (xm, x1, ym, y1)): cell(a, b, e, f, dep+1)
            return
        A, B, C, D = (x0, x1, y0, y1) if ax == 0 else (y0, y1, x0, x1)
        br = [A, B]
        for c in curves:
            for v in (C, D):
                q = crossings(c, 1-ax, v); br += list(q[(q > A) & (q < B)])
        br = np.unique(br)
        for a, b in zip(br[:-1], br[1:]):
            if b-a < 1e-14: continue
            for u, wu in zip(a+(b-a)*gc, (b-a)*wc):
                q = np.concatenate([crossings(c, ax, u) for c in curves]); q = np.r_[C, np.sort(q[(q > C) & (q < D)]), D]
                for e, f in zip(q[:-1], q[1:]):
                    if f-e < 1e-16: continue
                    m = (e+f)/2; r = region(*((u, m) if ax == 0 else (m, u))); v = e+(f-e)*gc; W = wu*(f-e)*wc
                    pts[r].append(np.c_[np.full(ngc, u), v, W] if ax == 0 else np.c_[v, np.full(ngc, u), W])
    ij = [(i, j) for i in range(len(XL)-1) for j in range(len(YL)-1) if (i, j) not in touched]
    I = np.array([a for a, _ in ij]); Jn = np.array([b for _, b in ij]); cx = np.c_[(XL[I]+XL[I+1])/2, (YL[Jn]+YL[Jn+1])/2]
    reg = np.zeros(len(ij), int)
    for q, c in enumerate(curves): reg[c.inside(cx)] = q+1
    hx = (XL[I+1]-XL[I])[:, None, None]; hy = (YL[Jn+1]-YL[Jn])[:, None, None]
    x = XL[I][:, None, None]+hx*g[None, :, None]+0*g[None, None]; y = YL[Jn][:, None, None]+hy*g[None, None]+0*g[None, :, None]; ww = hx*hy*w[None, :, None]*w[None, None]
    for r in pts:
        k = reg == r; pts[r].append(np.c_[x[k].ravel(), y[k].ravel(), ww[k].ravel()])
    for (i, j) in touched: cell(XL[i], XL[i+1], YL[j], YL[j+1], 0)
    return {r: np.concatenate(p) for r, p in pts.items()}
# ---------- the space
def vel_psi(p): f, x, y, xx, xy, yy = p.a; return [y, -x, xy, yy, -xx, -xy]
class Space:
    """form 'A': surfaces are walls; 'T': one stream function through the surface + W grad(phi); 'V': the same + W times a vector"""
    def __init__(s, n, curves, comp, form="A", lift="gen", q=True, slope=True, mfac=1., pflat=False, phi=True, nokink=False, bad=False):
        s.n = n; s.cv = curves; s.comp = comp; s.form = form; s.lift = lift; s.S = Sp1(n); s.slope = slope; s.N1 = (n+3)**2; s.q = q and len(curves) == 2
        s.bad = bad; s.nokink = nokink; s.pflat = pflat; s.phi = phi; s.M = MFIX or [max(2, int(np.floor(mfac*c.len*n/4))) for c in curves]
        if s.q: s.qd = [s.qdata(b) for b in range(2)]
    def pair(s, X):
        """stream function of a source in body 1 and a sink in body 2 (total one), cut on the segment between the centres"""
        c1, c2 = s.cv[0].cen, s.cv[1].cen; e = (c2-c1)/abs(c2-c1); r = J(*[np.zeros(len(X))]*6); sg = 1
        a, b, c = lin(X, 1, 0, -c1.real), lin(X, 0, 1, -c1.imag), None
        a1 = a*e.real+b*e.imag; b1 = b*e.real-a*e.imag; a2 = a1+(-abs(c2-c1))
        def ang(p, q):
            r2 = p.a[0]**2+q.a[0]**2; P, Q = p.a[0], q.a[0]; px, py, qx, qy = p.a[1], p.a[2], q.a[1], q.a[2]
            fP, fQ = -Q/r2, P/r2; fPP, fPQ = 2*P*Q/r2**2, (Q*Q-P*P)/r2**2
            H = lambda ux, vx, uy, vy: fPP*ux*uy+fPQ*(ux*vy+vx*uy)-fPP*vx*vy
            return J(np.arctan2(Q, P), fP*px+fQ*qx, fP*py+fQ*qy, H(px, qx, px, qx), H(px, qx, py, qy), H(py, qy, py, qy))
        A, B = ang(a1, b1), ang(a2, b1)       # A cuts behind body 1 at angle pi, so does B, difference cuts between
        psi = (A-B)*(1/(2*np.pi)); return psi
    def segdist(s, X):
        c1, c2 = s.cv[0].cen, s.cv[1].cen; L = abs(c2-c1); e = (c2-c1)/L; a = lin(X, 1, 0, -c1.real); b = lin(X, 0, 1, -c1.imag)
        p = a*e.real+b*e.imag; q = b*e.real-a*e.imag; u = p.a[0]
        lo, hi = u < 0, u > L; p2 = p+(-L); pp = J(*[np.where(lo, i, np.where(hi, j, 0)) for i, j in zip(p.a, p2.a)])
        return (pp*pp+q*q)
    def qdata(s, b):
        """what the lift inside body b must add to the uniform source so that the pair's velocity is met on the surface"""
        c = s.cv[b]; t = np.arange(512)*2*np.pi/512; z = c.z(t); d = c.z(t, 1); X = np.c_[z.real, z.imag]; sg = 1-2*b
        p = s.pair(X); u, v = p.a[2]-sg*(z-c.cen).real/(2*c.area), -p.a[1]-sg*(z-c.cen).imag/(2*c.area)
        sp_ = abs(d); gt = -v*d.real+u*d.imag; h = (-v*d.imag-u*d.real)/sp_
        F = np.fft.rfft(gt)/512; Hh = np.fft.rfft(h)/512; m = np.arange(len(F)); G = np.r_[0, F[1:]/(1j*m[1:])]; K = 80
        return G[:K], Hh[:K], abs(F[0])
    def names(s):
        """layout of unknowns: blocks (name, size)"""
        b = [("out", s.N1)]
        for i, c in enumerate(s.cv):
            if s.form == "A": b += [(f"in{i}", s.N1), (f"g{i}", 2*s.M[i]+1), (f"h{i}", 2*s.M[i]+1)]
            if s.comp[i]: b += [(f"p{i}", s.N1)]+([(f"p2{i}", s.N1)] if s.form == "V" else [])
        return b+([("q", 1)] if s.q else [])
    def curve_lift(s, i, X, inside, extra=None):
        c = s.cv[i]; M = s.M[i]
        if s.lift == "disc" and c.disc: return disc_lift(c, X, M, inside)
        return kernel_lift(c, X, lambda t: (modes(t, M), modes(t, M, 1), modes(t, M)))
    def fields(s, r, X):
        """list of (block, column indices or None, six arrays u v ux uy vx vy)"""
        out = []; S = s.S; ix, B = spl2(S, X); I, Jx = ix//(s.n+3), ix % (s.n+3)
        clamped = (I > 1) & (I < s.n+1) & (Jx > 1) & (Jx < s.n+1)
        wal = [lin(X, 1, 0, 0), lin(X, -1, 0, 1), lin(X, 0, 1, 0), lin(X, 0, -1, 1)]
        iv = lambda L: sum([(d*d).pw(-1) for d in L[1:]], (L[0]*L[0]).pw(-1))
        clampw = lambda f: [np.where(clamped, a, 0) for a in f]
        if s.form != "A":
            out.append(("out", ix, clampw(vel_psi(B))))
            if s.q:
                c = s.cv; psi = s.pair(X); dd = []
                for i in range(2): x0, y0, R = c[i].disc; x, y = lin(X, 1, 0, -x0), lin(X, 0, 1, -y0); dd.append((x*x+y*y+(-R*R))*(1/(2*R)))
                if r: # inside: uniform source, plus the other body's point source
                    sg = 3-2*r; z = c[r-1].cen; u0 = [sg*(X[:, 0]-z.real)/(2*c[r-1].area), sg*(X[:, 1]-z.imag)/(2*c[r-1].area), np.full(len(X), sg/(2*c[r-1].area)), 0*X[:, 0], 0*X[:, 0], np.full(len(X), sg/(2*c[r-1].area))]
                    z = c[2-r].cen; x, y = X[:, 0]-z.real, X[:, 1]-z.imag; r2 = x*x+y*y; f = -sg/(2*np.pi)
                    o = [f*x/r2, f*y/r2, f*(y*y-x*x)/r2**2, -2*f*x*y/r2**2, -2*f*x*y/r2**2, f*(x*x-y*y)/r2**2]
                    out.append(("q", None, [(a+b)[:, None] for a, b in zip(u0, o)]))
                else: out.append(("q", None, vel_psi((s.qblend(X, dd, wal)*psi).ex())))
            if r and s.comp[r-1]:
                d = s.dist(r-1, X); W = d.ex(); g = B.a
                w, wx, wy = W.a[:3]; Z = 0*g[0]
                if s.form == "T": out.append((f"p{r-1}", ix, s.gradphi(W, B)))
                else:
                    f = W*B; out.append((f"p{r-1}", ix, [f.a[0], Z, f.a[1], f.a[2], Z, Z])); out.append((f"p2{r-1}", ix, [Z, f.a[0], Z, Z, f.a[1], f.a[2]]))
            return out
        if r == 0:
            L = [s.curve_lift(i, X, False) for i in range(len(s.cv))]; ds = [l[0] for l in L]
            for i in range(len(ds)):
                rest = iv(wal+[d for k, d in enumerate(ds) if k != i]).pw(-.5); t = (ds[i]*(ds[i]+rest).pw(-1))
                t2 = t*t; bV = (t2*(-3)+t2*t*2+1).ex(); o = -t+1; bH = (o*o).ex()
                out += [(f"g{i}", None, vel_psi(bV*L[i][1])), (f"h{i}", None, vel_psi(bH*L[i][2]))]
            W2 = iv(ds).pw(-1).ex(); out.append(("out", ix, clampw(vel_psi(W2*B))))
            if s.q:
                if s.nokink:      # pair minus the walls' own lift of its value and slope: nothing is cut on the segment
                    dw, V, H = box_lift(X, s.pair); t = dw*(dw+iv(ds).pw(-.5)).pw(-1); t2 = t*t; o = -t+1; Pq = s.pair(X)-(t2*(-3)+t2*t*2+1)*V-o*o*H
                else: Pq = s.qblend(X, ds, wal)*s.pair(X)
                out.append(("q", None, vel_psi(Pq.ex())))
            return out
        i = r-1; M = s.M[i]; c = s.cv[i]
        if s.lift == "disc" and c.disc: d, V, H = disc_lift(c, X, M, True); V = J(*V.a)
        else:
            d, V, H = s.curve_lift(i, X, True)
        if s.bad: H = -H
        out += [(f"g{i}", None, vel_psi(V)), (f"h{i}", None, vel_psi(H)), (f"in{i}", ix, vel_psi((d*d).ex()*B))]
        if s.comp[i]: out.append((f"p{i}", ix, s.gradphi(d.ex(), B)))
        if s.q:
            G, Hh, _ = s.qd[i]; m = np.arange(len(G))
            def data(t):
                e = np.exp(1j*t[..., None]*m); f = lambda c_: (2*(e@c_).real-c_[0].real)[..., None]
                return f(G), f(G*1j*m), f(Hh)
            _, V, H = kernel_lift(c, X, data); u = vel_psi(V+H); sg = (1-2*i)/(2*c.area)
            u[0] = u[0]+sg*(X[:, :1]-c.cen.real); u[1] = u[1]+sg*(X[:, 1:2]-c.cen.imag); u[2] = u[2]+sg; u[5] = u[5]+sg
            out.append(("q", None, u))
        return out
    def qblend(s, X, ds, wal):
        iv = lambda L: sum([(d*d).pw(-1) for d in L[1:]], (L[0]*L[0]).pw(-1))
        sg = s.segdist(X); sg.a = (np.maximum(sg.a[0], 1e-30),)+tuple(sg.a[1:])
        e = sg.pw(-1) if not s.pflat else sg.pw(-2)*(.1**2)
        if s.pflat == "E":       # the builder's own code: sum of the distances to the two centres minus their distance (square of the distance at the segment)
            c1, c2 = s.cv[0].cen, s.cv[1].cen; D_ = lambda c: (lambda a, b: (a*a+b*b).pw(.5))(lin(X, 1, 0, -c.real), lin(X, 0, 1, -c.imag))
            q = D_(c1)+D_(c2)+(-abs(c2-c1)); q.a = (np.maximum(q.a[0], 1e-15),)+tuple(q.a[1:]); e = q.pw(-2)
        wb = (iv(ds)+e).pw(-.5); ww = iv(wal).pw(-.5); t = wb*(wb+ww).pw(-1); t2 = t*t; return t2*(-3)+t2*t*2+1
    def dist(s, i, X):
        c = s.cv[i]
        if c.disc:
            x0, y0, R = c.disc; x, y = lin(X, 1, 0, -x0), lin(X, 0, 1, -y0); return (x*x+y*y+(-R*R))*(-1/(2*R))
        return kernel_lift(c, X, lambda t: (0*t[..., None],)*3)[0]
    def gradphi(s, W, B):
        w, wx, wy = W.a[:3]; f, x, y, xx, xy, yy = B.a
        return [w*x, w*y, wx*x+w*xx, wy*x+w*xy, wx*y+w*xy, wy*y+w*yy]
def assemble(sc, Q, mu, stiff, rdt, force=None, pin=None, uold=None, ch=6000, ret=False):
    """mu, stiff per region; rdt = density over step; force(X) body force; pin[r] inner pressure; uold(r, X) old velocity"""
    bl = sc.names(); off = {}; o = 0
    for nme, k in bl: off[nme] = o; o += k
    A = np.zeros((o, o)); b = np.zeros(o)
    for r, P in Q.items():
        for a in range(0, len(P), ch):
            X, w = P[a:a+ch, :2], P[a:a+ch, 2]; F = sc.fields(r, X); nq = len(X); sq = np.sqrt(w)
            rows = [(0, np.sqrt(rdt)), (1, np.sqrt(rdt)), (2, np.sqrt(2*mu[r])), (5, np.sqrt(2*mu[r]))]
            SS = []; DD = []; di = []
            f = np.zeros((nq, 2)) if force is None else force(X, r)
            if uold is not None: f = f+rdt*uold(r, X)
            for nme, ix, u in F:
                th = u[2]+u[5] if nme[0] in "pq" else None
                R = [u[k]*(c*sq[:, None]) for k, c in rows]+[(u[3]+u[4])*(np.sqrt(mu[r])*sq[:, None])]
                R.append(th*(np.sqrt(stiff[r])*sq[:, None]) if th is not None and r else 0*u[0])
                R = np.concatenate(R); l = u[0]*(f[:, :1]*w[:, None])+u[1]*(f[:, 1:]*w[:, None])
                if pin is not None and pin[r] is not None and th is not None: l = l+th*(np.broadcast_to(pin[r](X) if callable(pin[r]) else pin[r], (nq,))*w)[:, None]
                if ix is None: DD.append(R); di.append(off[nme]+np.arange(R.shape[1])); b[di[-1]] += l.sum(0)
                else:
                    np.add.at(b, off[nme]+ix, l); I6 = np.tile(ix, (6, 1))+off[nme]
                    SS.append(sp.csr_matrix((R.ravel(), I6.ravel(), np.arange(0, R.size+1, 16)), (6*nq, o)))
            S = SS[0]
            for q in SS[1:]: S = S+q
            K = (S.T@S).tocoo(); A[K.row, K.col] += K.data
            if DD: D = np.concatenate(DD, 1); d = np.concatenate(di); C = S.T@D; A[:, d] += C; A[d, :] += C.T; A[np.ix_(d, d)] += D.T@D
    dg = np.sqrt(np.diag(A)); keep = dg > 1e-150
    # constants with no motion: phi's constant a region (outside constants of the stream function are clamped)
    return A, b, dg, keep, off, dict(bl)
def solve(A, b, dg, keep, eig=False):
    k = np.nonzero(keep)[0]; d = dg[k]; M = A[np.ix_(k, k)]/d[:, None]/d[None]; rhs = b[k]/d
    res = {}
    if eig: e = np.linalg.eigvalsh(M); res["eig"] = e
    try: c = sl.cho_factor(M, lower=True); x = sl.cho_solve(c, rhs); res["chol"] = 1
    except np.linalg.LinAlgError: x = np.linalg.lstsq(M, rhs, rcond=1e-15)[0]; res["chol"] = 0
    r = rhs-M@x
    if res["chol"]: x = x+sl.cho_solve(c, r); r = rhs-M@x
    y = np.zeros(len(b)); y[k] = x/d; res["res"] = float(abs(r).max()/abs(rhs).max()); return y, res
def evalu(sc, y, r, X):
    bl = sc.names(); off = {}; o = 0
    for nme, k in bl: off[nme] = o; o += k
    U = np.zeros((6, len(X)))
    for a in range(0, len(X), 6000):
        for nme, ix, u in sc.fields(r, X[a:a+6000]):
            c = y[off[nme]+ix] if ix is not None else y[off[nme]:off[nme]+u[0].shape[1]][None]
            for k in range(6): U[k, a:a+6000] += (u[k]*c).sum(1)
    return U

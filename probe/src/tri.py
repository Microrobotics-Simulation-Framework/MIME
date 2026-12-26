"""2-D flow with moving ellipses on a fixed lattice: triangle transport (FP) and a skew-transport control."""
import numpy as np, numba as nb, scipy.sparse as sp, time
from numba import njit
try:
    import pypardiso
    HAVE = True
except Exception:
    HAVE = False
import scipy.sparse.linalg as spl
MV = 170
# ---- triangle rules -------------------------------------------------------------------------------
def _r7():
    s = 15 ** .5; a = (6 - s) / 21; b = (6 + s) / 21; wa = (155 - s) / 1200; wb = (155 + s) / 1200
    P = [(1/3, 1/3, 1/3)]; W = [9/40]
    for q, w in ((a, wa), (b, wb)):
        for k in range(3):
            l = [q] * 3; l[k] = 1 - 2 * q; P.append(tuple(l)); W.append(w)
    return np.array(P), np.array(W)
def _r12():
    P = []; W = []
    for q, w in ((0.063089014491502, 0.050844906370207), (0.249286745170910, 0.116786275726379)):
        for k in range(3):
            l = [q] * 3; l[k] = 1 - 2 * q; P.append(tuple(l)); W.append(w)
    a, b = 0.310352451033785, 0.053145049844816; c = 1 - a - b
    import itertools
    for l in itertools.permutations((a, b, c)): P.append(l); W.append(0.082851075618374)
    W = np.array(W); return np.array(P), W / W.sum()
P7, W7 = _r7(); P12, W12 = _r12()
def _duffy(n):
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2
    P = []; W = []
    for i in range(n):
        for j in range(n):
            u = x[i]; v = x[j] * (1 - u); P.append((1 - u - v, u, v)); W.append(2 * w[i] * w[j] * (1 - u))
    return np.array(P), np.array(W)
G4x, G4w = np.polynomial.legendre.leggauss(5); G4x = (G4x + 1) / 2; G4w = G4w / 2

# ---- geometry -------------------------------------------------------------------------------------
@njit
def clip(P, n, a, b, c, sgn, Q):
    """keep sgn*(a x + b y - c) <= 0"""
    m = 0
    if n < 3: return 0
    s0 = sgn * (a * P[n-1, 0] + b * P[n-1, 1] - c)
    for i in range(n):
        s1 = sgn * (a * P[i, 0] + b * P[i, 1] - c); j = i - 1 if i > 0 else n - 1
        if (s0 < 0 and s1 > 0) or (s0 > 0 and s1 < 0):
            t = s0 / (s0 - s1)
            for k in range(4): Q[m, k] = P[j, k] + t * (P[i, k] - P[j, k])
            m += 1
        if s1 <= 0:
            for k in range(4): Q[m, k] = P[i, k]
            m += 1
        s0 = s1
    return m
@njit
def parea(P, n):
    a = 0.
    for i in range(1, n - 1):
        a += (P[i, 2]-P[0, 2])*(P[i+1, 3]-P[0, 3]) - (P[i+1, 2]-P[0, 2])*(P[i, 3]-P[0, 3])
    return .5 * a
@njit
def wedge(A, B):
    """root, tip place along the axis (centre of mass at 0), tip half thickness"""
    l = -1.4*A; r = .05; c = l*(1+2*r)/(3*(1+r)); return -c, l-c, -r*B
@njit
def side(k, A, B, NS):
    """ends of side k of the outline: polygon of an ellipse, or a box if A < 0 (half-width -A)"""
    if B < 0:  # tapered body: length .7*2|A| about its centre of mass, half thickness |B| at the root, .05|B| at the tip
        x0, x1, t = wedge(A, B); sx = (x0, x0, x1, x1, x0); sy = (-B, B, -t, t, -B); return sx[k], sy[k], sx[k+1], sy[k+1]
    if A < 0:
        sx = (-A, A, A, -A, -A); sy = (B, B, -B, -B, B); return sx[k], sy[k], sx[k+1], sy[k+1]
    t0 = 2*np.pi*k/NS; t1 = 2*np.pi*(k+1)/NS
    return A*np.cos(t0), B*np.sin(t0), A*np.cos(t1), B*np.sin(t1)
@njit
def bodycut(P, n, bod, NS, sx, sy, ib, OUT, no, nout):
    """cut polygon by body ib (polygon of NS sides, image shift sx, sy). Outside convex parts go to OUT; the inside rest stays in P. Returns nout, n."""
    xc = bod[ib, 0] + sx; yc = bod[ib, 1] + sy; th = bod[ib, 2]; A = bod[ib, 3]; B = bod[ib, 4]
    r = max(A, B) if A > 0 else np.sqrt(A*A+B*B); x0 = P[:n, 0].min(); x1 = P[:n, 0].max(); y0 = P[:n, 1].min(); y1 = P[:n, 1].max()
    if x0 > xc + r or x1 < xc - r or y0 > yc + r or y1 < yc - r:
        OUT[nout, :n] = P[:n]; no[nout] = n; return nout + 1, 0
    ct = np.cos(th); st = np.sin(th); Q = np.empty((MV, 4))
    for k in range(NS if A > 0 else 4):
        u0, v0, u1, v1 = side(k, A, B, NS)
        X0 = ct*u0 - st*v0; Y0 = st*u0 + ct*v0; X1 = ct*u1 - st*v1; Y1 = st*u1 + ct*v1
        a = Y1 - Y0; b = -(X1 - X0); q = np.sqrt(a*a + b*b); a /= q; b /= q; c = a*(xc + X0) + b*(yc + Y0)
        mx = -1e300; mn = 1e300
        for i in range(n):
            s = a*P[i, 0] + b*P[i, 1] - c
            if s > mx: mx = s
            if s < mn: mn = s
        if mx <= 0: continue
        if mn >= 0:
            OUT[nout, :n] = P[:n]; no[nout] = n; return nout + 1, 0
        m = clip(P, n, a, b, c, -1., Q)
        if m >= 3 and nout < OUT.shape[0] - 1:
            OUT[nout, :m] = Q[:m]; no[nout] = m; nout += 1
        m = clip(P, n, a, b, c, 1., Q); P[:m] = Q[:m]; n = m
        if n < 3: return nout, 0
    return nout, n
@njit
def shift(x, xc, L, per):
    return np.floor((x - xc) / L + .5) * L if per else 0.
@njit
def evbody(x, y, bod, ib, sx, sy, hw):
    """weight w, its gradient, arm rx, ry"""
    rx = x - bod[ib, 0] - sx; ry = y - bod[ib, 1] - sy; th = bod[ib, 2]; A = bod[ib, 3]; B = bod[ib, 4]; D = bod[ib, 5]
    ct = np.cos(th); st = np.sin(th); u = ct*rx + st*ry; v = -st*rx + ct*ry
    if B < 0:
        best = 1e300; pu = 0.; pv = 0.; ins = True
        for k in range(4):
            a0, b0, a1, b1 = side(k, A, B, 4); ex = a1-a0; ey = b1-b0; z = min(1., max(0., ((u-a0)*ex+(v-b0)*ey)/(ex*ex+ey*ey))); cu = a0+z*ex; cv = b0+z*ey; g = (u-cu)**2+(v-cv)**2
            if ey*(u-a0)-ex*(v-b0) > 0: ins = False
            if g < best: best = g; pu = cu; pv = cv
        du = u-pu; dv = v-pv; d = 0. if ins else np.sqrt(best)
    elif A < 0:
        du = max(abs(u)+A, 0.); dv = max(abs(v)-B, 0.); d = np.sqrt(du*du+dv*dv); s = 1.; q = 1.
    else: q = np.sqrt(u*u/(A*A) + v*v/(B*B)); s = min(A, B); d = s*(q - 1)
    if d <= 0: return 0., 0., 0., rx, ry
    if d >= D: return 1., 0., 0., rx, ry
    e = 1 - (d/D)**2; ch = e**3; dch = -6*d/(D*D)*e*e; den = d + hw*ch
    w = d/den; dw = (hw*ch - d*hw*dch)/(den*den)
    if B < 0: gu = du/d; gv = dv/d
    elif A < 0: gu = du/d*(1. if u > 0 else -1.); gv = dv/d*(1. if v > 0 else -1.)
    else: gu = s*u/(A*A)/q; gv = s*v/(B*B)/q
    return w, dw*(ct*gu - st*gv), dw*(st*gu + ct*gv), rx, ry
@njit
def q2(s, N, D):
    N[0] = (1-s)*(1-2*s); N[1] = 4*s*(1-s); N[2] = s*(2*s-1)
    D[0] = 4*s-3; D[1] = 4-8*s; D[2] = 4*s-1
@njit
def fields(x, y, i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, nx_, ny_, dx_, dy_):
    """local functions at a point of cell (i, j): scalars 0..8 (Q2 times weight), then per body the share and arms.
    F[k]; for body b: F[9+3b]=share, F[10+3b]=-share*ry, F[11+3b]=share*rx. Gradients FX, FY."""
    q2(x/h - i, nx_, dx_); q2(y/h - j, ny_, dy_)
    w = 1.; wx = 0.; wy = 0.; nbd = bod.shape[0]; cx = (i+.5)*h; cy = (j+.5)*h
    for b in range(nbd):
        sx = shift(cx, bod[b, 0], Lx, px); sy = shift(cy, bod[b, 1], Ly, py)
        wb, gx, gy, rx, ry = evbody(x, y, bod, b, sx, sy, hw)
        wx = wx*wb + w*gx; wy = wy*wb + w*gy; w *= wb; s = 1 - wb; k = 9 + 3*b
        F[k] = s; FX[k] = -gx; FY[k] = -gy
        F[k+1] = -s*ry; FX[k+1] = gx*ry; FY[k+1] = gy*ry - s
        F[k+2] = s*rx; FX[k+2] = -gx*rx + s; FY[k+2] = -gy*rx
    for a in range(3):
        for c in range(3):
            v = nx_[a]*ny_[c]; F[3*a+c] = w*v
            FX[3*a+c] = wx*v + w*dx_[a]/h*ny_[c]; FY[3*a+c] = wy*v + w*nx_[a]*dy_[c]/h
    return w

@njit
def mesh(nx, ny, h, m, bod, NS, Lx, Ly, px, py, cap):
    """triangles that follow the outline: m x m sub-cells a cell"""
    X = np.empty((cap, 3, 2)); C = np.empty((cap, 2), np.int64); nt = 0; hs = h/m; nbd = bod.shape[0]
    P = np.empty((MV, 4)); S1 = np.empty((400, MV, 4)); n1 = np.empty(400, np.int64); S2 = np.empty((400, MV, 4)); n2 = np.empty(400, np.int64)
    for i in range(nx):
        for j in range(ny):
            for a in range(m):
                for b in range(m):
                    x0 = i*h + a*hs; y0 = j*h + b*hs
                    k1 = 1; n1[0] = 4
                    for q in range(4):
                        ux = 1. if q in (1, 2) else 0.; uy = 1. if q >= 2 else 0.
                        S1[0, q, 0] = x0 + ux*hs; S1[0, q, 1] = y0 + uy*hs; S1[0, q, 2] = S1[0, q, 0]; S1[0, q, 3] = S1[0, q, 1]
                    for ib in range(nbd):
                        sx = shift((i+.5)*h, bod[ib, 0], Lx, px); sy = shift((j+.5)*h, bod[ib, 1], Ly, py); k2 = 0
                        for k in range(k1):
                            P[:n1[k]] = S1[k, :n1[k]]
                            k2, r = bodycut(P, n1[k], bod, NS, sx, sy, ib, S2, n2, k2)
                        for k in range(k2): S1[k, :n2[k]] = S2[k, :n2[k]]; n1[k] = n2[k]
                        k1 = k2
                    for k in range(k1):
                        o = (i + j + a + b) % 2 if n1[k] == 4 else 0
                        for q in range(1, n1[k]-1):
                            i0 = o; i1 = (q + o) % n1[k]; i2 = (q + 1 + o) % n1[k]
                            ax = S1[k, i1, 0]-S1[k, i0, 0]; ay = S1[k, i1, 1]-S1[k, i0, 1]; bx = S1[k, i2, 0]-S1[k, i0, 0]; by = S1[k, i2, 1]-S1[k, i0, 1]
                            if ax*by - ay*bx <= 1e-15*h*h: continue
                            for d in range(2): X[nt, 0, d] = S1[k, i0, d]; X[nt, 1, d] = S1[k, i1, d]; X[nt, 2, d] = S1[k, i2, d]
                            C[nt, 0] = i; C[nt, 1] = j; nt += 1
    return X[:nt].copy(), C[:nt].copy()

@njit
def linmap(X, C, h, bod, hw, Lx, Ly, px, py, U, V, nx, ny, RP, RW):
    """nearest linear velocity on each fresh triangle: nodal values P[t, a, comp]. U: node values (2nx+1.., comp)."""
    nt = X.shape[0]; P = np.zeros((nt, 3, 2)); nl = 9 + 3*bod.shape[0]
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    NX = U.shape[0]; NY = U.shape[1]
    for t in range(nt):
        i = C[t, 0]; j = C[t, 1]; r = np.zeros((3, 2))
        for q in range(RW.size):
            x = 0.; y = 0.
            for a in range(3): x += RP[q, a]*X[t, a, 0]; y += RP[q, a]*X[t, a, 1]
            fields(x, y, i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
            u = 0.; v = 0.
            for a in range(3):
                for c in range(3):
                    I = (2*i+a) % NX; J = (2*j+c) % NY; f = F[3*a+c]; u += f*U[I, J, 0]; v += f*U[I, J, 1]
            for b in range(bod.shape[0]):
                k = 9+3*b; u += F[k]*V[b, 0] + F[k+1]*V[b, 2]; v += F[k]*V[b, 1] + F[k+2]*V[b, 2]
            for a in range(3): r[a, 0] += RW[q]*RP[q, a]*u; r[a, 1] += RW[q]*RP[q, a]*v
        for d in range(2):
            s = r[0, d]+r[1, d]+r[2, d]
            for a in range(3): P[t, a, d] = 12*r[a, d] - 3*s
    return P

@njit
def flown(X, A0, nx, ny, h, bod, NS, hw, Lx, Ly, px, py, RP, RW, cap):
    """blocks int lambda_a F_k over flown triangle x cell, material measure"""
    nt = X.shape[0]; nl = 9 + 3*bod.shape[0]; nbd = bod.shape[0]
    T = np.empty(cap, np.int64); I = np.empty(cap, np.int64); J = np.empty(cap, np.int64); S = np.zeros((cap, 3, nl)); n = 0; lost = 0.
    P = np.empty((MV, 4)); R = np.empty((MV, 4)); Q = np.empty((MV, 4)); O = np.empty((400, MV, 4)); no = np.empty(400, np.int64); O2 = np.empty((400, MV, 4)); no2 = np.empty(400, np.int64)
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    for t in range(nt):
        for a in range(3):
            P[a, 0] = X[t, a, 0]; P[a, 1] = X[t, a, 1]; P[a, 2] = 1. if a == 1 else 0.; P[a, 3] = 1. if a == 2 else 0.
        j0 = int(np.floor(P[:3, 1].min()/h)); j1 = int(np.floor(P[:3, 1].max()/h)); got = 0.
        for j in range(j0, j1+1):
            if not py and (j < 0 or j >= ny): continue
            m = clip(P, 3, 0., 1., j*h, -1., R); m = clip(R, m, 0., 1., (j+1)*h, 1., Q)
            if m < 3: continue
            R[:m] = Q[:m]; mr = m
            i0 = int(np.floor(R[:m, 0].min()/h)); i1 = int(np.floor(R[:m, 0].max()/h))
            for i in range(i0, i1+1):
                if not px and (i < 0 or i >= nx): continue
                m = clip(R, mr, 1., 0., i*h, -1., Q)
                if m < 3: continue
                m = clip(Q, m, 1., 0., (i+1)*h, 1., O[0])
                if m < 3: continue
                k1 = 1; no[0] = m; kk = 0
                T[n] = t; I[n] = i % nx; J[n] = j % ny; S[n] = 0.
                # every body: outside parts and the inside rest both go on
                for ib in range(nbd):
                    sx = shift((i+.5)*h, bod[ib, 0], Lx, px); sy = shift((j+.5)*h, bod[ib, 1], Ly, py); k2 = 0
                    for k in range(k1):
                        k2, r = bodycut(O[k], no[k], bod, NS, sx, sy, ib, O2, no2, k2)
                        if r >= 3: O2[k2, :r] = O[k, :r]; no2[k2] = r; k2 += 1
                    for k in range(k2): O[k, :no2[k]] = O2[k, :no2[k]]; no[k] = no2[k]
                    k1 = k2
                for k in range(k1):
                    for q in range(1, no[k]-1):
                        ar = abs((O[k, q, 2]-O[k, 0, 2])*(O[k, q+1, 3]-O[k, 0, 3]) - (O[k, q+1, 2]-O[k, 0, 2])*(O[k, q, 3]-O[k, 0, 3]))
                        if ar == 0.: continue
                        kk += 1; got += ar
                        for z in range(RW.size):
                            x = RP[z, 0]*O[k, 0, 0]+RP[z, 1]*O[k, q, 0]+RP[z, 2]*O[k, q+1, 0]; y = RP[z, 0]*O[k, 0, 1]+RP[z, 1]*O[k, q, 1]+RP[z, 2]*O[k, q+1, 1]
                            l1 = RP[z, 0]*O[k, 0, 2]+RP[z, 1]*O[k, q, 2]+RP[z, 2]*O[k, q+1, 2]; l2 = RP[z, 0]*O[k, 0, 3]+RP[z, 1]*O[k, q, 3]+RP[z, 2]*O[k, q+1, 3]
                            fields(x, y, i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4); w = RW[z]*ar*A0[t]
                            for e in range(nl):
                                S[n, 0, e] += w*(1-l1-l2)*F[e]; S[n, 1, e] += w*l1*F[e]; S[n, 2, e] += w*l2*F[e]
                if kk > 0: n += 1
        lost += A0[t]*(1-got)
    return T[:n].copy(), I[:n].copy(), J[:n].copy(), S[:n].copy(), lost

@njit
def points(nx, ny, h, bod, NS, Lx, Ly, px, py, RP, RW, GX, GW, cap, both):
    """quadrature points of the fluid (pieces outside bodies). both=k: bodies k.. are extra cutters whose inside is kept"""
    cell = np.empty(cap, np.int64); x = np.empty(cap); y = np.empty(cap); w = np.empty(cap); n = 0; nbd = bod.shape[0]
    O = np.empty((600, MV, 4)); no = np.empty(600, np.int64); O2 = np.empty((600, MV, 4)); no2 = np.empty(600, np.int64)
    for i in range(nx):
        for j in range(ny):
            for q in range(4):
                O[0, q, 0] = (i + (1. if q in (1, 2) else 0.))*h; O[0, q, 1] = (j + (1. if q >= 2 else 0.))*h; O[0, q, 2] = O[0, q, 0]; O[0, q, 3] = O[0, q, 1]
            no[0] = 4; k1 = 1; cut = False
            for ib in range(nbd):
                sx = shift((i+.5)*h, bod[ib, 0], Lx, px); sy = shift((j+.5)*h, bod[ib, 1], Ly, py); k2 = 0
                for k in range(k1):
                    n0 = no[k]; k2, r = bodycut(O[k], n0, bod, NS, sx, sy, ib, O2, no2, k2)
                    if r >= 3:
                        cut = True
                        if ib >= both: O2[k2, :r] = O[k, :r]; no2[k2] = r; k2 += 1
                if k2 != 1: cut = True
                for k in range(k2): O[k, :no2[k]] = O2[k, :no2[k]]; no[k] = no2[k]
                k1 = k2
            if not cut:
                for a in range(GX.size):
                    for b in range(GX.size):
                        cell[n] = i*ny+j; x[n] = (i+GX[a])*h; y[n] = (j+GX[b])*h; w[n] = GW[a]*GW[b]*h*h; n += 1
                continue
            for k in range(k1):
                for q in range(1, no[k]-1):
                    ar = .5*((O[k, q, 0]-O[k, 0, 0])*(O[k, q+1, 1]-O[k, 0, 1]) - (O[k, q+1, 0]-O[k, 0, 0])*(O[k, q, 1]-O[k, 0, 1]))
                    if ar <= 0: continue
                    for z in range(RW.size):
                        cell[n] = i*ny+j; w[n] = RW[z]*ar
                        x[n] = RP[z, 0]*O[k, 0, 0]+RP[z, 1]*O[k, q, 0]+RP[z, 2]*O[k, q+1, 0]; y[n] = RP[z, 0]*O[k, 0, 1]+RP[z, 1]*O[k, q, 1]+RP[z, 2]*O[k, q+1, 1]; n += 1
    return cell[:n].copy(), x[:n].copy(), y[:n].copy(), w[:n].copy()

@njit
def forms(cell, x, y, w, nx, ny, h, bod, hw, Lx, Ly, px, py, U, V, dotr):
    """cell matrices: mass, strain, skew transport by the field (U, V), rows. Local order: x-comp 9, y-comp 9, bodies 3 each"""
    nc = nx*ny; nbd = bod.shape[0]; nl = 9+3*nbd; nd = 18+3*nbd
    M = np.zeros((nc, nd, nd)); K = np.zeros((nc, nd, nd)); N = np.zeros((nc, nd, nd)) if dotr else np.zeros((1, nd, nd)); B = np.zeros((nc, 3, nd)); ar = np.zeros(nc); cm = np.zeros((nc, 3))
    for q in range(w.size):
        c = cell[q]; ar[c] += w[q]; cm[c, 0] += w[q]*x[q]; cm[c, 1] += w[q]*y[q]
    for c in range(nc):
        if ar[c] > 0: cm[c, 0] /= ar[c]; cm[c, 1] /= ar[c]
    for q in range(w.size):
        c = cell[q]; cm[c, 2] += w[q]*((x[q]-cm[c, 0])**2+(y[q]-cm[c, 1])**2)
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    f = np.zeros((nd, 2)); g = np.zeros((nd, 4)); cg = np.zeros((nd, 2)); NX = U.shape[0]; NY = U.shape[1]
    for q in range(w.size):
        c = cell[q]; i = c//ny; j = c % ny
        fields(x[q], y[q], i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        for k in range(9):
            f[k, 0] = F[k]; f[9+k, 1] = F[k]; g[k, 0] = FX[k]; g[k, 1] = FY[k]; g[9+k, 2] = FX[k]; g[9+k, 3] = FY[k]
        for b in range(nbd):
            e = 9+3*b; k = 18+3*b
            f[k, 0] = F[e]; g[k, 0] = FX[e]; g[k, 1] = FY[e]; f[k+1, 1] = F[e]; g[k+1, 2] = FX[e]; g[k+1, 3] = FY[e]
            f[k+2, 0] = F[e+1]; f[k+2, 1] = F[e+2]; g[k+2, 0] = FX[e+1]; g[k+2, 1] = FY[e+1]; g[k+2, 2] = FX[e+2]; g[k+2, 3] = FY[e+2]
        s = np.sqrt(cm[c, 2]/ar[c]) if ar[c] > 0 else 1.; r1 = (x[q]-cm[c, 0])/s; r2 = (y[q]-cm[c, 1])/s
        if dotr:
            u = 0.; v = 0.
            for a in range(3):
                for d in range(3):
                    I = (2*i+a) % NX; J = (2*j+d) % NY; u += F[3*a+d]*U[I, J, 0]; v += F[3*a+d]*U[I, J, 1]
            for b in range(nbd):
                k = 9+3*b; u += F[k]*V[b, 0]+F[k+1]*V[b, 2]; v += F[k]*V[b, 1]+F[k+2]*V[b, 2]
            for a in range(nd): cg[a, 0] = u*g[a, 0]+v*g[a, 1]; cg[a, 1] = u*g[a, 2]+v*g[a, 3]
        for a in range(nd):
            dv = w[q]*(g[a, 0]+g[a, 3]); B[c, 0, a] += dv; B[c, 1, a] += dv*r1; B[c, 2, a] += dv*r2
            for b in range(nd):
                M[c, a, b] += w[q]*(f[a, 0]*f[b, 0]+f[a, 1]*f[b, 1])
                K[c, a, b] += w[q]*(2*g[a, 0]*g[b, 0]+2*g[a, 3]*g[b, 3]+(g[a, 1]+g[a, 2])*(g[b, 1]+g[b, 2]))
                if dotr: N[c, a, b] += .5*w[q]*(f[a, 0]*cg[b, 0]+f[a, 1]*cg[b, 1]-f[b, 0]*cg[a, 0]-f[b, 1]*cg[a, 1])
    return M, K, N, B, ar
@njit
def readload(cell, x, y, w, nx, ny, h, bn, bo, hw, Lx, Ly, px, py, U, V):
    """load of the old field (old pose bo) on the new functions (pose bn), over the whole box"""
    nbd = bn.shape[0]; nl = 9+3*nbd; NX = U.shape[0]; NY = U.shape[1]; R = np.zeros((NX, NY, 2)); RV = np.zeros((nbd, 3)); E = 0.
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    for q in range(w.size):
        i = cell[q]//ny; j = cell[q] % ny
        fields(x[q], y[q], i, j, h, Lx, Ly, px, py, bo, hw, F, FX, FY, a1, a2, a3, a4); u = 0.; v = 0.
        for a in range(3):
            for d in range(3):
                I = (2*i+a) % NX; J = (2*j+d) % NY; u += F[3*a+d]*U[I, J, 0]; v += F[3*a+d]*U[I, J, 1]
        for b in range(nbd):
            k = 9+3*b; u += F[k]*V[b, 0]+F[k+1]*V[b, 2]; v += F[k]*V[b, 1]+F[k+2]*V[b, 2]
        E += w[q]*(u*u+v*v)
        fields(x[q], y[q], i, j, h, Lx, Ly, px, py, bn, hw, F, FX, FY, a1, a2, a3, a4)
        for a in range(3):
            for d in range(3):
                I = (2*i+a) % NX; J = (2*j+d) % NY; R[I, J, 0] += w[q]*F[3*a+d]*u; R[I, J, 1] += w[q]*F[3*a+d]*v
        for b in range(nbd):
            k = 9+3*b; RV[b, 0] += w[q]*F[k]*u; RV[b, 1] += w[q]*F[k]*v; RV[b, 2] += w[q]*(F[k+1]*u+F[k+2]*v)
    return R, RV, E

# ---- the rig --------------------------------------------------------------------------------------
class Rig:
    def __init__(s, n, nu, bodies, rho, dt, per=(False, False), m=2, NS=128, share=.1, close='none', hold=None, wallU=(0., 0.), free=False, hwf=1., Lx=1., Ly=1., kick_lump=False):
        """bodies: rows x, y, angle, A, B, D(width of the lift). hold: per body list of 3, None = free, number = speed kept"""
        s.n = n; s.h = 1./n; s.nx = int(round(Lx*n)); s.ny = int(round(Ly*n)); s.nu = nu; s.b = np.array(bodies, float).reshape(-1, 6); s.nb = len(s.b)
        s.rho = np.broadcast_to(np.array(rho, float), (s.nb,)).copy(); s.dt = dt; s.px, s.py = per; s.Lx = Lx; s.Ly = Ly; s.m = m; s.NS = NS; s.share = share; s.close = close
        s.NX = 2*s.nx + (0 if s.px else 1); s.NY = 2*s.ny + (0 if s.py else 1); s.nu_n = s.NX*s.NY; s.nd = 2*s.nu_n + 3*s.nb; s.hw = hwf*s.h; s.free = free
        s.hold = hold if hold is not None else [[None]*3 for _ in range(s.nb)]; s.wallU = wallU; s.f = np.zeros((s.nb, 3))
        fx = np.zeros((s.NX, s.NY), bool)
        if not free:
            if not s.px: fx[[0, -1], :] = True
            if not s.py: fx[:, [0, -1]] = True
        fv = np.zeros((s.NX, s.NY, 2)); fv[..., 0] = wallU[0]; fv[..., 1] = wallU[1]
        s.wfix = np.concatenate([fx.ravel(), fx.ravel(), np.zeros(3*s.nb, bool)]); s.wval = np.concatenate([fv[..., 0].ravel(), fv[..., 1].ravel(), np.zeros(3*s.nb)])
        # polygon body mass
        P = s.NS; s.Mb = np.zeros((s.nb, 3))
        for b in range(s.nb):
            A, B = s.b[b, 3:5]; t = 2*np.pi*np.arange(P+1)/P; X = A*np.cos(t); Y = B*np.sin(t);
            if A < 0: X = np.array([-A, A, A, -A, -A]); Y = np.array([B, B, -B, -B, B])
            if B < 0: q = [side(k, A, B, 4) for k in (0, 1, 2, 3, 0)]; X = np.array([z[0] for z in q]); Y = np.array([z[1] for z in q])
            c = X[:-1]*Y[1:]-X[1:]*Y[:-1]
            a = c.sum()/2; I = (c*(X[:-1]**2+X[:-1]*X[1:]+X[1:]**2+Y[:-1]**2+Y[:-1]*Y[1:]+Y[1:]**2)).sum()/12; s.Mb[b] = s.rho[b]*np.array([a, a, I])
        s.area = s.Mb/s.rho[:, None]
        s.vk = False; s._vk = None; s.cons = None; s.u = np.zeros(s.nd); s.log = []; s.t = 0.; s.force = np.zeros((s.nb, 3)); s.cell = None
        ci, cj = np.meshgrid(np.arange(s.nx), np.arange(s.ny), indexing='ij'); s.cd = s.dofs(ci.ravel(), cj.ravel())
    def dofs(s, i, j):
        a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3)
        nd = ((2*i[:, None]+a) % s.NX)*s.NY + (2*j[:, None]+c) % s.NY
        bd = np.broadcast_to(2*s.nu_n+np.arange(3*s.nb), (len(i), 3*s.nb)); return np.hstack([nd, nd+s.nu_n, bd])
    def UV(s, u):
        k = s.nu_n; return np.stack([u[:k].reshape(s.NX, s.NY), u[k:2*k].reshape(s.NX, s.NY)], -1), u[2*k:].reshape(s.nb, 3)
    def par(s): return s.Lx, s.Ly, s.px, s.py
    def pts(s, bod, extra=None):
        bb = bod if extra is None else np.vstack([bod, extra])
        return points(s.nx, s.ny, s.h, bb, s.NS, *s.par(), P12, W12, G4x, G4w, s.nx*s.ny*25+400000, 0 if extra is not None else len(bod))
    def spm(s, A):
        d = s.cd; n = d.shape[1]; return sp.csr_matrix((A.ravel(), (np.repeat(d, n, 1).ravel(), np.tile(d, (1, n)).ravel())), (s.nd, s.nd))
    def build(s, bod, u=None):
        c, x, y, w = s.pts(bod); U, V = s.UV(s.u if u is None else u)
        M, K, N, B, ar = forms(c, x, y, w, s.nx, s.ny, s.h, bod, s.hw, *s.par(), U, V, u is not None)
        k = ar > 1e-11*s.h**2; s.minfrac = ar[k].min()/s.h**2; B = B[k]/np.sqrt(ar[k])[:, None, None]; d = s.cd[k]; nr = 3*k.sum()
        Bm = sp.csr_matrix((B.ravel(), (np.repeat(np.arange(nr), d.shape[1]), np.repeat(d, 3, 0).ravel())), (nr, s.nd))
        full = np.argmax(ar[k]); keep = np.ones(nr, bool)
        if not s.free: keep[3*full] = False
        Mb = sp.diags(np.concatenate([np.zeros(2*s.nu_n), s.Mb.ravel()]))
        return s.spm(M)+Mb, s.spm(K)*s.nu, (s.spm(N) if u is not None else None), Bm[np.flatnonzero(keep)]
    def fixed(s, extra=False):
        f = s.wfix.copy(); v = s.wval.copy(); k = 2*s.nu_n
        for b in range(s.nb):
            for d in range(3):
                q = s.hold[b][d]
                if q is not None: f[k+3*b+d] = True; v[k+3*b+d] = q(s.t+s.tc) if callable(q) else q
        return f, v
    def solve(s, A, B, r, fix, sym=True):
        f, v = fix; dg = A.diagonal(); act = (dg > 1e-26*dg.max()) & ~f; x = np.where(f, v, 0.); r0 = r - A@x
        ia = np.flatnonzero(act); D = 1/np.sqrt(dg[ia]); Aa = A[ia][:, ia]; S = sp.diags(D); As = (S@Aa@S).tocsr(); rs = D*r0[ia]
        if B is not None:
            Bx = -(B@x); Ba = (B[:, ia]@S).tocsr(); nn = np.sqrt(np.asarray(Ba.multiply(Ba).sum(1)).ravel()); ok = nn > 1e-14; Ba = sp.diags(1/nn[ok])@Ba[np.flatnonzero(ok)]; bx = Bx[ok]/nn[ok]
            KK = sp.bmat([[As, Ba.T], [Ba, sp.csr_matrix((len(bx), len(bx)))]], format='csr'); rr = np.concatenate([rs, bx])
        else: KK = As; rr = rs
        KK.sort_indices()
        nr = max(np.abs(rr).max(), 1e-300); s.res = 1.; S2 = None
        if HAVE:
            ps = pypardiso.PyPardisoSolver(mtype=-2 if sym else 11); ps.iparm[:] = 0; ps.iparm[0] = 1; ps.iparm[1] = 2 if sym else 0; ps.iparm[9] = 8 if sym else 13; ps.iparm[10] = 1; ps.iparm[12] = 1; ps.iparm[20] = 1
            if sym:
                T = sp.triu(KK).tocoo(); q = np.arange(KK.shape[0]); FF = sp.csr_matrix((np.concatenate([T.data, np.zeros(len(q))]), (np.concatenate([T.row, q]), np.concatenate([T.col, q]))), KK.shape)
            else: FF = KK
            FF.sort_indices(); ps.factorize(FF); S2 = lambda q: ps.solve(FF, q)
        def refine(sol, q, it=8):
            z = sol(q); g = q-KK@z; e = np.abs(g).max(); t = 1e-14*max(np.abs(q).max(), 1e-300)
            for _ in range(it):
                if not e > t: break
                z2 = z+sol(g); g2 = q-KK@z2; e2 = np.abs(g2).max()
                if not e2 < e: break
                z, g, e = z2, g2, e2
            return z, e
        if S2 is not None: z, e = refine(S2, rr); s.res = e/nr
        if not s.res < 1e-9:
            s.nfall = getattr(s, 'nfall', 0)+1; best = (s.res if s.res == s.res else 1e300, S2, z if S2 is not None else None)
            def p11(o):
                p2 = pypardiso.PyPardisoSolver(mtype=11); p2.iparm[:] = 0; p2.iparm[0] = 1; p2.iparm[1] = o; p2.iparm[9] = 13; p2.iparm[10] = 1; p2.iparm[12] = 1; p2.factorize(KK); s._more = getattr(s, '_more', [])+[p2]; return lambda q: p2.solve(KK, q)
            tries = ([lambda: p11(0), lambda: p11(2)] if HAVE else [])+[lambda: spl.splu(KK.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True)).solve, lambda: spl.splu(KK.tocsc()).solve]
            for tr in tries:
                S3 = tr(); z3, e3 = refine(S3, rr)
                if e3/nr < best[0]: best = (e3/nr, S3, z3)
                if best[0] < 1e-9: break
            s.res, S2, z = best
        sol = lambda q: refine(S2, q)[0]
        x[ia] = D*z[:len(ia)]
        lam = None
        if B is not None: lam = np.zeros(B.shape[0]); lam[ok] = z[len(ia):]/nn[ok]
        rea = A@x-r + (B.T@lam if B is not None else 0.)
        def proj(g):
            q = np.zeros(len(rr)); q[:len(ia)] = D*g[ia]; y = sol(q); o = np.zeros(s.nd); o[ia] = D*y[:len(ia)]; return o
        s.proj = proj
        if HAVE: s._free = ps
        return x, rea
    def done(s):
        if HAVE and getattr(s, '_free', None) is not None: s._free.free_memory(everything=True); s._free = None
        for p in getattr(s, '_more', []): p.free_memory(everything=True)
        s._more = []
    def G(s, X, A0, bod):
        T, I, J, S, lost = flown(X, A0, s.nx, s.ny, s.h, bod, s.NS, s.hw, *s.par(), P7, W7, len(X)*12+1000)
        nt = len(X); nq = len(T); a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3)
        nd = ((2*I[:, None]+a) % s.NX)*s.NY + (2*J[:, None]+c) % s.NY; rows = []; cols = []; vals = []
        for e in range(3):
            for comp in range(2):
                r = 6*T+2*e+comp
                rows.append(np.repeat(r, 9)); cols.append((nd+comp*s.nu_n).ravel()); vals.append(S[:, e, :9].ravel())
                for b in range(s.nb):
                    k = 2*s.nu_n+3*b
                    rows += [r, r]; cols += [np.full(nq, k+comp), np.full(nq, k+2)]; vals += [S[:, e, 9+3*b], S[:, e, 10+3*b+comp]]
        g = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (6*nt, s.nd)); g.sum_duplicates(); g.eliminate_zeros(); return g, lost
    def volkeep(s, X, P, A0):
        """flight velocity: the nearest field that is linear on each triangle, has zero divergence on each and no jump of its normal part:
        curl of a stream function, quadratic on the triangles. Periodic box without bodies only."""
        nt = len(X); N = s.nx*s.m; H = s.h/s.m
        if s._vk is None:
            nodes = np.concatenate([X, .5*(X[:, [0, 1, 2]]+X[:, [1, 2, 0]])], 1); q = np.rint(nodes/(H/2)).astype(int) % (2*N); idx = q[..., 0]*2*N+q[..., 1]
            d = 2*A0; g = np.stack([np.stack([X[:, (a+1) % 3, 1]-X[:, (a+2) % 3, 1], X[:, (a+2) % 3, 0]-X[:, (a+1) % 3, 0]], -1) for a in range(3)], 1)/d[:, None, None]  # grad of lambda_a
            R = []; C = []; W = []
            for c in range(3):  # value at corner c
                l = np.eye(3)[c]
                for a in range(3):
                    gr = (4*l[a]-1)*g[:, a]; b = (a+1) % 3; gm = 4*(l[a]*g[:, b]+l[b]*g[:, a])
                    for col, gg in ((idx[:, a], gr), (idx[:, 3+a], gm)):
                        R += [6*np.arange(nt)+2*c, 6*np.arange(nt)+2*c+1]; C += [col, col]; W += [gg[:, 1], -gg[:, 0]]
            Cm = sp.csr_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), (6*nt, 4*N*N))
            Mt = sp.kron(sp.diags(A0/12), sp.kron(np.eye(3)+1, np.eye(2)), format='csr'); A = (Cm.T@Mt@Cm).tocsc()[1:, 1:]
            s._vk = (Cm, Mt, spl.splu(A, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True)))
        Cm, Mt, lu = s._vk; mean = s.lin(A0, P).sum((0, 1))/A0.sum(); r = Cm.T@(Mt@(P-mean).reshape(-1))
        w = Cm@np.concatenate([[0.], lu.solve(r[1:])]); return w.reshape(-1, 3, 2)+mean
    @staticmethod
    def lin(A0, P):
        """mass of nodal linear fields; P (nt,3,2)"""
        return ((A0/12)[:, None, None]*(P+P.sum(1, keepdims=True)))
    def EP(s, A0, P, V): return .5*(P*s.lin(A0, P)).sum() + .5*(s.Mb*V*V).sum()
    def move(s, b, V, dt): c = b.copy(); c[:, :3] += dt*V; return c
    def step(s, rule='FP'):
        return s.fp() if rule == 'FP' else s.kdk() if rule == 'KDK' else s.today()
    def fp(s):
        dt = s.dt; U, V0 = s.UV(s.u); V0 = V0.copy()
        E0 = getattr(s, 'E1', None)
        X, C = mesh(s.nx, s.ny, s.h, s.m, s.b, s.NS, *s.par(), s.nx*s.ny*s.m**2*2+60000)
        A0 = .5*((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 1, 1]-X[:, 0, 1])*(X[:, 2, 0]-X[:, 0, 0]))
        P0 = linmap(X, C, s.h, s.b, s.hw, *s.par(), U, V0, s.nx, s.ny, P12, W12)
        Ep0 = s.EP(A0, P0, V0)
        W0 = s.volkeep(X, P0, A0) if s.vk else P0
        Xh = X + .5*dt*W0; bh = s.move(s.b, V0, .5*dt)
        g, lo1 = s.G(Xh, A0, bh)
        L = sp.kron(sp.diags(12/A0), sp.kron(np.eye(3)-.25, np.eye(2)), format='csr')  # inverse of the linear mass
        Mh = (g.T@(L@g)).tocsr() + sp.diags(np.concatenate([np.zeros(2*s.nu_n), s.Mb.ravel()]))
        _, K, _, B = s.build(bh); s.tc = .5*dt; k = 2*s.nu_n
        r = 2*(g.T@P0.reshape(-1)); r[k:] += 2*(s.Mb*V0).ravel() + dt*s.f.ravel(); A = 2*Mh + dt*(1-s.share)*K
        # functions seen by no triangle but by the strain keep a tiny mass so the system has a diagonal
        v, rea = s.solve(A, B, r, s.fixed()); s.done(); kr = s.res; imp = rea[k:].copy()
        Pv = (L@(g@v)).reshape(-1, 3, 2); P1 = 2*Pv-P0; Vh = v[k:].reshape(s.nb, 3); V1 = 2*Vh-V0; Dk = dt*(1-s.share)*(v@(K@v))
        Ep1 = s.EP(A0, P1, V1); W1 = (P1+W0-P0 if s.vk == 2 else s.volkeep(X, P1, A0)) if s.vk else P1; X1 = Xh + .5*dt*W1; b1 = s.move(bh, V1, .5*dt)
        det = ((X1[:, 1, 0]-X1[:, 0, 0])*(X1[:, 2, 1]-X1[:, 0, 1])-(X1[:, 1, 1]-X1[:, 0, 1])*(X1[:, 2, 0]-X1[:, 0, 0]))*.5/A0
        g1, lo2 = s.G(X1, A0, b1); r1 = g1.T@P1.reshape(-1); r1[k:] += (s.Mb*V1).ravel()
        M, K1, _, B1 = s.build(b1)
        if s.cons is not None:  # diagnostic: a uniform part is handed over by the new grid's own mass, so double cover cannot touch it
            c = s.cons[0]*s.unit(0, b1)+s.cons[1]*s.unit(1, b1); Pc = np.broadcast_to(np.array(s.cons), P1.shape)
            r1 = r1 - g1.T@Pc.reshape(-1) + (M@c); q = np.zeros(s.nd); q[k::3] = s.Mb[:, 0]*s.cons[0]; q[k+1::3] = s.Mb[:, 1]*s.cons[1]; r1 -= q
        s.tc = dt; fx = s.fixed(); u, rea = s.solve(M+dt*s.share*K1, B1, r1, fx); imp += rea[k:]; wk = float(rea@u)  # wk: work of walls and holders inside the reset
        mom0 = s.momP(A0, X, P0, V0, s.b); mom1 = s.momP(A0, X1, P1, V1, b1)
        Mu = M@u; E1 = .5*u@Mu; Dr = dt*s.share*(u@(K1@u)); Ep1 += wk; raw = (E1+Dr-Ep1)/max(Ep1, 1e-300); s.raw_plain = (E1-Ep1)/max(Ep1, 1e-300); scale = 1.
        if s.close != 'none':
            dirs = []
            for q in range(2 if s.px and s.py else 3):
                e = s.unit(q, b1); dirs.append(s.proj(M@e))
            Z = np.array(dirs); Gm = Z@(M@Z.T); cz = np.linalg.solve(Gm, Z@Mu); base = cz@Z; d = u-base  # d carries no momentum
            tgt = Ep1-Dr if s.close == 'at' else min(E1, Ep1-Dr)
            a_ = .5*d@(M@d); b_ = d@(M@base); c_ = .5*base@(M@base)-tgt; di = b_*b_-4*a_*c_
            if di >= 0 and a_ > 0: scale = (-b_+np.sqrt(di))/(2*a_)
            else: scale = np.nan if a_ > 0 else 1.
            if np.isfinite(scale): u = base+scale*d
        s.done(); s.keep = (g1, A0, M, K1, B1, dt*s.share); s.force = imp.reshape(s.nb, 3)/dt; s.b = b1; s.u = u; s.t += dt; E1c = .5*u@(M@u)
        s.log.append((s.t, Ep0, Ep1, E1, E1c, Dk, Dr, raw, s.raw_plain, scale, det.min(), (det <= 0).sum(), lo1, lo2, max(kr, s.res), s.minfrac, *(mom1-mom0)))
        return u
    def kick(s, X, A0, P0, V0, bod, tau, tc):
        """one midpoint solve in the pieces' own mass; returns 2 v - p0"""
        k = 2*s.nu_n; g, _ = s.G(X, A0, bod); L = sp.kron(sp.diags(12/A0), sp.kron(np.eye(3)-.25, np.eye(2)), format='csr')
        Mh = (g.T@(L@g)).tocsr()+sp.diags(np.concatenate([np.zeros(k), s.Mb.ravel()])); _, K, _, B = s.build(bod); s.tc = tc
        r = 2*(g.T@P0.reshape(-1)); r[k:] += 2*(s.Mb*V0).ravel(); v, _ = s.solve(2*Mh+tau*K, B, r, s.fixed()); s.done()
        return 2*(L@(g@v)).reshape(-1, 3, 2)-P0, 2*v[k:].reshape(s.nb, 3)-V0
    def kdk(s):
        """half kick, one whole flight from the fresh mesh, half kick, reset. s.vk: fly along the volume-keeping velocity"""
        dt = s.dt; U, V0 = s.UV(s.u); V0 = V0.copy(); k = 2*s.nu_n
        X, C = mesh(s.nx, s.ny, s.h, s.m, s.b, s.NS, *s.par(), s.nx*s.ny*s.m**2*2+60000)
        A0 = .5*((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 1, 1]-X[:, 0, 1])*(X[:, 2, 0]-X[:, 0, 0]))
        P0 = linmap(X, C, s.h, s.b, s.hw, *s.par(), U, V0, s.nx, s.ny, P12, W12); Ep0 = s.EP(A0, P0, V0); ta = .5*dt*(1-s.share)
        Pm, Vm = s.kick(X, A0, P0, V0, s.b, ta, .25*dt); X1 = X+dt*(s.volkeep(X, Pm, A0) if s.vk else Pm); b1 = s.move(s.b, Vm, dt)
        P1, V1 = s.kick(X1, A0, Pm, Vm, b1, ta, .75*dt); Ep1 = s.EP(A0, P1, V1)
        det = ((X1[:, 1, 0]-X1[:, 0, 0])*(X1[:, 2, 1]-X1[:, 0, 1])-(X1[:, 1, 1]-X1[:, 0, 1])*(X1[:, 2, 0]-X1[:, 0, 0]))*.5/A0
        g1, lo = s.G(X1, A0, b1); r1 = g1.T@P1.reshape(-1); r1[k:] += (s.Mb*V1).ravel(); M, K1, _, B1 = s.build(b1); s.tc = dt; u, _ = s.solve(M+dt*s.share*K1, B1, r1, s.fixed()); s.done()
        E1 = .5*u@(M@u); Dr = dt*s.share*(u@(K1@u)); raw = (E1+Dr-Ep1)/max(Ep1, 1e-300); s.b = b1; s.u = u; s.t += dt; s.keep = (g1, A0, M, K1, B1, dt*s.share)
        s.log.append((s.t, Ep0, Ep1, E1, E1, 0., Dr, raw, (E1-Ep1)/max(Ep1, 1e-300), 1., det.min(), (det <= 0).sum(), 0., lo, s.res, s.minfrac, 0., 0., 0.)); return u
    def unit(s, q, b):
        """space member equal to x-shift, y-shift, turn about 0 (walls apart)"""
        o = np.zeros(s.nd); k = s.nu_n
        X, Y = np.meshgrid(np.arange(s.NX)*s.h/2, np.arange(s.NY)*s.h/2, indexing='ij')
        if q == 0: o[:k] = 1; o[2*k::3] = 1
        if q == 1: o[k:2*k] = 1; o[2*k+1::3] = 1
        if q == 2:
            o[:k] = -Y.ravel(); o[k:2*k] = X.ravel()
            for c in range(s.nb): o[2*k+3*c:2*k+3*c+3] = -b[c, 1], b[c, 0], 1
        o[s.wfix] = 0; return o
    def momP(s, A0, X, P, V, b):
        W = s.lin(A0, P); m = W.sum((0, 1)); l = (X[..., 0]*W[..., 1]-X[..., 1]*W[..., 0]).sum()
        m = m+(s.Mb*V)[:, :2].sum(0); l += (s.Mb[:, 2]*V[:, 2]+s.Mb[:, 0]*(b[:, 0]*V[:, 1]-b[:, 1]*V[:, 0])).sum(); return np.array([m[0], m[1], l])
    def today(s):
        """skew transport at the old pose, then backward Euler at the new pose with the never-continued read"""
        dt = s.dt; k = 2*s.nu_n; M, K, N, _ = s.build(s.b, s.u); s.tc = 0.; f, v = s.fixed(); u0 = s.u
        E0 = .5*u0@(M@u0)
        w, rea = s.solve((M+.5*dt*N).tocsr(), None, M@u0-.5*dt*(N@u0), (f, v), False); s.done(); imp = rea[k:].copy()
        U, V = s.UV(w); b1 = s.move(s.b, V, dt); c, x, y, q = s.pts(b1, s.b); R, RV, _ = readload(c, x, y, q, s.nx, s.ny, s.h, b1, s.b, s.hw, *s.par(), U, V)
        r = np.concatenate([R[..., 0].ravel(), R[..., 1].ravel(), (RV+(s.Mb-s.area)*V+dt*s.f).ravel()])
        # new functions inside the new body are the body's own motion, so the body's fluid-density mass is in the load
        M1, K1, _, B1 = s.build(b1); s.tc = dt; u, rea = s.solve(M1+dt*K1, B1, r, s.fixed()); s.done(); imp += rea[k:]
        s.force = imp.reshape(s.nb, 3)/dt; s.b = b1; s.u = u; s.t += dt; E1 = .5*u@(M1@u)
        s.log.append((s.t, E0, .5*w@(M@w), E1, E1, 0., dt*(u@(K1@u)), 0., 0., 1., 1., 0, 0., 0., s.res, s.minfrac, 0., 0., 0.))
        return u
    def worst(s, it=12):
        """largest ratio over all fields: energy of a field as seen by the flown triangles / its own energy + 2 x the share's loss;
        with and without the loss. At most 1 means the reset cannot raise the energy, whatever the flow."""
        g, A0, M, K, B, tau = s.keep; L = sp.kron(sp.diags(12/A0), sp.kron(np.eye(3)-.25, np.eye(2)), format='csr'); k = 2*s.nu_n; mb = np.concatenate([np.zeros(k), s.Mb.ravel()]); out = []
        for c in (0., 2*tau):
            A = (M+c*K).tocsr(); x = np.random.default_rng(1).standard_normal(s.nd); s.tc = 0.; f = s.fixed(); f = (f[0], 0*f[1])
            x, _ = s.solve(A, B, A@x, f); q = 0.
            for _ in range(it):
                y = g.T@(L@(g@x))+mb*x; q = (x@y)/(x@(A@x)); x = s.proj(y); x /= np.sqrt(x@(A@x))
            s.done(); out.append(float(q))
        return out
    def start(s, V, bg=(0., 0.)):
        """fluid at uniform speed bg, bodies at V, then the nearest admissible field (rows, walls)"""
        M, K, _, B = s.build(s.b); o = bg[0]*s.unit(0, s.b)+bg[1]*s.unit(1, s.b); k = 2*s.nu_n; o[k:] = np.ravel(V)
        s.tc = 0.; s.start_solve = None
        f, v = s.fixed(); f = f.copy(); v = v.copy(); f[k:] = True; v[k:] = np.ravel(V)
        u, _ = s.solve(M+1e-9*K, B, M@o, (f, v)); s.done(); s.u = u
    @property
    def V(s): return s.u[2*s.nu_n:].reshape(s.nb, 3)
COL = 't Ep0 Ep1 E1 E1c Dk Dr raw rawplain scale detmin ninv lost1 lost2 res minfrac dmx dmy dL'.split()

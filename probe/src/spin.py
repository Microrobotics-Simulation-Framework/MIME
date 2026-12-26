"""triangle transport, arrival cover levelled for every scalar of the new grid by one Poisson-type solve on the new grid; the volume that
a cell's functions gain or lose is handed over at one velocity, the mean velocity of the pieces round that cell; the reset carries the
small symmetric matrix that makes the read of the pieces a contraction"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from numba import njit
import tri
from tri import Rig, clip, shift, evbody, fields, mesh, linmap, forms, parea, side, MV, COL

def _r16():
    P = [(1/3, 1/3, 1/3)]; W = [.144315607677787]
    for a, w in ((.459292588292723, .095091634267285), (.170569307751760, .103217370534718), (.050547228317031, .032458497623198)):
        for k in range(3):
            l = [a]*3; l[k] = 1-2*a; P.append(tuple(l)); W.append(w)
    import itertools
    a, b = .008394777409958, .263112829634638
    for l in itertools.permutations((a, b, 1-a-b)): P.append(l); W.append(.027230314174435)
    W = np.array(W); return np.array(P), W/W.sum()
P16, W16 = _r16()
def split(P, W, k):
    """the rule on k x k parts of the triangle"""
    pp = []; ww = []
    for i in range(k):
        for j in range(k-i):
            T = [np.array([[i, j], [i+1, j], [i, j+1]])/k]
            if i+j < k-1: T.append(np.array([[i+1, j+1], [i, j+1], [i+1, j]])/k)
            for v in T: pp.append(P@np.column_stack([1-v.sum(1), v])); ww.append(W/k**2)
    return np.concatenate(pp), np.concatenate(ww)

MP = 6000
@njit
def cutout(P, n, bod, NS, sx, sy, ib, OUT, no, nout, Q):
    """as tri.bodycut, with every write checked; returns -1 when the list is full"""
    xc = bod[ib, 0]+sx; yc = bod[ib, 1]+sy; th = bod[ib, 2]; A = bod[ib, 3]; B = bod[ib, 4]; r = max(A, B) if A > 0 else np.sqrt(A*A+B*B)
    if n < 3: return nout, 0
    if nout > OUT.shape[0]-3: return -1, 0
    if P[:n, 0].min() > xc+r or P[:n, 0].max() < xc-r or P[:n, 1].min() > yc+r or P[:n, 1].max() < yc-r:
        OUT[nout, :n] = P[:n]; no[nout] = n; return nout+1, 0
    ct = np.cos(th); st = np.sin(th)
    for k in range(NS if A > 0 else 4):
        u0, v0, u1, v1 = side(k, A, B, NS)
        X0 = ct*u0-st*v0; Y0 = st*u0+ct*v0; X1 = ct*u1-st*v1; Y1 = st*u1+ct*v1
        a = Y1-Y0; b = -(X1-X0); q = np.sqrt(a*a+b*b); a /= q; b /= q; c = a*(xc+X0)+b*(yc+Y0)
        mx = -1e300; mn = 1e300
        for i in range(n):
            s = a*P[i, 0]+b*P[i, 1]-c; mx = max(mx, s); mn = min(mn, s)
        if mx <= 0: continue
        if nout > OUT.shape[0]-3 or n > MV-3: return -1, 0
        if mn >= 0:
            OUT[nout, :n] = P[:n]; no[nout] = n; return nout+1, 0
        m = clip(P, n, a, b, c, -1., Q)
        if m >= 3: OUT[nout, :m] = Q[:m]; no[nout] = m; nout += 1
        m = clip(P, n, a, b, c, 1., Q); P[:m] = Q[:m]; n = m
        if n < 3: return nout, 0
    return nout, n
@njit
def more(A, n):
    B = np.zeros((2*n,)+A.shape[1:], A.dtype); B[:n] = A[:n]; return B

@njit
def carried(X, A0, nx, ny, h, bod, NS, hw, Lx, Ly, px, py, RP, RW, full):
    """pieces X cut by the lattice and the bodies: blocks S = int lambda_a F_k of every part; or, if full, the points themselves:
    cell, piece, mirror signs; x, y, weight, l1, l2"""
    nt = X.shape[0]; nbd = bod.shape[0]; nl = 9+3*nbd; cap = 8*nt+1000 if not full else 1
    T = np.zeros(cap, np.int64); I = np.zeros(cap, np.int64); J = np.zeros(cap, np.int64); S = np.zeros((cap, 3, nl)); n = 0; lost = 0.; nq = RW.size
    cq = 14*nt*nq+1000 if full else 1; qi = np.zeros((cq, 4), np.int32); qx = np.zeros((cq, 5)); m0 = 0
    P = np.zeros((MV, 4)); R = np.zeros((MV, 4)); Q = np.zeros((MV, 4)); QQ = np.zeros((MV, 4)); O = np.zeros((MP, MV, 4)); no = np.zeros(MP, np.int64); O2 = np.zeros((MP, MV, 4)); no2 = np.zeros(MP, np.int64)
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3); bad = 0
    for t in range(nt):
        for a in range(3):
            P[a, 0] = X[t, a, 0]; P[a, 1] = X[t, a, 1]; P[a, 2] = 1. if a == 1 else 0.; P[a, 3] = 1. if a == 2 else 0.
        if not (np.abs(P[:3, :2]).max() < 1e4): bad = 1; break
        j0 = int(np.floor(P[:3, 1].min()/h)); j1 = int(np.floor(P[:3, 1].max()/h)); got = 0.
        for j in range(j0, j1+1):
            if not py and (j < -1 or j > ny): continue
            jr = min(max(j, 0), ny-1) if not py else j
            m = clip(P, 3, 0., 1., j*h, -1., R); m = clip(R, m, 0., 1., (j+1)*h, 1., Q)
            if m < 3: continue
            R[:m] = Q[:m]; mr = m
            i0 = int(np.floor(R[:m, 0].min()/h)); i1 = int(np.floor(R[:m, 0].max()/h))
            for i in range(i0, i1+1):
                if not px and (i < -1 or i > nx): continue
                ir = min(max(i, 0), nx-1) if not px else i
                m = clip(R, mr, 1., 0., i*h, -1., Q)
                if m < 3: continue
                m = clip(Q, m, 1., 0., (i+1)*h, 1., O[0])
                if m < 3: continue
                if not full:
                    if n >= T.shape[0]: T = more(T, n); I = more(I, n); J = more(J, n); S = more(S, n)
                    T[n] = t; I[n] = ir % nx; J[n] = jr % ny
                k1 = 1; no[0] = m; kk = 0; c = (ir % nx)*ny+jr % ny
                for ib in range(nbd):
                    sx = shift((i+.5)*h, bod[ib, 0], Lx, px); sy = shift((j+.5)*h, bod[ib, 1], Ly, py); k2 = 0
                    for k in range(k1):
                        k2, r = cutout(O[k], no[k], bod, NS, sx, sy, ib, O2, no2, k2, QQ)
                        if k2 < 0: return T, I, J, S, lost, qi, qx, 2
                        if r >= 3: O2[k2, :r] = O[k, :r]; no2[k2] = r; k2 += 1
                    for k in range(k2): O[k, :no2[k]] = O2[k, :no2[k]]; no[k] = no2[k]
                    k1 = k2
                for k in range(k1):
                    for q in range(1, no[k]-1):
                        ar = abs((O[k, q, 2]-O[k, 0, 2])*(O[k, q+1, 3]-O[k, 0, 3])-(O[k, q+1, 2]-O[k, 0, 2])*(O[k, q, 3]-O[k, 0, 3]))
                        if ar == 0.: continue
                        kk += 1; got += ar
                        if full and m0+nq > qi.shape[0]: qi = more(qi, m0); qx = more(qx, m0)
                        for z in range(nq):
                            x = RP[z, 0]*O[k, 0, 0]+RP[z, 1]*O[k, q, 0]+RP[z, 2]*O[k, q+1, 0]; y = RP[z, 0]*O[k, 0, 1]+RP[z, 1]*O[k, q, 1]+RP[z, 2]*O[k, q+1, 1]
                            l1 = RP[z, 0]*O[k, 0, 2]+RP[z, 1]*O[k, q, 2]+RP[z, 2]*O[k, q+1, 2]; l2 = RP[z, 0]*O[k, 0, 3]+RP[z, 1]*O[k, q, 3]+RP[z, 2]*O[k, q+1, 3]
                            if ir != i: x = -x if i < 0 else 2*Lx-x   # past a wall: at its mirror place
                            if jr != j: y = -y if j < 0 else 2*Ly-y
                            w = RW[z]*ar*A0[t]
                            if full:
                                qi[m0, 0] = c; qi[m0, 1] = t; qi[m0, 2] = -1 if ir != i else 1; qi[m0, 3] = -1 if jr != j else 1; qx[m0, 0] = x-(i-ir % nx)*h if ir == i else x; qx[m0, 1] = y-(j-jr % ny)*h if jr == j else y; qx[m0, 2] = w; qx[m0, 3] = l1; qx[m0, 4] = l2; m0 += 1; continue
                            fields(x, y, ir, jr, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
                            for e in range(nl): S[n, 0, e] += w*(1-l1-l2)*F[e]; S[n, 1, e] += w*l1*F[e]; S[n, 2, e] += w*l2*F[e]
                if not full:
                    if kk > 0: n += 1
                    else: S[n] = 0.
        lost += A0[t]*(1-got)
    return T[:n].copy(), I[:n].copy(), J[:n].copy(), S[:n].copy(), lost, qi[:m0].copy(), qx[:m0].copy(), bad

@njit
def read(qi, qx, P1, Xh, nx, ny, h, bod, bodh, hw, Lx, Ly, px, py, U, V):
    """per cell: cover of each scalar, its load (two components), the pieces' momentum, the load of the kick's stress carried by the pieces"""
    nbd = bod.shape[0]; nl = 9+3*nbd; nd = 18+3*nbd; nc = nx*ny; mm = np.zeros((nc, nl)); L = np.zeros((nc, nl, 2)); pp = np.zeros((nc, 2)); Z = np.zeros((nc, nd)); NX = U.shape[0]; NY = U.shape[1]
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3); H = np.empty(nl); HX = np.empty(nl); HY = np.empty(nl)
    for q in range(len(qi)):
        c = qi[q, 0]; t = qi[q, 1]; w = qx[q, 2]; l1 = qx[q, 3]; l2 = qx[q, 4]; l0 = 1-l1-l2; fields(qx[q, 0], qx[q, 1], c//ny, c % ny, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        p0 = l0*P1[t, 0, 0]+l1*P1[t, 1, 0]+l2*P1[t, 2, 0]; p1 = l0*P1[t, 0, 1]+l1*P1[t, 1, 1]+l2*P1[t, 2, 1]; pp[c, 0] += w*p0; pp[c, 1] += w*p1
        for e in range(nl): g = w*F[e]; mm[c, e] += g; L[c, e, 0] += g*p0; L[c, e, 1] += g*p1; FX[e] *= qi[q, 2]; FY[e] *= qi[q, 3]
        xh = l0*Xh[t, 0, 0]+l1*Xh[t, 1, 0]+l2*Xh[t, 2, 0]; yh = l0*Xh[t, 0, 1]+l1*Xh[t, 1, 1]+l2*Xh[t, 2, 1]; ih = int(np.floor(xh/h)); jh = int(np.floor(yh/h))
        if not px: ih = min(max(ih, 0), nx-1)
        if not py: jh = min(max(jh, 0), ny-1)
        fields(xh, yh, ih, jh, h, Lx, Ly, px, py, bodh, hw, H, HX, HY, a1, a2, a3, a4); ux = 0.; uy = 0.; vx = 0.; vy = 0.
        for a in range(3):
            for b in range(3):
                ii = (2*ih+a) % NX; jj = (2*jh+b) % NY; e = 3*a+b
                ux += HX[e]*U[ii, jj, 0]; uy += HY[e]*U[ii, jj, 0]; vx += HX[e]*U[ii, jj, 1]; vy += HY[e]*U[ii, jj, 1]
        for b in range(nbd):
            e = 9+3*b; ux += HX[e]*V[b, 0]+HX[e+1]*V[b, 2]; uy += HY[e]*V[b, 0]+HY[e+1]*V[b, 2]; vx += HX[e]*V[b, 1]+HX[e+2]*V[b, 2]; vy += HY[e]*V[b, 1]+HY[e+2]*V[b, 2]
        sxx = 2*w*ux; syy = 2*w*vy; sxy = w*(uy+vx)
        for e in range(9): Z[c, e] += sxx*FX[e]+sxy*FY[e]; Z[c, 9+e] += sxy*FX[e]+syy*FY[e]
        for b in range(nbd):
            e = 9+3*b; k0 = 18+3*b
            Z[c, k0] += sxx*FX[e]+sxy*FY[e]; Z[c, k0+1] += sxy*FX[e]+syy*FY[e]; Z[c, k0+2] += sxx*FX[e+1]+sxy*(FY[e+1]+FX[e+2])+syy*FY[e+2]
    return mm, L, pp, Z
@njit
def slide(qi, qx, P1, th, g, nx, ny, h, bod, hw, Lx, Ly, px, py):
    """every point of the pieces slides by d = grad(th), th on the lattice g times finer (per fine cell and scalar): added cover of the
    fine scalars, added cover and load of the scalars of the grid, to first order"""
    nl = 9+3*bod.shape[0]; hf = h/g; mf = np.zeros((g*g*nx*ny, nl)); mm = np.zeros((nx*ny, nl)); L = np.zeros((nx*ny, nl, 2)); s2 = 0.; mx = 0.
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    for q in range(len(qi)):
        c = qi[q, 0]; t = qi[q, 1]; x = qx[q, 0]; y = qx[q, 1]; w = qx[q, 2]; l1 = qx[q, 3]; l2 = qx[q, 4]; l0 = 1-l1-l2; i = c//ny; j = c % ny
        i2 = min(max(int(np.floor(x/hf)), g*i), g*i+g-1); j2 = min(max(int(np.floor(y/hf)), g*j), g*j+g-1); cf = i2*g*ny+j2
        fields(x, y, i2, j2, hf, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4); dx = 0.; dy = 0.
        for e in range(nl): dx += th[cf, e]*FX[e]; dy += th[cf, e]*FY[e]
        for e in range(nl): mf[cf, e] += w*(dx*FX[e]+dy*FY[e])
        if g > 1: fields(x, y, i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        p0 = l0*P1[t, 0, 0]+l1*P1[t, 1, 0]+l2*P1[t, 2, 0]; p1 = l0*P1[t, 0, 1]+l1*P1[t, 1, 1]+l2*P1[t, 2, 1]; s2 += w*(dx*dx+dy*dy); mx = max(mx, abs(dx), abs(dy))
        for e in range(nl): z = w*(dx*FX[e]+dy*FY[e]); mm[c, e] += z; L[c, e, 0] += z*p0; L[c, e, 1] += z*p1
    return mf, mm, L, s2, mx
@njit
def square(qi, qx, th, g, nx, ny, h, bod, hw, Lx, Ly, px, py):
    """per cell: int (d . grad F_a) (d . grad F_b) over the pieces, d the whole slide"""
    nl = 9+3*bod.shape[0]; hf = h/g; G = np.zeros((nx*ny, nl, nl)); F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3); z = np.empty(nl)
    for q in range(len(qi)):
        c = qi[q, 0]; x = qx[q, 0]; y = qx[q, 1]; w = qx[q, 2]; i = c//ny; j = c % ny
        i2 = min(max(int(np.floor(x/hf)), g*i), g*i+g-1); j2 = min(max(int(np.floor(y/hf)), g*j), g*j+g-1); cf = i2*g*ny+j2
        fields(x, y, i2, j2, hf, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4); dx = 0.; dy = 0.
        for e in range(nl): dx += th[cf, e]*FX[e]; dy += th[cf, e]*FY[e]
        if g > 1: fields(x, y, i, j, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        for e in range(nl): z[e] = dx*FX[e]+dy*FY[e]
        for e in range(nl):
            for e2 in range(nl): G[c, e, e2] += w*z[e]*z[e2]
    return G
@njit
def cover(x, y, w, cf, nx, ny, h, bod, hw, Lx, Ly, px, py):
    nl = 9+3*bod.shape[0]; mm = np.zeros((nx*ny, nl)); F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    for q in range(w.size):
        c = cf[q]; fields(x[q], y[q], c//ny, c % ny, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        for e in range(nl): mm[c, e] += w[q]*F[e]
    return mm

@njit
def scal(cell, x, y, w, nx, ny, h, bod, hw, Lx, Ly, px, py):
    """for every cell and scalar function: mass, stiffness, own volume"""
    nc = nx*ny; nl = 9+3*bod.shape[0]; M = np.zeros((nc, nl, nl)); K = np.zeros((nc, nl, nl)); v = np.zeros((nc, nl))
    F = np.empty(nl); FX = np.empty(nl); FY = np.empty(nl); a1 = np.empty(3); a2 = np.empty(3); a3 = np.empty(3); a4 = np.empty(3)
    for q in range(w.size):
        c = cell[q]; fields(x[q], y[q], c//ny, c % ny, h, Lx, Ly, px, py, bod, hw, F, FX, FY, a1, a2, a3, a4)
        for a in range(nl):
            v[c, a] += w[q]*F[a]
            for b in range(nl): M[c, a, b] += w[q]*F[a]*F[b]; K[c, a, b] += w[q]*(FX[a]*FX[b]+FY[a]*FY[b])
    return M, K, v

class Spin(Rig):
    rp = (P16, W16); hand = 1; slides = 3; fine = 1; sq = 1.; tie = 1e-10
    def pts(s, bod, extra=None):
        """the points of the new grid ARE the points of the next step's fresh triangles"""
        if extra is not None: return Rig.pts(s, bod, extra)
        X, C = s.tri(bod); RP, RW = s.rp; A = s.ar(X); w = (A[:, None]*RW).ravel(); xy = np.einsum('qa,tad->tqd', RP, X).reshape(-1, 2)
        return np.repeat(C[:, 0]*s.ny+C[:, 1], len(RW)), xy[:, 0].copy(), xy[:, 1].copy(), w
    def tri(s, bod):
        c = getattr(s, '_tri', None)
        if c is None or not np.array_equal(c[0], bod): s._tri = c = (bod.copy(),)+mesh(s.nx, s.ny, s.h, s.m, bod, s.NS, *s.par(), s.nx*s.ny*s.m**2*2+60000*max(1, s.nb))
        return c[1], c[2]
    @staticmethod
    def ar(X): return .5*((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 1, 1]-X[:, 0, 1])*(X[:, 2, 0]-X[:, 0, 0]))
    def maps(s):
        """vector unknowns -> the two scalar fields: lattice, then a body's share, share x (-ry), share x rx"""
        k = s.nu_n; r = np.arange(s.nb); ns = k+3*s.nb; one = np.ones
        s.ns = ns; f = lambda i, j: sp.csr_matrix((one(len(i)), (i, j)), (ns, s.nd))
        s.Ex = f(np.concatenate([np.arange(k), k+3*r, k+3*r+1]), np.concatenate([np.arange(k), 2*k+3*r, 2*k+3*r+2]))
        s.Ey = f(np.concatenate([np.arange(k), k+3*r, k+3*r+2]), np.concatenate([k+np.arange(k), 2*k+3*r+1, 2*k+3*r+2]))
        s.one = np.zeros(ns); s.one[:k] = 1; s.one[k::3] = 1; s.onel = np.concatenate([np.ones(9), np.tile([1., 0, 0], s.nb)])
        i, j = np.meshgrid(np.arange(s.nx), np.arange(s.ny), indexing='ij'); i = i.ravel(); j = j.ravel(); a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3)
        s.cs = np.hstack([((2*i[:, None]+a) % s.NX)*s.NY+(2*j[:, None]+c) % s.NY, np.broadcast_to(k+np.arange(3*s.nb), (len(i), 3*s.nb))]).astype(np.int64)
        R = []; C = []
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a = i+di; b = j+dj; ok = (s.px | ((a >= 0) & (a < s.nx))) & (s.py | ((b >= 0) & (b < s.ny))); R.append((i*s.ny+j)[ok]); C.append((a % s.nx*s.ny+b % s.ny)[ok])
        s.ties(s.b); s.Zc = sp.csr_matrix((np.ones(sum(map(len, R))), (np.concatenate(R), np.concatenate(C))), (s.nx*s.ny,)*2); s.Zc.data[:] = 1.
    def finer(s, g):
        if not hasattr(s, '_fin'): s._fin = {}
        if g not in s._fin:
            nx = g*s.nx; ny = g*s.ny; NX = 2*nx+(0 if s.px else 1); NY = 2*ny+(0 if s.py else 1); i, j = np.divmod(np.arange(nx*ny), ny); a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3); k = NX*NY; one = np.ones(k+3*s.nb); one[k+1::3] = 0; one[k+2::3] = 0
            s._fin[g] = (np.hstack([((2*i[:, None]+a) % NX)*NY+(2*j[:, None]+c) % NY, np.broadcast_to(k+np.arange(3*s.nb), (len(i), 3*s.nb))]).astype(np.int64), k+3*s.nb, one, s.onel)
        return s._fin[g]
    def sps(s, A):
        d = s.cs; n = d.shape[1]; return sp.csr_matrix((A.ravel(), (np.repeat(d, n, 1).ravel(), np.tile(d, (1, n)).ravel())), (s.ns, s.ns))
    def rows(s, a):
        d = s.cs; return sp.csr_matrix((a.ravel(), (np.repeat(np.arange(len(d)), d.shape[1]), d.ravel())), (len(d), s.ns))
    def ties(s, bod):
        """tie x h^2 x strain energy of the plain lattice field (no lift) over every whole cell that holds fluid: zero on shared speed and
        turning, the size of a viscosity tie h^2 / dt; it only keeps the node values of functions nobody can see from growing to 1e15"""
        if s.tie == 0: return sp.csr_matrix((s.nd, s.nd))
        if not hasattr(s, 'K0'):
            x, w = np.polynomial.legendre.leggauss(3); x = (x+1)/2; w = w/2; a = lambda t: np.stack([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)]); d = lambda t: np.stack([4*t-3, 4-8*t, 4*t-1])
            gx = np.einsum('aq,bp->abqp', d(x), a(x)).reshape(9, 9); gy = np.einsum('aq,bp->abqp', a(x), d(x)).reshape(9, 9); W = np.outer(w, w).ravel(); xx = gx@(W[:, None]*gx.T); yy = gy@(W[:, None]*gy.T); xy = gx@(W[:, None]*gy.T)
            s.K0 = np.block([[2*xx+yy, xy.T], [xy, xx+2*yy]]); s.K1 = xx+yy
        X, C = s.tri(bod); c = np.unique(C[:, 0]*s.ny+C[:, 1]); d = s.cd[c][:, :18]; V = np.tile(s.tie*s.h**2*s.K0, (len(c), 1, 1))
        return sp.csr_matrix((V.ravel(), (np.repeat(d, 18, 1).ravel(), np.tile(d, (1, 18)).ravel())), (s.nd, s.nd))
    def cut(s, X, A0, bod, full=False):
        r = carried(X, A0, s.nx, s.ny, s.h, bod, s.NS, s.hw, *s.par(), *s.rp, full)
        if r[-1]: raise FloatingPointError('a piece flew over 1e4 lengths or is not a number' if r[-1] == 1 else 'more than %d parts in one cell' % MP)
        return r
    def tog(s, T, I, J, S, nt):
        a = np.repeat(np.arange(3), 3); c = np.tile(np.arange(3), 3); nq = len(T); nd = ((2*I[:, None]+a) % s.NX)*s.NY+(2*J[:, None]+c) % s.NY; rows = []; cols = []; vals = []
        for e in range(3):
            for comp in range(2):
                r = 6*T+2*e+comp; rows.append(np.repeat(r, 9)); cols.append((nd+comp*s.nu_n).ravel()); vals.append(S[:, e, :9].ravel())
                for b in range(s.nb):
                    k = 2*s.nu_n+3*b; rows += [r, r]; cols += [np.full(nq, k+comp), np.full(nq, k+2)]; vals += [S[:, e, 9+3*b], S[:, e, 10+3*b+comp]]
        g = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (6*nt, s.nd)); g.sum_duplicates(); g.eliminate_zeros(); return g
    def level(s, qi, qx, P1, m, p, b1):
        """the load that brings every scalar function to its own volume: first a slide by grad(theta), theta from ONE symmetric solve on the
        new grid; what that leaves over (second order, or volume no piece reaches) is handed over in each cell at one velocity, the mean
        of the pieces in the cells round it, with the same matrix"""
        m0 = m; g = s.fine; c, x, y, w = s.pts(b1); F = np.zeros((s.ns, 2)); add = lambda a: np.bincount(s.cs.ravel(), a.ravel(), s.ns); smax = 0.; s2 = 0.; second = 0.
        def solver(cs, ns, one, onel, K, v, m, tie):
            """missing volume of every scalar, and theta from it; the tie of the node values stands in this matrix too, its flux sums to zero in every cell"""
            wet = np.flatnonzero(v@onel > 0); K[np.ix_(wet, np.arange(9), np.arange(9))] += tie*s.K1; ad = lambda a: np.bincount(cs.ravel(), a.ravel(), ns); tgt = ad(v); got = ad(m); r = tgt*((got@one)/(tgt@one))-got
            n = cs.shape[1]; X = sp.csr_matrix((K.ravel(), (np.repeat(cs, n, 1).ravel(), np.tile(cs, (1, n)).ravel())), (ns, ns)); dg = X.diagonal(); act = np.flatnonzero(dg > 1e-26*dg.max()); D = sp.diags(1/np.sqrt(dg[act])); Xs = (D@X[act][:, act]@D).tocsc()
            lu = spl.splu(Xs+1e-12*sp.eye(len(act)), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True))
            def pot(f):
                f = D@f[act]; z = lu.solve(f)
                for _ in range(4): z += lu.solve(f-Xs@z)
                t = np.zeros(ns); t[act] = D@z; return t[cs]
            return r, pot, ad, tgt
        if s.slides:
            cs, ns, one, onel = s.finer(g); hf = s.h/g; fc = lambda x, y, c: np.clip(np.floor(x/hf).astype(np.int64), g*(c//s.ny), g*(c//s.ny)+g-1)*g*s.ny+np.clip(np.floor(y/hf).astype(np.int64), g*(c % s.ny), g*(c % s.ny)+g-1)
            _, K, v = scal(fc(x, y, c), x, y, w, g*s.nx, g*s.ny, hf, b1, s.hw, *s.par()); mf = m if g == 1 else cover(qx[:, 0].copy(), qx[:, 1].copy(), qx[:, 2].copy(), fc(qx[:, 0], qx[:, 1], qi[:, 0].astype(np.int64)), g*s.nx, g*s.ny, hf, b1, s.hw, *s.par())
            r, pot, ad, _ = solver(cs, ns, one, onel, K, v, mf, s.tie); s.first_f = np.abs(r).max()/s.h**2
            for _ in range(s.slides):
                th = pot(r); s.ths = getattr(s, 'ths', [])+[th] if _ else [th]; df, dm, dL, a_, b_ = slide(qi, qx, P1, pot(r), g, s.nx, s.ny, s.h, b1, s.hw, *s.par()); r = r-ad(df); m = m+dm; s2 += a_; smax = max(smax, b_/s.h)
                for d in (0, 1): F[:, d] += add(dL[:, :, d])
        _, K, v = scal(c, x, y, w, s.nx, s.ny, s.h, b1, s.hw, *s.par()); r, pot, _, tgt = solver(s.cs, s.ns, s.one, s.onel, K, v, m, s.tie); first = second = np.abs(r).max()/s.h**2
        if s.hand:
            q = np.einsum('cab,cb->ca', K, pot(r)); own = m0@s.onel; a = s.Zc@own; use = np.abs(q).max(1) > 0
            if (use & (a <= 0)).any(): raise FloatingPointError('no piece near a cell that lacks volume')
            pb = (s.Zc@p)*np.where(use, 1/np.where(a > 0, a, 1.), 0.)[:, None]; r = r-add(q)
            for d in (0, 1): F[:, d] += add(q*pb[:, d][:, None])
        s.N = None
        if s.sq:  # the square of the correction, added to the reset: zero on shared speed, second order in the missing volume
            N = sp.csr_matrix((s.ns, s.ns))
            if s.slides: N = N+s.sps(square(qi, qx, sum(s.ths), g, s.nx, s.ny, s.h, b1, s.hw, *s.par()))
            if s.hand: H = sp.diags(np.sqrt(own))@s.Zc.T@sp.diags(np.where(use, 1/np.where(a > 0, a, 1.), 0.))@s.rows(q); N = N+H.T@H
            N = s.sq*(s.Ex.T@N@s.Ex+s.Ey.T@N@s.Ey); s.N = (.5*(N+N.T)).tocsr()
        s.lvl = (first, second, np.abs(r).max()/s.h**2, float(np.sqrt(s2/tgt@s.one))/s.h if 0 else float(np.sqrt(s2/(tgt@s.one)))/s.h, smax)   # largest miss: before, after the slide, at the end; slide rms, max in cells
        return s.Ex.T@F[:, 0]+s.Ey.T@F[:, 1]
    def step(s, rule='SPIN'):
        if not hasattr(s, 'ns'): s.maps()
        dt = s.dt; U, V0 = s.UV(s.u); V0 = V0.copy(); k = 2*s.nu_n; RP, RW = s.rp; X, C = s.tri(s.b); A0 = s.ar(X); u0 = s.u
        P0 = linmap(X, C, s.h, s.b, s.hw, *s.par(), U, V0, s.nx, s.ny, RP, RW); Ep0 = s.EP(A0, P0, V0)
        Xh = X+.5*dt*P0; bh = s.move(s.b, V0, .5*dt); T, I, J, S, lo1 = s.cut(Xh, A0, bh)[:5]; g = s.tog(T, I, J, S, len(X)); L = sp.kron(sp.diags(12/A0), sp.kron(np.eye(3)-.25, np.eye(2)), format='csr')
        Mh = (g.T@(L@g)).tocsr()+sp.diags(np.concatenate([np.zeros(k), s.Mb.ravel()])); _, K, _, B = s.build(bh); s.tc = .5*dt; r = 2*(g.T@P0.reshape(-1)); r[k:] += 2*(s.Mb*V0).ravel()+dt*s.f.ravel()
        v, rea = s.solve(2*Mh+dt*K+2*s.ties(bh), B, r, s.fixed()); s.done(); kr = s.res; imp = rea[k:].copy()
        P1 = 2*(L@(g@v)).reshape(-1, 3, 2)-P0; Vh = v[k:].reshape(s.nb, 3); V1 = 2*Vh-V0; Dk = dt*(v@(K@v)); Ep1 = s.EP(A0, P1, V1); s.Vflight = Vh
        X1 = Xh+.5*dt*P1; b1 = s.move(bh, V1, .5*dt); det = s.ar(X1)/A0; M, K1, _, B1 = s.build(b1)
        *_, lo2, qi, qx, _ = s.cut(X1, A0, b1, True); m, l, p, Z = read(qi, qx, P1, Xh, s.nx, s.ny, s.h, b1, bh, s.hw, *s.par(), *s.UV(v))
        f = np.bincount(s.cd.ravel(), Z.ravel(), s.nd)*s.nu*dt*s.share; r1 = f+s.level(qi, qx, P1, m, p, b1); s.npt = len(qi); s.dia = (qi, qx, P1)
        for d, E in ((0, s.Ex), (1, s.Ey)): r1 += E.T@np.bincount(s.cs.ravel(), l[:, :, d].ravel(), s.ns)
        r1[k:] += (s.Mb*V1).ravel(); s.tc = dt; u, rea = s.solve(M+dt*s.share*K1+s.ties(b1)+(0 if s.N is None else s.N), B1, r1, s.fixed()); imp += rea[k:]; wk = float(rea@u); s.done()
        mom0 = s.momP(A0, X, P0, V0, s.b); mom1 = s.momP(A0, X1, P1, V1, b1); E1 = .5*u@(M@u); Dr = dt*s.share*(u@(K1@u))-f@u; Ep1 += wk; raw = (E1+Dr-Ep1)/max(Ep1, 1e-300)
        s.keep = (None, A0, M, K1, B1, dt*s.share); s.force = imp.reshape(s.nb, 3)/dt; s.b = b1; s.u = u; s.t += dt; s.pmax = float(np.sqrt((P1**2).sum(-1)).max())
        s.log.append((s.t, Ep0, Ep1, E1, E1, Dk, Dr, raw, (E1-Ep1)/max(Ep1, 1e-300), 1., det.min(), (det <= 0).sum(), s.lvl[2], lo2, max(kr, s.res), s.minfrac, *(mom1-mom0)))
        return u

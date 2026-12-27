"""The one average: value (and slope) at x of least beam energy to every face point of the material that looks at x. Jets in x: v, x, y, xx, xy, yy."""
import math, numpy as np, numba as nb
Q = 4
GN = {m: np.polynomial.legendre.leggauss(m) for m in (3, 5, 10)}
GX = np.zeros((3, 10)); GW = np.zeros((3, 10)); GM = np.array([3, 5, 10])
for i, m in enumerate(GM): GX[i, :m], GW[i, :m] = GN[m]
K3 = sum(w*math.pi/2*math.cos(math.pi/2*x)**(Q+2) for x, w in zip(*np.polynomial.legendre.leggauss(30)))     # flat face at distance d: sum of weights = K3/d^3 (beams)
K1 = sum(w*math.pi/2*math.cos(math.pi/2*x)**Q for x, w in zip(*np.polynomial.legendre.leggauss(30)))          # K1/d (strings)

@nb.njit(cache=True, fastmath=True)
def mul(a, b, o):
    o[0] = a[0]*b[0]; o[1] = a[0]*b[1]+a[1]*b[0]; o[2] = a[0]*b[2]+a[2]*b[0]
    o[3] = a[0]*b[3]+2*a[1]*b[1]+a[3]*b[0]; o[4] = a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0]; o[5] = a[0]*b[5]+2*a[2]*b[2]+a[5]*b[0]
@nb.njit(cache=True, fastmath=True)
def fun(a, f0, f1, f2, o):
    o[0] = f0; o[1] = f1*a[1]; o[2] = f1*a[2]; o[3] = f1*a[3]+f2*a[1]*a[1]; o[4] = f1*a[4]+f2*a[1]*a[2]; o[5] = f1*a[5]+f2*a[2]*a[2]

@nb.njit(cache=True, fastmath=True)
def sums(X, beam, D, el, eg, sgn, ndof, GX, GW, GM, oc, pg, npu):
    """el (ne, 9): kind, then line: x0 y0 x1 y1 / arc: cx cy R t0 t1. eg (ne, 7): data columns (psi_i, gx_i, gy_i, psi_j, gx_j, gy_j, bubble). sgn: +1 if the material lies left of the face.
    returns S (n, 3 or 1, 6) x monomials and R (n, ncol, rows, 6)"""
    n = len(X); ne = len(el); nr = 3 if beam else 2; Mo = np.zeros((n, 6, 6)); R = np.zeros((n, ndof, nr, 6)); H_ = np.zeros((n, npu, 6)); J = np.zeros((6, 6)); W = np.zeros(6); f = np.zeros(7); p = np.zeros((7, 2)); pr = Q+4 if beam else Q+2; D2 = D*D; W0 = .1; t1 = np.zeros(6); t2 = np.zeros(6); t3 = np.zeros(6); t4 = np.zeros(6)
    for i in range(n):
        x, y = X[i, 0], X[i, 1]
        for k in range(ne):
            e = el[k]; line = e[0] == 0.
            if line:
                dx, dy = e[3]-e[1], e[4]-e[2]; L = math.hypot(dx, dy); tx, ty = dx/L, dy/L; s0 = (e[1]-x)*tx+(e[2]-y)*ty; s1 = s0+L; d = ((x-e[1])*(-ty)+(y-e[2])*tx)*sgn[k]
                if d <= 1e-13 or d >= D or s0 > D or s1 < -D: continue
            else:
                rx, ry = x-e[1], y-e[2]; rr = math.hypot(rx, ry); d = abs(rr-e[3])
                if d >= D or d < 1e-14: continue
                L = e[3]*abs(e[5]-e[4]); o = 1. if e[5] > e[4] else -1.; th = math.atan2(ry, rx); m_ = (e[4]+e[5])/2; th = m_+((th-m_+math.pi) % (2*math.pi))-math.pi; s0 = e[3]*(e[4]-th)*o; s1 = s0+L
            f0, f1 = math.atan(s0/d), math.atan(s1/d); df = f1-f0; c = 0 if df < .25 and L < .35*max(d, abs(s0), abs(s1), 1e-300) else 1 if df < .6 else 2; m = GM[c]
            nsub = 1 if c < 2 or df < 1.6 else 2
            for sub in range(nsub):
              fa = f0+df*sub/nsub; fw = df/nsub
              for g in range(m):
                ph = fa+fw*(GX[c, g]+1)/2; T = math.tan(ph); s = d*T; ds = d*(1+T*T)*fw/2*GW[c, g]; u = (s-s0)/L
                if line: yx, yy = x+s*tx+d*ty*sgn[k], y+s*ty-d*tx*sgn[k]
                else: q = e[4]+(e[5]-e[4])*u; cq, sq = math.cos(q), math.sin(q); yx, yy = e[1]+e[3]*cq, e[2]+e[3]*sq; tx, ty = -sq*o, cq*o
                nx, ny = -ty*sgn[k], tx*sgn[k]; ax, ay = x-yx, y-yy; h = nx*ax+ny*ay; s2 = ax*ax+ay*ay
                if h <= 0 or s2 >= D2: continue
                w = 1-s2/D2; F = s2**(-.5*pr)
                F1 = F*(-.5*pr/s2*w-4/D2); F2 = F*(.5*pr*(.5*pr+1)/s2/s2*w*w+2*.5*pr/s2*4/D2*w+12/D2/D2)*w*w; F1 *= w**3; F *= w**4
                h2 = h*h; H = h2*h2; H1 = 4*h2*h; H2 = 12*h2
                W[0] = H*F; W[1] = H1*nx*F+H*F1*2*ax; W[2] = H1*ny*F+H*F1*2*ay
                W[3] = H2*nx*nx*F+2*H1*nx*F1*2*ax+H*(F2*4*ax*ax+2*F1); W[5] = H2*ny*ny*F+2*H1*ny*F1*2*ay+H*(F2*4*ay*ay+2*F1); W[4] = H2*nx*ny*F+H1*F1*2*(nx*ay+ny*ax)+H*F2*4*ax*ay
                dark = False
                for z in range(len(oc)):                                 # opaque bodies: ellipse mapped to the unit circle
                    q = oc[z]; Xx = q[0]*(x-q[4])+q[1]*(y-q[5]); Xy = q[2]*(x-q[4])+q[3]*(y-q[5]); Yx = q[0]*(yx-q[4])+q[1]*(yy-q[5]); Yy = q[2]*(yx-q[4])+q[3]*(yy-q[5]); dx_, dy_ = Xx-Yx, Xy-Yy; l2 = dx_*dx_+dy_*dy_; cr = Xx*Yy-Xy*Yx
                    if cr*cr >= l2: continue
                    pj = Xx*dx_+Xy*dy_
                    if pj <= 0 or pj >= l2: continue
                    dp = 1-cr*cr/l2; ex = (dp/W0)**3
                    if ex > 40: dark = True; break
                    c1 = q[0]*Yy-q[2]*Yx; c2 = q[1]*Yy-q[3]*Yx; l_1 = 2*(q[0]*dx_+q[2]*dy_); l_2 = 2*(q[1]*dx_+q[3]*dy_); l11 = 2*(q[0]**2+q[2]**2); l12 = 2*(q[0]*q[1]+q[2]*q[3]); l22 = 2*(q[1]**2+q[3]**2); v = 1/l2
                    t1[0] = cr*cr; t1[1] = 2*cr*c1; t1[2] = 2*cr*c2; t1[3] = 2*c1*c1; t1[4] = 2*c1*c2; t1[5] = 2*c2*c2; t2[0] = l2; t2[1] = l_1; t2[2] = l_2; t2[3] = l11; t2[4] = l12; t2[5] = l22
                    fun(t2, v, -v*v, 2*v**3, t3); mul(t1, t3, t4); t4 *= -1.; g0 = math.exp(-ex); g1_ = -3*dp*dp/W0**3; g2_ = -6*dp/W0**3; fun(t4, g0, g0*g1_, g0*(g1_*g1_+g2_), t1); mul(W, t1, t2)
                    for a in range(6): W[a] = t2[a]
                if dark: continue
                for a in range(6): W[a] *= ds; J[0, a] = W[a]
                if beam:
                    rx_, ry_ = -ax, -ay                              # r = y - x
                    for (a, b, v0, g1, g2) in ((1, 0, rx_, -1., 0.), (2, 0, ry_, 0., -1.), (3, 1, rx_, -1., 0.), (4, 1, ry_, 0., -1.), (5, 2, ry_, 0., -1.)):
                        z = J[b]; o_ = J[a]; o_[0] = z[0]*v0; o_[1] = z[1]*v0+z[0]*g1; o_[2] = z[2]*v0+z[0]*g2; o_[3] = z[3]*v0+2*z[1]*g1; o_[4] = z[4]*v0+z[1]*g2+z[2]*g1; o_[5] = z[5]*v0+2*z[2]*g2
                    for a in range(6):
                        for b in range(6): Mo[i, a, b] += J[a, b]
                else:
                    for b in range(6): Mo[i, 0, b] += J[0, b]
                for a in range(2):
                    q_ = pg[k, a]
                    if q_ >= 0:
                        hat = u if a else 1-u
                        for b in range(6): H_[i, q_, b] += hat*J[0, b]
                # data: potential cubic between nodes with end slopes grad.t ; grad.n linear + bubble; grad = (-uy, ux)
                u2 = u*u; u3 = u2*u; h00 = 2*u3-3*u2+1; h10 = (u3-2*u2+u)*L; h01 = 3*u2-2*u3; h11 = (u3-u2)*L; d00 = (6*u2-6*u)/L; d10 = 3*u2-4*u+1; d01 = -d00; d11 = 3*u2-2*u
                n0, n1, nbb = 1-u, u, 4*u*(1-u)
                if line: t0x, t0y, t1x, t1y = tx, ty, tx, ty
                else:                                                     # round face: the same with 1, angle, cos, sin in place of 1, u, u^2, u^3, so that rigid motions are exact
                    t0x, t0y, t1x, t1y = -math.sin(e[4])*o, math.cos(e[4])*o, -math.sin(e[5])*o, math.cos(e[5])*o
                    A_ = L/e[3]; v = A_*u; cA, sA, cv, sv = math.cos(A_), math.sin(A_), math.cos(v), math.sin(v); Rr = e[3]
                    # f = a + b v + c cos v + d sin v ; (value, slope in v) at the ends
                    # f(0)=0, f'(0)=0: f = p (v - sin v) + q (1 - cos v); f(A)=F, f'(A)=G
                    a11, a12, a21, a22 = A_-sA, 1-cA, 1-cA, sA; D_ = a11*a22-a12*a21
                    p1, q1 = a22/D_, -a21/D_; p2, q2 = -a12/D_, a11/D_
                    h01 = p1*(v-sv)+q1*(1-cv); d01 = (p1*(1-cv)+q1*sv)/Rr; h11 = (p2*(v-sv)+q2*(1-cv))*Rr; d11 = p2*(1-cv)+q2*sv
                    w_ = A_-v; cw, sw = math.cos(w_), math.sin(w_); h00 = p1*(w_-sw)+q1*(1-cw); d00 = -(p1*(1-cw)+q1*sw)/Rr; h10 = -(p2*(w_-sw)+q2*(1-cw))*Rr; d10 = p2*(1-cw)+q2*sw
                    n0, n1 = sw/sA, sv/sA; nbb = (1-n0-n1)/(1-1/math.cos(A_/2))
                mx, my = -ty, tx
                f[0] = h00; f[3] = h01; f[1] = h10*t0y; f[2] = -h10*t0x; f[4] = h11*t1y; f[5] = -h11*t1x; f[6] = 0
                # grad.t0 at node = -uy t0x + ux t0y ; normal part in the local frame at the node, interpolated along the face
                sp0 = (d00, d10*t0y, -d10*t0x, d01, d11*t1y, -d11*t1x, 0.); sn = (0., n0*t0x, n0*t0y, 0., n1*t1x, n1*t1y, nbb)      # grad.m, m = (-ty, tx): uy ty + ux tx = u.t
                for a in range(7): p[a, 0] = sp0[a]*tx+sn[a]*mx; p[a, 1] = sp0[a]*ty+sn[a]*my
                for a in range(7):
                    q_ = eg[k, a]
                    if q_ < 0: continue
                    if beam:
                        A, B, C = f[a], p[a, 0], p[a, 1]
                        for b in range(6):
                            R[i, q_, 0, b] += 12*A*J[0, b]-6*(B*J[1, b]+C*J[2, b]); R[i, q_, 1, b] += 6*A*J[1, b]-2*(B*J[3, b]+C*J[4, b]); R[i, q_, 2, b] += 6*A*J[2, b]-2*(B*J[4, b]+C*J[5, b])
                    else:
                        for b in range(6): R[i, q_, 0, b] += J[0, b]*p[a, 1]; R[i, q_, 1, b] -= J[0, b]*p[a, 0]
    return Mo, R, H_

@nb.njit(cache=True, fastmath=True)
def close(Mo, R, L, beam, D, K3, K1, NB, SD, H_):
    """add the beam to the lattice, solve. L (n, nl, 10): splines with all derivatives to third order. Returns psi jets of face data, of lattice, of bubble (beam) or shares (string)"""
    n, nd = R.shape[0], R.shape[1]; nl = L.shape[1]; k3 = K3/D**3; k1 = K1/D; m = np.zeros((3, 3, 6)); t = np.zeros(6); t2 = np.zeros(6); c = np.zeros((3, 6)); det = np.zeros(6); inv = np.zeros(6); O = np.zeros((n, nd, 1 if beam else 2, 6)); P = np.zeros((n, nl, 6)); G = np.zeros((n, nl*(NB+2*SD), 6)); lam = np.zeros((3, 6)); gx = np.zeros(6); gy = np.zeros(6); sh = np.zeros(6); cb = np.zeros(6); gs = np.zeros((NB+2, 6)); one = np.zeros(6)
    for i in range(n):
        J = Mo[i]
        if not beam:
            t[:] = J[0]; t[0] += k1; v = 1/t[0]; fun(t, v, -v*v, 2*v**3, inv)
            for q in range(nd):
                for r in range(2): mul(inv, R[i, q, r], O[i, q, r])
            for q in range(nl): mul(inv, L[i, q, :6], t2); P[i, q] = k1*t2
            continue
        m[0, 0] = 12*J[0]; m[0, 1] = 6*J[1]; m[0, 2] = 6*J[2]; m[1, 1] = 4*J[3]; m[1, 2] = 4*J[4]; m[2, 2] = 4*J[5]; m[0, 0, 0] += 12*k3; m[1, 1, 0] += 2*D*D*k3; m[2, 2, 0] += 2*D*D*k3
        s = 1/m[0, 0, 0]; q2 = 1/math.sqrt(m[1, 1, 0]+m[2, 2, 0])*math.sqrt(s)                     # scaling: lengths by q2
        def_ = 0.
        mul(m[1, 1], m[2, 2], c[0]); mul(m[1, 2], m[1, 2], t); c[0] -= t; mul(m[1, 2], m[0, 2], c[1]); mul(m[0, 1], m[2, 2], t); c[1] -= t; mul(m[0, 1], m[1, 2], c[2]); mul(m[1, 1], m[0, 2], t); c[2] -= t
        mul(m[0, 0], c[0], det); mul(m[0, 1], c[1], t); det += t; mul(m[0, 2], c[2], t); det += t; v = 1/det[0]; fun(det, v, -v*v, 2*v**3, inv)
        for r in range(3): mul(inv, c[r], lam[r])
        for q in range(nd):
            for r in range(3): mul(lam[r], R[i, q, r], t); O[i, q, 0] += t
        sh[:] = 12*k3*lam[0]; v = max(sh[0], 1e-300)**(1/3); fun(sh, v, v/3/sh[0], -2*v/9/sh[0]**2, cb)            # cb: like a distance to the faces, 1 far away
        mul(cb, cb, t); t2[:] = -sh; t2[0] += 1; mul(t, t2, gs[0])                                               # bubble: cb^2 (1 - cb^3), then times cb, cb^2
        for r in range(1, NB): mul(gs[r-1], cb, gs[r])
        if SD:                                                              # bubble that knows its side: times the mean direction to the faces that x sees, over the distance
            t[:] = 6*J[0]; t[0] += 6*k3; mul(t, cb, t2); v = 1/t2[0]; fun(t2, v, -v*v, 2*v**3, t)
            for r in range(2): t2[:] = 6*J[1+r]/D; mul(t2, t, c[0]); mul(gs[0], c[0], gs[NB+r])
        if H_.shape[1]:                                                      # pull numbers of the faces
            t[:] = J[0]; t[0] += k3; v = 1/t[0]; fun(t, v, -v*v, 2*v**3, t2); mul(gs[0], t2, t)
            for q in range(H_.shape[1]): mul(t, H_[i, q], t2); H_[i, q] = t2
        for q in range(nl):
            l = L[i, q]; gx[0] = l[1]; gx[1] = l[3]; gx[2] = l[4]; gx[3] = l[6]; gx[4] = l[7]; gx[5] = l[8]; gy[0] = l[2]; gy[1] = l[4]; gy[2] = l[5]; gy[3] = l[7]; gy[4] = l[8]; gy[5] = l[9]
            mul(lam[0], l[:6], t); P[i, q] = 12*k3*t; mul(lam[1], gx, t); P[i, q] += 2*D*D*k3*t; mul(lam[2], gy, t); P[i, q] += 2*D*D*k3*t; 
            for r in range(NB+2*SD): mul(gs[r], l[:6], G[i, q+r*nl])
    return O, P, G, H_

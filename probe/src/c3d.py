"""A told cube marching in a closed box of water, with inertia. Flow = curl[ w (S + grad phi + T) + (1 - w) T0 ].
Coat: split tetrahedra that ride with the cube (T nought twice on its skin, phi free); room: cubic splines at rest. w = (1-h(D/c)) (1-h(D/(D+z))), D = distance to the cube.
A step: the old flow is carried (linear in time over the step, skew, two inner times, one or two passes), then one symmetric friction solve. Units: viscosity 1, half side 1.
Parts of form.py (cutting, splines, mesh) and wf.py (the element) are used unchanged."""
import numpy as np, sys, json, time, itertools, resource, os, mmap, tempfile, scipy.sparse as sp, numba as nb
from form import coatmesh, cut, both, Spl, h_
from wf import WF, SUB, EXPO, COEF, EDGE
from rules import R as RULES
I3 = np.eye(3); NP = int(os.environ.get('NPROC', 4)); EXA = np.array(EXPO)
def rot(ax, t): a = np.zeros(3); a[ax] = 1; K = np.cross(np.eye(3), a).T; K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t)*K + (1 - np.cos(t))*K@K
# ---------------------------------------------------------------- numbers at a point
@nb.njit(cache=True)
def basis(M, Ai, xl, N, g, H):
    """28 cubics at one place: M[20,28] control points, Ai[4,4]; fills N[28], g[28,3], H[28,6] (xx yy zz xy xz yz)"""
    l = np.zeros(4); G = Ai[:, :3]
    for a in range(4): l[a] = Ai[a, 0]*xl[0] + Ai[a, 1]*xl[1] + Ai[a, 2]*xl[2] + Ai[a, 3]
    p = np.ones((4, 4)); d1 = np.zeros((4, 4)); d2 = np.zeros((4, 4))
    for a in range(4):
        p[a, 1] = l[a]; p[a, 2] = l[a]*l[a]; p[a, 3] = p[a, 2]*l[a]; d1[a, 1] = 1; d1[a, 2] = 2*l[a]; d1[a, 3] = 3*p[a, 2]; d2[a, 2] = 2; d2[a, 3] = 6*l[a]
    N[:] = 0; g[:] = 0; H[:] = 0; q = np.zeros(10); db = np.zeros(4); hb = np.zeros((4, 4))
    for e in range(20):
        i0, i1, i2, i3 = EXA[e, 0], EXA[e, 1], EXA[e, 2], EXA[e, 3]; c = COEF[e]; p0, p1, p2, p3 = p[0, i0], p[1, i1], p[2, i2], p[3, i3]; a0, a1, a2, a3 = d1[0, i0], d1[1, i1], d1[2, i2], d1[3, i3]
        q[0] = c*p0*p1*p2*p3; db[0] = c*a0*p1*p2*p3; db[1] = c*p0*a1*p2*p3; db[2] = c*p0*p1*a2*p3; db[3] = c*p0*p1*p2*a3
        hb[0, 0] = c*d2[0, i0]*p1*p2*p3; hb[1, 1] = c*p0*d2[1, i1]*p2*p3; hb[2, 2] = c*p0*p1*d2[2, i2]*p3; hb[3, 3] = c*p0*p1*p2*d2[3, i3]
        hb[0, 1] = c*a0*a1*p2*p3; hb[0, 2] = c*a0*p1*a2*p3; hb[0, 3] = c*a0*p1*p2*a3; hb[1, 2] = c*p0*a1*a2*p3; hb[1, 3] = c*p0*a1*p2*a3; hb[2, 3] = c*p0*p1*a2*a3
        q[1:] = 0
        for a in range(4):
            for k in range(3): q[1 + k] += db[a]*G[a, k]
            for b in range(a, 4):
                v = hb[a, b]
                if v == 0: continue
                f = 1. if a != b else .5
                q[4] += f*v*2*G[a, 0]*G[b, 0]; q[5] += f*v*2*G[a, 1]*G[b, 1]; q[6] += f*v*2*G[a, 2]*G[b, 2]
                q[7] += f*v*(G[a, 0]*G[b, 1] + G[a, 1]*G[b, 0]); q[8] += f*v*(G[a, 0]*G[b, 2] + G[a, 2]*G[b, 0]); q[9] += f*v*(G[a, 1]*G[b, 2] + G[a, 2]*G[b, 1])
        for m in range(28):
            z = M[e, m]
            if z == 0: continue
            N[m] += q[0]*z
            for k in range(3): g[m, k] += q[1 + k]*z
            for k in range(6): H[m, k] += q[4 + k]*z
@nb.njit(cache=True)
def hh(t):
    t = min(max(t, 0.), 1.); ins = 0. < t < 1.
    return t*t*(3 - 2*t), 6*t*(1 - t), (6 - 12*t if ins else 0.), (-12. if ins else 0.)
@nb.njit(cache=True)
def weight(xl, half, c, zf, n3, Vb, dVz, nofloor, gw, Hw, dl, gd):
    """w and slopes in the frame of xl; zf height over the floor, n3 the floor's normal; dl = dw/dz at fixed D, times the grid's vertical speed Vb.n3 (the part of the rate that doesn't ride), gd its slope"""
    e0 = xl[0] - min(max(xl[0], -half[0]), half[0]); e1 = xl[1] - min(max(xl[1], -half[1]), half[1]); e2 = xl[2] - min(max(xl[2], -half[2]), half[2]); D = max(np.sqrt(e0*e0 + e1*e1 + e2*e2), 1e-300)
    n = np.zeros(3); n[0] = e0/D; n[1] = e1/D; n[2] = e2/D; m = np.zeros(3)
    for k in range(3): m[k] = 1. if abs(xl[k]) > half[k] else 0.
    a, a1, a2, a3 = hh(D/c); a = 1 - a; a1 = -a1/c; a2 = -a2/c/c
    L = D + zf; s = D/L
    if nofloor: b, b1, b2, b3 = 1., 0., 0., 0.
    else: b, b1, b2, b3 = hh(s); b = 1 - b; b1 = -b1; b2 = -b2; b3 = -b3
    sD = zf/L**2; sz = -D/L**2; sDD = -2*zf/L**3; sDz = (D - zf)/L**3; szz = 2*D/L**3
    w = a*b; FD = a1*b + a*b1*sD; Fz = a*b1*sz
    FDD = a2*b + 2*a1*b1*sD + a*(b2*sD*sD + b1*sDD); FDz = a1*b1*sz + a*(b2*sD*sz + b1*sDz); Fzz = a*(b2*sz*sz + b1*szz)
    for i in range(3):
        gw[i] = FD*n[i] + Fz*n3[i]
        for j in range(3):
            Hw[i, j] = FDD*n[i]*n[j] + FD*((m[i] if i == j else 0.) - n[i]*n[j])/D + FDz*(n[i]*n3[j] + n3[i]*n[j]) + Fzz*n3[i]*n3[j]
    Vz = Vb[0]*n3[0] + Vb[1]*n3[1] + Vb[2]*n3[2]; dl[0] = Fz*Vz
    for i in range(3): gd[i] = (FDz*n[i] + Fzz*n3[i])*Vz + Fz*dVz[i]
    return w
@nb.njit(cache=True)
def turn1(RT, v, t):
    for k in range(3): t[k] = RT[0, k]*v[0] + RT[1, k]*v[1] + RT[2, k]*v[2]
    v[:] = t
@nb.njit(cache=True)
def turn2(RT, A, t):
    for k in range(3):
        for l in range(3): t[k, l] = A[k, 0]*RT[0, l] + A[k, 1]*RT[1, l] + A[k, 2]*RT[2, l]
    for k in range(3):
        for l in range(3): A[k, l] = RT[0, k]*t[0, l] + RT[1, k]*t[1, l] + RT[2, k]*t[2, l]
@nb.njit(cache=True)
def pfac(x, half, L2, edge, g, H):
    """the factor of the coat's table (key P): P = D^2 (1/L^2 + sum over the sharp edges of 1/r^2), D and r plain distances to the skin and to each edge (a piece of line). Frame of x. Slopes g, second slopes H. edge = 0: planted fault, no edge terms"""
    e = np.zeros(3); m = np.zeros(3); D = 0.; R = 1/L2; gR = np.zeros(3); HR = np.zeros((3, 3)); d = np.zeros(3)
    for k in range(3):
        q = abs(x[k]) - half[k]
        if q > 0: m[k] = 1.; e[k] = q if x[k] > 0 else -q
        D += e[k]*e[k]
    for a in range(3 if edge > 0 else 0):
        b, c = (a + 1) % 3, (a + 2) % 3
        for sb in (-1., 1.):
            for sc in (-1., 1.):
                d[a] = e[a]; d[b] = x[b] - sb*half[b]; d[c] = x[c] - sc*half[c]; f = 1/(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]); R += f
                for i in range(3):
                    gR[i] -= 2*f*f*d[i]; HR[i, i] -= 2*f*f*(m[a] if i == a else 1.)
                    for j in range(3): HR[i, j] += 8*f*f*f*d[i]*d[j]
    for i in range(3):
        g[i] = 2*e[i]*R + D*gR[i]
        for j in range(3): H[i, j] = (2*m[i]*R if i == j else 0.) + 2*(e[i]*gR[j] + gR[i]*e[j]) + D*HR[i, j]
    return D*R
@nb.njit(cache=True, fastmath=True)
def fill(x, sw, tet, sub, MM, AA, Cx, Cy, Cz, x0, cell, cen, RT, turned, half, c, V, om, am, want, nofloor, BU, BS, BA, PL=0., edge=1.):
    """columns: coat (3 x 28, phi 28) if tet >= 0, room (3 x 64), told (6) if tet >= 0. Columns have world directions; RT turns world vectors into the cube's frame, where the tables lie"""
    n = len(x); coat = tet >= 0; o1 = 112 if coat else 0; ms = 28 if coat else 0; m = o1 + 192 + (6 if coat else 0); N = np.zeros(28); g = np.zeros((28, 3)); H = np.zeros((28, 6)); F1 = np.zeros((92, 3)); F2 = np.zeros((92, 6)); NN = np.zeros(92); GG = np.zeros((92, 3)); gw = np.zeros(3); Hw = np.zeros((3, 3)); dl = np.zeros(1); gd = np.zeros(3); n3 = RT[:, 2].copy(); Vb = np.zeros(3); dVz = RT @ np.array([-om[1], om[0], 0.]); rl = np.zeros(3); Vl = np.zeros(3); tv = np.zeros(3); tm = np.zeros((3, 3)); tn = np.zeros((3, 3));  cc = np.zeros(3); D2 = np.zeros((3, 3)); X1 = np.zeros((3, 3, 4)); TA = np.zeros(3); T = np.zeros((3, 3)); r2 = np.sqrt(2.); r6 = np.sqrt(6.); r = np.zeros(3); wd = 0.; gwd = np.zeros(3); U = np.zeros(3); W6 = np.zeros((3, 3)); Ar = np.zeros(3); cu = np.zeros(3); rel = np.zeros(3); du = np.zeros((3, 3)); gP = np.zeros(3); HP = np.zeros((3, 3)); Pv = 1.; hb = np.zeros(6)
    doN = want[2]; doK = want[1]
    for i in range(n):
        for k in range(3): r[k] = x[i, k] - cen[k]
        Vb[0] = V[0] + om[1]*r[2] - om[2]*r[1]; Vb[1] = V[1] + om[2]*r[0] - om[0]*r[2]; Vb[2] = V[2] + om[0]*r[1] - om[1]*r[0]; s = sw[i]; w = 0.
        if coat:
            for k in range(3): rl[k] = RT[k, 0]*r[0] + RT[k, 1]*r[1] + RT[k, 2]*r[2]; Vl[k] = RT[k, 0]*Vb[0] + RT[k, 1]*Vb[1] + RT[k, 2]*Vb[2]
            w = weight(rl, half, c, x[i, 2], n3, Vl, dVz, nofloor, gw, Hw, dl, gd); basis(MM[sub[i]], AA[sub[i]], rl, N, g, H)
            if turned:
                turn1(RT, gw, tv); turn1(RT, gd, tv); turn2(RT, Hw, tm)
                for j in range(28):
                    turn1(RT, g[j], tv); tn[0, 0] = H[j, 0]; tn[1, 1] = H[j, 1]; tn[2, 2] = H[j, 2]; tn[0, 1] = tn[1, 0] = H[j, 3]; tn[0, 2] = tn[2, 0] = H[j, 4]; tn[1, 2] = tn[2, 1] = H[j, 5]; turn2(RT, tn, tm); H[j, 0] = tn[0, 0]; H[j, 1] = tn[1, 1]; H[j, 2] = tn[2, 2]; H[j, 3] = tn[0, 1]; H[j, 4] = tn[0, 2]; H[j, 5] = tn[1, 2]
            if PL > 0:
                Pv = pfac(rl, half, PL, edge, gP, HP)
                if turned: turn1(RT, gP, tv); turn2(RT, HP, tm)
            for j in range(28):
                f = N[j]; a0, a1, a2 = g[j, 0], g[j, 1], g[j, 2]
                if PL > 0:                        # table times P; phi keeps the plain functions g, H
                    hb[0] = Pv*H[j, 0] + 2*gP[0]*a0 + f*HP[0, 0]; hb[1] = Pv*H[j, 1] + 2*gP[1]*a1 + f*HP[1, 1]; hb[2] = Pv*H[j, 2] + 2*gP[2]*a2 + f*HP[2, 2]; hb[3] = Pv*H[j, 3] + gP[0]*a1 + gP[1]*a0 + f*HP[0, 1]; hb[4] = Pv*H[j, 4] + gP[0]*a2 + gP[2]*a0 + f*HP[0, 2]; hb[5] = Pv*H[j, 5] + gP[1]*a2 + gP[2]*a1 + f*HP[1, 2]
                    a0 = Pv*a0 + f*gP[0]; a1 = Pv*a1 + f*gP[1]; a2 = Pv*a2 + f*gP[2]; f = Pv*f
                else:
                    for k in range(6): hb[k] = H[j, k]
                NN[j] = f; GG[j, 0] = a0; GG[j, 1] = a1; GG[j, 2] = a2
                F1[j, 0] = w*a0 + f*gw[0]; F1[j, 1] = w*a1 + f*gw[1]; F1[j, 2] = w*a2 + f*gw[2]
                F2[j, 0] = w*hb[0] + 2*gw[0]*a0 + f*Hw[0, 0]; F2[j, 1] = w*hb[1] + 2*gw[1]*a1 + f*Hw[1, 1]; F2[j, 2] = w*hb[2] + 2*gw[2]*a2 + f*Hw[2, 2]
                F2[j, 3] = w*hb[3] + gw[0]*a1 + gw[1]*a0 + f*Hw[0, 1]; F2[j, 4] = w*hb[4] + gw[0]*a2 + gw[2]*a0 + f*Hw[0, 2]; F2[j, 5] = w*hb[5] + gw[1]*a2 + gw[2]*a1 + f*Hw[1, 2]
        for d in range(3):
            C = Cx if d == 0 else (Cy if d == 1 else Cz); h = cell[d]; u = (x[i, d] - x0[d])/h
            for q in range(4): X1[d, 0, q] = C[0, q] + u*(C[1, q] + u*(C[2, q] + u*C[3, q])); X1[d, 1, q] = (C[1, q] + u*(2*C[2, q] + 3*u*C[3, q]))/h; X1[d, 2, q] = (2*C[2, q] + 6*u*C[3, q])/h**2
        w0 = 1 - w; j = ms
        for a in range(4):
            for b in range(4):
                v00 = X1[0, 0, a]*X1[1, 0, b]; v10 = X1[0, 1, a]*X1[1, 0, b]; v01 = X1[0, 0, a]*X1[1, 1, b]; v20 = X1[0, 2, a]*X1[1, 0, b]; v02 = X1[0, 0, a]*X1[1, 2, b]; v11 = X1[0, 1, a]*X1[1, 1, b]
                for e in range(4):
                    z0, z1, z2 = X1[2, 0, e], X1[2, 1, e], X1[2, 2, e]; f = v00*z0; a0 = v10*z0; a1 = v01*z0; a2 = v00*z1; h0 = v20*z0; h1 = v02*z0; h2 = v00*z2; h3 = v11*z0; h4 = v10*z1; h5 = v01*z1; NN[j] = f; GG[j, 0] = a0; GG[j, 1] = a1; GG[j, 2] = a2
                    if coat:
                        F1[j, 0] = w0*a0 - f*gw[0]; F1[j, 1] = w0*a1 - f*gw[1]; F1[j, 2] = w0*a2 - f*gw[2]; F2[j, 0] = w0*h0 - 2*gw[0]*a0 - f*Hw[0, 0]; F2[j, 1] = w0*h1 - 2*gw[1]*a1 - f*Hw[1, 1]; F2[j, 2] = w0*h2 - 2*gw[2]*a2 - f*Hw[2, 2]
                        F2[j, 3] = w0*h3 - gw[0]*a1 - gw[1]*a0 - f*Hw[0, 1]; F2[j, 4] = w0*h4 - gw[0]*a2 - gw[2]*a0 - f*Hw[0, 2]; F2[j, 5] = w0*h5 - gw[1]*a2 - gw[2]*a1 - f*Hw[1, 2]
                    else: F1[j, 0] = a0; F1[j, 1] = a1; F1[j, 2] = a2; F2[j, 0] = h0; F2[j, 1] = h1; F2[j, 2] = h2; F2[j, 3] = h3; F2[j, 4] = h4; F2[j, 5] = h5
                    j += 1
        # speeds
        for part in range(2 if coat else 1):
            o, j0, j1 = (o1, ms, ms + 64) if part == 0 else (0, 0, 28); L = j1 - j0
            for j in range(j0, j1):
                fx, fy, fz = s*F1[j, 0], s*F1[j, 1], s*F1[j, 2]; q = o + j - j0
                BU[i, 0, q] = 0; BU[i, 1, q] = fz; BU[i, 2, q] = -fy; BU[i, 0, q + L] = -fz; BU[i, 1, q + L] = 0; BU[i, 2, q + L] = fx; BU[i, 0, q + 2*L] = fy; BU[i, 1, q + 2*L] = -fx; BU[i, 2, q + 2*L] = 0
                if doK:
                    xx, yy, zz, xy, xz, yz = s*F2[j, 0], s*F2[j, 1], s*F2[j, 2], s*F2[j, 3], s*F2[j, 4], s*F2[j, 5]
                    BS[i, 0, q] = -yz; BS[i, 1, q] = r2*3*yz/r6; BS[i, 2, q] = xz; BS[i, 3, q] = -xy; BS[i, 4, q] = zz - yy; q += L
                    BS[i, 0, q] = -xz; BS[i, 1, q] = -r2*3*xz/r6; BS[i, 2, q] = -yz; BS[i, 3, q] = xx - zz; BS[i, 4, q] = xy; q += L
                    BS[i, 0, q] = 2*xy; BS[i, 1, q] = 0.; BS[i, 2, q] = yy - xx; BS[i, 3, q] = yz; BS[i, 4, q] = -xz
        if coat:
            for j in range(28): q = 84 + j; a0, a1, a2 = g[j, 0], g[j, 1], g[j, 2]; BU[i, 0, q] = s*(gw[1]*a2 - gw[2]*a1); BU[i, 1, q] = s*(gw[2]*a0 - gw[0]*a2); BU[i, 2, q] = s*(gw[0]*a1 - gw[1]*a0)
            rr = r[0]*r[0] + r[1]*r[1] + r[2]*r[2]
            for l in range(6):
                Ar[:] = 0; cu[:] = 0; a = l % 3; b = (a + 1) % 3; e = (a + 2) % 3
                if l < 3: Ar[b] = -.5*r[e]; Ar[e] = .5*r[b]; cu[a] = 1
                else: Ar[a] = -.5*rr; cu[b] = -r[e]; cu[e] = r[b]
                q = o1 + 192 + l; BU[i, 0, q] = s*(gw[1]*Ar[2] - gw[2]*Ar[1] + w*cu[0]); BU[i, 1, q] = s*(gw[2]*Ar[0] - gw[0]*Ar[2] + w*cu[1]); BU[i, 2, q] = s*(gw[0]*Ar[1] - gw[1]*Ar[0] + w*cu[2])
        if doN:
            for k in range(3):
                z = 0.
                for j in range(m): z += BU[i, k, j]*am[j]
                cc[k] = z/s
            for part in range(2 if coat else 1):
                o, j0, j1 = (o1, ms, ms + 64) if part == 0 else (0, 0, 28); L = j1 - j0
                if part == 0:
                    for k in range(3): rel[k] = cc[k]; gwd[k] = 0
                    wd = 0.
                    if coat:                    # the room's weight 1 - w changes at the rate -(dl - Vb.grad w)
                        wd = -(dl[0] - Vb[0]*gw[0] - Vb[1]*gw[1] - Vb[2]*gw[2])
                        for k in range(3): gwd[k] = -(gd[k] - Hw[k, 0]*Vb[0] - Hw[k, 1]*Vb[1] - Hw[k, 2]*Vb[2])
                        gwd[0] += gw[1]*om[2] - gw[2]*om[1]; gwd[1] += gw[2]*om[0] - gw[0]*om[2]; gwd[2] += gw[0]*om[1] - gw[1]*om[0]
                else:
                    for k in range(3): rel[k] = cc[k] - Vb[k]; gwd[k] = gd[k]
                    wd = dl[0]
                for j in range(j0, j1):
                    q = o + j - j0; f = NN[j]; h0, h1, h2, h3, h4, h5 = F2[j, 0], F2[j, 1], F2[j, 2], F2[j, 3], F2[j, 4], F2[j, 5]
                    fx = s*(h0*rel[0] + h3*rel[1] + h4*rel[2] + wd*GG[j, 0] + f*gwd[0]); fy = s*(h3*rel[0] + h1*rel[1] + h5*rel[2] + wd*GG[j, 1] + f*gwd[1]); fz = s*(h4*rel[0] + h5*rel[1] + h2*rel[2] + wd*GG[j, 2] + f*gwd[2])
                    BA[i, 0, q] = 0; BA[i, 1, q] = fz; BA[i, 2, q] = -fy; BA[i, 0, q + L] = -fz; BA[i, 1, q + L] = 0; BA[i, 2, q + L] = fx; BA[i, 0, q + 2*L] = fy; BA[i, 1, q + 2*L] = -fx; BA[i, 2, q + 2*L] = 0
        if coat and (doK or doN):
            for j in range(34):
                if j < 28:
                    a0, a1, a2 = g[j, 0], g[j, 1], g[j, 2]
                    for d in range(3):
                        p0, p1, p2 = Hw[d, 0], Hw[d, 1], Hw[d, 2]; e0 = H[j, 0] if d == 0 else H[j, 2 + d]; e1 = H[j, 3] if d == 0 else (H[j, 1] if d == 1 else H[j, 5]); e2 = H[j, 4] if d == 0 else (H[j, 5] if d == 1 else H[j, 2])
                        T[0, d] = p1*a2 - p2*a1 + gw[1]*e2 - gw[2]*e1; T[1, d] = p2*a0 - p0*a2 + gw[2]*e0 - gw[0]*e2; T[2, d] = p0*a1 - p1*a0 + gw[0]*e1 - gw[1]*e0
                    q = 84 + j; U[0] = gd[1]*a2 - gd[2]*a1; U[1] = gd[2]*a0 - gd[0]*a2; U[2] = gd[0]*a1 - gd[1]*a0
                else:
                    l = j - 28; a = l % 3; b = (a + 1) % 3; e = (a + 2) % 3; Ar[:] = 0; cu[:] = 0; du[:] = 0; W6[:] = 0        # du: slopes of the rigid motion, W6: of its potential [k, d]
                    if l < 3: Ar[b] = -.5*r[e]; Ar[e] = .5*r[b]; cu[a] = 1; W6[b, e] = -.5; W6[e, b] = .5
                    else:
                        Ar[a] = -.5*(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]); cu[b] = -r[e]; cu[e] = r[b]; du[b, e] = -1; du[e, b] = 1
                        for d in range(3): W6[a, d] = -r[d]
                    for d in range(3):
                        T[0, d] = Hw[d, 1]*Ar[2] - Hw[d, 2]*Ar[1] + gw[1]*W6[2, d] - gw[2]*W6[1, d] + gw[d]*cu[0] + w*du[0, d]; T[1, d] = Hw[d, 2]*Ar[0] - Hw[d, 0]*Ar[2] + gw[2]*W6[0, d] - gw[0]*W6[2, d] + gw[d]*cu[1] + w*du[1, d]; T[2, d] = Hw[d, 0]*Ar[1] - Hw[d, 1]*Ar[0] + gw[0]*W6[1, d] - gw[1]*W6[0, d] + gw[d]*cu[2] + w*du[2, d]
                    q = o1 + 192 + l; U[0] = gd[1]*Ar[2] - gd[2]*Ar[1] + dl[0]*cu[0]; U[1] = gd[2]*Ar[0] - gd[0]*Ar[2] + dl[0]*cu[1]; U[2] = gd[0]*Ar[1] - gd[1]*Ar[0] + dl[0]*cu[2]
                if doK: BS[i, 0, q] = s*(T[0, 0] - T[1, 1]); BS[i, 1, q] = s*r2*(T[0, 0] + T[1, 1] - 2*T[2, 2])/r6; BS[i, 2, q] = s*(T[0, 1] + T[1, 0]); BS[i, 3, q] = s*(T[0, 2] + T[2, 0]); BS[i, 4, q] = s*(T[1, 2] + T[2, 1])
                if doN:
                    for k in range(3): BA[i, k, q] = s*(T[k, 0]*rel[0] + T[k, 1]*rel[1] + T[k, 2]*rel[2] + U[k])
            if doN:
                for j in range(118):            # everything that rides turns with the cube
                    q = j if j < 112 else o1 + 192 + j - 112; u0, u1, u2 = BU[i, 0, q], BU[i, 1, q], BU[i, 2, q]; BA[i, 0, q] += om[1]*u2 - om[2]*u1; BA[i, 1, q] += om[2]*u0 - om[0]*u2; BA[i, 2, q] += om[0]*u1 - om[1]*u0
@nb.njit(cache=True, fastmath=True)
def split(B, coat, G):
    """the slopes behind the columns of T and T0: u = slope x e_a"""
    k = 92 if coat else 64
    for i in range(len(B)):
        for j in range(k):
            o, L = (j, 28) if coat and j < 28 else ((112 + j - 28, 64) if coat else (j, 64)); G[i, 2*k + j] = B[i, 1, o]; G[i, k + j] = -B[i, 2, o]; G[i, j] = B[i, 2, o + L]
@nb.njit(cache=True)
def join(Q, coat, A, f):
    """A[(a,i),(b,j)] += f (same a, b: sum_p Q[pi,pj]; less Q[bi,aj])"""
    k = 92 if coat else 64; at = np.zeros((3, k), np.int64)
    for a in range(3):
        for j in range(k): at[a, j] = (28*a + j if j < 28 else 112 + 64*a + j - 28) if coat else 64*a + j
    for a in range(3):
        for i in range(k):
            r = at[a, i]
            for b in range(3):
                for j in range(k): A[r, at[b, j]] -= f*Q[b*k + i, a*k + j]
            for p in range(3):
                for j in range(k): A[r, at[a, j]] += f*Q[p*k + i, p*k + j]
GEN = np.r_[84:112, 304:310]
@nb.njit(cache=True)
def scat(ip, ix, dat, ld, K, where):
    """adds the local matrices K[q] to the upper storages dat[q]"""
    m = len(ld); nw = len(dat)
    for i in range(m):
        I = ld[i]
        if I < 0: continue
        for p in range(ip[I], ip[I + 1]): where[ix[p]] = p
        for q in range(nw):
            d = dat[q]; k = K[q, i]
            for j in range(m):
                J = ld[j]
                if J >= I: d[where[J]] += k[j]
@nb.njit(cache=True)
def remap(ip, ix, dat, ip2, ix2, d2):
    for I in range(len(ip) - 1):
        b = ip2[I]
        for p in range(ip[I], ip[I + 1]):
            if dat[p] == 0: continue
            while ix2[b] < ix[p]: b += 1
            assert ix2[b] == ix[p]; d2[b] = dat[p]
@nb.njit(parallel=True, cache=True)
def apply6(ip, ix, M0, M1, MA, MB, SA, SB, a, b, dt, q, nt):
    """the carrying stage's matrix on (a, b): rows (ya, yb)"""
    n = len(a); ya = np.zeros((nt, n)); yb = np.zeros((nt, n)); q0, q1 = q, 1 - q; xa = (1 - q0)*a + q0*b; xb = (1 - q1)*a + q1*b; e = b - a; tot = ip[n]
    cu = np.searchsorted(ip, np.linspace(0, tot, nt + 1).astype(np.int64)); cu[0] = 0; cu[nt] = n
    for t in nb.prange(nt):
        A, B = ya[t], yb[t]
        for I in range(cu[t], cu[t + 1]):
            for p in range(ip[I], ip[I + 1]):
                J = ix[p]; ma, mb, sa, sb = MA[p], MB[p], SA[p], SB[p]; m0, m1 = M0[p], M1[p]
                # row I from J
                for k in range(2 if J != I else 1):
                    if k == 0: R, C, g = I, J, 1.
                    else: R, C, g = J, I, -1.
                    if J == I: sa = sb = 0.
                    ea, eb = ma*e[C], mb*e[C]; va, vb = ma*xa[C], mb*xb[C]; ca, cb = dt*g*sa*xa[C], dt*g*sb*xb[C]
                    A[R] += .5*(m0*a[C] + .5*((1 - q0)*ea + va) + (1 - q0)*ca + .5*((1 - q1)*eb + vb) + (1 - q1)*cb)
                    B[R] += .5*(m1*b[C] + .5*(q0*ea - va) + q0*ca + .5*(q1*eb - vb) + q1*cb)
    for t in range(1, nt): ya[0] += ya[t]; yb[0] += yb[t]
    return ya[0], yb[0]
@nb.njit(parallel=True, cache=True)
def symv(ip, ix, M, x, nt):
    n = len(x); y = np.zeros((nt, n)); cu = np.searchsorted(ip, np.linspace(0, ip[n], nt + 1).astype(np.int64)); cu[0] = 0; cu[nt] = n
    for t in nb.prange(nt):
        Y = y[t]
        for I in range(cu[t], cu[t + 1]):
            for p in range(ip[I], ip[I + 1]):
                J = ix[p]; Y[I] += M[p]*x[J]
                if J != I: Y[J] += M[p]*x[I]
    for t in range(1, nt): y[0] += y[t]
    return y[0]
def forked(f, parts):
    """runs f(part) in children, returns their lists of arrays"""
    d = tempfile.mkdtemp(dir='/dev/shm' if os.path.isdir('/dev/shm') else None); pid = []
    for i, p in enumerate(parts):
        c = os.fork()
        if c == 0:
            rc = 1
            try:
                for j, a in enumerate(f(p)): np.save('%s/%d_%d.npy' % (d, i, j), a)
                rc = 0
            except BaseException: import traceback; traceback.print_exc()
            os._exit(rc)
        pid.append(c)
    bad = [os.waitpid(p, 0)[1] for p in pid]; assert not any(bad), 'a child failed'; r = []
    for i in range(len(parts)):
        L = []; j = 0
        while os.path.exists('%s/%d_%d.npy' % (d, i, j)): fn = '%s/%d_%d.npy' % (d, i, j); L.append(np.load(fn)); os.remove(fn); j += 1
        r.append(L)
    os.rmdir(d); return r
class Cube:
    def __init__(s, o):
        s.o = o; W, H = o.get('W', 3.), o.get('H', 5.); s.mir = mir = tuple(o['mir']); s.half = np.array(o.get('b', [1., 1., 1.])); s.c = c = o.get('c', .5); s.rho = float(o['rho']); s.plant = o.get('plant', '')
        n = o['n']; n = [n]*3 if np.isscalar(n) else n; P, T, lay = coatmesh(s.half, n, o['nd'], c, o.get('q', 1.), o.get('qd', 1.), False, o.get('jit', 0.), np.random.default_rng(3), o.get('lat'), o.get('dep'))
        if o.get('fan'): import fanmesh; P, T, lay = fanmesh.mesh(s.half, c, o['lat'], o['dep'], int(o['fan']))
        if o.get('even'):                           # the cells of one quarter mirrored into the others, so that the cells have the cube's own symmetry
            T = T[(P[T][:, :, :2] > -1e-9).all((1, 2))]
            for ax in (0, 1): Q = P.copy(); Q[:, ax] *= -1; T = np.concatenate([T, (T + len(P))[:, [1, 0, 2, 3]]]); P = np.concatenate([P, Q]); lay = np.concatenate([lay, lay])
            _, i, inv = np.unique(np.round(P, 9) + 0., axis=0, return_index=True, return_inverse=True); P, lay, T = P[i], lay[i], inv.ravel()[T]
        for ax in (0, 1):
            if mir[ax]: T = T[(P[T][:, :, ax] > -1e-9).all(1)]
        u, inv = np.unique(T, return_inverse=True); P, lay, T = P[u], lay[u], inv.reshape(T.shape); s.P = P; s.w = w = WF(P, T, .05 if s.plant == 'split' else 0.); s.k = w.ndof; s.T = T
        E = np.unique(np.sort(np.array([[t[i], t[j]] for t in w.T for i, j in EDGE]), 1), axis=0); nv = len(P); assert 4*nv + 2*len(E) == s.k; s.E = E; sk = lay == 0; s.skin = np.concatenate([np.repeat(sk, 4), np.repeat(sk[E].all(1), 2)]); s.PL = float(o.get('L', c))**2 if o.get('P') else 0.; s.edge = 0. if s.plant == 'noedge' else 1.
        if s.PL:                                    # table times P: only what stands on the body's edges is nought, the rest of the skin is free
            o3 = np.where(abs(abs(P) - s.half) < 1e-9, np.sign(P), 0.); o3[lay > 0] = 0; ek = (o3 != 0).sum(1) >= 2; es = ((o3[E[:, 0]] == o3[E[:, 1]]) & (o3[E[:, 0]] != 0)).sum(1) >= 2; s.skin = np.concatenate([np.repeat(ek, 4), np.repeat(es, 2)])
        s.tet = w.X[:, np.array(SUB)].reshape(-1, 4, 3); nt = len(T); s.key = np.stack([np.repeat(np.arange(nt), 12), np.tile(np.arange(12), nt)], 1)
        hr = o['hr']; f = lambda a, b: np.linspace(a, b, int(round((b - a)/hr)) + 1)
        full = np.array(o['kx'], float) if o.get('kx') else f(-W, W); ky = np.array(o['ky'], float) if o.get('ky') else full; pos = lambda k: np.concatenate([[0.], k[k > 1e-9]])
        kx = pos(full) if mir[0] else full; ky = pos(ky) if mir[1] else ky; kz = np.array(o['kz'], float) if o.get('kz') else f(0., H)
        if o.get('thin'): kz = np.unique(np.concatenate([np.array(o['thin'], float), kz[kz > max(o['thin']) + 1e-9]]))
        s.kn = [kx, ky, kz]; s.S = [Spl(k) for k in s.kn]; s.numbers(); s.rul = {k: (np.array(a), np.array(b)) for k, (a, b) in RULES.items()}; s.fac = (2 if mir[0] else 1)*(2 if mir[1] else 1)
    def numbers(s):
        mir, k, nv = s.mir, s.k, len(s.P); par = lambda ax, c: (mir[ax] if c == ax else -mir[ax]); f = np.zeros((4, k), bool); f[:3] |= s.skin
        if s.plant == 'nophi': f[3] = True
        elif mir[0] <= 0 and mir[1] <= 0: f[3, 0] = True
        for ax in (0, 1):
            if mir[ax] == 0: continue
            on = abs(s.P[:, ax]) < 1e-9; eo = on[s.E].all(1)
            for c in range(4):
                ev = par(ax, c) == 1 if c < 3 else -mir[ax] == 1
                for d in range(4):
                    if (d == ax + 1) == ev: f[c, 4*np.flatnonzero(on) + d] = True
                th = s.P[s.E[:, 1]] - s.P[s.E[:, 0]]; th /= np.linalg.norm(th, axis=1)[:, None]; rf = I3[np.argmin(np.abs(th), 1)]; n1 = np.cross(th, rf); n1 /= np.linalg.norm(n1, axis=1)[:, None]; n2 = np.cross(th, n1)
                for d, nn in ((0, n1), (1, n2)): al = abs(nn[:, ax]); assert ((al[eo] < 1e-9) | (al[eo] > 1 - 1e-9)).all(); i = np.flatnonzero(eo & ((al > .5) if ev else (al < .5))); f[c, 4*nv + 2*i + d] = True
        s.num = np.full(4*k, -1); fr = np.flatnonzero(~f.ravel()); s.num[fr] = np.arange(len(fr)); cnt = s.nbody = len(fr); M = [q.n for q in s.S]; rn = np.full((3,) + tuple(M), -1)
        for c in range(3):
            keep = np.ones(M, bool); tie = [False, False]; keep[-2:] = False; keep[:, -2:] = False; keep[:, :, -2:] = False; keep[:, :, :2] = False
            for ax in (0, 1):
                sl = [slice(None)]*3
                if not mir[ax]: sl[ax] = slice(0, 2); keep[tuple(sl)] = False
                else: sl[ax] = 0; keep[tuple(sl)] = False; tie[ax] = par(ax, c) == 1
            a = np.flatnonzero(keep.ravel()); q = np.full(keep.size, -1); q[a] = cnt + np.arange(len(a)); cnt += len(a); q = q.reshape(M)
            if tie[0]: q[0] = q[1]
            if tie[1]: q[:, 0] = q[:, 1]
            rn[c] = q
        s.rn = rn; s.N = cnt; t = np.arange(6) + cnt; ok = np.ones(6, bool)           # told motions that fit the mirrors: numbers N..N+5 exist always, the others stay empty
        for ax in (0, 1):
            if mir[ax]:
                for l in range(6): a = l % 3; ok[l] &= ((-1 if a == ax else 1)*(1 if l < 3 else -1)) == mir[ax]
        s.told = np.where(ok, t, -1); s.n = cnt + 6; s.ok6 = ok
    def pieces(s, cen, R=None, rich=None):
        """cuts the coat and the room's cells round it, cube at cen"""
        kn = s.kn; c = s.c; R = I3 if R is None else R
        def roomcut(X, K):
            for ax in range(3):
                lo, hi = X[:, :, ax].min(), X[:, :, ax].max()
                for v in kn[ax][1:-1]:
                    if lo < v < hi: X, K = both(cut(X, K, I3[ax], v))
            g = X.mean(1); return X, np.concatenate([K, np.stack([np.searchsorted(kn[d], g[:, d]) - 1 for d in range(3)], 1)], 1)
        def outside(X, K):
            A, B = [], []
            for d in range(3):
                for sg in (1., -1.): (Xo, Ko), (X, K) = cut(X, K, sg*R[:, d], s.half[d] + c + sg*R[:, d] @ cen); A.append(Xo); B.append(Ko)
            return np.concatenate(A), np.concatenate(B)
        def work(p):
            kind, i = p; 
            if kind == 0:
                X, K = s.tet[i::NP] @ R.T + cen, s.key[i::NP]
                if (X[:, :, 2] < 0).any(): (X, K), _ = cut(X, K, I3[2], 0.)
                for d in range(3):
                    for sg in (1., -1.): X, K = both(cut(X, K, sg*R[:, d], s.half[d] + sg*R[:, d] @ cen))
                X, K = roomcut(X, K)
            vol = abs(np.linalg.det(X[:, 1:] - X[:, :1]))/6; return X, K, vol
        L = [r for r in forked(work, [(0, i) for i in range(NP)])]
        C = np.array(list(itertools.product(*[range(len(k) - 1) for k in kn]))); lo = np.stack([kn[d][C[:, d]] for d in range(3)], 1); hi = np.stack([kn[d][C[:, d] + 1] for d in range(3)], 1); ex = abs(R) @ (s.half + c); touch = ((lo < cen + ex - 1e-12) & (hi > cen - ex + 1e-12)).all(1)
        Ct = C[touch]; A = []
        for pm in itertools.permutations(range(3)):
            v = [lo[touch]]
            for d in pm: y = v[-1].copy(); y[:, d] = hi[touch][:, d]; v.append(y)
            A.append(np.stack(v, 1))
        X, K = outside(np.concatenate(A), np.concatenate([-np.ones((6*len(Ct), 2), int), np.tile(Ct, (6, 1))], 1)); L.append([X, K, abs(np.linalg.det(X[:, 1:] - X[:, :1]))/6]); X, K, vol = [np.concatenate([l[j] for l in L]) for j in range(3)]
        full = np.prod([k[-1] - k[0] for k in kn]) - 8*s.half.prod()/s.fac; s.volerr = float((vol.sum() + np.prod(hi - lo, 1)[~touch].sum())/full - 1); nc = [len(k) - 1 for k in kn]
        # rule of points: by how much of a coat cell, a room cell, the fade and the local film a piece spans
        if s.o.get('qfix'): Q = np.full(len(X), s.o['qfix'])
        else:
            r = np.max([(X[:, :, d].max(1) - X[:, :, d].min(1))/(kn[d][K[:, 2 + d] + 1] - kn[d][K[:, 2 + d]]) for d in range(3)], 0); m = K[:, 0] >= 0; G = s.w.Ai4[K[m, 0]]; Y = (X[m] - cen) @ R; l = np.einsum('nad,nvd->nva', G[:, :, :3], Y) + G[:, None, :, 3]; r[m] = np.maximum(r[m], (l.max(1) - l.min(1)).max(1))
            ed = np.max([np.linalg.norm(Y[:, i] - Y[:, j], axis=1) for i, j in EDGE], 0); D = np.linalg.norm(Y - np.clip(Y, -s.half, s.half), axis=2); far = (D + X[m][:, :, 2]).min(1); rf = np.zeros(len(X)); rf[m] = np.maximum(ed/np.maximum(far, 1e-12), .5*ed/c)
            lev = np.searchsorted([.16, .32, .55, .8], r); lv2 = np.searchsorted([.12, .25, .5, .8, 1.3, 2.], rf); lev = np.clip(np.maximum(lev, lv2) + (s.o.get('rich', -3) if rich is None else rich), 0, 11); Q = np.array([1, 2, 4, 5, 6, 8, 9, 10, 12, 12, 12, 12])[lev]
            if s.o.get('poor'): Q = np.minimum(Q, 1)
        code = (K[:, 0] + 1)*int(np.prod(nc)) + (K[:, 2]*nc[1] + K[:, 3])*nc[2] + K[:, 4]; od = np.lexsort((Q, code)); X, K, vol, code, Q = X[od], K[od], vol[od], code[od], Q[od]; st = np.flatnonzero(np.r_[True, np.diff(code) > 0]); en = np.r_[st[1:], len(code)]
        g = dict(cen=np.array(cen, float), R=np.array(R), X=X, K=K, vol=vol, Q=Q, st=st, en=en, free=C[~touch], code=code[st]); s.cnt = np.array([len(s.rul[k][1]) for k in range(13)]); g['points'] = int(s.cnt[Q].sum()); g['n'] = len(X)
        KK = np.concatenate([K[st], np.concatenate([-np.ones((len(g['free']), 2), int), g['free']], 1)]); L = np.full((len(KK), 310), -1, np.int64); m = KK[:, 0] >= 0; d = s.w.dof[KK[m, 0]]; L[m, :112] = np.concatenate([s.num[c*s.k + d] for c in range(4)], 1)
        a = np.arange(4); i = (KK[:, 2, None, None, None] + a[:, None, None]), (KK[:, 3, None, None, None] + a[None, :, None]), (KK[:, 4, None, None, None] + a[None, None, :]); L[:, 112:304] = np.concatenate([s.rn[c][i].reshape(len(KK), 64) for c in range(3)], 1); L[m, 304:] = s.told; g['L'] = L; g['KK'] = KK; return g
    def pattern(s, gs):
        L = np.concatenate([g['L'] for g in gs]); r = np.repeat(np.arange(len(L)), 310); c = L.ravel(); ok = c >= 0; G = sp.csr_matrix((np.ones(ok.sum(), np.float32), (r[ok], c[ok])), (len(L), s.n)); G.data[:] = 1; d = sp.csr_matrix((np.ones(s.n, np.float32), (np.arange(s.n),)*2), (s.n,)*2); p = sp.triu(G.T @ G + d, format='csr'); p.sort_indices(); return p.indptr.astype(np.int64), p.indices.astype(np.int32)
    def sums(s, g, pat, want, V=None, om=None, am=None):
        """want (M, K, S): mass, loss, skew carrying by the flow of amounts am, the grid moving at V, om"""
        ip, ix = pat; want = np.array(want, bool); nz = len(ix); nw = int(want.sum()); V = np.zeros(3) if V is None else np.asarray(V, float); om = np.zeros(3) if om is None else np.asarray(om, float); ng = len(g['KK']); nst = len(g['st']); ampad = None if am is None else np.append(am, 0.); cells = [np.diff(k) for k in s.kn]; lg, wg = np.polynomial.legendre.leggauss(4); lg = (lg + 1)/2; wg = wg/2; hx = np.array(list(itertools.product(lg, lg, lg))); hw = np.array([a*b*c for a in wg for b in wg for c in wg]); cap = s.o.get('chunk', 260)
        mm = [np.frombuffer(mmap.mmap(-1, 8*nz*nw)).reshape(nw, nz) for _ in range(NP)]; w_ = np.zeros(ng); w_[:nst] = np.add.reduceat(s.cnt[g['Q']], g['st']) ; w_[:nst] *= np.where(g['KK'][:nst, 0] >= 0, 1, .45); w_[nst:] = 30; od = np.argsort(-w_); parts = [od[i::NP] for i in range(NP)]
        def work(i):
            out = mm[i]; where = np.zeros(s.n, np.int64); BU = np.zeros((cap, 3, 310)); BS = np.zeros((cap, 5, 310)); BA = np.zeros((cap, 3, 310)); GB = np.zeros((cap, 276)); GA = np.zeros((cap, 276)); RT = g['R'].T.copy(); turned = bool(abs(g['R'] - I3).max() > 1e-15); zero = np.zeros((12, 20, 28)); za = np.zeros((12, 4, 4))
            for q in parts[i]:
                k = g['KK'][q]; t = k[0]; L = g['L'][q] if t >= 0 else g['L'][q][112:304]; m = len(L); a = np.zeros(m) if am is None else ampad[L]
                if turned and t >= 0 and am is not None: a[:84] = (g['R'] @ a[:84].reshape(3, 28)).ravel(); a[304:307] = g['R'] @ a[304:307]; a[307:] = g['R'] @ a[307:]
                if q < nst:
                    a0, b0 = g['st'][q], g['en'][q]; cq = g['Q'][a0:b0]; xs, ws, us = [], [], []
                    for v in np.unique(cq): j = a0 + np.flatnonzero(cq == v); lam, wl = s.rul[v]; xs.append((lam @ g['X'][j]).reshape(-1, 3)); ws.append((g['vol'][j, None]*wl).ravel()); us.append(np.repeat(g['K'][j, 1], len(wl)))
                    xs, ws, us = np.concatenate(xs), np.concatenate(ws), np.concatenate(us)
                else: lo = np.array([s.kn[d][k[2 + d]] for d in range(3)]); hh_ = np.array([cells[d][k[2 + d]] for d in range(3)]); xs = lo + hx*hh_; ws = hw*hh_.prod(); us = np.zeros(64, int)
                x0 = np.array([s.kn[d][k[2 + d]] for d in range(3)]); cell = np.array([cells[d][k[2 + d]] for d in range(3)]); A = np.zeros((nw, m, m))
                for p in range(0, len(xs), cap):
                    x = xs[p:p + cap]; n = len(x); bu, bs, ba = (B[:n].reshape(n, B.shape[1], 310)[:, :, :m] for B in (BU, BS, BA))
                    fill(x, np.sqrt(ws[p:p + cap]), t, us[p:p + cap], s.w.M[t] if t >= 0 else zero, s.w.Ai[t] if t >= 0 else za, s.S[0].C[k[2]], s.S[1].C[k[3]], s.S[2].C[k[4]], x0, cell, g['cen'], RT, turned, s.half, s.c, V, om, a, want, s.plant == 'nofloor', bu, bs, ba, s.PL, s.edge); j = 0
                    U = bu.reshape(3*n, m) if m == 310 else np.ascontiguousarray(bu).reshape(3*n, m)
                    fast = not om.any() and not s.o.get('slow')
                    if fast and (want[0] or want[2]):
                        co = t >= 0; k3 = 276 if co else 192; G = GB[:n, :k3]; split(bu, co, G); W = U[:, GEN].T if co else None
                        if want[0]:
                            Q = G.T @ G; join(Q, co, A[j], s.rho)
                            if co: Z = s.rho*(W @ U); A[j][GEN] += Z; Z[:, GEN] = 0; A[j][:, GEN] += Z.T
                            j += 1
                    elif want[0]: A[j] += s.rho*(U.T @ U); j += 1
                    if want[1]: Z = np.ascontiguousarray(bs).reshape(5*n, m); A[j] += Z.T @ Z; j += 1
                    if want[2] and not fast: Z = np.ascontiguousarray(ba).reshape(3*n, m); Z = s.rho*(U.T @ Z); A[j] += Z
                    elif want[2]:
                        P = GA[:n, :k3]; split(ba, co, P); join(G.T @ P, co, A[j], s.rho)
                        if co: Z = ba.reshape(3*n, m); A[j][GEN] += s.rho*(W @ Z); Z = s.rho*(U.T @ Z[:, GEN]); Z[GEN] = 0; A[j][:, GEN] += Z
                if turned and t >= 0:            # columns of the cube have the cube's directions
                    for j in range(nw):
                        B = A[j]
                        for _ in range(2): B = B.T.copy(); B[:84] = np.tensordot(RT, B[:84].reshape(3, 28, -1), 1).reshape(84, -1); B[304:307] = RT @ B[304:307]; B[307:] = RT @ B[307:]
                        A[j] = B
                if want[2] and s.plant != 'skew': A[-1] = .5*(A[-1] - A[-1].T)
                scat(ip, ix, out, L, A, where)
            return []
        forked(work, range(NP)); r = mm[0].copy()
        for m in mm[1:]: r += m
        return list(r)
WF.Ai4 = None
def prepare(s):
    """places in the whole cell, for the rule of points"""
    X = s.w.X[:, :4]; A = np.concatenate([X.transpose(0, 2, 1), np.ones((len(X), 1, 4))], 1); s.w.Ai4 = np.linalg.inv(A)
class Chol:
    def __init__(s, pat, dat, free, add=None):
        """factor of the free part of a symmetric matrix in upper storage, scaled by its diagonal"""
        import pypardiso; n = free; ip, ix = pat; A = sp.csr_matrix((dat, ix, ip), (len(ip) - 1,)*2)[:n, :n].tocsr(); A.sort_indices(); d = A.diagonal(); s.sc = 1/np.sqrt(d); r = np.repeat(np.arange(n), np.diff(A.indptr)); A.data = A.data*s.sc[r]*s.sc[A.indices]; keep = (A.data != 0); A.eliminate_zeros(); s.A = A; s.ps = pypardiso.PyPardisoSolver(mtype=2); s.ps.factorize(A); s.n = n; s.count = 0
    def solve(s, b): s.count += 1; s.ps.set_phase(33); return s.sc*np.asarray(s.ps._call_pardiso(s.A, np.asfortranarray((s.sc*b)[:, None]))).reshape(-1)
    def cond(s, it=12):
        y = np.random.default_rng(0).normal(size=s.n); v = y.copy(); full = lambda u: s.A @ u + s.A.T @ u - u
        for _ in range(it): y = y/np.linalg.norm(y); y = s.solve(y/s.sc)/s.sc; v = v/np.linalg.norm(v); v = full(v)
        return float(np.linalg.norm(v)), float(1/np.linalg.norm(y))
    def free(s): s.ps.free_memory(everything=True)
@nb.njit(cache=True)
def both_halves(ip, ix, M, S, lam, dt, d, n, like):
    """lam M + dt S (M even, S skew, upper storage) as a whole matrix in single precision, scaled by d, first n numbers"""
    c = np.zeros(n + 1, np.int64)
    for I in range(n):
        for p in range(ip[I], ip[I + 1]):
            J = ix[p]
            if J >= n: continue
            c[I + 1] += 1
            if J != I: c[J + 1] += 1
    c = np.cumsum(c); w = c[:-1].copy(); q = np.empty(c[n], np.int32); v = np.empty(c[n], like.dtype)
    for I in range(n):                      # rows come out ordered: first what lies left of the diagonal, from the rows above
        for p in range(ip[I], ip[I + 1]):
            J = ix[p]
            if J < n and J != I: q[w[J]] = I; v[w[J]] = d[I]*d[J]*(lam*M[p] - dt*S[p]); w[J] += 1
    for I in range(n):
        for p in range(ip[I], ip[I + 1]):
            J = ix[p]
            if J < n: q[w[I]] = J; v[w[I]] = d[I]*d[J]*(lam*M[p] + (0. if J == I else dt*S[p])); w[I] += 1
    return c, q, v
LU = []
class Mean:
    """one complex LU, single precision, of the carrying matrix with both masses and both skew parts at their means. With T = [[.5,.5],[-.5,.5]], D = [[1/3,1/6],[1/6,1/3]] the matrix is T x M + dt D x S; D^-1 T has the values 2 +- i sqrt 2. It only speeds up the solver"""
    def __init__(s, pat, MA, MB, SA, SB, dt, N, d, double=False, K=None):
        import pypardiso, ctypes; s.ty = np.complex128 if double else np.complex64; s.ct = ctypes; s.lib = pypardiso.PyPardisoSolver().libmkl['pardiso']; s.N = N; s.d = d; l = 2 + 1j*np.sqrt(2.); B = np.array([[3, 1.], [-3, 1]]); ev, W = np.linalg.eig(B); k = np.argmax(ev.imag); s.w = W[:, k]; s.u = np.linalg.inv(W)[k] @ np.array([[4., -2], [-2, 4]])
        c, q, v = both_halves(*pat, .5*(MA + MB) + 0j if K is None else l*.5*(MA + MB) + dt*.5*(K[0] + K[1]), .5*(SA + SB), l if K is None else 1 + 0j, dt, d, N, np.zeros(1, s.ty)); assert len(q) < 2**31; s.ia = (c + 1).astype(np.int32); s.ja = q; s.ja += 1; s.a = v; s.pt = np.zeros(64, np.int64); s.ip = np.zeros(64, np.int32); s.ip[[0, 1, 9, 10, 12, 27]] = 1, 2, 13, 1, 1, 0 if double else 1; s.ip[24] = 0; s.call(12, None); LU[:] = [round(int(s.ip[i])/2**20, 2) for i in (14, 15, 16)]+[round(int(s.ip[17])/1e6, 1)]
    def call(s, ph, b):
        ct = s.ct; I = lambda v: ct.byref(ct.c_int32(v)); P = lambda a: a.ctypes.data_as(ct.c_void_p); er = ct.c_int32(0); x = np.zeros(s.N if b is not None else 1, s.ty); b = np.zeros(1, s.ty) if b is None else b; pm = np.zeros(1, np.int32)
        s.lib(P(s.pt), I(1), I(1), I(13), I(ph), I(s.N), P(s.a), P(s.ia), P(s.ja), P(pm), I(1), P(s.ip), I(0), P(b), P(x), ct.byref(er)); assert er.value == 0, er.value; return x
    def solve(s, r): N = s.N; y = s.call(33, (s.d*(s.u[0]*r[:N] + s.u[1]*r[N:])).astype(s.ty)); y = s.d*y; return np.concatenate([2*(s.w[0]*y).real, 2*(s.w[1]*y).real])
    def free(s): s.call(-1, None)
def gmres(A, prec, dd, b, x, tol, cap=400, kept=True):
    """prec from the right, lengths in numbers scaled by dd. prec rounds to single numbers, so it is not quite linear: what it gave is kept (flexible form) and the answer is put together from that. kept=False is the planted fault: prec of the sum. res ends with the TRUE leftover"""
    b0 = np.linalg.norm(dd*b); r = dd*(b - A(x)); be = np.linalg.norm(r); res = [be/b0]
    if res[0] < tol: return x, 0, res
    V, Z = [r/be], []; h = np.zeros((cap + 1, cap))
    for k in range(cap):
        z = prec(V[k]/dd).astype(np.float32); Z.append(z if kept else None); w = dd*A(z.astype(float)) if kept else dd*A(prec(V[k]/dd))
        for _ in range(2):
            for i, v in enumerate(V): q = v @ w; h[i, k] += q; w -= q*v
        h[k + 1, k] = np.linalg.norm(w); V.append(w/h[k + 1, k]); e = np.zeros(k + 2); e[0] = be; y = np.linalg.lstsq(h[:k + 2, :k + 1], e, rcond=None)[0]; res.append(np.linalg.norm(h[:k + 2, :k + 1] @ y - e)/b0)
        if res[-1] < tol: break
    c = np.zeros(len(b))
    for i in range(k + 1): c += y[i]*(Z[i] if kept else V[i])
    x = x + (c if kept else prec(c/dd)); res.append(np.linalg.norm(dd*(b - A(x)))/b0); return x, k + 1, res
ramp = lambda t, T=.25: np.where(t >= T, 1., (np.minimum(t, T)/T)**2*(3 - 2*np.minimum(t, T)/T)); way = lambda t, T=.25: np.where(t >= T, t - T/2, T*((np.minimum(t, T)/T)**3 - (np.minimum(t, T)/T)**4/2))
def now(): return round(int(open('/proc/self/statm').read().split()[1])*4096/2**30, 2)
TR = []
def mark(n): TR.append((n, now()))
def mem(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2)
def setup(o):
    s = Cube(o); prepare(s); return s
def hold(s, g, pat, M, K, eps):
    """the weak law: eps times each amount's own mass and loss, taken once; the room's from the empty room"""
    ip, ix = pat; dM, dK = M[ip[:-1]].copy(), K[ip[:-1]].copy(); nb_ = s.nbody; o = np.ones(s.n, bool); o[s.N:] = False
    one = lambda C: None; G = []          # the room without a cube, cell by cell
    for d in range(3):
        k = s.kn[d]; n = s.S[d].n; q = np.zeros((3, n)); x, w = np.polynomial.legendre.leggauss(4)
        for c in range(len(k) - 1): h = k[c + 1] - k[c]; v = s.S[d].ev(c, k[c] + h*(x + 1)/2); [np.add.at(q[j], np.arange(c, c + 4), (v[j]**2*w[:, None]*h/2).sum(0)) for j in range(3)]
        G.append(q)
    p = lambda a, b, c: np.einsum('i,j,k->ijk', G[0][a], G[1][b], G[2][c]); g2 = [p(1, 0, 0), p(0, 1, 0), p(0, 0, 1)]; h2 = p(2, 0, 0) + p(0, 2, 0) + p(0, 0, 2) + 2*(p(1, 1, 0) + p(1, 0, 1) + p(0, 1, 1))
    for c in range(3):
        q = s.rn[c].ravel(); z = q >= 0; m = s.rho*sum(g2[a] for a in range(3) if a != c).ravel(); dM[q[z]] = m[z]; dK[q[z]] = h2.ravel()[z]
    for d in (dM, dK): b = d[:nb_]; md = np.median(b[b > 0]); b[b < 1e-6*md] = 1e-3*md; d[s.N:] = 0
    return eps*dM, eps*dK
def march(o, out=None):
    import tempfile; tmp = os.path.join(tempfile.mkdtemp(), 'K1'); t0 = time.time(); s = setup(o); dt = o['dt']; ns = o['steps']; ax = o.get('ax', 0); sg = o.get('sg', 1.); cen0 = np.array(o['cen'], float); passes = o.get('passes', 2); eps = o.get('eps', 1e-10); nu = o.get('nu', 1.); e = np.zeros(3); e[ax] = sg; n, N = s.n, s.N; tl = np.arange(N, n); qs = .5 - 12**-.5; tol = o.get('tol', 1e-9); NT = NP; rest = o.get('rest', False)
    R0 = rot(1, o.get('tilt', 0.)); spin = o.get('spin'); pose = lambda t: cen0 + (0 if spin else e)*float(way(t)); turn = lambda t: rot(2, float(way(t)))@R0 if spin else R0; spd = lambda t: float(ramp(t)); rows = []; say = lambda d: print(json.dumps(d, default=float), flush=True); told = lambda v: v*e[np.arange(3)]
    g0 = s.pieces(pose(0.), turn(0.)); pat = s.pattern([g0]); M0, K0 = s.sums(g0, pat, (1, 1, 0)); wM, wK = hold(s, g0, pat, M0, K0, eps); dg = pat[0][:-1]; M0[dg] += wM; x0 = np.zeros(n); xm = None
    say(dict(unknowns=N, body=s.nbody, pieces=g0['n'], points=g0['points'], groups=len(g0['KK']), nnz=len(pat[1]), volerr=s.volerr, sec=round(time.time() - t0, 1), gib=mem())); k0 = 0
    if o.get('resume'): z = np.load(o['resume']); k0 = int(z['k']); x0, xm = z['x0'], z['xm']; rows = json.loads(str(z['rows'])); g0 = s.pieces(pose(k0*dt), turn(k0*dt)); pat = s.pattern([g0]); M0 = s.sums(g0, pat, (1, 0, 0))[0]; dg = pat[0][:-1]; M0[dg] += wM
    for k in range(k0, ns):
        t1 = time.time(); t = k*dt; p0, p1 = pose(t), pose(t + dt); vg = (p1 - p0)/dt; Va, Vb = np.zeros(6), np.zeros(6); ob = np.zeros(3); va, vb = spd(t), 1. if rest else spd(t + dt); u3 = slice(3, 6) if spin else slice(0, 3); eb = I3[2] if spin else R0.T@e; Va[u3] = eb*va; Vb[u3] = eb*vb; ob = I3[2]*float(way(t + dt) - way(t))/dt if spin else None; tc = ts = tf = tg = 0.; its = []; true = []; alarm = None; npts = 0
        g1 = g0 if rest else s.pieces(p1, turn(t + dt))
        if k == 0: pat1 = s.pattern([g1]); b1 = a = x0.copy(); r1 = np.zeros(6); st1 = 0.; u = time.time(); M1, K1 = (M0.copy(), K0.copy()) if rest else s.sums(g1, pat1, (1, 1, 0)); ts += time.time() - u; npts += g1['points']; M1[pat1[0][:-1]] += 0 if rest else wM; K1 = nu*K1; K1[pat1[0][:-1]] += wK
        else:
            gq = [s.pieces(p0 + q*(p1 - p0), rot(2, float(way(t) + q*(way(t + dt) - way(t)))) if spin else R0, o.get('rq', -2)) for q in (qs, 1 - qs)]; pat1 = s.pattern([g0, g1] + gq); tc += time.time() - t1; u = time.time(); dg = pat1[0][:-1]; M1, K1 = s.sums(g1, pat1, (1, 1, 0)); M1[dg] += wM; K1 = nu*K1; K1[dg] += wK; m0 = np.zeros(len(pat1[1])); remap(*pat, M0, *pat1, m0); M0 = m0; m0 = pat = g0 = None; npts += g1['points']; ts += time.time() - u
            Bk = None; y0, y1 = x0, (x0 if xm is None else 2*x0 - xm); Mq = [None]*2; sol = np.concatenate([x0[:N], x0[:N]]) if xm is None else np.concatenate([y0[:N], y1[:N]]); M0x = symv(*pat1, M0, x0, NT); told6 = np.zeros(n); told6[N:] = Va
            np.save(tmp, K1); K1 = None
            for ps in range(passes):
                if Bk is not None and o.get('refac'): Bk.free(); Bk = None
                mark('before sums'); u = time.time(); Sq = []
                for i, q in enumerate((qs, 1 - qs)):
                    c = y0 + q*(y1 - y0); c = c.copy(); c[N:] = 0; c[N:N + 3] = gq[i]['R'].T@vg; c[N + 3:] = 0 if ob is None else ob; w = s.sums(gq[i], pat1, (ps == 0, 0, 1), vg, ob, c); npts += gq[i]['points']
                    if ps == 0: w[0][dg] += wM; Mq[i] = w[0]
                    Sq.append(w[-1])
                ts += time.time() - u; u = time.time(); A = lambda a, b: apply6(*pat1, M0, M1, Mq[0], Mq[1], Sq[0], Sq[1], a, b, dt, qs, NT); pad = lambda z: (np.append(z[:N], np.zeros(6)), np.append(z[N:], np.zeros(6)))
                fr = lambda r: np.concatenate([r[0][:N], r[1][:N]]); rh = np.concatenate([M0x[:N], np.zeros(N)]) - fr(A(told6, told6)); Az = lambda z: fr(A(*pad(z)))
                if ps == 0 or o.get('refac'): dd = 1/np.sqrt(np.concatenate([M0[dg][:N], M1[dg][:N]])); mark('before factor'); u_ = time.time(); Bk = Mean(pat1, *Mq, *Sq, dt, N, 1/np.sqrt(.5*(M0[dg] + M1[dg])[:N]), o.get('double', False)); tf += time.time() - u_; u += time.time() - u_
                mark('factor'); sol, it, res = gmres(Az, Bk.solve, dd, rh, sol, tol, cap=o.get('cap', 400), kept=s.plant != 'sumprec'); its.append(it); true.append(res[-1]); mark('solved')
                a, b1 = pad(sol); a[N:] = Va; b1[N:] = Va; ra, rb = A(a, b1); r1 = (ra - M0x)[N:] + rb[N:]; resid = np.abs(fr((ra - M0x, rb))).max()
                if ps: d = [symv(*pat1, M0, y0 - a, NT) @ (y0 - a), symv(*pat1, M1, y1 - b1, NT) @ (y1 - b1)]; alarm = float(np.sqrt(sum(d)/(symv(*pat1, M0, a, NT) @ a + symv(*pat1, M1, b1, NT) @ b1)))
                y0, y1 = a, b1; tg += time.time() - u
            st1 = .5*(a - x0) @ symv(*pat1, M0, a - x0, NT); A = Az = None; del Sq, Mq, w
            Bk.free(); Bk = None
        dg = pat1[0][:-1]; K1 = np.load(tmp + '.npy') if k else K1; C = K1; C *= dt; C += M1; del K1; u = time.time(); FC = Chol(pat1, C, N); mark('friction factor'); tf += time.time() - u; x1 = np.zeros(n); x1[N:] = Vb; bb = symv(*pat1, M1, b1, NT); rh = (bb - symv(*pat1, C, x1, NT))[:N]; x1[:N] = FC.solve(rh); rr = rh - symv(*pat1, C, np.append(x1[:N], np.zeros(6)), NT)[:N]; x1[:N] += FC.solve(rr)
        r2 = (symv(*pat1, C, x1, NT) - bb)[N:]; en = lambda M, v: .5*v @ symv(*pat1, M, v, NT); f = s.fac; wr = lambda v: np.concatenate([g1['R']@v[:3], g1['R']@v[3:]]); loss = 2*(en(C, x1) - en(M1, x1)); E0 = en(M0, x0) if k else 0.; E1 = en(M1, x1); st2 = en(M1, x1 - b1); work = r1 @ Va + r2 @ Vb; weak = .5*wM @ x1**2; lw = dt*wK @ x1**2
        row = dict(t=t + dt, F=(f*wr(r1 + r2)/dt).tolist(), F1=(f*wr(r1)/dt).tolist(), E=f*(E1 - weak), loss=f*(loss - lw)/dt, work=f*work, step_loss=f*(st1 + st2), st1=f*st1/dt, st2=f*st2/dt, shut=(E1 - E0 + loss + st1 + st2 - work)/max(E1, abs(work)), rise=(E1 - E0 + loss - work)/max(E1, abs(work)), weak=(weak + lw)/E1, its=its, true=true, alarm=alarm, points=npts, pieces=g1['n'], nnz=len(pat1[1]), t_cut=round(tc, 1), t_sum=round(ts, 1), t_fac=round(tf, 1), t_it=round(tg, 1))
        if o.get('checks', 5) and k % o.get('checks', 5) == 0 or k == ns - 1: a_, b_ = FC.cond(); y = x1[:N]/FC.sc; row['k'] = a_/b_; row['kload'] = float(a_*(y**2).sum()/(2*en(C, x1))); row['largest'] = float(np.abs(x1[:N]).max())
        if s.volerr > 1e-9 or s.volerr < -1e-9: row['volerr'] = s.volerr
        FC.free(); FC = C = K0 = M1_ = None; xm, x0, M0, pat, g0 = x0, x1, M1, pat1, g1; row['sec'] = round(time.time() - t1, 1); row['gib'] = mem(); rows.append(row); say(row); o.get('trace') and say(dict(trace=list(TR), lu=LU)); TR.clear(); assert np.isfinite(E1)
        if out: np.savez_compressed(out + '.npz', k=k + 1, x0=x0, xm=xm.astype('f4'), rows=json.dumps(rows)); json.dump(dict(o, unknowns=N, rows=rows), open(out + '.json', 'w'))
        if o.get('minutes') and time.time() - t0 > 60*o['minutes'] - 1.3*row['sec']: say(dict(stopped=k + 1)); break
    return rows
def scan(o):
    """one step from rest (rho/dt = a) at many places along x: the 3 x 3 loads (x, z, about y). plant: from place number 'switch' on, the rule of points is one level poorer"""
    s = setup(o); N = s.N; wM = None; R = rot(1, o.get('tilt', 0.)); t0 = time.time()
    for j, dx in enumerate(o['places']):
        g = s.pieces(np.array(o['cen'], float) + [dx, 0, 0], R, o.get('rich', -2) - (1 if 'switch' in o and j >= o['switch'] else 0)); pat = s.pattern([g]); M, K = s.sums(g, pat, (1, 1, 0))
        if wM is None: wM, wK = hold(s, g, pat, M, K, o.get('eps', 1e-9))
        C = M + K; C[pat[0][:-1]] += wM + wK; F = Chol(pat, C, N); r = []; L = (0, 2, 4)
        X = []
        for l in L: x = np.zeros(s.n); x[N + l] = 1; b = symv(*pat, C, x, NP)[:N]; x[:N] = -F.solve(b); y = symv(*pat, C, x, NP); x[:N] -= F.solve(y[:N]); X.append(x); lo = np.linalg.norm(b + symv(*pat, C, np.append(x[:N], np.zeros(6)), NP)[:N])/np.linalg.norm(b)
        a_, b_ = F.cond(); E = s.fac*np.array([[a @ symv(*pat, C, b, NP) for b in X] for a in X]); F.free(); print(json.dumps(dict(dx=dx, E=E.tolist(), points=g['points'], nnz=len(pat[1]), sec=round(time.time() - t0, 1), gib=mem(), unknowns=N, cond=a_/b_, left=lo, P=o.get('P', 0), plant=s.plant, rho=s.rho, lat=o['lat'])), flush=True)
if __name__ == '__main__':
    for j, a in enumerate(sys.argv[1:]):
        o = json.loads(a) if a[0] == '{' else json.load(open(a)); scan(o) if 'places' in o else march(o, o.pop('out', None))

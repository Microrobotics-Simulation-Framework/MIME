"""kern.py: the compiled part. Common cut of all grids (R17), film pieces (R18), way to the skins (the one rule), weights (R9, R12), sums of M, K, N.
A field and its slopes travel as nine numbers: value, x, y, xx, xy, yy, and the rates in time at a fixed place of value, x, y."""
import numpy as np
from numba import njit, prange
from grid import POW
FM = dict(cache=True, fastmath={'contract', 'arcp', 'nsz'}, error_model='numpy')
MULT = np.array([1., 1, 1, 3, 3, 3, 3, 3, 3, 6])

# ---------- the common cut ----------
@njit(**FM)
def clip(P, n, ax, ay, bx, by, Q):                               # keep what lies left of a -> b
    nx, ny = -(by-ay), bx-ax; s = 1/np.sqrt(nx*nx+ny*ny); nx *= s; ny *= s; m = 0; d0 = (P[n-1, 0]-ax)*nx+(P[n-1, 1]-ay)*ny; x0, y0 = P[n-1, 0], P[n-1, 1]
    for i in range(n):
        x1, y1 = P[i, 0], P[i, 1]; d1 = (x1-ax)*nx+(y1-ay)*ny
        if (d0 > 1e-14 and d1 < -1e-14) or (d0 < -1e-14 and d1 > 1e-14): t = d0/(d0-d1); Q[m, 0] = x0+t*(x1-x0); Q[m, 1] = y0+t*(y1-y0); m += 1
        if d1 >= -1e-14: Q[m, 0] = x1; Q[m, 1] = y1; m += 1
        x0, y0, d0 = x1, y1, d1
    return m
@njit(**FM)
def area(P, n):
    a = 0.
    for i in range(1, n-1): a += (P[i, 0]-P[0, 0])*(P[i+1, 1]-P[0, 1])-(P[i, 1]-P[0, 1])*(P[i+1, 0]-P[0, 0])
    return a/2
NV = 20
@njit(**FM)
def wide(P, n, amin): return area(P, n) > max(amin, 1e-13*(P[:n, 0].max()-P[:n, 0].min()+P[:n, 1].max()-P[:n, 1].min()))      # a sliver under 1e-13 wide is dropped (its points would lie on a skin)
@njit(**FM)
def _grow(P, n, T, k):
    if k < len(n): return P, n, T
    m = 2*len(n); P2 = np.empty((m, NV, 2)); n2 = np.empty(m, np.int64); T2 = np.empty((m, T.shape[1]), np.int64); P2[:k] = P; n2[:k] = n; T2[:k] = T; return P2, n2, T2
@njit(**FM)
def cut(P, nv, tag, b, V, off, rim, cx, cy, amin):
    """cut every polygon by the small triangles V of body b and by the wedges outside its rim (rim: sides (k,2,2) turned left, seen from the middle). What neither covers is the body itself: dropped."""
    nt = len(V); lo = np.array([V[:, :, 0].min(), V[:, :, 1].min()]); hi = np.array([V[:, :, 0].max(), V[:, :, 1].max()]); h = max(np.sqrt((hi[0]-lo[0])*(hi[1]-lo[1])*2/nt), 1e-9)
    nx = int((hi[0]-lo[0])/h)+1; ny = int((hi[1]-lo[1])/h)+1; cnt = np.zeros(nx*ny+1, np.int64); box = np.empty((nt, 4), np.int64)
    for t in range(nt):
        for k in range(2):
            c0 = (V[t, :, k].min()-lo[k])/h; c1 = (V[t, :, k].max()-lo[k])/h; m = nx if k == 0 else ny; box[t, 2*k] = min(int(c0), m-1); box[t, 2*k+1] = min(int(c1), m-1)
        for i in range(box[t, 0], box[t, 1]+1):
            for j in range(box[t, 2], box[t, 3]+1): cnt[i*ny+j+1] += 1
    cnt = np.cumsum(cnt); fill = cnt[:-1].copy(); lst = np.empty(cnt[-1], np.int64)
    for t in range(nt):
        for i in range(box[t, 0], box[t, 1]+1):
            for j in range(box[t, 2], box[t, 3]+1): lst[fill[i*ny+j]] = t; fill[i*ny+j] += 1
    rmin, rmax = 1e30, 0.
    for k in range(len(rim)):
        ax, ay, bx, by = rim[k, 0, 0]-cx, rim[k, 0, 1]-cy, rim[k, 1, 0]-cx, rim[k, 1, 1]-cy; rmax = max(rmax, np.hypot(ax, ay)); rmin = min(rmin, (ax*by-ay*bx)/np.hypot(bx-ax, by-ay))
    N = max(2*len(nv), 1024); O = np.empty((N, NV, 2)); on = np.empty(N, np.int64); ot = np.empty((N, tag.shape[1]), np.int64); k = 0; seen = np.full(nt, -1); A = np.empty((NV, 2)); B = np.empty((NV, 2))
    for p in range(len(nv)):
        n = nv[p]; Q = P[p]; far = 0.; x0, x1, y0, y1 = Q[:n, 0].min(), Q[:n, 0].max(), Q[:n, 1].min(), Q[:n, 1].max()
        for i in range(n): far = max(far, np.hypot(Q[i, 0]-cx, Q[i, 1]-cy))
        if x1 < cx-rmax or x0 > cx+rmax or y1 < cy-rmax or y0 > cy+rmax:
            O, on, ot = _grow(O, on, ot, k); O[k] = Q; on[k] = n; ot[k] = tag[p]; ot[k, b] = -1; k += 1; continue
        if x1 >= lo[0] and x0 <= hi[0] and y1 >= lo[1] and y0 <= hi[1]:
            for i in range(max(int((x0-lo[0])/h), 0), min(int((x1-lo[0])/h), nx-1)+1):
                for j in range(max(int((y0-lo[1])/h), 0), min(int((y1-lo[1])/h), ny-1)+1):
                    for q in range(cnt[i*ny+j], cnt[i*ny+j+1]):
                        t = lst[q]
                        if seen[t] == p: continue
                        seen[t] = p; W = V[t]
                        if W[:, 0].min() > x1 or W[:, 0].max() < x0 or W[:, 1].min() > y1 or W[:, 1].max() < y0: continue
                        m = clip(Q, n, W[0, 0], W[0, 1], W[1, 0], W[1, 1], A)
                        if m > 2: m = clip(A, m, W[1, 0], W[1, 1], W[2, 0], W[2, 1], B)
                        if m > 2: m = clip(B, m, W[2, 0], W[2, 1], W[0, 0], W[0, 1], A)
                        if m > 2 and wide(A, m, amin): O, on, ot = _grow(O, on, ot, k); O[k, :m] = A[:m]; on[k] = m; ot[k] = tag[p]; ot[k, b] = off+t; k += 1
        if far > rmin:
            for r in range(len(rim)):
                a, c = rim[r, 0], rim[r, 1]; m = clip(Q, n, c[0], c[1], a[0], a[1], A)
                if m > 2: m = clip(A, m, cx, cy, a[0], a[1], B)
                if m > 2: m = clip(B, m, c[0], c[1], cx, cy, A)
                if m > 2 and wide(A, m, amin): O, on, ot = _grow(O, on, ot, k); O[k, :m] = A[:m]; on[k] = m; ot[k] = tag[p]; ot[k, b] = -1; k += 1
    return O[:k], on[:k], ot[:k]

# ---------- the way to a skin: one share from every piece (a side is an arc of angle nought) ----------
# S[k]: start, end, (cos v, sin v) with v = half the piece's angle, (1 if a corner stands at the start, 1 / L^2; negative: planted fault, one power of D less)
@njit(**FM)
def share(x, y, S, SV, o, n9):
    tx, ty = S[1, 0]-S[0, 0], S[1, 1]-S[0, 1]; l = np.sqrt(tx*tx+ty*ty); tx /= l; ty /= l; h = l/2; X = (x-S[0, 0])*tx+(y-S[0, 1])*ty-h; z = (x-S[0, 0])*ty-(y-S[0, 1])*tx; c, e = S[2, 0], S[2, 1]; r = 1/h      # X along, z outward
    q = (h*h-X*X-z*z)*.5*r; qs = -X*r; qz = -z*r; f = z*c-q*e; fs = -e*qs; fz = c-e*qz; f2 = e*r; t = z*e+q*c; ts = c*qs; tz = e+c*qz; t2 = -c*r      # second slopes of f, t: f2, t2 (both ways), 0 across
    G = z*z+q*q; p = np.sqrt(G); Gs = 2*q*qs; Gz = 2*z+2*q*qz; i = .5/p; ps = Gs*i; pz = Gz*i; pss = (2*(qs*qs-q*r))*i-ps*ps/p; psz = 2*qs*qz*i-ps*pz/p; pzz = (2+2*(qz*qz-q*r))*i-pz*pz/p
    if t > 0:                                                    # I = (p + t) / (2 p f^2)
        u = p+t; us, uz, uss, usz, uzz = ps+ts, pz+tz, pss+t2, psz, pzz+t2; w = 2*p*f*f; wf = 4*p*f; f4 = 2*f*f; w4 = 4*p; w5 = 4*f
        ws = f4*ps+wf*fs; wz = f4*pz+wf*fz; wss = f4*pss+wf*f2+w4*fs*fs+2*w5*ps*fs; wsz = f4*psz+w4*fs*fz+w5*(ps*fz+pz*fs); wzz = f4*pzz+wf*f2+w4*fz*fz+2*w5*pz*fz
        I = u/w; Is = (us-I*ws)/w; Iz = (uz-I*wz)/w; Iss = (uss-2*Is*ws-I*wss)/w; Isz = (usz-Is*wz-Iz*ws-I*wsz)/w; Izz = (uzz-2*Iz*wz-I*wzz)/w
    else:                                                        # the same, written 1 / (2 p (p - t))
        u = p-t; us, uz, uss, usz, uzz = ps-ts, pz-tz, pss-t2, psz, pzz-t2; w = 2*p*u; ws = 2*(ps*u+p*us); wz = 2*(pz*u+p*uz); wss = 2*(pss*u+2*ps*us+p*uss); wsz = 2*(psz*u+ps*uz+pz*us+p*usz); wzz = 2*(pzz*u+2*pz*uz+p*uzz)
        I = 1/w; Is = -I*ws*I; Iz = -I*wz*I; Iss = -(2*Is*ws+I*wss)*I; Isz = -(Is*wz+Iz*ws+I*wsz)*I; Izz = -(2*Iz*wz+I*wzz)*I
    # far off: times 1 + f sin v / (2 h), and cos^2 v / (8 h p) more: D stays near the distance however small the piece is; nothing changes at the skin
    w = .5*e*r; m = 1+w*f; ms = w*fs; mz = w*fz; m2 = w*f2; Iss = Iss*m+2*Is*ms+I*m2; Isz = Isz*m+Is*mz+Iz*ms; Izz = Izz*m+2*Iz*mz+I*m2; Is = Is*m+I*ms; Iz = Iz*m+I*mz; I *= m
    w = .125*c*c*r/p; u = 1/p; I += w; Is -= w*ps*u; Iz -= w*pz*u; Iss += w*u*(2*ps*ps*u-pss); Isz += w*u*(2*ps*pz*u-psz); Izz += w*u*(2*pz*pz*u-pzz)
    gx, gy = Is*tx+Iz*ty, Is*ty-Iz*tx; hxx = Iss*tx*tx+2*Isz*tx*ty+Izz*ty*ty; hxy = Iss*tx*ty-Isz*(tx*tx-ty*ty)-Izz*tx*ty; hyy = Iss*ty*ty-2*Isz*tx*ty+Izz*tx*tx
    o[0] += I; o[1] += gx; o[2] += gy; o[3] += hxx; o[4] += hxy; o[5] += hyy
    if n9 == 9:                                                  # the piece moves as a turn, a stretch g and a shift: its share goes as size^-2
        dx, dy = (SV[1, 0]-SV[0, 0])/l, (SV[1, 1]-SV[0, 1])/l; g = dx*tx+dy*ty; w = dy*tx-dx*ty; vx = SV[0, 0]+g*(x-S[0, 0])-w*(y-S[0, 1]); vy = SV[0, 1]+w*(x-S[0, 0])+g*(y-S[0, 1])
        o[6] -= vx*gx+vy*gy+2*g*I; o[7] -= g*gx+w*gy+hxx*vx+hxy*vy+2*g*gx; o[8] -= -w*gx+g*gy+hxy*vx+hyy*vy+2*g*gy
@njit(**FM)
def fun(a, f, f1, f2, o, n9):                                    # o = f(a)
    if n9 == 9: o[7] = f1*a[7]+f2*a[1]*a[6]; o[8] = f1*a[8]+f2*a[2]*a[6]; o[6] = f1*a[6]
    o[3] = f1*a[3]+f2*a[1]*a[1]; o[4] = f1*a[4]+f2*a[1]*a[2]; o[5] = f1*a[5]+f2*a[2]*a[2]; o[0] = f; o[1] = f1*a[1]; o[2] = f1*a[2]
@njit(**FM)
def mul(a, b, o, n9):
    o3 = a[0]*b[3]+2*a[1]*b[1]+a[3]*b[0]; o4 = a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0]; o5 = a[0]*b[5]+2*a[2]*b[2]+a[5]*b[0]
    if n9 == 9: o7 = a[0]*b[7]+a[1]*b[6]+a[6]*b[1]+a[7]*b[0]; o8 = a[0]*b[8]+a[2]*b[6]+a[6]*b[2]+a[8]*b[0]; o[6] = a[0]*b[6]+a[6]*b[0]; o[7] = o7; o[8] = o8
    o1 = a[0]*b[1]+a[1]*b[0]; o2 = a[0]*b[2]+a[2]*b[0]; o[0] = a[0]*b[0]; o[1] = o1; o[2] = o2; o[3] = o3; o[4] = o4; o[5] = o5
@njit(**FM)
def blend(r2, a, b, o, x, y, n9, vx, vy):                        # R11SQ2, tests: 0 within a of a corner, 1 beyond b, smooth between (cubic); o: value, slopes, second slopes, rates (shift only)
    r = np.sqrt(r2); z = (r-a)/(b-a); o[:] = 0.
    if z >= 1: o[0] = 1.; return
    if z <= 0: return
    f = z*z*(3-2*z); f1 = 6*z*(1-z)/(b-a); f2 = (6-12*z)/(b-a)**2; c, s = x/r, y/r; o[0] = f; o[1] = f1*c; o[2] = f1*s; o[3] = f2*c*c+f1*s*s/r; o[4] = (f2-f1/r)*c*s; o[5] = f2*s*s+f1*c*c/r
    if n9 == 9: o[6] = -(vx*o[1]+vy*o[2]); o[7] = -(o[3]*vx+o[4]*vy); o[8] = -(o[4]*vx+o[5]*vy)
@njit(**FM)
def ptest(x, y, S, SV, P, t, n9):
    """R11SQ2, tests on an upright box that shifts: other factors P. mode 1: (D/L)^2, no corner term; 2: 1/(r L) for 1/r^2; 3: P = 1 near the corners only; 4: P = 1 away from the corners only; +10: D the plain distance"""
    mode = int(S[1, 3, 1])-100; pd = mode >= 10; mode = mode % 10; L2 = S[0, 3, 1]; vx, vy = SV[0, 0, 0], SV[0, 0, 1]; d, c, u = np.zeros(9), np.zeros(9), np.zeros(9); lo, hi = S[0, 0], S[2, 0]
    if pd:
        ex = x-min(max(x, lo[0]), hi[0]); ey = y-min(max(y, lo[1]), hi[1]); d[0] = ex*ex+ey*ey; d[1] = 2*ex; d[2] = 2*ey; d[3] = 2. if ex != 0 else 0.; d[5] = 2. if ey != 0 else 0.
        if n9 == 9: d[6] = -(vx*d[1]+vy*d[2]); d[7] = -(d[3]*vx+d[4]*vy); d[8] = -(d[4]*vx+d[5]*vy)
    else: d[:] = P
    c[0] = L2; rm = 1e9; ix = iy = 0.
    for k in range(4):
        X, Y = x-S[k, 0, 0], y-S[k, 0, 1]; r = X*X+Y*Y; u[0] = r; u[1] = 2*X; u[2] = 2*Y; u[3] = 2; u[4] = 0; u[5] = 2
        if n9 == 9: u[6] = -2*(X*vx+Y*vy); u[7] = -2*vx; u[8] = -2*vy
        if r < rm: rm, ix, iy = r, X, Y
        if mode == 1: continue
        if mode == 2: l = np.sqrt(L2); fun(u, l/np.sqrt(r), -.5*l*r**-1.5, .75*l*r**-2.5, u, n9)
        else: fun(u, 1/r, -1/(r*r), 2/(r*r*r), u, n9)
        c += u
    mul(d, c, d, n9)
    if mode >= 3:                                                # 1 + B (P - 1), B = blend (3) or 1 - blend (4)
        blend(rm, S[2, 3, 1], S[3, 3, 1], c, ix, iy, n9, vx, vy)
        if mode == 4: c *= -1; c[0] += 1
        d[0] -= 1; mul(d, c, d, n9); d[0] += 1
    P[:] = d
@njit(**FM)
def way(x, y, S, SV, o, P, t, n9):                               # D and its slopes in o; the weight of the skin's table P = D^2 (1/L^2 + sum over corners of 1/r_c^2)
    o[:] = 0.
    for k in range(len(S)): share(x, y, S[k], SV[k], o, n9)
    J = o[0]; fun(o, 1/J, -1/(J*J), 2/(J*J*J), P, n9); d = 1/np.sqrt(J); fun(o, d, -.5*d/J, .75*d/(J*J), o, n9); c = t[0]; u = t[1]; c[:] = 0.; c[0] = abs(S[0, 3, 1])
    for k in range(len(S)):
        if S[k, 3, 0] > 0:
            X, Y = x-S[k, 0, 0], y-S[k, 0, 1]; r = X*X+Y*Y; u[0] = r; u[1] = 2*X; u[2] = 2*Y; u[3] = 2; u[4] = 0; u[5] = 2
            if n9 == 9: a, b = SV[k, 0, 0], SV[k, 0, 1]; u[6] = -2*(X*a+Y*b); u[7] = -2*a; u[8] = -2*b
            fun(u, 1/r, -1/(r*r), 2/(r*r*r), u, n9); c += u
    if S[0, 3, 1] == 0: P[:] = 0.; P[0] = 1.; return             # R11SQ2, key plain: the skin's table as it is, no factor
    if len(S) == 4 and S[1, 3, 1] >= 100: ptest(x, y, S, SV, P, t, n9); return
    mul(P, c, P, n9)
    if S[0, 3, 1] < 0: d = np.sqrt(P[0]); fun(P, d, .5/d, -.25/(d*P[0]), P, n9)         # planted
@njit(**FM)
def way0(x, y, S):
    J = 0.
    for k in range(len(S)):
        tx, ty = S[k, 1, 0]-S[k, 0, 0], S[k, 1, 1]-S[k, 0, 1]; l = np.sqrt(tx*tx+ty*ty); tx /= l; ty /= l; h = l/2; X = (x-S[k, 0, 0])*tx+(y-S[k, 0, 1])*ty-h; z = (x-S[k, 0, 0])*ty-(y-S[k, 0, 1])*tx; q = (h*h-X*X-z*z)/l; f = z*S[k, 2, 0]-q*S[k, 2, 1]; t = z*S[k, 2, 1]+q*S[k, 2, 0]; p = np.sqrt(z*z+q*q)
        if p == 0 or (t > 0 and f == 0): return 0.
        J += ((p+t)/(2*p*f*f) if t > 0 else 1/(2*p*(p-t)))*(1+f*S[k, 2, 1]/l)+S[k, 2, 0]**2/(4*l*p)
    return 1/np.sqrt(J)
@njit(**FM)
def pway(X, S):                                                  # P at many points (value and slopes), for the weak law
    o = np.empty((6, len(X))); D = np.zeros(9); P = np.zeros(9); t = np.zeros((2, 9)); Z = np.zeros_like(S)
    for i in range(len(X)): way(X[i, 0], X[i, 1], S, Z, D, P, t, 6); o[:, i] = P[:6]
    return o

# ---------- film pieces ----------
@njit(**FM)
def film(P, nv, tag, fz, SO, S, KO, K, theta, amin):
    """halve pieces where two coats act until no wider than theta x (D_b + D_c); at a skin corner until a tenth of the gap there. K: skin corners of every body."""
    nb = tag.shape[1]; N = 2*len(nv)+64; O = np.empty((N, NV, 2)); on = np.empty(N, np.int64); ot = np.empty((N, nb), np.int64); k = 0; st = np.empty((400, NV, 2)); sn = np.empty(400, np.int64); act = np.empty(nb, np.int64); D = np.empty((nb, NV+1)); A = np.empty((NV, 2))
    kd = np.empty((len(K), nb))
    for b in range(nb):
        for i in range(len(K)): kd[i, b] = way0(K[i, 0], K[i, 1], S[SO[b]:SO[b+1]]) if not KO[b] <= i < KO[b+1] else 0.
    for p in range(len(nv)):
        na = 0
        for b in range(nb):
            if tag[p, b] >= 0 and fz[tag[p, b]] > 0: act[na] = b; na += 1
        st[0] = P[p]; sn[0] = nv[p]; top = 1
        while top:
            top -= 1; n = sn[top]; Q = st[top].copy(); split = False
            if na > 1:
                w = 0.; i0 = j0 = 0; mx = my = 0.
                for i in range(n):
                    mx += Q[i, 0]/n; my += Q[i, 1]/n
                    for j in range(i):
                        d = np.hypot(Q[i, 0]-Q[j, 0], Q[i, 1]-Q[j, 1])
                        if d > w: w = d; i0, j0 = i, j
                lim = 1e30
                for a in range(na):
                    b = act[a]
                    for i in range(n): D[a, i] = way0(Q[i, 0], Q[i, 1], S[SO[b]:SO[b+1]])
                    D[a, n] = way0(mx, my, S[SO[b]:SO[b+1]])
                for a in range(na):
                    for c in range(a):
                        for i in range(n+1): lim = min(lim, theta*(max(D[a, i], 0)+max(D[c, i], 0)))
                if w > lim: split = True
                else:
                    for a in range(na):
                        b = act[a]
                        for q in range(KO[b], KO[b+1]):
                            for i in range(n):
                                if abs(Q[i, 0]-K[q, 0])+abs(Q[i, 1]-K[q, 1]) < 1e-11:
                                    for c in range(na):
                                        if c != a and w > .1*kd[q, act[c]]*(1+1e-9): split = True
                if split and w > 1e-9:
                    dx, dy = (Q[i0, 0]-Q[j0, 0])/w, (Q[i0, 1]-Q[j0, 1])/w; hx, hy = (Q[i0, 0]+Q[j0, 0])/2, (Q[i0, 1]+Q[j0, 1])/2
                    m = clip(Q, n, hx, hy, hx-dy*w, hy+dx*w, A)
                    if m > 2 and wide(A, m, amin): st[top, :m] = A[:m]; sn[top] = m; top += 1
                    m = clip(Q, n, hx, hy, hx+dy*w, hy-dx*w, A)
                    if m > 2 and wide(A, m, amin): st[top, :m] = A[:m]; sn[top] = m; top += 1
                    continue
            O, on, ot = _grow(O, on, ot, k); O[k, :n] = Q[:n]; on[k] = n; ot[k] = tag[p]; k += 1
    return O[:k], on[:k], ot[:k]

@njit(**FM)
def nearest(Q, n, c):                                            # least distance of a polygon from a point outside it or on it (0 inside)
    r = 1e30; inn = True
    for i in range(n):
        j = (i+1) % n; ax, ay = Q[i, 0]-c[0], Q[i, 1]-c[1]; ex, ey = Q[j, 0]-Q[i, 0], Q[j, 1]-Q[i, 1]; t = min(max(-(ax*ex+ay*ey)/(ex*ex+ey*ey), 0.), 1.); r = min(r, np.hypot(ax+t*ex, ay+t*ey))
        if ex*ay-ey*ax > 0: inn = False
    return 0. if inn else r
@njit(**FM)
def between(P, nv, tag, cap, amin):
    """a piece that reaches into two true round skins is cut by the straight line half way between them, so that each part meets one skin only"""
    nb = tag.shape[1]; N = 2*len(nv)+64; O = np.empty((N, NV, 2)); on = np.empty(N, np.int64); ot = np.empty((N, nb), np.int64); k = 0; A = np.empty((NV, 2)); st = np.empty((nb*nb+2, NV, 2)); sn = np.empty(nb*nb+2, np.int64)
    for p in range(len(nv)):
        st[0] = P[p]; sn[0] = nv[p]; top = 1
        while top:
            top -= 1; Q = st[top].copy(); n = sn[top]; b0 = c0 = -1
            for b in range(1, nb):
                i = tag[p, b]
                if i >= 0 and cap[i, 2] > 0 and nearest(Q, n, cap[i]) < cap[i, 2]-1e-15:
                    if b0 < 0: b0 = i
                    elif c0 < 0: c0 = i
            if c0 >= 0:
                dx, dy = cap[c0, 0]-cap[b0, 0], cap[c0, 1]-cap[b0, 1]; d = np.hypot(dx, dy); r = (cap[b0, 2]+d-cap[c0, 2])/2; hx, hy = cap[b0, 0]+dx/d*r, cap[b0, 1]+dy/d*r
                for sg in (1., -1.):
                    m = clip(Q, n, hx, hy, hx-sg*dy, hy+sg*dx, A)
                    if m > 2 and wide(A, m, amin): st[top, :m] = A[:m]; sn[top] = m; top += 1
                continue
            O, on, ot = _grow(O, on, ot, k); O[k, :n] = Q[:n]; on[k] = n; ot[k] = tag[p]; k += 1
    return O[:k], on[:k], ot[:k]

# ---------- points of the sums ----------
@njit(**FM)
def points(P, nv, tag, cap_, kor, TQ, TW, GX, GW):
    """points and weights piece by piece; a piece that crosses a true round skin is summed in strips by angle, from the skin or its lower side to its upper side."""
    nb = tag.shape[1]; n = len(nv); nq, ng = len(TW), len(GX); cap = 0
    for p in range(n): cap += max((nv[p]-2)*nq, (2*nv[p]+4)*ng*ng)
    X = np.empty((cap, 2)); W = np.empty(cap); ptr = np.zeros(n+1, np.int64); k = 0; an = np.empty(64); lost = 0.
    for p in range(n):
        Q = P[p]; m = nv[p]; hit = -1
        if area(Q, m) < 1e-20: ptr[p+1] = k; continue                  # round-off of a cut: nothing in it, and its points may lie on a skin
        for b in range(1, nb):
            i = tag[p, b]
            if i >= 0 and cap_[i, 2] > 0 and nearest(Q, m, cap_[i]) < cap_[i, 2]-1e-15: hit = i
        tip = -1                                                 # a skin's corner at one of the piece's: there the weight depends on the angle alone, so the sums run in rays from it
        for b in range(1, nb):
            i = tag[p, b]
            if i >= 0 and kor[i, 2] > 0:
                for j in range(m):
                    if abs(Q[j, 0]-kor[i, 0])+abs(Q[j, 1]-kor[i, 1]) < 1e-11: tip = j
        if hit < 0 and tip >= 0:
            whole = area(Q, m); tx, ty = Q[tip, 0], Q[tip, 1]
            for i in range(1, m-1):
                u, v = (tip+i) % m, (tip+i+1) % m; ax, ay = Q[u, 0]-tx, Q[u, 1]-ty; bx, by = Q[v, 0]-tx, Q[v, 1]-ty; a = ax*by-ay*bx
                if a < 2e-9*whole: continue
                for e in range(ng):
                    for g in range(ng): z = GX[g]; X[k, 0] = tx+GX[e]*(ax+z*(bx-ax)); X[k, 1] = ty+GX[e]*(ay+z*(by-ay)); W[k] = a*GW[e]*GX[e]*GW[g]; k += 1
        elif hit < 0:
            whole = area(Q, m)
            for i in range(1, m-1):
                ax, ay = Q[i, 0]-Q[0, 0], Q[i, 1]-Q[0, 1]; bx, by = Q[i+1, 0]-Q[0, 0], Q[i+1, 1]-Q[0, 1]; a = (ax*by-ay*bx)/2
                if a < 1e-9*whole: continue                    # three corners in line: its points would lie on a skin
                for q in range(nq): X[k, 0] = Q[0, 0]+TQ[q, 0]*ax+TQ[q, 1]*bx; X[k, 1] = Q[0, 1]+TQ[q, 0]*ay+TQ[q, 1]*by; W[k] = a*TW[q]; k += 1
        else:
            cx, cy, R = cap_[hit]; mx = my = 0.
            for i in range(m): mx += (Q[i, 0]-cx)/m; my += (Q[i, 1]-cy)/m
            a0 = np.arctan2(my, mx); c0, s0 = np.cos(a0), np.sin(a0); na = 0
            for i in range(m):
                j = (i+1) % m; ax, ay = (Q[i, 0]-cx)*c0+(Q[i, 1]-cy)*s0, -(Q[i, 0]-cx)*s0+(Q[i, 1]-cy)*c0; bx, by = (Q[j, 0]-cx)*c0+(Q[j, 1]-cy)*s0, -(Q[j, 0]-cx)*s0+(Q[j, 1]-cy)*c0
                an[na] = np.arctan2(ay, ax); na += 1; ex, ey = bx-ax, by-ay; A = ex*ex+ey*ey; B = ax*ex+ay*ey; C = ax*ax+ay*ay-R*R; d = B*B-A*C
                if d > 0:
                    for sg in (-1., 1.):
                        t = (-B+sg*np.sqrt(d))/A
                        if 0 < t < 1: an[na] = np.arctan2(ay+t*ey, ax+t*ex); na += 1
            ang = np.sort(an[:na])
            for q in range(na-1):
                u, v = ang[q], ang[q+1]
                if v-u < 1e-13: continue
                for g in range(ng):
                    a = u+(v-u)*GX[g]; ca, sa = np.cos(a0+a), np.sin(a0+a); lo, hi = 0., 1e30
                    for i in range(m):                           # the ray against each side: left of it is inside
                        j = (i+1) % m; ex, ey = Q[j, 0]-Q[i, 0], Q[j, 1]-Q[i, 1]; den = ex*sa-ey*ca; num = ex*(Q[i, 1]-cy)-ey*(Q[i, 0]-cx)
                        if den > 0: lo = max(lo, num/den)
                        elif den < 0: hi = min(hi, num/den)
                        elif num > 0: hi = -1.
                    lo = max(lo, R)
                    if hi-lo < 1e-13*(R+abs(cx)+abs(cy)): continue              # its points would lie on the skin
                    for e in range(ng): r = lo+(hi-lo)*GX[e]; X[k, 0] = cx+r*ca; X[k, 1] = cy+r*sa; W[k] = GW[g]*GW[e]*(v-u)*(hi-lo)*r; k += 1
        ptr[p+1] = k
    return X[:k], W[:k], ptr

# ---------- weights and sums ----------
@njit(**FM)
def shares(V, dV, o):                                            # slopes of the three shares of a small triangle, its middle speed and speed slopes
    x0, y0, x1, y1, x2, y2 = V[0, 0], V[0, 1], V[1, 0], V[1, 1], V[2, 0], V[2, 1]; d = (x1-x0)*(y2-y0)-(y1-y0)*(x2-x0); g = o[0]
    g[0, 0] = (y1-y2)/d; g[0, 1] = (x2-x1)/d; g[1, 0] = (y2-y0)/d; g[1, 1] = (x0-x2)/d; g[2, 0] = (y0-y1)/d; g[2, 1] = (x1-x0)/d
    for i in range(2):
        for j in range(2): o[1][i, j] = dV[0, i]*g[0, j]+dV[1, i]*g[1, j]+dV[2, i]*g[2, j]
@njit(**FM)
def cubics(x, y, V, dV, g, G, o, n9):                            # the ten cubics with their slopes and rates (they ride with the triangle)
    l0 = 1+(x-V[0, 0])*g[0, 0]+(y-V[0, 1])*g[0, 1]; l1 = (x-V[0, 0])*g[1, 0]+(y-V[0, 1])*g[1, 1]; l2 = 1-l0-l1; p0 = (1., l0, l0*l0, l0**3); p1 = (1., l1, l1*l1, l1**3); p2 = (1., l2, l2*l2, l2**3)
    vx = dV[0, 0]*l0+dV[1, 0]*l1+dV[2, 0]*l2; vy = dV[0, 1]*l0+dV[1, 1]*l1+dV[2, 1]*l2
    for r in range(10):
        a, b, c = POW[r]; m = MULT[r]; pa = p0[a]; pb = p1[b]; pc = p2[c]
        qa = a*p0[a-1] if a else 0.; qb = b*p1[b-1] if b else 0.; qc = c*p2[c-1] if c else 0.
        ra = a*(a-1)*p0[a-2] if a > 1 else 0.; rb = b*(b-1)*p1[b-2] if b > 1 else 0.; rc = c*(c-1)*p2[c-2] if c > 1 else 0.
        d0, d1, d2 = m*qa*pb*pc, m*pa*qb*pc, m*pa*pb*qc; h00, h11, h22, h01, h12, h02 = m*ra*pb*pc, m*pa*rb*pc, m*pa*pb*rc, m*qa*qb*pc, m*pa*qb*qc, m*qa*pb*qc
        gx = d0*g[0, 0]+d1*g[1, 0]+d2*g[2, 0]; gy = d0*g[0, 1]+d1*g[1, 1]+d2*g[2, 1]
        ux = h00*g[0, 0]+h01*g[1, 0]+h02*g[2, 0]; vx1 = h01*g[0, 0]+h11*g[1, 0]+h12*g[2, 0]; wx = h02*g[0, 0]+h12*g[1, 0]+h22*g[2, 0]
        uy = h00*g[0, 1]+h01*g[1, 1]+h02*g[2, 1]; vy1 = h01*g[0, 1]+h11*g[1, 1]+h12*g[2, 1]; wy = h02*g[0, 1]+h12*g[1, 1]+h22*g[2, 1]
        hxx = ux*g[0, 0]+vx1*g[1, 0]+wx*g[2, 0]; hxy = ux*g[0, 1]+vx1*g[1, 1]+wx*g[2, 1]; hyy = uy*g[0, 1]+vy1*g[1, 1]+wy*g[2, 1]
        o[0, r] = m*pa*pb*pc; o[1, r] = gx; o[2, r] = gy; o[3, r] = hxx; o[4, r] = hxy; o[5, r] = hyy
        if n9 == 9: o[6, r] = -(vx*gx+vy*gy); o[7, r] = -(G[0, 0]*gx+G[1, 0]*gy+hxx*vx+hxy*vy); o[8, r] = -(G[0, 1]*gx+G[1, 1]*gy+hxy*vx+hyy*vy)
@njit(**FM)
def motions(x, y, q, v, o, n9):                                  # 1, y, -x, -r^2/2 about the body's middle: the flow of a shift and a turn
    X, Y = x-q[0], y-q[1]; o[:, 10:14] = 0.; o[0, 10] = 1; o[0, 11] = Y; o[2, 11] = 1; o[0, 12] = -X; o[1, 12] = -1; o[0, 13] = -(X*X+Y*Y)/2; o[1, 13] = -X; o[2, 13] = -Y; o[3, 13] = -1; o[5, 13] = -1
    if n9 == 9: o[6, 11] = -v[1]; o[6, 12] = v[0]; o[6, 13] = X*v[0]+Y*v[1]; o[7, 13] = v[0]; o[8, 13] = v[1]
@njit(**FM)
def weights(x, y, na, act, isf, F, SO, S, SV, second, own, wS, wT, D, PS, tmp, n9):
    """second: 0 = the table shares the motion's weight; 1 = R9 as the page had it at 21:10; 2 = R9 of the addendum: through w_b"""
    # act: bodies whose grid is here (0 first), isf: their fade is not nought, F: their fades. wS: the weight of a body's motion (and of the room's table), wT: of its table: the same, or R9's second weight.
    nb = len(SO)-1; one = tmp[0]; one[:] = 0.; one[0] = 1.; films = 0
    for a in range(na): films += isf[a]
    g2 = False
    for a in range(1, na): g2 = g2 or (second > 0 and isf[a] and not own[act[a]])      # own: the table is the motion itself (matter that bends)
    for b in range(nb):
        need = g2
        for a in range(na):
            if act[a] == b and isf[a] and films > 1: need = True
        if need: way(x, y, S[SO[b]:SO[b+1]], SV[SO[b]:SO[b+1]], D[b], PS[b], tmp[6:8], n9)
    s, r, t, u = tmp[1], tmp[2], tmp[3], tmp[4]; wS[0] = one
    for a in range(1, na):
        b = act[a]; wS[a] = F[a]; wT[a] = F[a]
        if not isf[a]: wS[a] = 0.; wT[a] = 0.; continue
        g2 = second > 0 and not own[b]
        if g2:
            u[:] = 0.; one2 = tmp[5]; one2[:] = 0.; one2[0] = 1.
            for c in range(nb):
                if c != b:
                    s[:] = D[b]+D[c]; fun(s, 1/s[0], -1/s[0]**2, 2/s[0]**3, r, n9); u += r
                    if second == 2: mul(D[b], r, t, n9); t *= 2; t[0] += 1; fun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3, t, n9); mul(one2, t, one2, n9)
            if second == 2: mul(u, one2, u, n9)
            mul(PS[b], u, u, n9)
            if second == 1: mul(wT[a], u, wT[a], n9)
            else: wT[a] = u
        for e in range(na):
            c = act[e]
            if c == b or not isf[e]: continue
            s[:] = D[b]+D[c]; fun(s, 1/s[0], -1/s[0]**2, 2/s[0]**3, r, n9); mul(D[b], r, t, n9)
            fun(t, t[0]*t[0]*(3-2*t[0]), 6*t[0]*(1-t[0]), 6-12*t[0], u, n9); mul(F[e], u, u, n9); u *= -1; u[0] += 1; mul(wS[a], u, wS[a], n9)
            if g2 and second == 1: fun(t, t[0]*(2-t[0]), 2-2*t[0], -2., u, n9); mul(F[e], u, u, n9); u *= -1; u[0] += 1; mul(wT[a], u, wT[a], n9)
        if not g2: wT[a] = wS[a]
        elif second == 2: mul(wT[a], wS[a], wT[a], n9)
        wS[0] -= wS[a]
    wT[0] = wS[0]

@njit(parallel=True, **FM)
def sums(X, W, ptr, tag, grp, off, V, dV, C, dC, fC, dfC, fz, col, zc, q, qv, SO, S, SV, second, own, rh, mu, want, xm, moving, bad):
    """want: 1 = M, 2 = K, 4 = N carried by the flow with amounts xm, 8 = only the totals (rho u^2, loss, area of every weight, sums of the two speeds) of the field xm. Pieces come sorted; grp: first piece of every group with the same triangles; off: first entry of its block."""
    ng = len(grp)-1; nb = tag.shape[1]; ne = off[-1] if want != 8 else 0; rows = np.empty(ne, np.int32); cols = np.empty(ne, np.int32); vM = np.zeros(ne if want & 1 else 0); vK = np.zeros(ne if want & 2 else 0); vN = np.zeros(ne if want & 4 else 0); tot = np.zeros((ng, 5+nb)); n9 = 9 if want & 4 else 6
    for g in prange(ng):
        act = np.zeros(nb, np.int64); isf = np.zeros(nb, np.int64); t0 = tag[grp[g]]; na = 1; allin = False
        for b in range(1, nb):
            if t0[b] >= 0: act[na] = b; na += 1
            if t0[b] >= 0 and fz[t0[b]] == 2: allin = True
        inside = t0[0] < 0; isf[0] = 0 if inside else fz[t0[0]] > 0; skip0 = allin and not isf[0]; rho = rh[act[1]] if inside else rh[0]; muh = 0. if inside else mu      # inside matter: its own density, no water's loss
        for a in range(1, na): isf[a] = 1
        cl = np.empty(16*nb, np.int64); sl = np.empty((nb, 3), np.int64); nd = nal = 0      # slots: first small function, first amount
        for a in range(na):
            b = act[a]; sl[a, 0] = nal; sl[a, 1] = nd; sl[a, 2] = 14 if (a and zc[b] >= 0) else 10
            if a == 0 and skip0: sl[a, 2] = 0; continue
            for i in range(12): cl[nd+i] = col[t0[b], i]
            if sl[a, 2] == 14:
                for i in range(4): cl[nd+12+i] = zc[b]+i
            nd += sl[a, 2]+2; nal += sl[a, 2]
        LM = np.zeros((nd, nd)); LK = np.zeros((nd, nd)); LN = np.zeros((nd, nd)); xl = np.zeros(nd); xa = np.zeros(nal); TT = np.zeros((nal, nd)); dT = np.zeros((nal, nd))
        for i in range(nd):
            if cl[i] >= 0: xl[i] = xm[cl[i]]
        gl = np.empty((nb, 3, 2)); gv = np.empty((nb, 2, 2)); B = np.zeros((9, 14)); F = np.zeros((nb, 9)); wS = np.zeros((nb, 9)); wT = np.zeros((nb, 9)); D = np.zeros((nb, 9)); PS = np.zeros((nb, 9)); tmp = np.empty((8, 9)); P = np.zeros((9, nal))
        np_ = 0
        for p in range(grp[g], grp[g+1]): np_ = max(np_, ptr[p+1]-ptr[p])
        Ux = np.empty((np_, nal)); Uy = np.empty((np_, nal)); Wx = np.empty((np_, nal)); Wy = np.empty((np_, nal)); E1 = np.empty((np_, nal)); E2 = np.empty((np_, nal)); Rx = np.empty((np_, nal)); Ry = np.empty((np_, nal))
        for p in range(grp[g], grp[g+1]):
            tg = tag[p]
            for a in range(na):
                k = max(tg[act[a]], 0); shares(V[k], dV[k], (gl[a], gv[a])); i0, j0, m = sl[a]
                if m:
                    TT[i0:i0+10, j0:j0+12] = C[k]
                    if moving: dT[i0:i0+10, j0:j0+12] = dC[k]
                    for i in range(m-10): TT[i0+10+i, j0+12+i] = 1.
            for i in range(nal):
                xa[i] = 0.
                for j in range(nd): xa[i] += TT[i, j]*xl[j]
            n = ptr[p+1]-ptr[p]
            for z in range(n):
                x, y = X[ptr[p]+z]; w = W[ptr[p]+z]
                for a in range(na):                              # fades first (they are functions of the same table)
                    k = tg[act[a]]; F[a] = 0.
                    if isf[a]:
                        cubics(x, y, V[k], dV[k], gl[a], gv[a], B, n9)
                        for e in range(n9):
                            for r in range(10): F[a, e] += B[e, r]*fC[k, r]
                        if moving:
                            for r in range(10): F[a, 6] += B[0, r]*dfC[k, r]; F[a, 7] += B[1, r]*dfC[k, r]; F[a, 8] += B[2, r]*dfC[k, r]
                weights(x, y, na, act, isf, F, SO, S, SV, second, own, wS, wT, D, PS, tmp, n9)
                if want == 8:
                    for a in range(na): tot[g, 3+act[a]] += w*wS[a, 0]
                for a in range(na):
                    i0, j0, m = sl[a]
                    if m == 0: continue
                    k = tg[act[a]]; cubics(x, y, V[k], dV[k], gl[a], gv[a], B, n9)
                    if m == 14: motions(x, y, q[act[a]], qv[act[a]], B, n9)
                    for (r0, r1, Q) in ((0, 10, wT[a]), (10, m, wS[a])):
                        for r in range(r0, r1):
                            i = i0+r; P[1, i] = Q[0]*B[1, r]+Q[1]*B[0, r]; P[2, i] = Q[0]*B[2, r]+Q[2]*B[0, r]
                            P[3, i] = Q[0]*B[3, r]+2*Q[1]*B[1, r]+Q[3]*B[0, r]; P[4, i] = Q[0]*B[4, r]+Q[1]*B[2, r]+Q[2]*B[1, r]+Q[4]*B[0, r]; P[5, i] = Q[0]*B[5, r]+2*Q[2]*B[2, r]+Q[5]*B[0, r]
                            if n9 == 9: P[7, i] = Q[0]*B[7, r]+Q[1]*B[6, r]+Q[6]*B[1, r]+Q[7]*B[0, r]; P[8, i] = Q[0]*B[8, r]+Q[2]*B[6, r]+Q[6]*B[2, r]+Q[8]*B[0, r]
                if want == 8:
                    ux = uy = e1 = e2 = 0.
                    for i in range(nal): ux += P[2, i]*xa[i]; uy += P[1, i]*xa[i]; e1 += (P[3, i]-P[5, i])*xa[i]; e2 += 2*P[4, i]*xa[i]
                    tot[g, 0] += rho*w*(ux*ux+uy*uy); tot[g, 1] += muh*w*(e1*e1+e2*e2); tot[g, 2] += w; tot[g, 3+nb] += w*ux; tot[g, 4+nb] -= w*uy; continue
                c1 = c2 = 0.
                if want & 4:
                    for i in range(nal): c1 += P[2, i]*xa[i]; c2 -= P[1, i]*xa[i]
                for i in range(nal):
                    Ux[z, i] = P[2, i]; Uy[z, i] = -P[1, i]; Wx[z, i] = w*P[2, i]; Wy[z, i] = -w*P[1, i]
                    if want & 2: E1[z, i] = P[3, i]-P[5, i]; E2[z, i] = 2*P[4, i]
                    if want & 4: Rx[z, i] = P[8, i]+c1*P[4, i]+c2*P[5, i]; Ry[z, i] = -P[7, i]-c1*P[3, i]-c2*P[4, i]
            if want == 8: continue
            if want & 1 or (want & 4 and moving):
                A = rho*(Wx[:n].T@Ux[:n]+Wy[:n].T@Uy[:n]); H = A@TT
                if want & 1: LM += TT.T@H
                if want & 4 and moving: LN += TT.T@(A@dT)
            if want & 2:
                for z in range(n):
                    w = np.sqrt(muh*W[ptr[p]+z])
                    for i in range(nal): E1[z, i] *= w; E2[z, i] *= w
                LK += TT.T@((E1[:n].T@E1[:n]+E2[:n].T@E2[:n])@TT)
            if want & 4: LN += TT.T@((rho*(Wx[:n].T@Rx[:n]+Wy[:n].T@Ry[:n]))@TT)
        if want == 8: continue
        o = off[g]
        for i in range(nd):
            for j in range(nd):
                if cl[i] >= 0 and cl[j] >= 0: rows[o] = cl[i]; cols[o] = cl[j]
                else: rows[o] = bad; cols[o] = bad
                if want & 1: vM[o] = LM[i, j]
                if want & 2: vK[o] = LK[i, j]
                if want & 4: vN[o] = LN[i, j]
                o += 1
    return rows, cols, vM, vK, vN, tot
@njit(cache=True)
def blocks(tag, fz, zc):
    """groups of pieces with the same whole triangles, and the size of every block"""
    n, nb = tag.shape; grp = [0]
    for p in range(1, n):
        for b in range(nb):
            if tag[p, b]//3 != tag[p-1, b]//3 or (tag[p, b] < 0) != (tag[p-1, b] < 0): grp.append(p); break
    grp.append(n); off = np.zeros(len(grp), np.int64)
    for g in range(len(grp)-1):
        t = tag[grp[g]]; nd = 0; allin = False
        for b in range(1, nb):
            if t[b] >= 0: nd += 16 if zc[b] >= 0 else 12; allin = allin or fz[t[b]] == 2
        if not (allin and (t[0] < 0 or fz[t[0]] == 0)): nd += 12
        off[g+1] = off[g]+nd*nd
    return np.array(grp), off

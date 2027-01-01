# the faded curl form in the plane, one step; the skin's weight is the thing under test.  Own program.
import os, sys, json, time, numpy as np, scipy.sparse as sp, numba as nb
from numba import njit
from outl import *; from scene import scene
from msh import refine
IDX = np.array([(3,0,0),(0,3,0),(0,0,3),(2,1,0),(2,0,1),(1,2,0),(0,2,1),(1,0,2),(0,1,2),(1,1,1)]); MUL = np.array([1,1,1,3,3,3,3,3,3,6.])
POS = {tuple(i): k for k, i in enumerate(IDX)}
def hct(V, T):
    """Bezier numbers of the 12 functions in the three small triangles (V_k, V_k+1, C); ends' numbers; edges"""
    nt = len(T); P = V[T]; C = P.mean(1); E = np.stack([np.sort(T[:, [k, (k+1) % 3]], 1) for k in range(3)], 1)
    U, inv = np.unique(E.reshape(-1, 2), axis=0, return_inverse=True); inv = inv.reshape(nt, 3)
    B = np.zeros((nt, 3, 10, 12)); G = np.zeros((nt, 3, 3, 3)); up = lambda b, e: POS[tuple(np.add(b, np.eye(3, dtype=int)[e]))]
    for k in range(3):
        i, j = k, (k+1) % 3; Vi, Vj = P[:, i], P[:, j]; b = B[:, k]
        for (q, me, a, o) in ((POS[(3,0,0)], i, None, None), (POS[(0,3,0)], j, None, None), (POS[(2,1,0)], i, Vj-Vi, 0), (POS[(2,0,1)], i, C-Vi, 0), (POS[(1,2,0)], j, Vi-Vj, 0), (POS[(0,2,1)], j, C-Vj, 0)):
            b[:, q, 3*me] = 1
            if a is not None: b[:, q, 3*me+1] = a[:, 0]/3; b[:, q, 3*me+2] = a[:, 1]/3
        M = np.stack([np.ones((nt, 3)), np.stack([Vi[:, 0], Vj[:, 0], C[:, 0]], 1), np.stack([Vi[:, 1], Vj[:, 1], C[:, 1]], 1)], 1); G[:, k] = np.linalg.inv(M)   # lam_a = G[a,0]+G[a,1]x+G[a,2]y
        lo, hi = V[E[:, k, 0]], V[E[:, k, 1]]; d = hi-lo; n = np.stack([-d[:, 1], d[:, 0]], 1)/np.linalg.norm(d, axis=1)[:, None]
        a = np.einsum('tax,tx->ta', G[:, k, :, 1:], n); r = np.zeros((nt, 12)); r[:, 9+k] = 1/3
        for bb, w in (((2,0,0), .25), ((1,1,0), .5), ((0,2,0), .25)):
            for e in range(3):
                if bb == (1,1,0) and e == 2: continue
                r -= w*a[:, e, None]*b[:, up(bb, e)]
        b[:, POS[(1,1,1)]] = r/(.5*a[:, 2])[:, None]
    c = [(B[:, i, POS[(2,0,1)]]+B[:, i, POS[(1,1,1)]]+B[:, (i+2) % 3, POS[(1,1,1)]])/3 for i in range(3)]
    for k in range(3): B[:, k, POS[(1,0,2)]] = c[k]; B[:, k, POS[(0,1,2)]] = c[(k+1) % 3]; B[:, k, 2] = (c[0]+c[1]+c[2])/3
    return B*MUL[None, None, :, None], G, U, inv, C
def amounts(V, U, val, grad):
    d = V[U[:, 1]]-V[U[:, 0]]; n = np.stack([-d[:, 1], d[:, 0]], 1)/np.linalg.norm(d, axis=1)[:, None]; return np.concatenate([np.column_stack([val, grad]).ravel(), np.einsum('ij,ij->i', n, (grad[U[:, 0]]+grad[U[:, 1]])/2)])
# ---- jets: (value, x, y, xx, xy, yy)
@njit(inline='always')
def mul(a, b): return (a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[2]*b[0], a[0]*b[3]+2*a[1]*b[1]+a[3]*b[0], a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0], a[0]*b[5]+2*a[2]*b[2]+a[5]*b[0])
@njit(inline='always')
def lin(s, a, t, b): return (s*a[0]+t*b[0], s*a[1]+t*b[1], s*a[2]+t*b[2], s*a[3]+t*b[3], s*a[4]+t*b[4], s*a[5]+t*b[5])
@njit(inline='always')
def fun(a, f, g, h): return (f, g*a[1], g*a[2], g*a[3]+h*a[1]*a[1], g*a[4]+h*a[1]*a[2], g*a[5]+h*a[2]*a[2])
@njit(inline='always')
def inv(a): v = 1/a[0]; return fun(a, v, -v*v, 2*v*v*v)
@njit(inline='always')
def root(a): v = np.sqrt(a[0]); return fun(a, v, .5/v, -.25/(v*a[0]))
LL = (float(os.environ.get('LL', '1')),)     # the far length in the weight (1 by the text)
ONE = (1., 0., 0., 0., 0., 0.); ZERO = (0., 0., 0., 0., 0., 0.)
@njit
def share(s, x, y, unify):
    if s[0] == 0:
        ex, ey, ln = s[3], s[4], s[5]; s1 = ((s[1]-x)*ex+(s[2]-y)*ey, -ex, -ey, 0., 0., 0.); s2 = (s1[0]+ln, -ex, -ey, 0., 0., 0.); Y = ((x-s[1])*-ey+(y-s[2])*ex, -ey, ex, 0., 0., 0.)
        if unify:   # the arc's formula for a side: f = Y, t = (h^2 - xi^2 - Y^2) / (2 h)
            h = ln/2; xi = lin(-.5, s1, -.5, s2); t = lin(-1/(2*h), lin(1, mul(xi, xi), 1, mul(Y, Y)), h/2, ONE); return tail(Y, t)
        yy = mul(Y, Y); r1 = root(lin(1, mul(s1, s1), 1, yy)); r2 = root(lin(1, mul(s2, s2), 1, yy))
        if s1[0]*s2[0] > 0: return mul(lin(.5*ln, s1, .5*ln, s2), inv(mul(mul(r1, r2), lin(1, mul(s2, r1), 1, mul(s1, r2)))))
        return mul(lin(.5, mul(s2, inv(r2)), -.5, mul(s1, inv(r1))), inv(yy))
    X = x-s[1]; Z = y-s[2]; R = s[3]; rr = (X*X+Z*Z, 2*X, 2*Z, 2., 0., 2.); f = lin(.5/R, rr, -.5*R, ONE)
    if s[8] > 0: return inv(mul(f, f))          # full circle
    S = (X*s[4]+Z*s[5], s[4], s[5], 0., 0., 0.); cw, sw = s[6], s[7]; t = lin(1/sw, S, -.5*cw/(R*sw), lin(1, rr, R*R, ONE)); return tail(f, t)
@njit
def tail(f, t):
    p = root(lin(1, mul(f, f), 1, mul(t, t)))
    if t[0] < 0: return lin(.5, inv(mul(p, lin(1, p, -1, t))), 0, ZERO)
    return mul(lin(.5, ONE, .5, mul(t, inv(p))), inv(mul(f, f)))
@njit
def way(segs, a, b, x, y, unify):
    I = ZERO
    for i in range(a, b): I = lin(1, I, 1, share(segs[i], x, y, unify))
    v = 1/np.sqrt(I[0]); return fun(I, v, -.5*v/I[0], .75*v/I[0]**2), inv(I)
@njit
def weightP(D, D2, cor, a, b, x, y, rule):      # rule 0: one weight; 1: sharp (1); 2: round (D^2); 3: planted (one power less)
    if rule == 1: return ONE
    if rule == 2: return D2
    c = (1/LL[0]**2, 0., 0., 0., 0., 0.)
    for i in range(a, b):
        X = x-cor[i, 0]; Z = y-cor[i, 1]; c = lin(1, c, 1, inv((X*X+Z*Z, 2*X, 2*Z, 2., 0., 2.)))
    if rule == 3: return mul(D, root(c))
    return mul(D2, c)
@njit
def table(B, G, x, y, N, out):                    # out[12, 6] of one small triangle
    l = (G[0, 0]+G[0, 1]*x+G[0, 2]*y, G[1, 0]+G[1, 1]*x+G[1, 2]*y, G[2, 0]+G[2, 1]*x+G[2, 2]*y)
    L = ((l[0], G[0, 1], G[0, 2], 0., 0., 0.), (l[1], G[1, 1], G[1, 2], 0., 0., 0.), (l[2], G[2, 1], G[2, 2], 0., 0., 0.))
    q00 = mul(L[0], L[0]); q11 = mul(L[1], L[1]); q22 = mul(L[2], L[2]); q01 = mul(L[0], L[1])
    Q = (mul(q00, L[0]), mul(q11, L[1]), mul(q22, L[2]), mul(q00, L[1]), mul(q00, L[2]), mul(q11, L[0]), mul(q11, L[2]), mul(q22, L[0]), mul(q22, L[1]), mul(q01, L[2]))
    for d in range(12):
        for m in range(6): out[d, m] = 0
        for i in range(10):
            c = B[i, d]
            if c != 0:
                for m in range(6): out[d, m] += c*Q[i][m]
# ---- cutting and sums
@njit
def clip(P, n, T, W):        # P convex, by triangle T (anticlockwise); returns n, result in P
    for k in range(3):
        ax, ay = T[k, 0], T[k, 1]; ex, ey = T[(k+1) % 3, 0]-ax, T[(k+1) % 3, 1]-ay; m = 0; le = np.sqrt(ex*ex+ey*ey); ex /= le; ey /= le
        for i in range(n):
            j = (i+1) % n; di = ex*(P[i, 1]-ay)-ey*(P[i, 0]-ax); dj = ex*(P[j, 1]-ay)-ey*(P[j, 0]-ax)
            if di >= 0: W[m, 0] = P[i, 0]; W[m, 1] = P[i, 1]; m += 1
            if (di > 0 and dj < 0) or (di < 0 and dj > 0): s = di/(di-dj); W[m, 0] = P[i, 0]+s*(P[j, 0]-P[i, 0]); W[m, 1] = P[i, 1]+s*(P[j, 1]-P[i, 1]); m += 1
        n = m
        if n < 3: return 0
        for i in range(n): P[i, 0] = W[i, 0]; P[i, 1] = W[i, 1]
    return n
@njit
def rays(t, s, th, nth, gx, gw, out, m):     # triangle t less the sliver between the chords and the arc s; angles th[] of the chord ends
    cx, cy, R = s[1], s[2], s[3]; ng = len(gx); a = np.empty(20); mx = (t[0, 0]+t[1, 0]+t[2, 0])/3-cx; my = (t[0, 1]+t[1, 1]+t[2, 1])/3-cy; r0 = np.hypot(mx, my); mx /= r0; my /= r0; n = 0
    base = np.arctan2(my, mx)
    for i in range(3): X = t[i, 0]-cx; Y = t[i, 1]-cy; a[n] = np.arctan2(mx*Y-my*X, mx*X+my*Y); n += 1
    lo = min(a[0], a[1], a[2]); hi = max(a[0], a[1], a[2])
    for i in range(3):
        X = t[i, 0]-cx; Y = t[i, 1]-cy; ex = t[(i+1) % 3, 0]-t[i, 0]; ey = t[(i+1) % 3, 1]-t[i, 1]; A = ex*ex+ey*ey; Bq = X*ex+Y*ey; C = X*X+Y*Y-R*R; d = Bq*Bq-A*C
        if d > 0:
            for sg in (-1., 1.):
                u = (-Bq+sg*np.sqrt(d))/A
                if 0 < u < 1: a[n] = np.arctan2(mx*(Y+u*ey)-my*(X+u*ex), mx*(X+u*ex)+my*(Y+u*ey)); n += 1
    t0 = min(th[0], th[nth-1]); t1 = max(th[0], th[nth-1]); hollow = th[nth-1] < th[0]
    for e in (t0, t1):
        q = (e-base+np.pi) % (2*np.pi)-np.pi
        if lo < q < hi: a[n] = q; n += 1
    a[:n].sort()
    for k in range(n-1):
        w = a[k+1]-a[k]
        if w < 1e-13: continue
        am = a[k]+w/2; full = base+am; full = t0+(full-t0) % (2*np.pi); inr = full < t1; act = False
        for g in range(-1, ng):
            z = am if g < 0 else a[k]+w*gx[g]; dx = mx*np.cos(z)-my*np.sin(z); dy = my*np.cos(z)+mx*np.sin(z); r1 = 1e300; r2 = -1e300
            for i in range(3):
                X = t[i, 0]-cx; Y = t[i, 1]-cy; ex = t[(i+1) % 3, 0]-t[i, 0]; ey = t[(i+1) % 3, 1]-t[i, 1]; c1 = dx*Y-dy*X; c2 = c1+dx*ey-dy*ex
                if c1*c2 <= 0 and c1 != c2: u = c1/(c1-c2); r = dx*(X+u*ex)+dy*(Y+u*ey); r1 = min(r1, r); r2 = max(r2, r)
            if r2 <= r1: continue
            if g < 0:
                if inr:
                    j = 0
                    while j < nth-2 and not (min(th[j], th[j+1]) <= full <= max(th[j], th[j+1])): j += 1
                    if hollow:   # body between R and the tangents' line
                        act = r2 > R and r1 < R*1.5 and r2 < polyr(th, nth, full, R)+1e-10
                    else: h = (th[j+1]-th[j])/2; rc = R*np.cos(h)/np.cos(full-th[j]-h); act = r1 < R and r1 > rc-1e-10
                continue
            if act:
                if hollow: r2 = max(min(r2, R), r1)
                else: r1 = min(max(r1, R), r2)
            if r2-r1 < 1e-13: continue
            for h in range(ng): r = r1+(r2-r1)*gx[h]; ww = gw[g]*w*gw[h]*(r2-r1)*r; out[m, 0] = cx+r*dx; out[m, 1] = cy+r*dy; out[m, 2] = ww; m += (ww > 0)
    return m
@njit
def chordr(th, nth, a, R):
    j = 0
    while j < nth-2 and not (min(th[j], th[j+1]) <= a <= max(th[j], th[j+1])): j += 1
    h = (th[j+1]-th[j])/2; return R*np.cos(h)/np.cos(a-th[j]-h)
@njit
def mindist(t, x, y):
    d = 1e300
    for k in range(3):
        ax = t[k, 0]; ay = t[k, 1]; ex = t[(k+1) % 3, 0]-ax; ey = t[(k+1) % 3, 1]-ay; u = min(max(((x-ax)*ex+(y-ay)*ey)/(ex*ex+ey*ey), 0.), 1.); d = min(d, np.hypot(ax+u*ex-x, ay+u*ey-y))
    return d
@njit
def polyr(th, nth, a, R):     # the tangents' line of a hollow arc: touching points: both ends and the cuts between
    j = 0
    while j < nth-2 and not (min(th[j], th[j+1]) <= a <= max(th[j], th[j+1])): j += 1
    m = (th[j]+th[j+1])/2; e = th[j] if abs(a-th[j]) < abs(a-th[j+1]) else th[j+1]; return R/np.cos(a-e)
@njit
def points(P, n, nbod, act, segs, so, cor, co, chord, cho, theta, thc, flo, gx, gw, out, unify, pair):
    st = np.empty((400, 3, 2)); ns = 0; m = 0; ng = len(gx); D = np.empty(3); big = 0
    for i in range(1, n-1):
        for q in range(2): st[ns, 0, q] = P[0, q]; st[ns, 1, q] = P[i, q]; st[ns, 2, q] = P[i+1, q]
        ns += 1
    while ns > 0:
        ns -= 1; t = st[ns].copy(); ar = ((t[1, 0]-t[0, 0])*(t[2, 1]-t[0, 1])-(t[1, 1]-t[0, 1])*(t[2, 0]-t[0, 0]))
        if ar < 1e-20: continue
        l2 = 0.; kk = 0
        for k in range(3):
            e = (t[(k+1) % 3, 0]-t[k, 0])**2+(t[(k+1) % 3, 1]-t[k, 1])**2
            if e > l2: l2 = e; kk = k
        le = np.sqrt(l2)
        if ar < 1e-12*le: continue
        gx_ = (t[0, 0]+t[1, 0]+t[2, 0])/3; gy_ = (t[0, 1]+t[1, 1]+t[2, 1])/3; split = False
        if act > 0 and le > flo:
            for i in range(co[0], co[nbod]):
                rc = np.hypot(gx_-cor[i, 0], gy_-cor[i, 1])
                if le > thc*rc: split = True
            if pair and not split:
                for k in range(4):
                    if k == 3: x = gx_; y = gy_
                    else: x = .97*t[k, 0]+.03*gx_; y = .97*t[k, 1]+.03*gy_
                    s1 = 1e300; s2 = 1e300
                    for b in range(nbod+1):
                        I = 0.
                        for i in range(so[b], so[b+1]): I += share(segs[i], x, y, unify)[0]
                        d = 1/np.sqrt(I)
                        if d < s1: s2 = s1; s1 = d
                        elif d < s2: s2 = d
                    if le > theta*(s1+s2): split = True; break
        if split and ns < 390:
            a, b, c = kk, (kk+1) % 3, (kk+2) % 3; x = (t[a, 0]+t[b, 0])/2; y = (t[a, 1]+t[b, 1])/2
            st[ns] = t; st[ns, b, 0] = x; st[ns, b, 1] = y; ns += 1; st[ns] = t; st[ns, a, 0] = x; st[ns, a, 1] = y; ns += 1; continue
        nh = 0; ih = 0
        if act > 0:
            for i in range(so[0], so[nbod]):
                s = segs[i]
                if s[0] == 1:
                    rc = np.hypot(gx_-s[1], gy_-s[2])
                    if abs(rc-s[3]) < le*1.01+.3*s[3] and rc > .75*le:
                        r1 = 1e300; r2 = 0.
                        for k in range(3): r = np.hypot(t[k, 0]-s[1], t[k, 1]-s[2]); r1 = min(r1, r); r2 = max(r2, r)
                        if s[9] > 0: hit = r1-.5*le*le/s[3] < s[3] and r2 > s[3]*.9
                        else: hit = r2 > s[3] and r1 < s[3]*1.2
                        if hit:
                            rs = 1e300 if s[9] > 0 else 0.
                            for k in range(4):
                                xx = (gx_ if k == 3 else t[k, 0])-s[1]; yy = (gy_ if k == 3 else t[k, 1])-s[2]; an = min(s[10], s[11])+(np.arctan2(yy, xx)-min(s[10], s[11])) % (2*np.pi)
                                if an < max(s[10], s[11]):
                                    if s[9] > 0: rs = min(rs, chordr(chord[cho[i]:cho[i+1]], cho[i+1]-cho[i], an, s[3]))
                                    else: rs = max(rs, polyr(chord[cho[i]:cho[i+1]], cho[i+1]-cho[i], an, s[3]))
                            if s[9] > 0 and rs < 1e299 and r2 < rs-.03*le: hit = False
                            if s[9] < 0 and rs > 0 and mindist(t, s[1], s[2]) > rs+.03*le: hit = False
                            if s[9] > 0 and mindist(t, s[1], s[2]) >= s[3]: hit = False
                        if hit:
                            f = (np.arctan2(gy_-s[2], gx_-s[1])-min(s[10], s[11])+le/rc) % (2*np.pi)
                            if f < abs(s[11]-s[10])+2*le/rc: nh += 1; ih = i
        if nh > 1:
            rc = 1e300
            for i in range(co[0], co[nbod]): rc = min(rc, np.hypot(gx_-cor[i, 0], gy_-cor[i, 1]))
        if nh > 1 and le > 1e-5 and le > .2*rc and ns < 390:
            a, b, c = kk, (kk+1) % 3, (kk+2) % 3; x = (t[a, 0]+t[b, 0])/2; y = (t[a, 1]+t[b, 1])/2
            st[ns] = t; st[ns, b, 0] = x; st[ns, b, 1] = y; ns += 1; st[ns] = t; st[ns, a, 0] = x; st[ns, a, 1] = y; ns += 1; continue
        if nh > 0:
            if m+15*ng*ng > len(out): return -1
            m = rays(t, segs[ih], chord[cho[ih]:cho[ih+1]], cho[ih+1]-cho[ih], gx, gw, out, m); continue
        if m+ng*ng > len(out): return -1
        for i in range(ng):
            for j in range(ng):
                u = gx[i]; v = (1-u)*gx[j]; out[m, 0] = t[0, 0]+u*(t[1, 0]-t[0, 0])+v*(t[2, 0]-t[0, 0]); out[m, 1] = t[0, 1]+u*(t[1, 1]-t[0, 1])+v*(t[2, 1]-t[0, 1]); out[m, 2] = gw[i]*gw[j]*(1-u)*ar; m += 1
    return m
@njit
def smooth(a): return fun(a, a[0]*a[0]*(3-2*a[0]), 6*a[0]*(1-a[0]), 6-12*a[0])
@njit
def fields(x, y, nbod, on, tb, tk, Bt, Gt, to, B0, G0, fb, f0, df, df0, t0, k0, segs, so, cor, co, mid, rule, unify, N, tab, out):
    """out[row, 6]: room 12, then for each body 16 (12 table, 4 motions)"""
    table(B0[k0], G0[k0], x, y, N, tab); anyon = False
    for b in range(nbod): anyon |= on[b]
    if not anyon:
        for d in range(12):
            for m in range(6): out[d, m] = tab[d, m]
        return
    F0 = ZERO
    for d in range(12): F0 = lin(1, F0, df0[d], (tab[d, 0], tab[d, 1], tab[d, 2], tab[d, 3], tab[d, 4], tab[d, 5]))
    D = [ZERO]*(nbod+1); D2 = [ZERO]*(nbod+1); F = [ZERO]*(nbod+1); F[nbod] = F0
    for b in range(nbod+1): D[b], D2[b] = way(segs, so[b], so[b+1], x, y, unify if b < nbod else 0)
    w0 = ONE; tt = np.empty((nbod, 12, 6))
    for b in range(nbod):
        if on[b]:
            table(Bt[to[b]+tb[b], tk[b]], Gt[to[b]+tb[b], tk[b]], x, y, N, tt[b]); z = ZERO
            for d in range(12): z = lin(1, z, df[b, d], (tt[b, d, 0], tt[b, d, 1], tt[b, d, 2], tt[b, d, 3], tt[b, d, 4], tt[b, d, 5]))
            F[b] = z
    for b in range(nbod):
        if not on[b]:
            for d in range(16):
                for m in range(6): out[12+16*b+d, m] = 0
            continue
        w = F[b]; q = ZERO; pr = ONE
        for c in range(nbod+1):
            if c == b: continue
            i = inv(lin(1, D[b], 1, D[c])); t = mul(D[b], i); q = lin(1, q, 1, i); pr = mul(pr, lin(1, ONE, 2, t)); w = mul(w, lin(1, ONE, -1, mul(F[c], smooth(t))))
        g = mul(mul(mul(w, weightP(D[b], D2[b], cor, co[b], co[b+1], x, y, rule)), q), inv(pr)); w0 = lin(1, w0, -1, w)
        for d in range(12):
            r = mul(g, (tt[b, d, 0], tt[b, d, 1], tt[b, d, 2], tt[b, d, 3], tt[b, d, 4], tt[b, d, 5]))
            for m in range(6): out[12+16*b+d, m] = r[m]
        X = x-mid[b, 0]; Y = y-mid[b, 1]
        for d, S in enumerate((w, mul(w, (Y, 0., 1., 0., 0., 0.)), mul(w, (-X, -1., 0., 0., 0., 0.)), mul(w, (-.5*(X*X+Y*Y), -X, -Y, -1., 0., -1.)))):
            for m in range(6): out[12+16*b+12+d, m] = S[m]
    for d in range(12):
        r = mul(w0, (tab[d, 0], tab[d, 1], tab[d, 2], tab[d, 3], tab[d, 4], tab[d, 5]))
        for m in range(6): out[d, m] = r[m]
@njit
def add(A, F, n, w, a):
    for i in range(n):
        p = (F[i, 3]-F[i, 5])*w; q = 4*F[i, 4]*w; gx = a*w*F[i, 1]; gy = a*w*F[i, 2]
        for j in range(n): A[i, j] += p*(F[j, 3]-F[j, 5])+q*F[j, 4]+gx*F[j, 1]+gy*F[j, 2]
@njit
def small(V, T, t, k, C, S): 
    for q in range(2): S[0, q] = V[T[t, k], q]; S[1, q] = V[T[t, (k+1) % 3], q]; S[2, q] = C[t, q]
@njit
def assemble(V0, T0, C0, B0, G0, nbod, Vt, Tt, Ct, Bt, Gt, to, coat, dof0, doft, fvt, fv0, segs, so, cor, co, mid, chord, cho, rule, unify, theta, thc, flo, gx, gw, a, cap):
    I = np.empty(cap, np.int32); J = np.empty(cap, np.int32); X = np.empty(cap); nz = 0; area = 0.; npt = 0
    bx0 = np.empty((len(T0), 4)); bxt = np.empty((len(Tt), 4))
    for t in range(len(T0)): p = V0[T0[t]]; bx0[t, 0] = p[:, 0].min(); bx0[t, 1] = p[:, 0].max(); bx0[t, 2] = p[:, 1].min(); bx0[t, 3] = p[:, 1].max()
    for t in range(len(Tt)): p = Vt[Tt[t]]; bxt[t, 0] = p[:, 0].min(); bxt[t, 1] = p[:, 0].max(); bxt[t, 2] = p[:, 1].min(); bxt[t, 3] = p[:, 1].max()
    P = np.empty((40, 2)); Q = np.empty((40, 2)); W = np.empty((40, 2)); S = np.empty((3, 2)); pts = np.empty((3000000, 3)); N = np.empty((10, 6)); tab = np.empty((12, 6)); F = np.empty((12+16*nbod, 6)); nf = 12+16*nbod
    A = np.empty((nf, nf)); ids = np.empty(nf, np.int64); tb = np.zeros(2, np.int64); tk = np.zeros(2, np.int64); on = np.zeros(2, np.bool_); df = np.empty((nbod, 12)); df0 = np.empty(12); two = nbod == 2; n2 = to[2]-to[1] if two else 1
    l1 = np.empty(len(Tt), np.int64); l2 = np.empty(len(Tt), np.int64)
    for t0 in range(len(T0)):
        m1 = 0; m2 = 0
        for t in range(to[0], to[1]):
            if bxt[t, 0] < bx0[t0, 1] and bxt[t, 1] > bx0[t0, 0] and bxt[t, 2] < bx0[t0, 3] and bxt[t, 3] > bx0[t0, 2]: l1[m1] = t; m1 += 1
        if two:
            for t in range(to[1], to[2]):
                if bxt[t, 0] < bx0[t0, 1] and bxt[t, 1] > bx0[t0, 0] and bxt[t, 2] < bx0[t0, 3] and bxt[t, 3] > bx0[t0, 2]: l2[m2] = t; m2 += 1
        else: m2 = 1
        for d in range(12): ids[d] = dof0[t0, d]; df0[d] = fv0[t0, d]
        for i1 in range(m1):
            a1 = l1[i1]; on[0] = coat[a1]; tb[0] = a1-to[0]
            for d in range(16): ids[12+d] = doft[a1, d]
            for d in range(12): df[0, d] = fvt[a1, d]
            for i2 in range(m2):
                if two:
                    a2 = l2[i2]; on[1] = coat[a2]; tb[1] = a2-to[1]
                    if bxt[a1, 0] >= bxt[a2, 1] or bxt[a1, 1] <= bxt[a2, 0] or bxt[a1, 2] >= bxt[a2, 3] or bxt[a1, 3] <= bxt[a2, 2]: continue
                    for d in range(16): ids[28+d] = doft[a2, d]
                    for d in range(12): df[1, d] = fvt[a2, d]
                hit = False; act = int(on[0])+int(on[1]) 
                for k0 in range(3):
                    for k1 in range(3 if on[0] else 1):
                        for k2 in range(3 if (two and on[1]) else 1):
                            small(V0, T0, t0, k0, C0, P); n = 3
                            if on[0]: small(Vt, Tt, a1, k1, Ct, S)
                            else: S[:] = Vt[Tt[a1]]
                            n = clip(P, n, S, W)
                            if n < 3: continue
                            if two:
                                if on[1]: small(Vt, Tt, a2, k2, Ct, S)
                                else: S[:] = Vt[Tt[a2]]
                                n = clip(P, n, S, W)
                                if n < 3: continue
                            m = points(P, n, nbod, act, segs, so, cor, co, chord, cho, theta, thc, flo, gx, gw, pts, unify, True)
                            if m < 0: return I[:1], J[:1], X[:1], -1., 0
                            if m == 0: continue
                            if not hit: A[:] = 0; hit = True
                            tk[0] = k1; tk[1] = k2; npt += m; nn = nf if act else 12
                            for g in range(m): fields(pts[g, 0], pts[g, 1], nbod, on, tb, tk, Bt, Gt, to, B0[t0], G0[t0], None, None, df, df0, t0, k0, segs, so, cor, co, mid, rule, unify, N, tab, F); add(A, F, nn, pts[g, 2], a); area += pts[g, 2]
                if hit:
                    nn = nf if act else 12
                    if nz+nn*nn > cap: return I[:1], J[:1], X[:1], -2., 0
                    for i in range(nn):
                        if i >= 12 and not on[(i-12)//16]: continue
                        for j in range(nn):
                            if j >= 12 and not on[(j-12)//16]: continue
                            if ids[i] >= 0 and ids[j] >= ids[i]: I[nz] = ids[i]; J[nz] = ids[j]; X[nz] = A[i, j]; nz += 1
    return I[:nz], J[:nz], X[:nz], area, npt
@njit
def weak(nbod, Vt, Tt, Ct, Bt, Gt, to, coat, doft, segs, so, cor, co, mid, chord, cho, rule, unify, thc, flo, gx, gw, a, V0, T0, C0, B0, G0, dof0, cap):
    I = np.empty(cap, np.int32); J = np.empty(cap, np.int32); X = np.empty(cap); nz = 0; P = np.empty((40, 2)); pts = np.empty((3000000, 3)); N = np.empty((10, 6)); F = np.empty((16, 6)); A = np.empty((16, 16)); tab = np.empty((12, 6))
    for b in range(nbod):
        for t in range(to[b], to[b+1]):
            if not coat[t]: continue
            A[:] = 0
            for k in range(3):
                small(Vt, Tt, t, k, Ct, P); m = points(P, 3, 1, 1, segs, so[b:b+2], cor, co[b:b+2], chord, cho, 1., thc, flo, gx, gw, pts, unify, False)
                for g in range(m):
                    x = pts[g, 0]; y = pts[g, 1]; table(Bt[t, k], Gt[t, k], x, y, N, tab); D, D2 = way(segs, so[b], so[b+1], x, y, unify); w = weightP(D, D2, cor, co[b], co[b+1], x, y, rule)
                    for d in range(12):
                        r = mul(w, (tab[d, 0], tab[d, 1], tab[d, 2], tab[d, 3], tab[d, 4], tab[d, 5]))
                        for q in range(6): F[d, q] = r[q]
                    Xx = x-mid[b, 0]; Y = y-mid[b, 1]
                    for d, S in enumerate((ONE, (Y, 0., 1., 0., 0., 0.), (-Xx, -1., 0., 0., 0., 0.), (-.5*(Xx*Xx+Y*Y), -Xx, -Y, -1., 0., -1.))):
                        for q in range(6): F[12+d, q] = S[q]
                    add(A, F, 16, pts[g, 2], a)
            for i in range(16):
                for j in range(16):
                    if doft[t, i] >= 0 and doft[t, j] >= 0: I[nz] = doft[t, i]; J[nz] = doft[t, j]; X[nz] = A[i, j]; nz += 1
    for t in range(len(T0)):
        A[:] = 0
        for k in range(3):
            small(V0, T0, t, k, C0, P); ar = (P[1, 0]-P[0, 0])*(P[2, 1]-P[0, 1])-(P[1, 1]-P[0, 1])*(P[2, 0]-P[0, 0])
            for i in range(len(gx)):
                for j in range(len(gx)):
                    u = gx[i]; v = (1-u)*gx[j]; table(B0[t, k], G0[t, k], P[0, 0]+u*(P[1, 0]-P[0, 0])+v*(P[2, 0]-P[0, 0]), P[0, 1]+u*(P[1, 1]-P[0, 1])+v*(P[2, 1]-P[0, 1]), N, tab); add(A, tab, 12, gw[i]*gw[j]*(1-u)*ar, a)
        for i in range(12):
            for j in range(12):
                if dof0[t, i] >= 0 and dof0[t, j] >= 0: I[nz] = dof0[t, i]; J[nz] = dof0[t, j]; X[nz] = A[i, j]; nz += 1
    return I[:nz], J[:nz], X[:nz]
# ---- set-up
def segrow(s, conv=None):
    r = np.zeros(12)
    if s[0] == 'L': d = s[2]-s[1]; ln = np.linalg.norm(d); r[1:6] = [*s[1], *(d/ln), ln]; return r
    c, R, a, b = s[1:]; w = abs(b-a); m = (a+b)/2; r[:12] = [1, *c, R, np.cos(m), np.sin(m), np.cos(w/2), np.sin(w/2), float(w > 2*np.pi-1e-9), np.sign(b-a), a, b]; return r
def tang(m, a):   # touching angles of the tangents' line whose corners sit at the angles m
    t = [a]
    for q in m: t.append(2*q-t[-1])
    return np.array(t)
def coatmesh(b, lv, sc=.004, g=.6, smax=.125, skin=0., L=1., arcn=32, over=0):
    C = corners(b); P = sample(b, 101); lo, hi = P.min(0)-12, P.max(0)+12
    def h(x):
        d = dist(b, x); r = np.where(d < L+.05, smax, smax+.8*(d-L-.05))
        if skin: r = np.minimum(r, skin+g*d)
        if len(C): r = np.minimum(r, sc+g*np.min(np.linalg.norm(x[:, None]-C[None], axis=2), 1))
        for s in b:
            if s[0] == 'A': r = np.minimum(r, 2*np.pi*s[2]/arcn+g*dist([s], x))
        return lv*r
    R = cut(b, h, hollow_out=True); Q = np.concatenate([p[:-1] for p in R]); n = len(Q)
    box = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]); ang = []
    for s, p in zip(b, R):
        if s[0] == 'L': ang.append(np.zeros(0)); continue
        if s[4] > s[3]: q = p-s[1]; th = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); th += s[3]-th[0]
        else: q = p[1:-1]-s[1]; m = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); m += 2*np.pi*np.round(((s[3]+s[4])/2-m[len(m)//2])/(2*np.pi)); th = tang(m, s[3]); assert abs(th[-1]-s[4]) < 1e-9
        ang.append(th)
    from scene import inner
    V, T = refine(np.concatenate([Q, box]), np.array([(i, (i+1) % n) for i in range(n)]+[(n+i, n+(i+1) % 4) for i in range(4)]), [inner(b)], h, q=26)
    return V, T, n, ang, C
def room(W, H, h, sw=.125, g=.6, lv=1.):
    def axis(W):
        s = [0]; d = sw*lv
        while d < h*lv: s.append(s[-1]+d); d *= 1+g
        n = int(np.ceil((W/2-s[-1])/(h*lv))); s = np.array(s); k = len(s); rest = np.linspace(s[-1], W-s[-1], max(2*n, 1)+1); return np.concatenate([s, rest[1:-1], W-s[::-1]])
    X, Y = axis(W), axis(H); V = np.array([(x, y) for y in Y for x in X]); nx = len(X); T = []
    for j in range(len(Y)-1):
        for i in range(nx-1):
            a = j*nx+i; b, c, d = a+1, a+nx+1, a+nx; T += [(a, b, c), (a, c, d)] if (i+j) % 2 == 0 else [(a, b, d), (b, c, d)]
    return V, np.array(T)
MESH = {}
def setup(sc, o):
    lv = float(o.get('lv', 1)); rule = dict(one=0, sharp=1, round=2, plant=3)[o.get('rule', 'one')]; L = 1.; W, H = sc['room']
    wall = poly([(0, 0), (W, 0), (W, H), (0, H)]); nbod = len(sc['bodies'])
    V0, T0 = room(W, H, float(o.get('H', .25)), lv=lv); B0, G0, U0, e0, C0 = hct(V0, T0)
    dw = lambda x: np.minimum.reduce([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]])
    def fade(d, x):
        e = 1e-6; s = lambda v: (lambda z: 1-z*z*(3-2*z))(np.clip((v-.5)/.5, 0, 1)); gr = np.stack([(d(x+[e, 0])-d(x-[e, 0]))/(2*e), (d(x+[0, e])-d(x-[0, e]))/(2*e)], 1); z = np.clip((d(x)-.5)/.5, 0, 1); return s(d(x)), -(6*z*(1-z)/.5)[:, None]*gr
    a0 = amounts(V0, U0, *fade(dw, V0)); n0 = len(V0); free0 = np.ones(3*n0+len(U0), bool); w = dw(V0) < 1e-12; free0[:3*n0] = np.repeat(~w, 3)
    mw = dw((V0[U0[:, 0]]+V0[U0[:, 1]])/2) < 1e-12; free0[3*n0:] = ~mw; num = np.full(len(free0), -1); num[free0] = np.arange(free0.sum()); tot = free0.sum()
    loc = lambda T, e, n: np.concatenate([np.stack([3*T[:, i]+d for i in range(3) for d in range(3)], 1), 3*n+e], 1)
    l0 = loc(T0, e0, n0); dof0 = num[l0]; fv0 = a0[l0]
    Vt, Tt, Ct, Bt, Gt, cot, dt, ft = [], [], [], [], [], [], [], []; to = [0]; segs = []; so = [0]; cor = []; co = [0]; ch = []; cho = [0]; told = []; const = []; nv = 0; body_amounts = []; blocks = []
    for b, (base, ang, sh) in enumerate(sc['pose']):
        key = (id(base) if 0 else json.dumps([[*map(lambda z: np.asarray(z).tolist() if not isinstance(z, str) else z, s)] for s in base]), lv, o.get('skin'), o.get('sc'), o.get('arcn'), o.get('smax'), o.get('g'))
        if key not in MESH:
            V, T, ns, an, C = coatmesh(base, lv, skin=float(o.get('skin', 0)), sc=float(o.get('sc', .004)), arcn=int(o.get('arcn', 32)), g=float(o.get('g', .6)), smax=float(o.get('smax', .125))); d = dist(base, V); ins = np.arange(len(V)) < ns
            ct = (np.where(ins, 0, d)[T] < L-1e-9).any(1); fa = fade(lambda x: dist(base, x), V); fa[0][ins] = 1; fa[1][ins] = 0; MESH[key] = V, T, ns, an, C, ct, fa
        V, T, ns, an, C, ct, fa = MESH[key]; c, s = np.cos(ang), np.sin(ang); Q = np.array([[c, -s], [s, c]]); sh = np.array(sh, float); VV = V@Q.T+sh
        Bb, Gb, Ub, eb, Cb = hct(VV, T); n = len(V); am = amounts(VV, Ub, fa[0], fa[1]@Q.T); lb = loc(T, eb, n); used = np.zeros(3*n+len(Ub), bool); used[lb[ct].ravel()] = True
        cm = C@Q.T+sh
        if rule in (0, 3):
            for p in cm: used[3*np.argmin(np.linalg.norm(VV-p, axis=1))+np.arange(3)] = False
        if rule == 1: used[:3*ns] = False; used[3*n:][(Ub < ns).all(1) & ((Ub[:, 1]-Ub[:, 0] == 1) | (Ub[:, 1]-Ub[:, 0] == ns-1))] = False
        num = np.full(len(used), -1); num[used] = tot+np.arange(used.sum()); start = tot; tot += used.sum(); z = np.arange(tot, tot+4); tot += 4; const.append(z[0]); told.append(z[1:]); blocks.append(np.arange(start, tot-3))
        dt.append(np.concatenate([num[lb], np.tile(z, (len(T), 1))], 1)); ft.append(am[lb]); Vt.append(VV); Tt.append(T+nv); nv += n; Ct.append(Cb); Bt.append(Bb); Gt.append(Gb); cot.append(ct); to.append(to[-1]+len(T)); body_amounts.append(int(used.sum()))
        for g, t_ in zip(sc['bodies'][b], an): segs.append(segrow(g)); ch += list(t_+ang if len(t_) else t_); cho.append(len(ch))
        so.append(len(segs)); cor += list(cm); co.append(len(cor))
    for g in wall: segs.append(segrow(g)); cho.append(len(ch))
    so.append(len(segs)); cat = np.concatenate
    return dict(V0=V0, T0=T0, C0=C0, B0=B0, G0=G0, nbod=nbod, Vt=cat(Vt), Tt=cat(Tt), Ct=cat(Ct), Bt=cat(Bt), Gt=cat(Gt), to=np.array(to), coat=cat(cot), dof0=dof0, doft=cat(dt), fvt=cat(ft), fv0=fv0, segs=np.array(segs), so=np.array(so), cor=np.array(cor).reshape(-1, 2) if cor else np.zeros((1, 2)), co=np.array(co), mid=np.array([p[2] for p in sc['pose']], float), chord=np.array(ch+[0.]), cho=np.array(cho), rule=rule), tot, told, const, blocks, body_amounts, int(free0.sum())
def true_area(sc):
    A = sc['room'][0]*sc['room'][1]
    for b in sc['bodies']:
        for s in b:
            p, q = ends(s); A -= (p[0]*q[1]-p[1]*q[0])/2
            if s[0] == 'A': w = s[4]-s[3]; A -= s[2]**2*(w-np.sin(w))/2
    return A
def system(sc, o):
    a = float(o.get('a', 0)); ng = int(o.get('ng', 6)); th = float(o.get('th', 1)); un = int(o.get('unify', 0)); eps = float(o.get('eps', 2.5e-6))*float(o.get('lv', 1))
    d, n, told, const, blocks, am, nr = setup(sc, o); x, w = np.polynomial.legendre.leggauss(ng); gx, gw = (x+1)/2, w/2; flo = float(o.get('flo', 2e-5)); cap = int(1.3e8) if d['nbod'] == 2 else int(3e7)
    I, J, X, area, npt = assemble(**d, unify=un, theta=th, thc=th, flo=flo, gx=gx, gw=gw, a=a, cap=cap); assert area > 0, area
    K = sp.csr_matrix((X, (I, J)), (n, n)); K = K+K.T-sp.diags(K.diagonal()); del I, J, X; k = {q: d[q] for q in 'nbod Vt Tt Ct Bt Gt to coat doft segs so cor co mid chord cho rule V0 T0 C0 B0 G0 dof0'.split()}
    I, J, X = weak(**k, unify=un, thc=th, flo=flo, gx=gx, gw=gw, a=a, cap=int(2e7)); K = K+eps*sp.csr_matrix((X, (I, J)), (n, n)); return (K+K.T)/2, told, const, blocks, dict(n=int(n), coat=am, room=nr, areaerr=float(area-true_area(sc)), points=int(npt))
def spd(A):
    import pypardiso; U = sp.triu(A, format='csr'); U.sort_indices(); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(U); return ps, U
def solve(sc, o):
    K, told, const, blocks, info = system(sc, o); n = K.shape[0]; info = {k: (v if isinstance(v, (float, list)) else int(v)) for k, v in info.items()}; mv = np.concatenate([told[k] for k in sc['move']]); al = np.concatenate(told); fr = np.ones(n, bool); fr[al] = False; fr = np.nonzero(fr)[0]
    A = K[fr][:, fr].tocsr(); s = 1/np.sqrt(A.diagonal()); S = sp.diags(s); A = (S@A@S).tocsr(); b = -s[:, None]*K[fr][:, mv].toarray()
    ps, U = spd(A); x = np.asfortranarray(ps.solve(U, b)); x = x+ps.solve(U, np.asfortranarray(b-A@x)); R = K[mv][:, mv].toarray()-b.T@x; R = R
    if int(o.get('cond', 1)):
        import scipy.sparse.linalg as sl; v = np.random.default_rng(0).normal(size=len(fr)); 
        for _ in range(30): v = ps.solve(U, v/np.linalg.norm(v)); v = np.asarray(v).ravel()
        info['cond'] = float(sl.eigsh(A, 1, which='LA', return_eigenvectors=False, tol=1e-2)[0]*np.linalg.norm(v)/1.); 
    if int(o.get('cg', 0)):
        inv_ = np.full(n, -1); inv_[fr] = np.arange(len(fr)); info['cg_diag'] = cg(A, b, lambda r: r) if int(o['cg']) == 1 else -1; ro = np.arange(info['room']); fs = []
        for q in [ro]+([np.concatenate(blocks)] if 'joint' in o else blocks): q = inv_[q]; q = q[q >= 0]; fs.append((q, *spd(A[q][:, q])))
        def pre(r):
            z = np.zeros_like(r)
            for q, p, u in fs: z[q] = np.asarray(p.solve(u, r[q])).ravel()
            return z
        info['cg_block'] = cg(A, b, pre)
        for q, p, u in fs: p.free_memory(everything=True)
    ps.free_memory(everything=True); return R, info
def cg(A, B, pre, tol=1e-10, mx=20000):
    out = []
    for j in range(B.shape[1]):
        b = B[:, j]; x = 0*b; r = b.copy(); z = pre(r); p = z.copy(); rz = r@z; n0 = np.linalg.norm(b); k = 0
        while np.linalg.norm(r) > tol*n0 and k < mx: q = A@p; al = rz/(p@q); x += al*p; r -= al*q; z = pre(r); z2 = r@z; p = z+z2/rz*p; rz = z2; k += 1
        out.append(k)
    return max(out)
if __name__ == '__main__':
    for arg in sys.argv[1:]:
        o = dict(kv.split('=') for kv in arg.split(',')); t = time.time()
        try: R, i = solve(scene(o), o); print(json.dumps(dict(kind='form', **o, R=R.tolist(), **i, sec=round(time.time()-t, 1))), flush=True)
        except Exception as e: print(json.dumps(dict(kind='form', **o, error=repr(e)[:300])), flush=True)

"""R8ONE: form 1, ONE MEASURE, plane, still, rigid bodies. psi = (1 - sum H_b) room + sum_b H_b (rigid_b + coat_b(xi, s)).
s runs from 0 on the body's face to 1 at whatever comes first; H = 1 - (3 s^2 - 2 s^3). Jets (f, x, y, xx, xy, yy) and spline lines: lib7 (r7ash's, borrowed)."""
import sys, os, math, json, time, numpy as np, scipy.sparse as sp, scipy.linalg as la
from scipy.interpolate import PchipInterpolator
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'truthlib'))
from lib7 import mul, comp, comp2, con, Line, grid, misfit
P_ = 4.                                              # power of the smooth "whatever comes first" (declared)
class Outline:
    """Closed outline, counter-clockwise, of pieces: ('s', a, b) straight; ('a', c, r, t0, t1, sg) arc, sg=+1 bulging (r may be 0: a corner's fan), -1 hollow."""
    def __init__(s, pieces, hb, m, fan=2, mult=1):
        s.pc = pieces; s.hb = hb; hmin = hb/2**m; s.hmin = hmin; s.len = []; kn = [0.]
        for p in pieces:
            L = math.hypot(*(np.subtract(p[2], p[1]))) if p[0] == 's' else (p[2]*abs(p[4]-p[3]) if p[2] > 0 else fan*hmin*abs(p[4]-p[3])/(math.pi/2)); s.len.append(L)
        s.x0 = np.r_[0., np.cumsum(s.len)]; s.P = s.x0[-1]; one = len(pieces) == 1
        for k, L in enumerate(s.len):                # the one size rule: cells double away from every break of the outline, from hmin up to hb
            if one: n = max(4, round(L/hb)); e = np.linspace(0, L, n+1)
            elif pieces[k][0] == 'a' and pieces[k][2] == 0: e = np.linspace(0, L, max(1, round(L/hmin))+1)
            else:
                a = [0.]; h = hmin
                while a[-1]+h < L/2-1e-12: a.append(a[-1]+h); h = min(2*h, hb)
                if L/2-a[-1] < .5*(a[-1]-a[-2] if len(a) > 1 else L): a = a[:-1] if len(a) > 1 else a
                e = np.r_[a, L-np.array(a[::-1])] if len(a) > 1 or L > 2*hmin else np.array([0., L]); e = np.unique(np.r_[e, L/2] if len(a) == 1 and L > 2*hmin else e)
            kn += list(s.x0[k]+e[1:])
            if not one and mult > 1: kn = kn[:-1]+[s.x0[k+1]-(mult-1-j)*1e-6*hmin for j in range(mult)]
        s.kn = np.array(kn[:-1]); mk = len(s.kn); p = 3; s.m = mk; s.line = Line(np.r_[s.kn[-p:]-s.P, s.kn, s.kn[:p+1]+s.P], p)
        s.q = None
    def at(s, xi):                                   # place and normal at xi
        xi = np.mod(xi, s.P); k = np.clip(np.searchsorted(s.x0, xi, 'right')-1, 0, len(s.pc)-1); X = np.zeros((len(xi), 2)); N = np.zeros((len(xi), 2))
        for j, p in enumerate(s.pc):
            i = np.flatnonzero(k == j); u = (xi[i]-s.x0[j])/s.len[j]
            if p[0] == 's': a, b = np.array(p[1], float), np.array(p[2], float); d = (b-a)/s.len[j]; X[i] = a+u[:, None]*(b-a); N[i] = [d[1], -d[0]]
            else: th = p[3]+u*(p[4]-p[3]); e = np.c_[np.cos(th), np.sin(th)]; X[i] = np.array(p[1])+p[2]*e; N[i] = p[5]*e
        return X, N
    def foot(s, x):                                  # way t (inside: negative) and xi of the nearest place
        n = len(x); T = np.full(n, np.inf); XI = np.zeros(n); A = np.full(n, np.inf)
        for j, p in enumerate(s.pc):
            if p[0] == 's':
                a, b = np.array(p[1], float), np.array(p[2], float); d = (b-a)/s.len[j]; r = x-a; u = r@d; t = r[:, 0]*d[1]-r[:, 1]*d[0]; ok = (u >= 0) & (u <= s.len[j])
            else:
                c, R, t0, t1, sg = p[1:]; r = x-np.array(c); rr = np.hypot(*r.T); th = np.arctan2(r[:, 1], r[:, 0]); lo, hi = min(t0, t1), max(t0, t1); th = lo+np.mod(th-lo, 2*np.pi); ok = th <= hi; u = (th-t0)/(t1-t0)*s.len[j]; t = sg*(rr-R)
            ok &= np.abs(t) < A; T[ok] = t[ok]; A[ok] = np.abs(t[ok]); XI[ok] = s.x0[j]+u[ok]
        return T, XI
    def poly(s, da=.004):
        o = []
        for j, p in enumerate(s.pc):
            if p[0] == 's': o.append(np.array(p[1], float)[None])
            elif p[2] > 0: k = max(3, int(p[2]*abs(p[4]-p[3])/da)); th = np.linspace(p[3], p[4], k+1)[:-1]; o.append(np.array(p[1])+p[2]*np.c_[np.cos(th), np.sin(th)])
        return np.concatenate(o)
    def medial(s, others=(), W=1., ns=6000):         # own inner reach at the mesh nodes: radius of the largest circle touching there and nowhere crossing the outline (one formula: slots, notches, hollow bends)
        xs = (np.arange(ns)+.5)*s.P/ns; Y = s.at(xs)[0]
        for o in others: Y = np.r_[Y, o.at((np.arange(ns)+.5)*o.P/ns)[0]]
        nod = np.unique(np.r_[s.kn, (s.kn+np.r_[s.kn[1:], s.P])/2]); nod = nod[np.r_[True, np.diff(nod) > 1e-12]]; X, N = s.at(nod); D = Y[None]-X[:, None]; a = (D*N[:, None]).sum(2); r2 = (D**2).sum(2)
        rho = np.where((a > 1e-9*np.sqrt(r2)) & (r2 > 1e-18), r2/np.maximum(2*a, 1e-300), np.inf).min(1); q = np.where(np.isfinite(rho), rho/(np.where(np.isfinite(rho), rho, 1.)+W), 1.)
        s.q = PchipInterpolator(np.r_[nod, s.P+nod[0]], np.r_[q, q[0]]); s.W = W; return s
    def invL(s, xi): q = np.clip(s.q(np.mod(xi-s.kn[0], s.P)+s.kn[0]), 1e-12, 1.); return (1-q)/(q*s.W)
def polygon(V):                                      # counter-clockwise corners; bulging corners get a fan of radius 0
    V = [np.array(v, float) for v in V]; n = len(V); o = []
    for i in range(n):
        a, b, c = V[i-1], V[i], V[(i+1) % n]; d0, d1 = b-a, c-b; o.append(('s', a, b)); cr = d0[0]*d1[1]-d0[1]*d1[0]
        if cr > 1e-12: t0 = math.atan2(-d0[0], d0[1]); t1 = math.atan2(-d1[0], d1[1]); t1 += 2*math.pi*(t1 < t0); o.append(('a', b, 0., t0, t1, 1.))
    return o[1:]+o[:1]
def disc(c, R): return [('a', np.array(c, float), R, 0., 2*math.pi, 1.)]
def box(c, a, b, th=0.): q, r = math.cos(th), math.sin(th); return polygon([np.array(c)+np.array([q*u-r*v, r*u+q*v]) for u, v in ((-a/2, -b/2), (a/2, -b/2), (a/2, b/2), (-a/2, b/2))])
def slotted(c, a, b, w, dep, kind):                  # box a x b with a slot of width w and depth dep from the top: round-bottomed, sharp (V) or square
    x0, y0 = c[0]-a/2, c[1]-b/2; x1, y1 = c[0]+a/2, c[1]+b/2; r = w/2
    if kind != 'round': mid = [(c[0], y1-dep)] if kind == 'vee' else [(c[0]+r, y1-dep), (c[0]-r, y1-dep)]; return polygon([(x0, y0), (x1, y0), (x1, y1), (c[0]+r, y1)]+mid+[(c[0]-r, y1), (x0, y1)])
    pl = polygon([(x0, y0), (x1, y0), (x1, y1), (c[0]+r, y1), (c[0]+r, y1-dep+r), (c[0]-r, y1-dep+r), (c[0]-r, y1), (x0, y1)]); o = []
    for p in pl:                                     # replace the slot's flat bottom by the hollow half circle
        if p[0] == 's' and abs(p[1][1]-(y1-dep+r)) < 1e-12 and abs(p[2][1]-(y1-dep+r)) < 1e-12: o.append(('a', np.array([c[0], y1-dep+r]), r, 0., -math.pi, -1.))
        else: o.append(p)
    return o
class Body:
    def __init__(s, pieces, hb=.5, m=3, ns=2, W=1., gs=0, mult=1):
        s.o = Outline(pieces, hb, m, mult=mult); s.W = W; s.ls = Line(np.r_[[0.]*4, [.5**j for j in range(gs, 0, -1)] if gs else np.linspace(0, 1, ns+1)[1:-1], [1.]*4], 3); s.nc = s.o.m*s.ls.n; s.n = 4+s.nc
        P = s.o.poly(); Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; s.c = ((P+Q)*k[:, None]).sum(0)/(6*A); s.A = A; s.Ip = (k*((P*P).sum(1)+(P*Q).sum(1)+(Q*Q).sum(1))).sum()/12-A*(s.c**2).sum()
class Scene:
    def __init__(s, bodies, room=(8., 6.), h=1., off=(.37, .21), mode='one'):
        s.b, s.room, s.h, s.mode = bodies, room, h, mode; s.ln = [Line(np.r_[[0.]*4, [v for v in np.arange(o*h, L, h) if .35*h < v < L-.35*h], [L]*4], 3) for L, o in zip(room, off)]
        s.nr = s.ln[0].n*s.ln[1].n; i, j = np.divmod(np.arange(s.nr), s.ln[1].n); s.dead = (i < 2) | (i > s.ln[0].n-3) | (j < 2) | (j > s.ln[1].n-3); s.o = np.cumsum([s.nr]+[b.n for b in bodies]); s.N = int(s.o[-1])
        for k, b in enumerate(bodies): b.o.medial([c.o for c in bodies if c is not b] if mode == 'medial' else (), b.W)
    def raw(s, x):                                   # for each body: way, xi, s
        F = [b.o.foot(x) for b in s.b]; out = []
        for k, b in enumerate(s.b):
            t, xi = F[k]; tp = np.clip(t, 0, None); g = (1-np.clip(tp/b.W, 0, 1)**P_)*(1-np.clip(tp*b.o.invL(xi), 0, 1)**P_)
            if s.mode != 'medial':
                for l in range(len(s.b)):
                    if l != k: e = np.clip(F[l][0], 0, None); g = g*(1-(tp/np.maximum(tp+e, 1e-300))**P_)
            out.append((t, xi, np.where(t <= 0, 0., np.clip(1-g, 0, 1)**(1/P_))))
        return out
    def jets(s, x):                                  # jets of xi and s by small differences (the map is explicit; the step follows the local length)
        R0 = s.raw(x); n = len(x); out = []; lam = np.full(n, np.inf)
        for t, xi, sv in R0: lam = np.minimum(lam, np.where(t > 0, np.maximum(t, 1e-9)/np.maximum(sv, 1e-6), np.inf))
        hh = 2e-3*np.clip(lam, 1e-7, .5); St = {}
        for i in (-1, 0, 1):
            for j in (-1, 0, 1): St[i, j] = R0 if (i, j) == (0, 0) else s.raw(x+np.c_[i*hh, j*hh])
        for k, b in enumerate(s.b):
            t, xi, sv = R0[k]; o = []
            for c in (1, 2):
                f = lambda i, j: (St[i, j][k][c] if c == 2 else xi+(np.mod(St[i, j][k][1]-xi+b.o.P/2, b.o.P)-b.o.P/2))
                o.append(np.stack([f(0, 0), (f(1, 0)-f(-1, 0))/(2*hh), (f(0, 1)-f(0, -1))/(2*hh), (f(1, 0)-2*f(0, 0)+f(-1, 0))/hh**2, (f(1, 1)-f(1, -1)-f(-1, 1)+f(-1, -1))/(4*hh**2), (f(0, 1)-2*f(0, 0)+f(0, -1))/hh**2]))
            out.append((t, o[0], o[1]))
        return out
    def rows(s, x):
        n = len(x); J = s.jets(x); r = con(n); R, C, V = [], [], []
        def put(m, I, F): R.append(np.repeat(m, I.shape[1])); C.append(I.ravel()); V.append(F.reshape(6, -1))
        for k, b in enumerate(s.b):
            t, XI, S = J[k]; sv = S[0]; ins = t <= 0; m = np.flatnonzero(ins | (sv < 1))
            if not len(m): continue
            H = comp(S[:, m], (1-sv[m])**2*(1+2*sv[m]), -6*sv[m]*(1-sv[m]), 12*sv[m]-6); H[:, ins[m]] = 0; H[0, ins[m]] = 1; r[:, m] -= H
            z = np.zeros(len(m)); o = z+1; u, v = (x[m]-b.c).T; rig = np.stack([np.stack([o, z, z, z, z, z]), np.stack([v, z, o, z, z, z]), np.stack([-u, -o, z, z, z, z]), np.stack([-(u*u+v*v)/2, -u, -v, -o, z, -o])], 2)
            put(m, np.tile(s.o[k]+np.arange(4), (len(m), 1)), mul(H, rig)); mo = m[~ins[m]]
            if len(mo):
                I, F = grid(b.o.line, b.ls, np.mod(XI[0, mo], b.o.P), np.clip(S[0, mo], 0, 1)); i, j = np.divmod(I, b.ls.n); F = comp2(XI[:, mo], S[:, mo], F)*(j >= 2)[None]; put(mo, s.o[k]+4+np.mod(i, b.o.m)*b.ls.n+j, mul(H[:, ~ins[m]], F))
        m = np.flatnonzero(np.abs(r[0]) > 1e-14)
        if len(m): I, F = grid(*s.ln, x[m, 0], x[m, 1]); put(m, I, mul(r[:, m], F))
        R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V, 1); return [sp.csr_matrix((v, (R, C)), (n, s.N)) for v in V], J, r[0]
    def hit(s, k, X, N, end, t0=None, inn=True):    # way along the normal to the next face of another body (inn: going in; else: coming out), at most end
        t = np.zeros(len(X)) if t0 is None else t0.copy(); O = [b for l, b in enumerate(s.b) if l != k]; tol = 1e-10
        for _ in range(200 if O else 0):
            e = np.min([b.o.foot(X+t[:, None]*N)[0] for b in O], 0); e = e if inn else -e; go = (e > tol) & (t < end)
            if not go.any(): break
            t = np.where(go, np.minimum(t+np.maximum(e, 1e-9), end), t)
        else: return t if O else end+0.
        return t
    def points(s, ng=4, nfoot=2., sub=3, rs=0., ngr=0):            # each grid lays its own points and sums its own weight x the law
        a, w = np.polynomial.legendre.leggauss(ng); a, w = (a+1)/2, w/2; X, Wt, G = [], [], []
        for k, b in enumerate(s.b):                  # coat: cells in (xi, s); along xi halved until the cell is under nfoot points' worth of sqrt(least local length x cell)
            e = list(np.unique(np.r_[b.o.kn, b.o.P])); cells = [(e[i], e[i+1]) for i in range(len(e)-1)]; done = []
            while cells:
                c0, c1 = cells.pop(); xm = np.linspace(c0, c1, 5); Xs = b.o.at(xm)[0]; ell = np.minimum(b.W, 1/np.maximum(b.o.invL(xm), 1e-300))
                for l, c in enumerate(s.b):
                    if l != k and s.mode != 'medial': ell = np.minimum(ell, np.clip(c.o.foot(Xs)[0], 1e-12, None))
                if c1-c0 > max(math.sqrt(ell.min()*b.o.hb)/nfoot, 1e-7): cells += [(c0, (c0+c1)/2), ((c0+c1)/2, c1)]
                else: done.append((c0, c1))
            d = np.array(done); se = np.unique(b.ls.t); xi = (d[:, :1]+(d[:, 1:]-d[:, :1])*a).ravel(); wx = ((d[:, 1:]-d[:, :1])*w).ravel(); sq = (se[:-1, None]+np.diff(se)[:, None]*a).ravel(); ws = (np.diff(se)[:, None]*w).ravel()
            XIg, Sg = [v.ravel() for v in np.meshgrid(xi, sq, indexing='ij')]; wg = np.outer(wx, ws).ravel(); Xo, No = b.o.at(XIg); lo = np.zeros(len(XIg)); hi = np.minimum(b.W, 1/np.maximum(b.o.invL(XIg), 1e-300)); hi = np.repeat(s.hit(k, *b.o.at(xi), hi.reshape(len(xi), -1)[:, 0]), len(sq)) if s.mode != 'medial' else hi
            for _ in range(60):                      # the way at which s takes its fixed value, along the normal
                t = (lo+hi)/2; sv = s.raw(Xo+t[:, None]*No)[k][2]; up = sv < Sg; lo = np.where(up, t, lo); hi = np.where(up, hi, t)
            X.append(Xo+((lo+hi)/2)[:, None]*No); Wt.append(wg); G.append(np.full(len(wg), k))
            if len(s.b) > 1 and s.mode != 'medial':  # behind another body the coat goes on: points in t there (group k + 100)
                Xr, Nr = b.o.at(xi); end = np.minimum(b.W, 1/np.maximum(b.o.invL(xi), 1e-300)); t2 = s.hit(k, Xr, Nr, end); 
                for _ in range(3):
                    i = np.flatnonzero(t2 < end-1e-9)
                    if not len(i): break
                    Xr, Nr, end, wr, t2 = Xr[i], Nr[i], end[i], (wx if _ == 0 else wr)[i], t2[i]; t1 = s.hit(k, Xr, Nr, end, t2, False)      # out of the body again
                    t3 = s.hit(k, Xr, Nr, end, np.minimum(t1+1e-9, end)); L = np.maximum(t3-t1, 0); q4 = ((np.arange(4)[:, None]+a)/4).ravel(); w4 = np.tile(w/4, 4); tt = t1[:, None]+L[:, None]*q4
                    X.append((Xr[:, None]+tt[..., None]*Nr[:, None]).reshape(-1, 2)); Wt.append((wr[:, None]*L[:, None]*w4).ravel()); G.append(np.full(tt.size, k+100)); t2 = t3
        ng = ngr or ng; a, w = np.polynomial.legendre.leggauss(ng); a, w = (a+1)/2, w/2
        e = [np.unique(l.t) for l in s.ln]; cells = [(e[0][i], e[0][i+1], e[1][j], e[1][j+1], 0) for i in range(len(e[0])-1) for j in range(len(e[1])-1)]; done = []
        while cells:                                 # room: cells quartered near faces (the weight has its slopes there)
            x0, x1, y0, y1, lv = cells.pop(); c = np.array([[(x0+x1)/2, (y0+y1)/2]]); dm = min(abs(b.o.foot(c)[0][0]) for b in s.b); sz = max(x1-x0, y1-y0)
            if (rs and sz > rs*1.0001 and dm < .7*sz+max(b.W for b in s.b)) or (lv < sub+6 and sz > max(.7*dm, s.h/2**sub) and dm < 1.5*sz+max(b.W for b in s.b)*0+sz): xm, ym = (x0+x1)/2, (y0+y1)/2; cells += [(x0, xm, y0, ym, lv+1), (xm, x1, y0, ym, lv+1), (x0, xm, ym, y1, lv+1), (xm, x1, ym, y1, lv+1)]
            else: done.append((x0, x1, y0, y1))
        d = np.array(done); gx = (d[:, :1]+(d[:, 1:2]-d[:, :1])*a); gy = (d[:, 2:3]+(d[:, 3:4]-d[:, 2:3])*a); X.append(np.stack([np.repeat(gx, ng, 1), np.tile(gy, (1, ng))], 2).reshape(-1, 2)); Wt.append((((d[:, 1]-d[:, 0])*(d[:, 3]-d[:, 2]))[:, None]*np.outer(w, w).ravel()).ravel()); G.append(np.full(len(Wt[-1]), -1))
        return np.concatenate(X), np.concatenate(Wt), np.concatenate(G)
    def assemble(s, pts, chunk=4000):
        x, w, g = pts; K = 0; s.area = 0.
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            (_, gx, gy, xx, xy, yy), J, r = s.rows(x[q]); wt = np.zeros(len(q))
            for k, b in enumerate(s.b):
                t, XI, S, T = J[k]; mm = g[q] == k+100; dt = np.abs(XI[1]*T[2]-XI[2]*T[1]); wt[mm] = (w[q]/np.maximum(dt, 1e-300)*np.where(S[0] < 1, (1-S[0])**2*(1+2*S[0]), 0))[mm]; m = g[q] == k; det = np.abs(XI[1]*S[2]-XI[2]*S[1]); sv = S[0]; wt[m] = (w[q]/np.maximum(det, 1e-300)*(1-sv)**2*(1+2*sv))[m]
            m = g[q] < 0; wt[m] = (w[q]*r)[m]; wt = np.where(np.isfinite(wt), wt, 0.); s.area += wt.sum(); a = np.sqrt(np.clip(wt, 0, None)); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsr(); K = K+A.T@A
        s.K = K.tocsr(); F = np.zeros((s.N, 3*len(s.b)))
        for k, b in enumerate(s.b): F[s.o[k]+1, 3*k] = 1; F[s.o[k]+2, 3*k+1] = 1; F[s.o[k]+3, 3*k+2] = b.Ip/b.A
        s.F = F; return s
    def solve(s, reg=1e-13, it=8):
        K = s.K.toarray(); g = np.diag(K).copy(); ok = g > 1e-26*g.max(); ok[:s.nr] &= ~s.dead
        for k in range(len(s.b)): ok[s.o[k]:s.o[k]+4] = True
        ok[s.o[0]] = False                           # one body's level of the stream function is free against the walls? no: the walls hold 0; kept for body 0 only if it has neighbours
        ok[s.o[0]] = True; i = np.flatnonzero(ok); g = np.maximum(g, 1e-300); d = 1/np.sqrt(g[i]); A = K[np.ix_(i, i)]*d*d[:, None]; b = d[:, None]*s.F[i]; L = la.cho_factor(A+reg*np.eye(len(i)), lower=True); z = la.cho_solve(L, b)
        for _ in range(it): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.x = np.zeros_like(s.F); s.x[i] = d[:, None]*z; s.P = s.F.T@s.x; s.n = len(i); return s

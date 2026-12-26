"""CHANGED COPY (seat R5BRW) of the plane second code: extra volume rows on a strip carried by each body (OPT strip, depth, phase; strip=0: none), and its two arithmetic mends on by default.
The velocity form in the plane, second code, written from the method page only. One convex body or disc in a convex room, or several.
u = T curl(psi) + m (lift + chi q), m = 1 - T; E = int a/2|u-old|^2 + D(u):D(u) + int T m (a/2|w|^2 + D(w):D(w)), w = curl(psi) - lift - chi q; rows int hat div u = 0."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, geom as G
from iface import placed, solid_at, rigid, nbody, inpoly, segd
OPT = dict(n=14, halve=True, drop=False, diff=True, slope=True, bend=.5, sum='drop', always=True, side=128, strip=0., depth=1., phase=0., cut=True, room=False)          # the frozen form; the rest are trials
DEG = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]; NC = [1, 3, 6, 10]; IX = {d: i for i, d in enumerate(DEG)}
PR = [[(IX[a], IX[d[0]-a[0], d[1]-a[1]]) for a in DEG if a[0] <= d[0] and a[1] <= d[1]] for d in DEG]


class J:
    """Taylor coefficients in x, y to a degree, for many points"""
    def __init__(s, c): s.c = c
    n = property(lambda s: NC.index(len(s.c)))
    def __add__(s, o):
        if isinstance(o, J): k = min(len(s.c), len(o.c)); return J(s.c[:k]+o.c[:k])
        c = s.c.copy(); c[0] = c[0]+o; return J(c)
    __radd__ = __add__
    def __neg__(s): return J(-s.c)
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.c*o)
        k = min(len(s.c), len(o.c)); r = np.empty((k,)+s.c.shape[1:])
        for i in range(k):
            t = 0.
            for a, b in PR[i]: t = t+s.c[a]*o.c[b]
            r[i] = t
        return J(r)
    __rmul__ = __mul__
    def f(s, *d):
        """function with derivatives d[0], d[1], .. at the value"""
        z = J(s.c.copy()); z.c[0] = 0.; n = s.n; F = [1., 1., 2., 6.]; r = np.zeros_like(s.c); r[0] = d[n]/F[n]; r = J(r)
        for k in range(n-1, -1, -1): r = r*z; r.c[0] = r.c[0]+d[k]/F[k]
        return r
    def pow(s, p): v = s.c[0]; return s.f(v**p, p*v**(p-1), p*(p-1)*v**(p-2), p*(p-1)*(p-2)*v**(p-3))
    def inv(s): return s.pow(-1.)
    def dx(s): n = s.n; return J(np.array([(a+1)*s.c[IX[a+1, b]] for a, b in DEG[:NC[n-1]]]))
    def dy(s): n = s.n; return J(np.array([(b+1)*s.c[IX[a, b+1]] for a, b in DEG[:NC[n-1]]]))
    def low(s, n): return J(s.c[:NC[n]])
    def clip01(s):
        c = s.c.copy(); v = c[0]; c[1:, (v <= 0) | (v >= 1)] = 0; c[0] = np.clip(v, 0, 1); return J(c)
def coord(x, k, n): c = np.zeros((NC[n], len(x))); c[0] = x; c[1+k] = 1.; return J(c)
def step(z): return z*z*(3-2*z)


class Form:
    """geometry of one placing: walls = room (0) + solids"""
    def __init__(s, sc, P, off, h):
        s.sc = sc; s.S = placed(sc, P); s.h = h; s.off = np.array(off, float); s.nb = nbody(sc); s.turn = [P[b['body']][2] for b in s.S]; s.room = np.array(sc['wall']['rooms'][0], float); assert len(sc['wall']['rooms']) == 1 and all(x['body'] >= 0 for x in s.S)
        s.poly = []; s.sharp = []; s.corn = []; rs = lambda p: float(segd(p, s.room, np.roll(s.room, -1, 0)).min())
        s.rs = rs
        for b in s.S:
            if b['disc'] is not None:
                c = np.array(b['disc'][:2]); v = G.touching(c, b['disc'][2], P[b['body']][2], rs, OPT['side']); s.poly.append(v); s.sharp.append(np.zeros(len(v), bool)); continue
            assert len(b['conv']) == 1; v = np.array(b['conv'][0], float); t = np.roll(v, -1, 0)-v; t /= np.hypot(*t.T)[:, None]; u = np.roll(t, 1, 0); ang = np.arctan2(u[:, 0]*t[:, 1]-u[:, 1]*t[:, 0], (u*t).sum(1)); sh = ang > OPT['bend']; s.poly.append(v); s.sharp.append(sh)
            s.corn += [(p, min(rs(p), .1*h)) for p, k in zip(v, sh) if k]

    def dist(s, X, k):
        """distance to wall k as Taylor coefficients to degree 3"""
        if k > 0 and s.S[k-1]['disc'] is not None:
            c = s.S[k-1]['disc']; x = coord(X[:, 0]-c[0], 0, 3); y = coord(X[:, 1]-c[1], 1, 3); return (x*x+y*y).pow(.5)-c[2]
        v = s.room if k == 0 else s.poly[k-1]; A, B = v, np.roll(v, -1, 0)
        if k == 0: A, B = B, A                                            # normal into the room
        return J(G.curve(X, A, B, G.G14, G.W14)).pow(-1/3)

    def fields(s, X):
        """T, chi (degree 1), film flow and lift of the columns (3 speeds a body, then a level a body) as (2, cols, points) degree-1 sets"""
        h = s.h; nw = 1+len(s.S); N = len(X); d = [s.dist(X, k) for k in range(nw)]; i = [z.inv() for z in d]; S = sum(i[1:], i[0]); Q = None; C = None
        g = [(z.dx(), z.dy()) for z in d]
        for a in range(nw):
            for b in range(a): q = i[a]*i[b]; Q = q if Q is None else Q+q; c = -(q*(g[a][0]*g[b][0]+g[a][1]*g[b][1])); C = c if C is None else C+c
        Qi = Q.inv(); D = S*Qi; C = C*Qi; sh = [z*S.inv() for z in i]; Hb = [z*z*(3-2*z) for z in sh]; sH = sum(Hb[1:], Hb[0]).inv(); C1 = C.low(1); one = C1+1
        # width and weight
        ok = one.c[0] > 1e-9; f = J(np.where(ok, one.c, 0)); f.c[0] = np.where(ok, one.c[0], 1.); w = D.low(1)*2*f.inv(); w.c[0] = np.where(ok, w.c[0], 1e9); w.c[1:] = np.where(ok, w.c[1:], 0); T = 1-step((w*(1/h)-1).clip01())
        if OPT['slope']: T = T*step(one.clip01())
        F = np.zeros((2, 4*s.nb, 3, N)); Lf = np.zeros((2, 4*s.nb, 3, N)); x = coord(X[:, 0], 0, 3); y = coord(X[:, 1], 1, 3); al = np.zeros((3, N)); al = J(al); AL = []
        for b in range(nw):
            t = d[b].low(1)*(1/(2*h)); a = (1-t.clip01()); a = a*a*t.inv(); a.c[:, t.c[0] >= 1] = 0; AL.append(a); al = al+a
        chi = (al+1).inv()
        for k, b in enumerate(s.S):
            e = 3*b['body']; k = k+1; rx = x-b['ref'][0]; ry = y-b['ref'][1]; rest = None
            for o in range(nw):
                if o != k: rest = i[o] if rest is None else rest+i[o]
            dr = rest.inv(); nx = (dr.dx()-g[k][0])*.5; ny = (dr.dy()-g[k][1])*.5; H = Hb[k]*sH; z = sh[k]*(1-sh[k]); G2 = 2*(z*z)*D
            cf = chi*AL[k]; cf = cf.low(1); cols = [(ry, e, (1., 0.), None), (-rx, e+1, (0., 1.), None), ((rx*rx+ry*ry)*-.5, e+2, None, 1), (None, 3*s.nb+b['body'], None, None)]
            for Ps, j, v, om in cols:
                psi = H if Ps is None else H*Ps+G2*(nx*Ps.dx()+ny*Ps.dy()); psi = psi.low(2); F[0, j] = psi.dy().c; F[1, j] = -psi.dx().c
                if v is not None: Lf[0, j] = cf.c*v[0]; Lf[1, j] = cf.c*v[1]
                elif om: Lf[0, j] = -(cf*ry).c; Lf[1, j] = (cf*rx).c
        return T, chi, F, Lf, dict(d=d, w=w, C=C1)

    def outline(s, k):
        """(length round body k, number of tents) of its strip"""
        b = s.S[k]; v = s.poly[k]; L = 2*np.pi*b['disc'][2] if b['disc'] is not None else float(np.hypot(*(np.roll(v, -1, 0)-v).T).sum()); return L, max(3, int(round(L/(OPT['strip']*s.h))))

    def strip(s, X):
        """hats of the strips at points: tents along each body's outline (place of the nearest point of the body), falling straight from 1 at the wall to 0 at depth"""
        o = []; de = OPT['depth']*s.h
        for k, b in enumerate(s.S):
            L, N = s.outline(k)
            if b['disc'] is not None: c = s.S[k]['disc']; x = X-np.array(c[:2]); d = np.hypot(*x.T)-c[2]; u = c[2]*((np.arctan2(x[:, 1], x[:, 0])-s.turn[k]) % (2*np.pi))
            else:
                v = s.poly[k]; e = np.roll(v, -1, 0)-v; l = np.hypot(*e.T); t = np.clip(((X[:, None]-v[None])*e).sum(2)/l**2, 0, 1); q = np.sqrt(((X[:, None]-v[None]-t[..., None]*e)**2).sum(2)); i = q.argmin(1); r = np.arange(len(X)); d = q[r, i]; u = (np.r_[0, np.cumsum(l)[:-1]][i]+t[r, i]*l[i])
            g = np.maximum(1-np.maximum(d, 0)/de, 0); z = u/(L/N)+OPT['phase']; f = np.floor(z); z = z-f; j = f.astype(int) % N; H = np.zeros((N, len(X))); r = np.arange(len(X)); H[j, r] = (1-z)*g; H[(j+1) % N, r] += z*g; o.append(H)
        if OPT['room']:                                                   # trial: the room's walls carry a strip too (its hats jump on the lines that halve a corner)
            v = s.room; e = np.roll(v, -1, 0)-v; l = np.hypot(*e.T); N = s.roomtents(); L = l.sum(); t = np.clip(((X[:, None]-v[None])*e).sum(2)/l**2, 0, 1); q = np.sqrt(((X[:, None]-v[None]-t[..., None]*e)**2).sum(2)); i = q.argmin(1); r = np.arange(len(X)); g = np.maximum(1-q[r, i]/de, 0); z = (np.r_[0, np.cumsum(l)[:-1]][i]+t[r, i]*l[i])/(L/N); f = np.floor(z); z = z-f; j = f.astype(int) % N; H = np.zeros((N, len(X))); H[j, r] = (1-z)*g; H[(j+1) % N, r] += z*g; o.append(H)
        return np.concatenate(o)

    def roomtents(s): return max(3, int(round(np.hypot(*(np.roll(s.room, -1, 0)-s.room).T).sum()/(OPT['strip']*s.h))))

    def tentcuts(s, k, rg):
        """body's outside strips cut where tents bend and at the strip's depth (a polygon only)"""
        if s.S[k]['disc'] is not None or not OPT['strip'] or not OPT['cut']: return rg
        v = s.poly[k]; e = np.roll(v, -1, 0)-v; l = np.hypot(*e.T); a = np.r_[0, np.cumsum(l)[:-1]]; L, N = s.outline(k); m = (np.arange(-1, N+2)-OPT['phase'])*L/N; o = []; de = OPT['depth']*s.h
        for z in rg:
            if len(z) == 2: o.append(z); continue
            i = int(np.argmin(np.abs(v-z[0][0]).sum(1))); t = e[i]/l[i]; n = z[0][1]; c = [x-a[i] for x in m if 1e-12 < x-a[i] < l[i]-1e-12]; y = [None]+sorted(c)+[None]
            for p, q in zip(y[:-1], y[1:]):
                w = z+([(v[i]+p*t, t)] if p is not None else [])+([(v[i]+q*t, -t)] if q is not None else []); o += [w+[(v[i]+de*n, -n)], w+[(v[i]+de*n, n)]]
        return o

    def pieces(s):
        """list of (cell, X, W)"""
        h, o = s.h, s.off; lo = np.floor((s.room.min(0)-o)/h+1e-12).astype(int); hi = np.ceil((s.room.max(0)-o)/h-1e-12).astype(int); out = []; R = s.room; e = np.roll(R, -1, 0)-R; no = np.stack([-e[:, 1], e[:, 0]], 1); rg = [s.tentcuts(k, G.regions(v, z)) for k, (v, z) in enumerate(zip(s.poly, s.sharp))]
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                c = o+h*np.array([i, j]); p = np.array([c, c+[h, 0], c+[h, h], c+[0, h]])
                for a, n in zip(R, no):
                    p = G.clip(p, a, n)
                    if p is None: break
                if p is None: continue
                ps = [p]
                for v, r in zip(s.poly, rg):
                    nw = []
                    for p in ps:
                        q = p; t = np.roll(v, -1, 0)-v
                        for a, tt in zip(v, t):
                            q = G.clip(q, a, np.array([-tt[1], tt[0]]))
                            if q is None: break
                        if (q is None or G.parea(q) < 1e-28) and not OPT['always']: nw.append(p); continue
                        for z in r:
                            q = p
                            for a, n in z:
                                q = G.clip(q, a, n)
                                if q is None: break
                            if q is not None: nw.append(q)
                    ps = nw
                X = []; W = []
                for p in ps:
                    for q in (G.halve(p, s.corn) if OPT['halve'] else [p]):
                        if abs(G.parea(q)) < 1e-14*h*h: continue                # a sliver of rounding (its points can sit on a wall)
                        far = s.far(q); a, b = G.gauss(q, 4 if far else OPT['n']); X.append(a); W.append(b)
                if X: out.append(((i, j), np.concatenate(X), np.concatenate(W)))
        return out

    def far(s, q):
        """piece over two cells from every wall (smooth distance at its corners and middle, and true distance along its sides)"""
        z = np.concatenate([q, (q+np.roll(q, -1, 0))/2, q.mean(0)[None]])
        for k in range(1+len(s.S)):
            v = s.room if k == 0 else s.poly[k-1]
            if k and any(inpoly(v, z)): return False
            if np.min(segd(z, v, np.roll(v, -1, 0))) < 2*s.h: return False
        return min(s.dist(z, k).c[0].min() for k in range(1+len(s.S))) >= 2*s.h


def q2(z):
    return np.stack([(2*z-1)*(z-1), 4*z*(1-z), z*(2*z-1)], 1), np.stack([4*z-3, 4-8*z, 4*z-1], 1)


class Space:
    def __init__(s, sc, P, off, h, a, old=None):
        s.F = F = Form(sc, P, off, h); s.h = h; s.a = a; nb = F.nb; s.nb = nb; s.pc = F.pieces(); cells = [c for c, *_ in s.pc]; nd = sorted({(2*i+p, 2*j+q) for i, j in cells for p in range(3) for q in range(3)}); s.nd = {z: k for k, z in enumerate(nd)}; s.nn = len(nd); co = sorted({(i+p, j+q) for i, j in cells for p in range(2) for q in range(2)}); s.co = {z: k for k, z in enumerate(co)}; s.nc = len(co); s.nst = sum(F.outline(k)[1] for k in range(len(F.S)))+(F.roomtents() if OPT['room'] else 0) if OPT['strip'] else 0; s.nr = s.nc+s.nst
        s.nq = 2*s.nn; s.N = s.nq+4*nb; I, V, JJ = [], [], []; bi, bj, bv = [], [], []; r = np.zeros(s.N); c0 = 0.; s.npt = 0; s.area = 0.
        for c, X, W in s.pc:
            Ke = 0; Be = 0; Bs = 0
            for lo in range(0, len(X), 6000):
                x, w = X[lo:lo+6000], W[lo:lo+6000]; ix, U, Wd = s.tab(c, x); hat = U[-1]; U = U[:-1]; s.npt += len(x); s.area += w.sum()
                def rows(U, w): D = [U[2]*np.sqrt(2*w), U[5]*np.sqrt(2*w), (U[3]+U[4])*np.sqrt(w)]; return D+([U[0]*np.sqrt(a*w), U[1]*np.sqrt(a*w)] if a else [])
                for R in rows(U, w)+(rows(Wd[0], w*Wd[1]) if OPT['diff'] else []): Ke = Ke+R@R.T
                Be = Be+(hat*w)@(U[2]+U[5]).T
                if s.nst: Bs = Bs+(F.strip(x)*w)@(U[2]+U[5]).T
                if old is not None and a: f = old(x); np.add.at(r, ix, a*(U[0]@(w*f[:, 0])+U[1]@(w*f[:, 1]))); c0 += a*(w@(f**2).sum(1))
            I.append(np.repeat(ix, len(ix))); JJ.append(np.tile(ix, len(ix))); V.append(Ke.ravel()); k = [s.co[c[0]+p, c[1]+q] for p in range(2) for q in range(2)]; bi.append(np.repeat(k, len(ix))); bj.append(np.tile(ix, 4)); bv.append(Be.ravel())
            if s.nst: k = np.flatnonzero(np.abs(Bs).sum(1)); bi.append(np.repeat(s.nc+k, len(ix))); bj.append(np.tile(ix, len(k))); bv.append(Bs[k].ravel())
        z = np.concatenate; s.K = sp.csr_matrix((z(V), (z(I), z(JJ))), (s.N, s.N)); s.B = sp.csr_matrix((z(bv), (z(bi), z(bj))), (s.nr, s.N)); s.r = r; s.c0 = c0

    def tab(s, c, x):
        """for the points x of cell c: functions' numbers; [u1, u2, u1x, u1y, u2x, u2y, hats], ([w the same], T m)"""
        F = s.F; h = s.h; T, chi, A, L, _ = F.fields(x); m = 1-T; f = m*chi; z = (x-F.off)/h-np.array(c); (a, da), (b, db) = q2(z[:, 0]), q2(z[:, 1]); ph = (a[:, :, None]*b[:, None, :]).reshape(len(x), 9).T; px = (da[:, :, None]*b[:, None, :]).reshape(len(x), 9).T/h; py = (a[:, :, None]*db[:, None, :]).reshape(len(x), 9).T/h
        n9 = np.array([s.nd[2*c[0]+p, 2*c[1]+q] for p in range(3) for q in range(3)]); nb4 = 4*s.nb; ix = np.concatenate([n9, n9+s.nn, s.nq+np.arange(nb4)]); n = len(ix); U = np.zeros((6, n, len(x))); Wd = np.zeros((6, n, len(x)))
        for g, O, sg in ((f, U, 1), (chi, Wd, -1)):
            v, gx, gy = sg*g.c[0]*ph, sg*(g.c[1]*ph+g.c[0]*px), sg*(g.c[2]*ph+g.c[0]*py); O[0, :9] = v; O[2, :9] = gx; O[3, :9] = gy; O[1, 9:18] = v; O[4, 9:18] = gx; O[5, 9:18] = gy
        for e in range(2):
            u = T.c[0]*A[e]; l = L[e]
            U[e, 18:] = T.c[0]*A[e][:, 0]+m.c[0]*l[:, 0]; Wd[e, 18:] = A[e][:, 0]-l[:, 0]
            for k in (1, 2): U[1+2*e+k, 18:] = T.c[0]*A[e][:, k]+m.c[0]*l[:, k]+T.c[k]*(A[e][:, 0]-l[:, 0]); Wd[1+2*e+k, 18:] = A[e][:, k]-l[:, k]
        hat = np.stack([(p*z[:, 0]+(1-p)*(1-z[:, 0]))*(q*z[:, 1]+(1-q)*(1-z[:, 1])) for p in range(2) for q in range(2)]); return ix, [*U, hat], (Wd, T.c[0]*m.c[0])

    def solve(s, U, old=()):
        """U (3 nb, columns) given speeds; old: columns that take the old flow. All unknowns x and pressures"""
        nb = s.nb; fr = np.r_[0:s.nq, s.nq+3*nb:s.N]; gi = np.arange(s.nq, s.nq+3*nb); m = U.shape[1]; dg = s.K.diagonal()[fr]; fr = fr[dg > 0]; dg = s.K.diagonal()[fr]; d = 1/np.sqrt(dg); K = sp.diags(d)@s.K[fr][:, fr]@sp.diags(d); B = s.B[:, fr]; rn = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel()); kr = np.flatnonzero(rn > 1e-13*rn.max()); s.kr = kr; B = B[kr]@sp.diags(d); e = 1/np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
        if OPT['sum'] == 'drop':                                          # rows times the sum's complement: replace the last kept row by nothing
            i = np.arange(len(kr)) != (kr < s.nc).sum()-1; kr = kr[i]; B = B[i]; e = e[i]           # the last kept CORNER row, never a strip row
        if OPT['sum'] == 'drop0': kr = kr[1:]; B = B[1:]; e = e[1:]          # another corner: the answer may not care
        if OPT['sum'] == 'dropm': i = np.arange(len(kr)) != len(kr)//2; kr = kr[i]; B = B[i]; e = e[i]
        B = sp.diags(e)@B; f = np.zeros((s.N, m)); 
        for j in old: f[:, j] = s.r
        rhs = np.concatenate([d[:, None]*(f[fr]-s.K[fr][:, gi]@U), -(e[:, None]*(s.B[kr][:, gi]@U))]); M = sp.bmat([[K, B.T], [B, None]], format='csc'); n = len(fr); lu = sl.splu(M+sp.diags(np.r_[np.full(n, 1e-13), np.full(len(kr), -1e-13)], format='csc')); x = lu.solve(rhs)
        for _ in range(4): x = x+lu.solve(rhs-M@x)
        s.res = float(np.abs(rhs-M@x).max()/np.abs(rhs).max()); Z = np.zeros((s.N, m)); Z[fr] = d[:, None]*x[:n]; Z[gi] = U; p = np.zeros((s.nr, m)); p[kr] = e[:, None]*x[n:]; s.cond = float(np.abs(x).max()); s.sys = (K, B, kr); return Z, p, f

    def hold(s):
        """how independent the rows are: eigenvalues of B K^-1 B^T with every row at 1 (smallest three; with the corner rows alone; with the strip rows alone)"""
        K, B, kr = s.sys; n = K.shape[0]; S = B@sl.splu((K+1e-13*sp.eye(n)).tocsc()).solve(B.T.toarray()); S = (S+S.T)/2; o = []
        for i in (np.arange(len(kr)), np.flatnonzero(kr < s.nc), np.flatnonzero(kr >= s.nc)):
            if len(i): Q = S[np.ix_(i, i)]; d = 1/np.sqrt(np.diag(Q)); o.append(np.linalg.eigvalsh(Q*d*d[:, None])[:3].tolist())
        return o

    def at(s, X, Z):
        """flow at points: (columns, points, 2)"""
        V = np.zeros((Z.shape[1], len(X), 2)); c = np.floor((X-s.F.off)/s.h).astype(int); key = {}
        for i, k in enumerate(map(tuple, c)): key.setdefault(k, []).append(i)
        for k, i in key.items():
            if (2*k[0]+1, 2*k[1]+1) in s.nd: ix, U, _ = s.tab(k, X[i]); V[:, i, 0] = Z[ix].T@U[0]; V[:, i, 1] = Z[ix].T@U[1]
        return V


def work(sc, P, off, h, a=0.):
    """work matrix R and its by-hand twin from the equations' leftovers"""
    s = Space(sc, P, off, h, a); U = np.eye(3*s.nb); Z, p, f = s.solve(U); R = Z.T@(s.K@Z); gi = np.arange(s.nq, s.nq+3*s.nb); s.R2 = (s.K@Z+s.B.T@p)[gi]; s.Z = Z; return R, s


class Vel:
    def near(s, sc, P, off, h, q, w, a, X):
        nb = nbody(sc); m = len(q); jw = [j for j in range(m) if w[j] is not None]; f = None
        if jw:
            assert len(jw) < 2; f = w[jw[0]]
        S = Space(sc, P, off, h, a, f); Z, p, r = S.solve(np.array(q, float).reshape(m, -1).T, jw); E = .5*(Z*(S.K@Z)).sum(0)-(Z*r).sum(0)
        if jw: E[jw[0]] += .5*S.c0
        s.info = dict(unknowns=S.N+S.nr, rows=S.nr, sizes=[h]*len(S.pc)); s.S = S; Sd = placed(sc, P); si = solid_at(Sd, X); room = np.any([inpoly(r, X) for r in sc['wall']['rooms']], 0); V = np.zeros((m, len(X), 2)); 
        for k, v in enumerate(S.F.poly): si[(si < 0) & (segd(X, v, np.roll(v, -1, 0)).min(1) < 1e-12)] = k        # a point on a wall has the wall's speed
        i = np.flatnonzero((si < 0) & room & (segd(X, S.F.room, np.roll(S.F.room, -1, 0)).min(1) > 1e-12)); V[:, i] = S.at(X[i], Z)
        for k in np.unique(si[si >= 0]):
            g = si == k; b = Sd[k]['body']
            for j in range(m): V[j, g] = rigid(X[g], Sd[k]['ref'], q[j][b])
        return E, V

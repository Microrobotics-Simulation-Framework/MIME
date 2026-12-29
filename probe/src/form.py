"""Plane flow as the curl of a potential. psi = (1 - sum c_b) room splines + sum over bodies [c_b (rigid motions or plain splines) + R_b plain splines].
Every body has one straight cubic lattice that rides with its best rigid motion; its outline enters only through a smooth distance d.
One measure s: 0 on the own face, 1 at the coat's end, a wall or another body. Share c = (1-s)^2 (1+2s), ramp R = d s (1-s)^2.  Jets are (6, n): f, x, y, xx, xy, yy."""
import math, time, numpy as np, scipy.sparse as sp, scipy.linalg as la, triangle as tr
def jmul(a, b):
    if a.ndim < b.ndim: a = a[:, :, None]
    if b.ndim < a.ndim: b = b[:, :, None]
    f, x, y, xx, xy, yy = a; g, u, v, uu, uv, vv = b; return np.stack([f*g, x*g+f*u, y*g+f*v, xx*g+2*x*u+f*uu, xy*g+x*v+y*u+f*uv, yy*g+2*y*v+f*vv])
def jfun(a, f, f1, f2): return np.stack([f, f1*a[1], f1*a[2], f2*a[1]**2+f1*a[3], f2*a[1]*a[2]+f1*a[4], f2*a[2]**2+f1*a[5]])
def inpoly(X, P):
    r = np.zeros(len(X), bool)
    for (ax, ay), (bx, by) in zip(P, np.roll(P, -1, 0)):
        if ay != by: m = (ay > X[:, 1]) != (by > X[:, 1]); r ^= m & (X[:, 0] < (bx-ax)*(X[:, 1]-ay)/(by-ay)+ax)
    return r
def segd(X, P):
    o = np.full(len(X), 1e9)
    for a, b in zip(P, np.roll(P, -1, 0)): e = b-a; t = np.clip((X-a)@e/(e@e), 0, 1); o = np.minimum(o, np.hypot(*(X-a-t[:, None]*e).T))
    return o
def way(X, P):
    """smooth distance to the outline P: (1/2 integral ds / r^3)^(-1/2), jets"""
    I = np.zeros((6, len(X)))
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); t = (b-a)/L; m = np.array([-t[1], t[0]]); y = X-a; n = y@m; n = np.where(abs(n) < 1e-14*L, 1e-14*L, n); v1 = -(y@t); v2 = v1+L; r1, r2 = np.hypot(v1, n), np.hypot(v2, n)
        near = np.where(v1*v2 > 0, np.minimum(abs(v1), abs(v2)), 0.); far = abs(n) < 1e-3*near; nn = np.where(far, 1., n)
        same = (v1*v2 > 0) & ~far; f1, f2 = v1/r1, v2/r2; z = np.where(same, f1+f2, 1.); G = np.where(same, (v2*v2-v1*v1)/(r1*r1*r2*r2*z), (f2-f1)/nn**2)
        F1, F2 = r1**-3, r2**-3; Gn = -(2*G+v2*F2-v1*F1)/nn; Gnn = -(3*Gn-3*nn*(v2*r2**-5-v1*r1**-5))/nn
        if far.any(): u1, u2 = v1[far], v2[far]; q = n[far]; sg = np.sign(u1); A = sg*(u1**-2-u2**-2)/2; B = sg*(u1**-4-u2**-4)/4; G[far] = A-1.5*q*q*B; Gn[far] = -3*q*B; Gnn[far] = -3*B
        Gt = F1-F2; Gtt = 3*v1*r1**-5-3*v2*r2**-5; Gtn = -3*n*(r1**-5-r2**-5)
        I[0] += G; I[1] += Gt*t[0]+Gn*m[0]; I[2] += Gt*t[1]+Gn*m[1]; I[3] += Gtt*t[0]**2+2*Gtn*t[0]*m[0]+Gnn*m[0]**2; I[4] += Gtt*t[0]*t[1]+Gtn*(t[0]*m[1]+t[1]*m[0])+Gnn*m[0]*m[1]; I[5] += Gtt*t[1]**2+2*Gtn*t[1]*m[1]+Gnn*m[1]**2
    k = 2**.5; return jfun(I, k*I[0]**-.5, -.5*k*I[0]**-1.5, .75*k*I[0]**-2.5)
def bsp(u):                                        # uniform cubic: values, slopes, second slopes of the 4 splines on a cell, u in [0, 1]
    v = 1-u; return np.stack([np.stack([v**3, 3*u**3-6*u*u+4, 3*v**3-6*v*v+4, u**3], 1)/6, np.stack([-v*v, 3*u*u-4*u, -3*v*v+4*v, u*u], 1)/2, np.stack([v, 3*u-2, 3*v-2, u], 1)])
class Lattice:
    """plain splines of spacing h, halved again and again where want(cell centres, spacing) says so; a function stays while one of its cells is not halved further (nested levels, no function said twice)"""
    def __init__(s, inside, lo, hi, h, want=None, depth=0):
        s.h, s.lev, s.n = h, [], 0; i0 = np.floor(np.array(lo)/h).astype(int)-1; m = np.ceil(np.array(hi)/h).astype(int)+1-i0; on = None
        for l in range(depth+1):
            H = h/2**l; o = i0*2**l; N = m*2**l; c = np.stack(np.meshgrid(*[(o[d]+np.arange(N[d])+.5)*H for d in (0, 1)], indexing='ij'), -1); dom = inside(c.reshape(-1, 2), H).reshape(N)
            on = dom if on is None else np.repeat(np.repeat(on, 2, 0), 2, 1) & dom; fin = np.zeros(N, bool)
            if l < depth and want is not None:
                q = np.argwhere(on); w = want(c[on], H)
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1): k = np.clip(q[w]+[a, b], 0, N-1); fin[k[:, 0], k[:, 1]] = True
                fin &= on
            Q = np.pad(dom, 3); A = np.pad(on, 3); B = np.pad(fin, 3); W = lambda Z: np.lib.stride_tricks.sliding_window_view(Z, (4, 4)); some = W(Q).any((2, 3)); act = some & (W(A) | ~W(Q)).all((2, 3)) & ~(W(B) | ~W(Q)).all((2, 3))
            no = np.full(act.shape, -1); no[act] = s.n+np.arange(act.sum()); s.n += int(act.sum()); s.lev.append((H, o, N, no)); on = fin
            if not fin.any(): break
    def at(s, X):                                  # level by level: points, columns, jets
        for H, o, N, no in s.lev:
            u = X/H; i = np.floor(u).astype(int); f = u-i; i -= o; ok = ((i >= 0) & (i < N)).all(1); q = np.flatnonzero(ok); i = i[q]
            I = no[i[:, 0, None, None]+np.arange(4)[None, :, None], i[:, 1, None, None]+np.arange(4)[None, None, :]].reshape(len(q), 16); k = (I >= 0).any(1); q, I = q[k], I[k]
            if not len(q): continue
            A, B = bsp(f[q, 0]), bsp(f[q, 1]); m = lambda a, b, e: (A[a][:, :, None]*B[b][:, None, :]).reshape(len(q), 16)/H**e; g = I >= 0; yield q, np.maximum(I, 0), np.stack([m(0, 0, 0), m(1, 0, 1), m(0, 1, 1), m(2, 0, 2), m(1, 1, 2), m(0, 2, 2)])*g
    def cell(s, X):                                # size of the local cell
        o = np.full(len(X), s.h)
        for q, I, T in s.at(X): pass
        for (H, o_, N, no) in s.lev[1:]: i = np.floor(X/H).astype(int)-o_; ok = ((i >= 0) & (i < N)).all(1); q = np.flatnonzero(ok); i = i[q]; k = (no[i[:, 0, None, None]+np.arange(4)[None, :, None], i[:, 1, None, None]+np.arange(4)[None, None, :]] >= 0).any((1, 2)); o[q[k]] = H
        return o
def trirule(n): x, w = np.polynomial.legendre.leggauss(n); x = (x+1)/2; w = w/2; a = np.repeat(x, n); return np.stack([a*(1-np.tile(x, n)), a*np.tile(x, n)], 1), np.repeat(w, n)*np.tile(w, n)*a
def clamped(L, h, o): g = np.arange((o % 1)*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; return np.r_[[0.]*4, g, [L]*4]
class Room:                                        # cubic splines, value and slope 0 on the walls
    def __init__(s, room, h, off): s.k = [clamped(L, h, o) for L, o in zip(room, off)]; s.m = [len(k)-8 for k in s.k]; s.n = s.m[0]*s.m[1]
    def at(s, x):
        J = [];
        for d in (0, 1):
            kn = s.k[d]; n = len(kn)-4; i = np.clip(np.searchsorted(kn, x[:, d], 'right')-1, 3, n-1); N = [np.ones((len(x), 1))]
            for q in range(1, 4):
                o = np.zeros((len(x), q+1)); P = N[-1]
                for r in range(q): a, b = kn[i-q+1+r], kn[i+1+r]; t = P[:, r]/(b-a); o[:, r] += (b-x[:, d])*t; o[:, r+1] += (x[:, d]-a)*t
                N.append(o)
            def der(P, q):
                o = np.zeros((len(x), q+1))
                for r in range(q): t = q*P[:, r]/(kn[i+1+r]-kn[i-q+1+r]); o[:, r] -= t; o[:, r+1] += t
                return o
            J.append((i-3-2, [N[3], der(N[2], 3), der(der(N[1], 2), 3)]))
        (i, A), (j, B) = J; I = i[:, None]+np.arange(4); K = j[:, None]+np.arange(4); g = ((I >= 0) & (I < s.m[0]))[:, :, None] & ((K >= 0) & (K < s.m[1]))[:, None, :]; g = g.reshape(len(x), 16); m = lambda a, b: (A[a][:, :, None]*B[b][:, None, :]).reshape(len(x), 16)
        return np.where(g, (I[:, :, None]*s.m[1]+K[:, None, :]).reshape(len(x), 16), 0), np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])*g
class Form:
    """bodies: dicts poly, mu (None = rigid), rho, k; optional th (angle of its lattice), mid. ar = density of the water / step. Options h (room cell), hb (lattice / h), w (coat / h), depth, turn, slot, nq, kap, lift"""
    def __init__(s, bodies, room, ar=0., h=1., hb=.5, w=1., off=(.37, .21), loff=(.5, .5), depth=0, turn=1., slot=1., nq=6, kap=.45, lift=1e-13, old=None, mu=1., rho=1.):
        s.__dict__.update(ar=ar, h=h, w=w*h, nq=nq, kap=kap, lift=lift, old=old, mu=mu, rho=rho, L=np.array(room, float)); s.t0 = time.time(); s.B = []; s.R = Room(room, h, off); at = s.R.n
        for b in bodies:
            P = np.array(b['poly'], float); q = np.roll(P, -1, 0); z = P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]; P = P if z.sum() > 0 else P[::-1]; mid = np.array(b.get('mid', ((P+q)*z[:, None]).sum(0)/(3*z.sum()))); t = b.get('th', 0.); T = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); hl = hb*h; mv = np.array(loff)*hl
            Z = (P-mid)@T+mv; ins = lambda X, H, Z=Z: inpoly(X, Z) | (segd(X, Z) < s.w+.71*H); W = (lambda X, H, Z=Z: s.want(X, H, Z, turn, slot)) if depth else None
            B = dict(b, poly=P, T=T, mid=mid, mv=mv, rigid=b.get('mu') is None, S=Lattice(ins, Z.min(0)-s.w-hl, Z.max(0)+s.w+hl, hl, W, depth)); B['o'] = at; B['o2'] = at+(4 if B['rigid'] else B['S'].n); at = B['o2']+B['S'].n; s.B.append(B)
        s.N = at; s.points()
    def want(s, X, H, Z, turn, slot):
        """halve a cell if the outline turns by more than `turn` rad inside it (its half diagonal round its centre)"""
        a = np.roll(Z, 1, 0); b = np.roll(Z, -1, 0); u, v = Z-a, b-Z; k = np.abs(np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(1))); d = np.hypot(X[:, None, 0]-Z[None, :, 0], X[:, None, 1]-Z[None, :, 1]) < .71*H; return (d*k).sum(1) > turn
    def shares(s, x):
        n = len(x); D, I = [], []; F = np.ones(n, bool)
        for B in s.B: i = inpoly(x, B['poly']); I.append(i); F &= ~i
        m = np.flatnonzero(F); y = x[m]; D = [way(y, B['poly']) if len(m) else np.zeros((6, 0)) for B in s.B]; O = []
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.L[d])): j = np.zeros((6, len(m))); j[0] = np.maximum(sg*(y[:, d]-L), 1e-300); j[1+d] = sg; O.append(j)
        C, Rr = [], []; p4 = lambda j: jfun(j, j[0]**4, 4*j[0]**3, 12*j[0]**2)
        for b, d in enumerate(D):
            c, r = np.zeros((6, n)), np.zeros((6, n)); c[0, I[b]] = 1.; k = np.flatnonzero(d[0] < s.w); dm = d[:, k]; E = p4(dm/s.w)
            for j in range(len(D)+4):
                if j == b: continue
                o = D[j][:, k] if j < len(D) else O[j-len(D)][:, k]; t = dm+o; a = p4(jmul(dm, jfun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))); E = E+a-jmul(E, a)
            e = E[0]; v = jfun(E, e**.25, .25*e**-.75, -.1875*e**-1.75); e = v[0] = np.minimum(v[0], 1.); c[:, m[k]] = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6); r[:, m[k]] = jmul(dm, jfun(v, e*(1-e)**2, (1-e)*(1-3*e), 6*e-4)); C.append(c); Rr.append(r)
        return C, Rr
    def rows(s, x, val=False):
        n = len(x); C, Rr = s.shares(x); rr, cc, vv = [], [], []; f = -sum(C) if C else np.zeros((6, n)); f[0] += 1
        def put(p, I, T): rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
        m = np.flatnonzero(abs(f).max(0) > 0)
        if len(m): I, T = s.R.at(x[m]); put(m, I, jmul(f[:, m], T))
        for B, c, r in zip(s.B, C, Rr):
            m = np.flatnonzero(abs(c).max(0) > 0); y = x[m]-B['mid']; X = y@B['T']+B['mv']; a, b, q = B['T'][0], B['T'][1], None
            if B['rigid']: o = np.ones(len(m)); z = 0*o; put(m, np.tile(B['o']+np.arange(4), (len(m), 1)), jmul(c[:, m], np.stack([np.stack([y[:, 1], z, o, z, z, z]), np.stack([-y[:, 0], -o, z, z, z, z]), np.stack([-.5*(y**2).sum(1), -y[:, 0], -y[:, 1], -o, z, -o]), np.stack([o, z, z, z, z, z])], 2)))
            for i, I, T in B['S'].at(X):
                g, gx, gy, xx, xy, yy = T; T = np.stack([g, a[0]*gx+a[1]*gy, b[0]*gx+b[1]*gy, a[0]**2*xx+2*a[0]*a[1]*xy+a[1]**2*yy, a[0]*b[0]*xx+(a[0]*b[1]+a[1]*b[0])*xy+a[1]*b[1]*yy, b[0]**2*xx+2*b[0]*b[1]*xy+b[1]**2*yy]); j = m[i]
                if not B['rigid']: put(j, I+B['o'], jmul(c[:, j], T))
                k = np.flatnonzero(abs(r[:, j]).max(0) > 0)
                if len(k): put(j[k], I[k]+B['o2'], jmul(r[:, j[k]], T[:, k]))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); return [sp.csr_matrix((vv[k], (rr, cc)), (n, s.N)) for k in range(6)]
    def points(s):
        """triangles fitted to every outline; size: kap x (local cell, sum of the two nearest ways)"""
        P = [B['poly'] for B in s.B]; V = [np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*s.L]+P; S = []; n = 0
        for p in V: k = np.arange(len(p)); S.append(np.stack([k, np.roll(k, -1)], 1)+n); n += len(p)
        V = np.concatenate(V); S = np.concatenate(S); hm = s.kap*s.h
        def size(x):
            d = np.sort(np.stack([segd(x, p) for p in P]+[x[:, 0], s.L[0]-x[:, 0], x[:, 1], s.L[1]-x[:, 1]]), 0); o = np.minimum(hm, s.kap*(d[0]+d[1])) if len(P) else np.full(len(x), hm)
            for B, p in zip(s.B, P): q = np.flatnonzero((segd(x, p) < s.w*1.2) | inpoly(x, p)); o[q] = np.minimum(o[q], s.kap*1.5*B['S'].cell((x[q]-B['mid'])@B['T']+B['mv']))
            return o
        t = tr.triangulate(dict(vertices=V, segments=S), 'pq30a%g' % (.45*hm**2))
        for _ in range(24):
            p, e = t['vertices'], t['triangles']; k = p[e]; A = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; w = .45*size(k.mean(1))**2
            if not (A > w).any(): break
            t['triangle_max_area'] = np.maximum(w, A/8)[:, None]; t = tr.triangulate(t, 'rpq30a')
        V, e = t['vertices'], t['triangles']; r, w = trirule(s.nq); a, b, c = V[e[:, 0]], V[e[:, 1]], V[e[:, 2]]; J = abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]); s.x = (a[:, None]+r[None, :, :1]*(b-a)[:, None]+r[None, :, 1:]*(c-a)[:, None]).reshape(-1, 2); s.wt = (J[:, None]*w).ravel()
        g = V[e].mean(1); tag = np.full(len(e), -1)
        for b, p in enumerate(P): tag[inpoly(g, p)] = b
        s.tag = np.repeat(tag, len(w)); s.npt = len(s.x)
    def solve(s, loads, force):
        K = 0; F = np.zeros((s.N, len(loads))); mu = np.array([0. if B['rigid'] else B['mu'] for B in s.B]+[s.mu]); ms = np.array([s.ar*B.get('rho', 1.)/s.rho+B.get('k', 0.) for B in s.B]+[s.ar])
        for q in np.array_split(np.arange(s.npt), max(1, s.npt//8000)):
            x, w, g = s.x[q], s.wt[q], s.tag[q]; f, gx, gy, xx, xy, yy = s.rows(x); a = np.sqrt(w*mu[g]); m = np.sqrt(w*ms[g]); A = [sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(m)@gx, sp.diags(m)@gy] if m.any() else []); A = sp.vstack(A).tocsr(); K = K+A.T@A
            for j, l in enumerate(loads): v = force(l, x)*(w*((g == l['body']) if l['body'] >= 0 else (g < 0)))[:, None]; F[:, j] += gy.T@v[:, 0]-gx.T@v[:, 1]
            if s.old is not None: v = s.old(x)*(w*ms[g])[:, None]; F[:, -1] += gy.T@v[:, 0]-gx.T@v[:, 1]
        s.setup = time.time()-s.t0; K = K.toarray(); dg = np.diag(K); i = np.flatnonzero(dg > 1e-26*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b = d[:, None]*F[i]; M = A.copy(); M[np.diag_indices(len(i))] += s.lift; L = la.cho_factor(M, lower=True, check_finite=False); z = la.cho_solve(L, b)
        for _ in range(6): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.c = np.zeros_like(F); s.c[i] = d[:, None]*z; s.P = F.T@s.c; s.n = len(i); s.sec = time.time()-s.t0; return s
    def vel(s, x): f, gx, gy, *_ = s.rows(x); return np.stack([gy@s.c, -(gx@s.c)], 1)
def worst(P, Q): e = la.eigh((P+P.T)/2, (Q+Q.T)/2, eigvals_only=True)-1; return e.min(), e.max()
def pct(P, Q): w = worst(P, Q); return [round(float(v), 2) for v in 100*np.diag(P)/np.diag(Q)-100], [round(100*float(v), 2) for v in w]

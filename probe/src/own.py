"""Two plane flow codes with laws and elastic bodies added from outside, both by the same recipe.
Problem: smallest  int mu |2D|^2/2 + int k |u - g|^2 / 2 + [inside a body: G 2|D|^2/2 + lam (div)^2/2 + kb |u - gb|^2/2] - P . Q
Body: motion on its outline = polynomials of degree p; inside: these plus bubble functions (zero on the outline); outside: share x polynomial x decay."""
import math, types
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
import iface, pr, present, zpot_kern as kn, zpot_space as pot
from geo import Poly
from p4cells import Ratio
from zpot_space import OPT, Geo, Level, alive, terms, tri, GL, direct
from mf import J, curl
GX, GW = np.polynomial.legendre.leggauss(12); GX = (GX+1)/2; GW = GW/2
def fan(P, m=12):
    g, w = GL[0][m, :m], GL[1][m, :m]; o = []
    for k in range(1, len(P)-1):
        b, c = P[k]-P[0], P[k+1]-P[k]; Jc = abs(b[0]*c[1]-b[1]*c[0]); s, t = np.repeat(g, m), np.tile(g, m); o.append(np.column_stack([P[0]+s[:, None]*(b+t[:, None]*c), Jc*s*np.repeat(w, m)*np.tile(w, m)]))
    return np.concatenate(o) if o else np.zeros((0, 3))
def clip(P, n, c):
    Q = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        x, y = a@n-c, b@n-c
        if x >= 0: Q.append(a)
        if x*y < 0: Q.append(a+(b-a)*x/(x-y))
    return np.array(Q).reshape(-1, 2)
def split(co, V):
    """pieces of a convex polygon inside and outside the convex polygon V"""
    o = []; r = co
    for a, b in zip(V, np.roll(V, -1, 0)):
        t = b-a; n = np.array([-t[1], t[0]])/np.hypot(*t); q = clip(r, -n, -(n@a)); r = clip(r, n, n@a)
        if len(q) > 2: o.append(q)
        if len(r) < 3: return o
    return o+[r]
def inside(V, X): return np.all([(X-a)@np.array([-(b-a)[1], (b-a)[0]]) >= 0 for a, b in zip(V, np.roll(V, -1, 0))], 0)
def dist2(V, X):
    """square of the distance to a convex polygon, with slopes"""
    a = np.zeros((6, len(X))); best = np.full(len(X), np.inf)
    for p, q in zip(V, np.roll(V, -1, 0)):
        t = q-p; L = np.hypot(*t); t = t/L; n = np.array([t[1], -t[0]]); y = X-p; s = y@t; d = y@n; m = (d > 0) & (s >= 0) & (s <= L) & (d*d < best)
        best[m] = d[m]**2; a[:, m] = np.stack([d*d, 2*d*n[0], 2*d*n[1], 0*d+n[0]**2, 0*d+2*n[0]*n[1], 0*d+n[1]**2])[:, m]
        r = (y*y).sum(1); m = (r < best) & ~inside(V, X); best[m] = r[m]; a[:, m] = np.stack([r, 2*y[:, 0], 2*y[:, 1], 0*r+1, 0*r, 0*r+1])[:, m]
    return J(a)
def powers(x, p):
    v = [np.ones_like(x)]
    for _ in range(p): v.append(v[-1]*x)
    d = [np.zeros_like(x)]+[k*v[k-1] for k in range(1, p+1)]; e = [np.zeros_like(x)]+[k*d[k-1] for k in range(1, p+1)]; return v, d, e
def monos(y, R, p):
    """scalar monomials of degree <= p as jets (6, n, K)"""
    z = y/R; a, b = powers(z[:, 0], p), powers(z[:, 1], p); o = []
    for d in range(p+1):
        for i in range(d, -1, -1): j = d-i; o.append(np.stack([a[0][i]*b[0][j], a[1][i]*b[0][j]/R, a[0][i]*b[1][j]/R, a[2][i]*b[0][j]/2/R**2, a[1][i]*b[1][j]/R**2, a[0][i]*b[2][j]/2/R**2]))
    return np.stack(o, 2)
class Body:
    """elastic body with a real inside: G 2|D|^2 + lam div^2 + kb |u - gb|^2, as an energy of its outline's motion"""
    def __init__(s, V, G, lam, kb, gb, p, pot=False, q=None):
        s.V = V = np.asarray(V, float); s.p = p; s.pot = pot; X = fan(V); s.X, s.W = X[:, :2], X[:, 2]; s.cen = s.W@s.X/s.W.sum(); s.R = float(np.hypot(*(V-s.cen).T).max()); s.q = p if q is None else q; s.law = G, lam, kb, gb
        s.C = np.eye(monos(s.X[:1], 1., p+pot).shape[2]); z = monos(s.X-s.cen, s.R, p+pot)[0]; qz = np.sqrt(s.W/s.W.sum())[:, None]*z; dz = 1/np.sqrt((qz**2).sum(0)); rz = np.linalg.qr(qz*dz)[1]; s.C = dz[:, None]*np.linalg.inv(rz)      # R6MLN: same functions, orthogonalised without squaring (thin sheets)
        s.K = s.C.shape[0]-1 if pot else 2*s.C.shape[0]; u, E = s.inn(s.X); w = s.W; g = gb(s.X); F = np.concatenate([E[0]*np.sqrt(2*G*w)[:, None], E[1]*np.sqrt(2*G*w)[:, None], E[2]*np.sqrt(G*w)[:, None], (E[0]+E[1])*np.sqrt(lam*w)[:, None], u[0]*np.sqrt(kb*w)[:, None], u[1]*np.sqrt(kb*w)[:, None]]); t = np.concatenate([np.zeros(4*len(w)), g[0]*np.sqrt(kb*w), g[1]*np.sqrt(kb*w)])
        k = s.K; A = F.T@F; b = F.T@t; s.S = sl.solve(A[k:, k:]+1e-13*np.diag(np.diag(A)[k:]), np.column_stack([A[k:, :k], b[k:]]), assume_a='pos'); s.A = A[:k, :k]-A[:k, k:]@s.S[:, :k]; s.b = b[:k]-A[:k, k:]@s.S[:, k]; s.c = t@t-b[k:]@s.S[:, k]; s.A = (s.A+s.A.T)/2
    def shapes(s, X, g=None):
        """the outline functions as jets, times a jet g: velocity (2, n, K), strain (3, n, K), slopes (4, n, K)"""
        M = J(np.einsum('anj,jk->ank', monos(X-s.cen, s.R, s.p+s.pot), s.C))
        if g is not None: M = J(g.a[:, :, None])*M
        a = M.a
        if s.pot: a = a[:, :, 1:] if g is None else a[:, :, 1:]; return np.stack([a[2], -a[1]]), np.stack([a[4], -a[4], 2*a[5]-2*a[3]]), None
        Z = np.zeros_like(a[0]); u = np.stack([np.hstack([a[0], Z]), np.hstack([Z, a[0]])]); D = np.stack([np.hstack([a[1], Z]), np.hstack([a[2], Z]), np.hstack([Z, a[1]]), np.hstack([Z, a[2]])]); return u, np.stack([D[0], D[3], D[1]+D[2]]), D
    def inn(s, X):
        """outline functions then bubbles"""
        u, E, _ = s.shapes(X); d = 0.
        for a, b in zip(s.V, np.roll(s.V, -1, 0)): t = b-a; t = t/np.hypot(*t); n = np.array([-t[1], t[0]]); d = d+(J.lin(np.maximum((X-a)@n, 1e-12), n[0], n[1])).inv()
        B = J(d.inv().a[:, :, None]/s.R)*J(monos(X-s.cen, s.R, s.q)); a = B.a; Z = np.zeros_like(a[0]); return np.concatenate([u, np.stack([np.hstack([a[0], Z]), np.hstack([Z, a[0]])])], 2), np.concatenate([E, np.stack([np.hstack([a[1], Z]), np.hstack([Z, a[2]]), np.hstack([a[2], a[1]])])], 2)
    def decay(s, X): t = dist2(s.V, X)*(-(s.p+1)/(2*s.R**2)); v = np.exp(np.maximum(t.a[0], -300)); return t.f(v, v, v)
    def at(s, a, X):
        x = np.r_[a, s.S[:, s.K]-s.S[:, :s.K]@a]; u, _ = s.inn(X); return (u@x).T
    def tell(s, a):
        """force and torque the tether puts on the body; mean change of volume"""
        x = np.r_[a, s.S[:, s.K]-s.S[:, :s.K]@a]; u, E = s.inn(s.X); v = u@x; f = s.law[2]*(s.law[3](s.X)-v)*s.W; y = s.X-s.cen; e = E@x; return [f[0].sum(), f[1].sum(), float((f[1]*y[:, 0]-f[0]*y[:, 1]).sum()), float(np.sqrt(s.W@(e[0]+e[1])**2/s.W.sum()))]
def inset(V, a):
    """convex polygon moved inwards by a"""
    n = len(V); L = []
    for p, q in zip(V, np.roll(V, -1, 0)): t = (q-p)/np.hypot(*(q-p)); m = np.array([-t[1], t[0]]); L.append((m, m@p+a))
    return np.array([np.linalg.solve(np.array([L[i-1][0], L[i][0]]), [L[i-1][1], L[i][1]]) for i in range(n)])
def depth(V, X):
    """smooth depth below the outline: unit slope at the sides; and who is inside"""
    m = inside(V, X); d = 0.
    for p, q in zip(V, np.roll(V, -1, 0)): t = (q-p)/np.hypot(*(q-p)); n = np.array([-t[1], t[0]]); d = d+J.lin(np.maximum((X-p)@n, 1e-14), n[0], n[1]).inv()
    return d.inv(), m
ZERO = lambda X: np.zeros((2, len(X)))
class SP(pr.Space):
    body = None; lay = None
    def funcs(s, X, a, pc):
        if s.lay is not None:                                    # layer below the outline of a porous body: (1 - exp(-depth/delta)) x the form's own functions
            V, D, k = s.lay; m = s.nm; s.nm = 3*len(s.cen); F, _, _ = super().funcs(X, a, pc); s.nm = m; d, i = depth(V, X); e = np.exp(-d.a[0]/D); q = (1-e)*i; g = (e/D*i)[:, None]*d.a[1:3].T; Z = np.zeros((len(X), len(k))); N, x, y = (f[:, k].toarray() for f in F); x = q[:, None]*x+g[:, :1]*N; y = q[:, None]*y+g[:, 1:]*N; N = q[:, None]*N
            return F, np.stack([np.hstack([N, Z]), np.hstack([Z, N])], 1), np.stack([np.hstack([x, Z]), np.hstack([y, Z]), np.hstack([Z, x]), np.hstack([Z, y])], 1)
        if s.body is None: return super().funcs(X, a, pc)
        k = s.nm; s.nm = 3
        try: F, L, dL = super().funcs(X, a, pc)
        finally: s.nm = k
        w, gw, ph, P, G, l, gl = s.weight(X, pc); z = [ph[b] for b in np.where(s.rid == 0)[0]]; p = sum(a for a, _ in z); g = sum(a for _, a in z); sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw; j = np.zeros((6, len(X))); j[0] = sh; j[1:3] = gs.T
        u, _, D = s.body.shapes(X, J(j)*s.body.decay(X)); return F, u.transpose(1, 0, 2), D.transpose(1, 0, 2)
class PF:
    """present form"""
    def __init__(s, sc, h, off, body=None, cut=None, lay=None):
        B, op = present.bodies(sc, iface.pose(sc, 0.)); Hl = B[0].V; a, b = Hl.min(0), Hl.max(0); off = np.array(off, float); o = off+h*np.floor((a-off)/h-1e-9); o = np.where(a-o < .02*h, o-h, o); n = int(np.ceil(((b-o)/h).max()+.02)); src = [pr.Src(q.t/1.2, q) for q in B if not q.outer]; rat = Ratio(B, h, h); old = None; s.body = body; s.h = h
        if cut is not None: V = np.asarray(cut, float); t0 = pr.Tree(o, n, h, lambda X, H: rat(X, H) > 1/pr.RAMP); old = types.SimpleNamespace(bodies=[Poly(V, t=1e3)]+([Poly(inset(V, a*lay), t=1e3) for a in (1.5, 5)] if lay else []), tree=t0, corners=np.zeros((0, 3)))
        S = s.S = SP(src, B, rat, o, n, h=h, old=old, ng=present.NG); S.nend = len(op); S.capped = int((rat(S.tree.X, S.tree.H) > 1+1e-6).sum()); S.big, S.bigq = rat.look(S.tree.X, S.tree.H)
        if lay:
            F, _, _ = S.funcs(S.X, S.a, S.pc); d, i = depth(V, S.X); w = np.where(i & (d.a[0] < 5*lay), S.W, 0); k = np.flatnonzero(np.asarray(abs(F[0]).T@w).ravel() > 1e-9*lay*h); S.lay = V, lay, k; S.nm = 2*len(k); S.N = 2*S.ns+S.nm; s.nlay = S.nm
        if body: S.body = body; S.nm = body.K; S.N = 2*S.ns+S.nm; S.vent = set(range(S.nreg))
        S.matrices(); s.ends = S.ends() if S.nend else None; F, L, dL = S.funcs(S.X, S.a, S.pc); Z = sp.csr_matrix(F[0].shape); c = sp.csr_matrix; z = lambda a, b, m: sp.hstack([a, b, c(m)], 'csr'); s.V = [z(F[0], Z, L[:, 0]), z(Z, F[0], L[:, 1])]; s.G = [z(F[1], Z, dL[:, 0]), z(Z, F[2], dL[:, 3]), z(F[2], Z, dL[:, 1])+z(Z, F[1], dL[:, 2])]; s.pen = S.A-sum(f*(g.T@sp.diags(S.W)@g) for f, g in zip((2, 2, 1), s.G))
    def solve(s, mu=None, k=None, g=ZERO, P=None, last=True):
        S = s.S; W = S.W; X = S.X; D = sp.diags; m = np.ones(len(W)) if mu is None else mu; A = sum(f*(q.T@D(W*m)@q) for f, q in zip((2, 2, 1), s.G))+s.pen; r = np.zeros(S.N); c = 0.
        if k is not None: kk = k(X); gg = g(X); A = A+sum(v.T@D(W*kk)@v for v in s.V); r = r+sum(v.T@(W*kk*q) for v, q in zip(s.V, gg)); c += W@(kk*(gg**2).sum(0))
        if P is not None: r = r+s.ends.T@P
        if s.body: b = s.body; A = A+sp.block_diag([sp.csr_matrix((2*S.ns,)*2), b.A]); r[2*S.ns:] += b.b; c += b.c
        A = A.tocsr(); x, p = S.kkt(A, np.arange(S.N))(r[:, None]); s.x = x[:, 0]; s.A = A; s.J = c-r@s.x; s.nun = S.N+S.B.shape[0]; s.np = len(W); s.held = int(sp.triu(A).nnz+S.B.nnz+sp.triu(S.C).nnz); s.res = S.res; s.Q = s.ends@s.x if S.nend else np.zeros(0); s.rate = [q@s.x for q in s.G]; s.r2 = 2*s.rate[0]**2+2*s.rate[1]**2+s.rate[2]**2
        if not last: return s
        sc = np.array([max(s.speed(), 1e-300)]); s.warn, s.marks = present.marks(S, x, p, sc); Z = sp.bmat([[A, S.B.T], [S.B, -S.C-1e-14*sp.eye(S.B.shape[0])]]).tocsc(); s.fac = iface.fill(Z)['fill']; s.work = float((np.diff((abs(s.V[0])+abs(s.V[1])).tocsr().indptr)+3.)@(np.diff((abs(s.V[0])+abs(s.V[1])).tocsr().indptr)+3.)); return s
    def speed(s): return math.sqrt(s.S.W@((s.V[0]@s.x)**2+(s.V[1]@s.x)**2)/s.S.W.sum())
    def r2_(s): return s.r2
    def outline(s): return s.x[2*s.S.ns:]
    def at(s, X):
        S = s.S; o = np.full((len(X), 2), np.nan); f = ~inside(s.body.V, X) if s.body else np.ones(len(X), bool)
        if s.body: o[~f] = s.body.at(s.outline(), X[~f])
        Y = X[f]; a = S.tree.find(Y); F, L, _ = S.funcs(Y, a, S.piece(Y, a)); n = S.ns; o[f] = np.stack([F[0]@s.x[:n]+L[:, 0]@s.x[2*n:], F[0]@s.x[n:2*n]+L[:, 1]@s.x[2*n:]], 1); return o
class ZF:
    """second form"""
    def __init__(s, sc, h, off, body=None, cut=None, lay=None):
        S = iface.placed(sc, iface.pose(sc, 0.)); bit = pot.bits(sc)[0]; G = s.G = Geo(sc, bit, S, h); s.h = h; s.sel, s.tf, s.ta, s.tb = terms(OPT['set']); s.nt = len(s.tf); s.off = np.asarray(off, float); s.body = body; s.nz = G.nz+(body.K if body else 0); s.lay = None; s.work = 0.; s.memo = []; V = None if cut is None else np.asarray(cut, float); hull = np.array(sc['wall']['hull'], float)
        if lay:                                                  # cells that the outline's layer touches: three functions each
            z = [p+(q-p)*t for V_ in (V, inset(V, lay)) for p, q in zip(V_, np.roll(V_, -1, 0)) for t in np.linspace(0, 1, 400)]; near = set()
            for p in z: near |= {tuple(c) for c in alive(np.array([p])-s.off, h, *np.floor((p-s.off)/(h/4)).astype(int))[0]}
            s.lay = V, lay, {c: k for k, c in enumerate(sorted(near))}, hull; s.nlay = 3*len(near); s.nz += s.nlay
        q = s.q = h/4; lo = np.floor((G.lo-s.off)/q+1e-9).astype(int); hi = np.ceil((G.hi-s.off)/q-1e-9).astype(int); s.np = 0
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                x0 = s.off+q*np.array([i, j]); X = kn.fill_box(x0[0], x0[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, OPT['beta'], OPT['cq'], OPT['small'], OPT['wmin'], 40, *GL, OPT['nq'], OPT['nqo'], OPT['nlow'], OPT['slope'], q)
                if V is not None:
                    co = x0+q*np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); z = split(co, V)
                    if lay:
                        for a in (1.5, 5): z = [y for u in z for y in split(u, inset(V, a*lay))]
                    if len(z) > 1:                               # quarter cell cut by the outline of the other material: whole pieces, cut by the room's sides
                        for a, b in zip(hull, np.roll(hull, -1, 0)): t = b-a; n = np.array([-t[1], t[0]]); z = [clip(y, n, n@a) for y in z if len(y)]
                        z = [fan(y) for y in z if len(y) > 2]; X = np.concatenate(z) if z else np.zeros((0, 3))
                for a in range(0, len(X), 1500):
                    Y = X[a:a+1500]; c, U, E = s.cols(Y[:, :2], i, j); s.memo.append((c, Y, U, E)); s.np += len(Y); s.work += len(Y)*float(U.shape[2])**2
    def cols(s, P, i, j):
        G = s.G; h = s.h; Hs, B, _, _ = G.shapes(P, s.sel); c, N = alive(P-s.off, h, i, j); cc = s.off+h*(np.array(c, float)+.5); n = len(P); m = len(c); A = kn.columns(Hs, B, G.bod, G.cen, G.num, G.nz+3*len(G.cen), N, P, cc, h, s.tf, s.ta, s.tb, 1., np.ones(n))[:, :m*s.nt+G.nz]; E = np.stack([A[:n]/2, -A[:n]/2, A[n:2*n]]); U = np.stack([A[2*n:3*n], A[3*n:]])
        if s.body: k = int(np.flatnonzero(G.bod == 0)[0]); u, e, _ = s.body.shapes(P, J(np.asarray(Hs[k]))*s.body.decay(P)); U = np.concatenate([U, u], 2); E = np.concatenate([E, e], 2)
        if s.lay:
            V, D, ix, hull = s.lay; d, ins = depth(V, P); e = np.exp(-d.a[0]/D); L = d.f((d.a[0]-D*(1-e))*ins, (1-e)*ins, e/D*ins); W = 0.
            for p, q in zip(hull, np.roll(hull, -1, 0)): t = (q-p)/np.hypot(*(q-p)); nn = np.array([-t[1], t[0]]); y = J.lin(np.maximum((P-p)@nn, 1e-13), nn[0], nn[1]).inv(); W = W+y*y
            L = L*W.inv(); u = np.zeros((2, n, s.nlay)); e = np.zeros((3, n, s.nlay))
            for z, Nk, x in zip(c, N, cc):
                k = ix.get(tuple(z))
                if k is None or not ins.any(): continue
                b = L*J(np.asarray(Nk)); u[:, :, 3*k], e[:, :, 3*k] = curl(b)
                for a in (0, 1): u[:, :, 3*k+1+a], e[:, :, 3*k+1+a] = curl(b*J.lin((P[:, a]-x[a])/h, (1-a)/h, a/h))
            U = np.concatenate([U, u], 2); E = np.concatenate([E, e], 2)
        return [tuple(z) for z in c], U, E
    def solve(s, mu=None, k=None, g=ZERO, P=None, last=True):
        acc = {}; at = 0; cid = {}; c0 = 0.; nt = s.nt; b = s.body; G = s.G
        for c, Y, U, E in s.memo:
            w = Y[:, 2]; n = len(w); m = np.ones(n) if mu is None else mu[at:at+n]; at += n; z = np.sqrt(w*m)[:, None]; r2 = math.sqrt(2.); R = [np.hstack([E[0]*z*r2, 0*z]), np.hstack([E[1]*z*r2, 0*z]), np.hstack([E[2]*z, 0*z])]
            if k is not None:
                kk = np.sqrt(w*k(Y[:, :2]))
                if kk.max() > 0: gg = g(Y[:, :2]); R += [np.hstack([U[q]*kk[:, None], -(gg[q]*kk)[:, None]]) for q in (0, 1)]
            e = acc.setdefault(tuple(c), []); e.append(np.vstack(R))
            if len(e) > 6: acc[tuple(c)] = [tri(np.vstack(e))]
        s.box = [(None, None, [cid.setdefault(z, len(cid)) for z in c], tri(np.vstack(R))) for c, R in acc.items()]; s.cid = cid
        if b: w, Q = np.linalg.eigh(b.A); sq = np.sqrt(np.maximum(w, 1e-14*w.max()))[:, None]*Q.T; t = (Q.T@b.b)/np.sqrt(np.maximum(w, 1e-14*w.max())); row = np.zeros((b.K, nt+s.nz+1)); row[:, nt+G.nz:-1] = sq; row[:, -1] = -t; s.box.append((None, None, [0], row)); c0 = b.c-t@t
        s.P = P; s.raw, s.num, A = s.go(np.arange(nt)); one = np.ones((1, 1)); s.J = A.pair(s.xx, one)[1][0]+c0-(0 if P is None else 2*(G.Qz@s.num[:G.nz])@P); s.nun = A.n; sz = lambda r, c: r*c-min(r, c)*(min(r, c)-1)/2; s.held = int(sum(sz(R.shape[0], int((np.abs(R).max(0) > 0).sum())) for R in A.R)+A.nc*A.nt*(A.nt+1)/2); s.res = float(np.abs(A.resid(s.xx, one)+s.load).max()); s.Q = G.Qz@s.num[:G.nz]; s.fac = iface.fill(A.S)['fill']
        s.r2 = np.concatenate([2*e[0]**2+2*e[1]**2+e[2]**2 for e in (E@s.vec(c, s.raw, s.num) for c, _, _, E in s.memo)]); r, n, _ = s.go(pot.sub_terms(OPT['set'], OPT['sub'])); D = {}; tot = np.zeros(2)       # the mark: fewer functions a cell; change of mean speed, a cell
        for c, Y, U, E in s.memo:
            w = Y[:, 2]; v = U@s.vec(c, s.raw, s.num); d = v-U@s.vec(c, r, n); q = D.setdefault(tuple(np.floor((Y[:, :2].mean(0)-s.off)/s.h).astype(int)), np.zeros(5)); q += np.r_[w.sum(), d@w, v@w]; tot += [w@(v**2).sum(0), w.sum()]
        sc = math.sqrt(tot[0]/tot[1]); s.sp = sc; s.marks = dict(speed=max(np.hypot(*q[1:3])/max(np.hypot(*q[3:]), sc*q[0]) for q in D.values() if q[0] > .02*s.h**2)); s.warn = bool(s.marks['speed'] > OPT['tell']); return s
    def go(s, k):
        nt = s.nt; o = lambda m, w: np.concatenate([q*nt+k for q in range(m)]+[np.arange(m*nt, w)]); L = Level(list(s.cid), [(None, None, c, tri(R[:, o(len(c), R.shape[1])])) for _, _, c, R in s.box], len(k), s.nz); ld = np.zeros((L.n, 1))
        if s.P is not None: q = np.zeros(s.nz); q[:s.G.nz] = s.G.Qz.T@s.P; ld[L.nc*L.nt:, 0] = q/L.dz
        x = direct(L, np.ones((1, 1)), ld); s.xx, s.load = (x, ld) if len(k) == nt else (s.xx, s.load); n = L.nc*L.nt; raw = np.zeros((L.nc, nt)); raw[:, k] = np.einsum('zij,zj->zi', L.B, x[:n, 0].reshape(L.nc, -1)); return raw, x[n:, 0]/L.dz, L
    def vec(s, c, raw, num): return np.r_[np.concatenate([raw[s.cid[z]] if z in s.cid else np.zeros(s.nt) for z in c]), num]
    def speed(s): return s.sp
    def outline(s): return s.num[s.G.nz:]
    def at(s, X):
        o = np.full((len(X), 2), np.nan); f = ~inside(s.body.V, X) if s.body else np.ones(len(X), bool)
        if s.body: o[~f] = s.body.at(s.outline(), X[~f])
        f = np.flatnonzero(f); q = np.floor((X[f]-s.off)/s.q).astype(int)
        for z in np.unique(q, axis=0): m = f[(q == z).all(1)]; c, U, _ = s.cols(X[m], *z); o[m] = (U@s.vec(c, s.raw, s.num)).T
        return o

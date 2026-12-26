"""Plane flow code: lattice Q2 velocity times a wall factor, a cubic stream function between two near walls, one volume row a lattice corner.
Written from a ten-line description only. Viscosity 1. Energy = a/2 int |v - w|^2 + int D(v):D(v)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl

# ---------- truncated Taylor series in two variables, order 3: c[k] multiplies dx^i dy^j ----------
IDX = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]; POS = {p: k for k, p in enumerate(IDX)}
MUL = [(POS[p], POS[q], POS[(p[0]+q[0], p[1]+q[1])]) for p in IDX for q in IDX if sum(p)+sum(q) <= 3]


def jm(a, b):
    o = np.zeros(np.broadcast(a, b).shape)
    for i, j, k in MUL: o[k] += a[i]*b[j]
    return o


def jc(n, v=0.): o = np.zeros((10, n)); o[0] = v; return o
def jcomp(g, f):
    """f = (f, f', f'', f''') at g[0]"""
    d = g.copy(); d[0] = 0; d2 = jm(d, d); d3 = jm(d2, d); o = f[1]*d+f[2]/2*d2+f[3]/6*d3; o[0] += f[0]; return o
def jrec(g): v = g[0]; return jcomp(g, (1/v, -1/v**2, 2/v**3, -6/v**4))
def jsqrt(g): v = np.sqrt(g[0]); return jcomp(g, (v, .5/v, -.25/v**3, .375/v**5))
def jdx(a):
    o = np.zeros_like(a)
    for (i, j), k in POS.items():
        if i+j < 3: o[k] = (i+1)*a[POS[(i+1, j)]]
    return o
def jdy(a):
    o = np.zeros_like(a)
    for (i, j), k in POS.items():
        if i+j < 3: o[k] = (j+1)*a[POS[(i, j+1)]]
    return o
def jlin(n, c, gx, gy): o = jc(n); o[0] = c; o[1] = gx; o[2] = gy; return o


# ---------- geometry: pieces are half planes (room walls) and convex polygons grown by a radius (bodies) ----------
def half(n, p): return dict(kind='half', n=np.array(n, float), p=np.array(p, float), body=-1)
def body(V, r=0., ref=None, k=0):
    V = np.array(V, float).reshape(-1, 2); return dict(kind='poly', V=V, r=float(r), ref=np.array(V.mean(0) if ref is None else ref, float), body=k)
def room(x0=0., y0=0., x1=9., y1=6.): return [half((0, 1), (x0, y0)), half((0, -1), (x0, y1)), half((1, 0), (x0, y0)), half((-1, 0), (x1, y0))], (x0, y0, x1, y1)
def boxv(c, lx, ly, turn=0.):
    C, S = np.cos(turn), np.sin(turn); p = np.array([[-lx/2, -ly/2], [lx/2, -ly/2], [lx/2, ly/2], [-lx/2, ly/2]]); return p@np.array([[C, S], [-S, C]])+np.array(c, float)
def moved(b, pose):
    C, S = np.cos(pose[2]), np.sin(pose[2]); R = np.array([[C, S], [-S, C]]); o = dict(b); o['V'] = (b['V']-b['ref'])@R+b['ref']+np.array(pose[:2]); o['ref'] = b['ref']+np.array(pose[:2]); return o


def _edges(b): V = b['V']; W = np.roll(V, -1, 0); e = W-V; L = np.hypot(e[:, 0], e[:, 1]); t = e/L[:, None]; return V, t, L, np.stack([t[:, 1], -t[:, 0]], 1)
def sdist(b, X):
    """signed distance, negative inside"""
    X = np.asarray(X, float)
    if b['kind'] == 'half': return (X-b['p'])@b['n']
    V = b['V']
    if len(V) == 1: return np.hypot(X[:, 0]-V[0, 0], X[:, 1]-V[0, 1])-b['r']
    V, t, L, n = _edges(b); w = X[:, None]-V[None]; s = np.clip((w*t).sum(2), 0, L); dd = np.sqrt(((w-s[..., None]*t)**2).sum(2)).min(1); hp = (w*n).sum(2).max(1)
    return np.where(hp <= 0, hp, dd)-b['r']


def djet(b, X):
    """distance as a series (outside the piece)"""
    n = len(X); x, y = X[:, 0], X[:, 1]
    if b['kind'] == 'half': return jlin(n, (X-b['p'])@b['n'], b['n'][0], b['n'][1])
    V = b['V']
    def rad(c):
        q = jc(n); q[0] = (x-c[:, 0])**2+(y-c[:, 1])**2; q[1] = 2*(x-c[:, 0]); q[2] = 2*(y-c[:, 1]); q[3] = 1; q[5] = 1; q[0] = np.maximum(q[0], 1e-300); return jsqrt(q)
    if len(V) == 1: o = rad(np.broadcast_to(V[0], (n, 2)))
    else:
        V, t, L, nn = _edges(b); w = X[:, None]-V[None]; s = (w*t).sum(2); sc = np.clip(s, 0, L); dd = ((w-sc[..., None]*t)**2).sum(2); k = dd.argmin(1); i = np.arange(n); s = s[i, k]; Lk = L[k]
        o = jlin(n, (w[i, k]*nn[k]).sum(1), nn[k, 0], nn[k, 1]); v = (s <= 0) | (s >= Lk)
        if v.any(): c = np.where((s <= 0)[:, None], V[k], V[k]+Lk[:, None]*t[k]); o[:, v] = rad(c)[:, v]
    o[0] -= b['r']; return o


def chord(b, ax, c):
    """where the line (coordinate ax = c) is inside a convex body: (lo, hi) of the other coordinate; lo = hi if it misses"""
    c = np.asarray(c, float); o = 1-ax; cen = b['V'].mean(0); R = np.hypot(*(b['V']-cen).T).max()+b['r']+1e-9; lo = np.full(len(c), cen[o]-R); hi = np.full(len(c), cen[o]+R)
    def f(z): X = np.zeros((len(c), 2)); X[:, ax] = c; X[:, o] = z; return sdist(b, X)
    a, d = lo.copy(), hi.copy()
    for _ in range(90):
        p, q = a+(d-a)/3, d-(d-a)/3; m = f(p) < f(q); d = np.where(m, q, d); a = np.where(m, a, p)
    z = (a+d)/2; fm = f(z); hit = fm < 0; l0, l1 = lo.copy(), z.copy(); h0, h1 = z.copy(), hi.copy()
    for _ in range(60):
        p = (l0+l1)/2; m = f(p) < 0; l1 = np.where(m, p, l1); l0 = np.where(m, l0, p); q = (h0+h1)/2; m = f(q) < 0; h0 = np.where(m, q, h0); h1 = np.where(m, h1, q)
    return np.where(hit, (l0+l1)/2, z), np.where(hit, (h0+h1)/2, z)


# ---------- integration points: columns with breaks at lattice lines, walls, corners ----------
def gauss(n): g, w = np.polynomial.legendre.leggauss(n); return (g+1)/2, w/2
def panels(a, b, near, nn=(3, 12), nf=(1, 8)):
    X = []; W = []
    for fl, (ns, ng) in ((True, nn), (False, nf)):
        m = (near == fl) & (b-a > 1e-15)
        if not m.any(): X.append(np.zeros(0)); W.append(np.zeros(0)); continue
        g, w = gauss(ng); A = a[m]; L = (b[m]-A)/ns; x = A[:, None, None]+L[:, None, None]*(np.arange(ns)[None, :, None]+g[None, None]); X.append(x.ravel()); W.append((L[:, None, None]*w[None, None]+0*x).ravel())
    return X, W


def quad(B, box, off, h, nn=(3, 12), nf=(1, 8), pad=3.):
    x0, y0, x1, y1 = box; bods = [b for b in B if b['kind'] == 'poly']; lx = off[0]+h*np.arange(np.ceil((x0-off[0])/h-1e-12), np.floor((x1-off[0])/h+1e-12)+1); ly = off[1]+h*np.arange(np.ceil((y0-off[1])/h-1e-12), np.floor((y1-off[1])/h+1e-12)+1)
    xb = [np.array([x0, x1]), lx]; bbx = []; bby = []
    for b in bods:
        V = b['V']; r = b['r']; xb.append(V[:, 0]); bbx.append((V[:, 0].min()-r, V[:, 0].max()+r)); bby.append((V[:, 1].min()-r, V[:, 1].max()+r)); xb.append(np.array(bbx[-1]))
        if r > 0:
            if len(V) > 1: _, t, L, n = _edges(b); xb += [V[:, 0]+r*n[:, 0], np.roll(V[:, 0], -1)+r*n[:, 0]]
            xb += [np.array([bbx[-1][0]+r*4.**-k for k in range(1, 6)]+[bbx[-1][1]-r*4.**-k for k in range(1, 6)])]
        if len(ly): xb += list(chord(b, 1, ly))
    xb = np.unique(np.clip(np.concatenate(xb), x0, x1)); a, b_ = xb[:-1], xb[1:]; nearx = np.zeros(len(a), bool)
    for u, v in bbx: nearx |= (b_ > u-pad*h) & (a < v+pad*h)
    Xs = []; Ws = []; (xn, xf), (wn, wf) = panels(a, b_, nearx, nn, nf)
    for xs, wx, fl in ((xn, wn, True), (xf, wf, False)):
        if not len(xs): continue
        yb = [np.broadcast_to(np.r_[y0, y1, ly], (len(xs), len(ly)+2))]
        for b in bods: yb += [np.clip(c, y0, y1)[:, None] for c in chord(b, 0, xs)]
        yb = np.sort(np.concatenate(yb, 1), 1); ya, yc = yb[:, :-1], yb[:, 1:]; ii = np.repeat(np.arange(len(xs)), ya.shape[1]); ya, yc = ya.ravel(), yc.ravel(); mid = np.stack([xs[ii], (ya+yc)/2], 1); ok = (yc-ya > 1e-15)
        for b in bods: ok &= sdist(b, mid) > 0
        ii, ya, yc = ii[ok], ya[ok], yc[ok]; neary = np.zeros(len(ya), bool)
        if fl:
            for (u, v), (p, q) in zip(bby, bbx): neary |= (yc > u-pad*h) & (ya < v+pad*h) & (xs[ii] > p-pad*h) & (xs[ii] < q+pad*h)
        for ns, ng, m in ((*nn, neary), (*nf, ~neary)):
            if not m.any(): continue
            g, w = gauss(ng); A = ya[m]; L = (yc[m]-A)/ns; y = A[:, None, None]+L[:, None, None]*(np.arange(ns)[None, :, None]+g[None, None]); W = L[:, None, None]*w[None, None]*wx[ii[m]][:, None, None]+0*y; Xs.append(np.stack([np.repeat(xs[ii[m]], ns*ng), y.ravel()], 1)); Ws.append(W.ravel())
    return np.concatenate(Xs), np.concatenate(Ws)


# ---------- the velocity field of the form ----------
def step(s):
    """smooth step of a series, clipped"""
    o = jc(s.shape[1]); v = s[0]; o[0] = (v >= 1)*1.; m = (v > 0) & (v < 1)
    if m.any(): z = s[:, m]; z2 = jm(z, z); o[:, m] = 3*z2-2*jm(z2, z)
    return o


PAIR = 'two'     # R5LCK's switch: 'two' = the two nearest pieces (original); 'body' = nearest room wall and nearest body piece
SUMOUT = 0; DENSE = 0.; CUT = 1e-24; REF = 0     # R5LCK's switches: functions kept above CUT x the largest own energy (original 1e-24); refinement passes of the solve (original 0)
def pairof(d, B):
    if PAIR == 'two': return np.argsort(d, 0)[:2]
    bod = np.array([b['body'] for b in B]); r, q = np.flatnonzero(bod < 0), np.flatnonzero(bod >= 0); return np.stack([r[d[r].argmin(0)], q[d[q].argmin(0)]])


def field(B, X, h, lam=1., reach=2., film=True, slope=True, hard=None):
    """at points X (in the fluid): weight of the lattice part (value, dx, dy); the given part for unit motions and levels: U (n, 2, 3 nb + nb), dU (n, 2, 2, ..) [component, direction]"""
    n = len(X); nb = 1+max(b['body'] for b in B); J = np.array([djet(b, X) for b in B]); d = J[:, 0]; o = pairof(d, B); ia, ib = o.min(0), o.max(0); i = np.arange(n); da, db = J[ia, :, i].T, J[ib, :, i].T
    D = da+db; s = D*(1/(lam*h)); s[0] -= 1; m = step(s) if film else jc(n, 1.)
    if hard is not None: m = jc(n, 1.*(s[0] >= hard))       # planted switch (control only)
    T = -m; T[0] += 1
    asum = jc(n); A = []
    for k, b in enumerate(B):
        t = J[k]*(1/(reach*h)); a = jc(n); q = t[0] < 1
        if q.any(): u = -t[:, q]; u[0] += 1; a[:, q] = jm(jm(u, u), jrec(np.maximum(t[:, q], [[1e-300]]+[[-np.inf]]*9)))
        A.append(a); asum += a
    asum[0] += 1; chi = jrec(asum); g = jm(m, chi); x, y = X[:, 0], X[:, 1]; U = np.zeros((n, 2, 4*nb)); dU = np.zeros((n, 2, 2, 4*nb)); bod = np.array([b['body'] for b in B]); f = np.flatnonzero(T[0] > 0)
    def put(c, ux, uy, idx=None):
        idx = slice(None) if idx is None else idx; U[idx, 0, c] += ux[0]; U[idx, 1, c] += uy[0]; dU[idx, 0, 0, c] += ux[1]; dU[idx, 0, 1, c] += ux[2]; dU[idx, 1, 0, c] += uy[1]; dU[idx, 1, 1, c] += uy[2]
    def psi(be, k, nn, xx, yy):
        r = [b for b in B if b['body'] == be][0]['ref']; p = jc(nn)
        if k == 0: p[0] = yy; p[2] = 1
        if k == 1: p[0] = -xx; p[1] = -1
        if k == 2: p[0] = -.5*((xx-r[0])**2+(yy-r[1])**2); p[1] = -(xx-r[0]); p[2] = -(yy-r[1]); p[3] = -.5; p[5] = -.5
        return p
    if len(f):
        eta = jm(da[:, f], jrec(D[:, f])); e2 = jm(eta, eta); h01 = 3*e2-2*jm(e2, eta); ome = -eta; ome[0] += 1; cor = 2*jm(jm(e2, ome), db[:, f]); Tf = T[:, f]; nax, nay = jdx(da[:, f]), jdy(da[:, f])
        sa = (bod[ia[f]][None] == np.arange(nb)[:, None])*1.; sb = (bod[ib[f]][None] == np.arange(nb)[:, None])*1.
        for be in range(nb):
            sg = sb[be]-sa[be]
            if not sg.any(): continue
            for k in range(3):
                P = psi(be, k, len(f), x[f], y[f]); ps = jm(P, h01)
                if slope: ps = ps+jm(cor, jm(jdx(P), nax)+jm(jdy(P), nay))
                ps = ps*sg; ua = P*sa[be]; put(3*be+k, jm(Tf, jdy(ps)+jdy(ua)), jm(Tf, -jdx(ps)-jdx(ua)), f)
            lv = h01*sg; put(3*nb+be, jm(Tf, jdy(lv)), jm(Tf, -jdx(lv)), f)
    w = np.flatnonzero(m[0] > 0)
    if len(w):
        for be in range(nb):
            sh = sum(jm(A[k][:, w], chi[:, w]) for k in range(len(B)) if bod[k] == be); sh = jm(m[:, w], sh)
            for k in range(3): P = psi(be, k, len(w), x[w], y[w]); put(3*be+k, jm(sh, jdy(P)), jm(sh, -jdx(P)), w)
    return g[:3].T, U, dU, T[0]


def q2(z): return np.stack([(1-z)*(1-2*z), 4*z*(1-z), z*(2*z-1)], 1), np.stack([4*z-3, 4-8*z, 4*z-1], 1)


class Space:
    def __init__(s, B, box, off, h, **kw):
        s.B, s.box, s.off, s.h, s.kw = B, box, np.array(off, float), h, kw; x0, y0, x1, y1 = box; s.i0 = np.floor((np.array([x0, y0])-s.off)/h+1e-12).astype(int); s.nc = np.ceil((np.array([x1, y1])-s.off)/h-1e-12).astype(int)-s.i0; s.nn = 2*s.nc+1; s.nb = 1+max(b['body'] for b in B)
    def basis(s, X, fkw=None):
        """sparse value and gradient tables of the lattice part (weight times Q2), the given part, the hats"""
        n = len(X); g, U, dU, T = field(s.B, X, s.h, **(s.kw if fkw is None else fkw)); z = (X-s.off)/s.h-s.i0; c = np.clip(np.floor(z).astype(int), 0, s.nc-1); z = z-c; (Nx, Dx), (Ny, Dy) = q2(z[:, 0]), q2(z[:, 1]); Dx, Dy = Dx/s.h, Dy/s.h
        N = (Nx[:, :, None]*Ny[:, None]).reshape(n, 9); Gx = (Dx[:, :, None]*Ny[:, None]).reshape(n, 9); Gy = (Nx[:, :, None]*Dy[:, None]).reshape(n, 9); node = ((2*c[:, 0, None, None]+np.arange(3)[None, :, None])*s.nn[1]+2*c[:, 1, None, None]+np.arange(3)[None, None]).reshape(n, 9)
        F = g[:, :1]*N; Fx = g[:, 1:2]*N+g[:, :1]*Gx; Fy = g[:, 2:3]*N+g[:, :1]*Gy; nn = s.nn[0]*s.nn[1]; r = np.repeat(np.arange(n), 9); M = lambda v: sp.csr_matrix((v.ravel(), (r, node.ravel())), (n, nn))
        hx = np.stack([1-z[:, 0], z[:, 0]], 1); hy = np.stack([1-z[:, 1], z[:, 1]], 1); H = sp.csr_matrix(((hx[:, :, None]*hy[:, None]).ravel(), (np.repeat(np.arange(n), 4), ((c[:, 0, None, None]+np.arange(2)[None, :, None])*(s.nc[1]+1)+c[:, 1, None, None]+np.arange(2)[None, None]).ravel())), (n, (s.nc[0]+1)*(s.nc[1]+1)))
        return M(F), M(Fx), M(Fy), U, dU, H, T
    def solve(s, Q, w=None, a=0., jw=None, nn=(3, 12), nf=(1, 8), Xe=None, eps=1e-11):
        """Q (columns, nb, 3) speeds; w old flow for column jw. Returns energies, flows at Xe, extras"""
        X, W = quad(s.B, s.box, s.off, s.h, nn, nf); F, Fx, Fy, U, dU, H, T = s.basis(X); nb = s.nb; n = len(X); Z = sp.csr_matrix(F.shape); r2 = np.sqrt(.5)
        G = sp.vstack([sp.hstack([Fx, Z]), sp.hstack([Z, Fy]), sp.hstack([r2*Fy, r2*Fx])]).tocsr(); G0 = np.concatenate([dU[:, 0, 0], dU[:, 1, 1], r2*(dU[:, 0, 1]+dU[:, 1, 0])]); C = sp.hstack([Fx, Fy]).tocsr(); C0 = dU[:, 0, 0]+dU[:, 1, 1]; P = sp.vstack([sp.hstack([F, Z]), sp.hstack([Z, F])]).tocsr(); P0 = np.concatenate([U[:, 0], U[:, 1]])
        # unknowns: lattice values, then one level a body
        G = sp.hstack([G, sp.csr_matrix(G0[:, 3*nb:])]).tocsr(); C = sp.hstack([C, sp.csr_matrix(C0[:, 3*nb:])]).tocsr(); P = sp.hstack([P, sp.csr_matrix(P0[:, 3*nb:])]).tocsr(); G0, C0, P0 = G0[:, :3*nb], C0[:, :3*nb], P0[:, :3*nb]
        W3 = sp.diags(np.tile(W, 3)); W2 = sp.diags(np.tile(W, 2)); K = (2*(G.T@W3@G)+a*(P.T@W2@P)).tocsr(); dg = K.diagonal(); keep = np.flatnonzero(dg > CUT*dg.max()); sc = 1/np.sqrt(dg[keep]); Sx = sp.csr_matrix((sc, (keep, np.arange(len(keep)))), (K.shape[0], len(keep)))
        Bm = (H.T@sp.diags(W)@C).tocsr(); Bs = (Bm@Sx).tocsr(); rn = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel()); rows = np.flatnonzero(rn > 1e-12*rn.max()); Rs = sp.csr_matrix((1/rn[rows], (np.arange(len(rows)), rows)), (len(rows), Bm.shape[0])); Bs = (Rs@Bs).tocsr(); Ks = (Sx.T@K@Sx).tocsr()
        if SUMOUT: hv = np.asarray(H.T@W).ravel(); mk = np.zeros(len(hv)); mk[rows] = 1; hv = hv*mk
        Qm = np.array(Q, float).reshape(len(Q), -1).T; V0 = P0@Qm; wv = np.zeros_like(V0)
        if w is not None and a: ww = w(X); wv[:, jw] = np.concatenate([ww[:, 0], ww[:, 1]])
        E0 = G0@Qm; f = -Sx.T@(2*(G.T@(W3@E0))+a*(P.T@(W2@(V0-wv)))); gall = -(H.T@(W[:, None]*(C0@Qm))); gr = Rs@gall if not SUMOUT else Rs@(gall-hv[:, None]*gall.sum(0)/hv.sum()); dropped = np.setdiff1d(np.arange(Bm.shape[0]), rows)
        KK = sp.bmat([[Ks, Bs.T], [Bs, -eps*sp.eye(len(rows))]]).tocsc(); lu = sl.splu(KK); rh = np.concatenate([f, gr]); sol = lu.solve(rh)
        for _ in range(REF): sol = sol+lu.solve(rh-KK@sol)
        if DENSE:      # R5LCK: exact null-space solve of the same system, no softening
            Bd = (Rs@((Bm@Sx).toarray()-np.outer(hv/hv.sum(), np.asarray((Bm@Sx).sum(0)).ravel()))) if SUMOUT else Bs.toarray(); u_, sv, vt = np.linalg.svd(Bd, full_matrices=True); r_ = int((sv > DENSE*sv[0]).sum()); s.sv = sv[-6:]/sv[0]; xp = vt[:r_].T@((u_[:, :r_].T@gr)/sv[:r_, None]); N_ = vt[r_:].T; Kd = Ks.toarray(); y_ = np.linalg.lstsq(N_.T@Kd@N_, N_.T@(f-Kd@xp), rcond=1e-15)[0]; sol = np.concatenate([xp+N_@y_, np.zeros((len(rows), f.shape[1]))])
        xs = np.zeros((K.shape[0], Qm.shape[1])); xs[keep] = sc[:, None]*sol[:len(keep)]
        e = E0+G@xs; v = V0+P@xs-wv; Ed = (np.tile(W, 3)[:, None]*e**2).sum(0); E = Ed+a/2*(np.tile(W, 2)[:, None]*v**2).sum(0)
        s.info = dict(unknowns=int(len(keep)+len(rows)), rows=int(len(rows)), points=n, dropped_rhs=float(np.abs(gall[dropped]).max()) if len(dropped) else 0., rowres=float(np.abs((Bm@xs-gall)[rows]).max()), levels=xs[-nb:].tolist()); s.last = dict(X=X, W=W, e=e, T=T, rows=rows, rn=rn, x=xs, keep=keep)
        Vout = None
        if Xe is not None:
            Vout = np.zeros((Qm.shape[1], len(Xe), 2)); x0, y0, x1, y1 = s.box; inr = (Xe[:, 0] > x0) & (Xe[:, 0] < x1) & (Xe[:, 1] > y0) & (Xe[:, 1] < y1); sol_ = np.full(len(Xe), -1)
            for b in s.B:
                if b['kind'] == 'poly': sol_[sdist(b, Xe) <= 0] = b['body']
            fl = np.flatnonzero(inr & (sol_ < 0)); F, _, _, U, _, _, _ = s.basis(Xe[fl]); nn_ = F.shape[1]; lev = U[:, :, 3*nb:]; U = U[:, :, :3*nb]
            for c in range(2): Vout[:, fl, c] = (U[:, c]@Qm+F@xs[c*nn_:(c+1)*nn_]+lev[:, c]@xs[2*nn_:]).T
            for b in s.B:
                if b['kind'] != 'poly': continue
                m = np.flatnonzero(inr & (sol_ == b['body'])); q = Qm[3*b['body']:3*b['body']+3]; Vout[:, m, 0] = (q[0][:, None]-q[2][:, None]*(Xe[m, 1]-b['ref'][1])[None]); Vout[:, m, 1] = (q[1][:, None]+q[2][:, None]*(Xe[m, 0]-b['ref'][0])[None])
        return E, Vout


def work(B, box, off, h, **kw):
    """3 nb x 3 nb work matrix at rest"""
    S = Space(B, box, off, h, **{k: v for k, v in kw.items() if k in ('lam', 'reach', 'film', 'slope', 'hard')}); m = 3*S.nb; u = np.eye(m); ks = [(i, j) for i in range(m) for j in range(i, m)]; E, _ = S.solve([(u[i]+u[j] if i != j else u[i]).reshape(S.nb, 3) for i, j in ks], **{k: v for k, v in kw.items() if k in ('nn', 'nf')}); E = dict(zip(ks, 2*E))
    return np.array([[E[i, i] if i == j else (E[min(i, j), max(i, j)]-E[i, i]-E[j, j])/2 for j in range(m)] for i in range(m)]), S


def worst(R, Rr): return float(np.abs(np.linalg.eigvals(np.linalg.solve(Rr, R))-1).max())

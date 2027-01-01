"""form.py: bodies, places, matrices, the step. Everything is a body: an outline, a grid laid once, a law (R1 to R8)."""
import numpy as np, scipy.sparse as sp
import grid as gr, kern as kn, lay as ly

def dunavant():                                                  # 25 points, exact to degree 10 (checked in tests.py)
    o = [[1/3, 1/3, .090817990382754]]
    for a, w in ((.485577633383657, .036725957756467), (.109481575485037, .045321059435528)): o += [[a, a, w], [a, 1-2*a, w], [1-2*a, a, w]]
    for a, b, w in ((.307939838764121, .550352941820999, .072757916845420), (.246672560639903, .728323904597411, .028327242531057), (.066803251012200, .923655933587500, .009421666963733)):
        c = 1-a-b; o += [[p, q, w] for p, q in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))]
    return np.array(o)
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def collapsed(n): x, w = gauss(n); return np.array([[a, b*(1-a), 2*u*v*(1-a)] for a, u in zip(x, w) for b, v in zip(x, w)])
RULE = {10: (dunavant(), gauss(6)), 14: (collapsed(8), gauss(8))}

LEVEL = dict(H=.25, sw=.125, smax=.125, sc=.004, sn=.015, n=32, ns=16, g=.6, L=1., L0=1., B=.5, eps=2.5e-6)
class Form:
    """bodies: list of dicts {R} or {box}; mass: (n,3) of free bodies or nought; free: which places are unknown."""
    def __init__(s, room, bodies, rho, mu=1., level=1., second=2, eps=None, mass=None, theta=1., degree=10, **kw):
        N = dict(LEVEL, **kw); k = level; s.N = N; s.H = N['H']*k; s.B = N['B']; s.eps = N['eps']*(s.H/.25) if eps is None else eps; s.rho, s.mu, s.second, s.theta, s.degree = float(rho), float(mu), int(second), theta, degree
        W, Hh = room; s.area = W*Hh; s.nb = len(bodies)+1; g = N['g']; s.layer = float(np.sqrt(mu*N.get('lay', np.inf)/rho)) if rho > 0 else 1e9; N['layer'] = s.layer; s.lawn = dict(ly.LAW, **{z: N[z] for z in ly.LAW if z in N}); N['lawn'] = s.lawn; G = ly.room(W, Hh, s.H, s.lawn, k, N['L0'], s.layer) if N.get('wall') else gr.room(W, Hh, s.H, N['sw']*k, g); X = G.X; c = np.array([W, Hh])/2; s.own = np.array([0]+[int('G' in b) for b in bodies]); s.rh = np.array([rho]+[b.get('rho', 0.) for b in bodies], float); e = c-abs(X-c); i = e.argmin(1); d = e.min(1); gd = np.zeros_like(X); gd[range(len(X)), i] = -np.sign(X-c)[range(len(X)), i]
        s.G = [G]; s.F = [gr.fade(G, d, gd, N['L0'], N.get('B0', s.B))]; skin = [d < 1e-12]; s.body = [None]+list(bodies); s.sides = [np.array([[[0, 0], [W, 0]], [[W, 0], [W, Hh]], [[W, Hh], [0, Hh]], [[0, Hh], [0, 0]]], float)]; s.K = [np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float)]; s.circ = [0.]; s.L = [N['L0']]
        for b in bodies: G, F, sk, sd, K, R, L = maker(b, N, k, s.B); s.L.append(L); s.G.append(G); s.F.append(F); skin.append(sk); s.sides.append(sd); s.K.append(K); s.circ.append(R)
        n = 0; s.zc = np.full(s.nb, -1); s.num = []; s.col = []                              # numbers of the amounts
        for b in range(s.nb):
            G = s.G[b]
            if b and not s.own[b]: s.zc[b] = n; n += 4
            z = np.concatenate([np.repeat(skin[b], 3), skin[b][G.E].all(1) & G.edge]) if s.circ[b] == 0 and not s.own[b] else np.zeros(G.n, bool); m = np.full(G.n, -1); m[~z] = n+np.arange((~z).sum()); n += (~z).sum(); s.num.append(m); s.col.append(np.repeat(m[G.loc], 3, 0))
        s.n = n = int(n); s.off = np.concatenate([[0], np.cumsum([3*len(G.T) for G in s.G])]); s.Col = np.concatenate(s.col); s.C = np.concatenate([G.table().reshape(-1, 10, 12) for G in s.G]); s.fC = np.concatenate([np.einsum('kij,kj->ki', G.table().reshape(-1, 10, 12), np.repeat(F[G.loc], 3, 0)) for G, F in zip(s.G, s.F)])
        s.fz = np.where(abs(s.fC).max(1) < 1e-13, 0, np.where((abs(s.fC-1).max(1) < 1e-12), 2, 1)); s.V = [G.small() for G in s.G]; s.SO = np.concatenate([[0], np.cumsum([len(x) for x in s.sides])]); s.KO = np.concatenate([[0], np.cumsum([len(x) for x in s.K])])
        s.kn = {}; s.skin = {}; s.rims = {}
        for b in np.flatnonzero(s.own): G = s.G[b]; s.skin[b] = skinsides(G); s.rims[b] = rimof(G, skin[b], True); s.kn[b] = np.array([np.hypot(*(G.X-k).T).argmin() for k in s.K[b]]); s.sides[b] = G.X[s.skin[b]]
        s.SO = np.concatenate([[0], np.cumsum([len(x) for x in s.sides])]); s.rim = [None]+[rimof(G, sk) for G, sk in zip(s.G[1:], skin[1:])]; s.mass = np.zeros((s.nb-1-s.own.sum(), 3)) if mass is None else np.array(mass, float); s.solid = [0. if o else np.pi*R**2 if R else polyarea(K) for o, R, K in zip(s.own[1:], s.circ[1:], s.K[1:])]; s.nc = [3*(G.tag == 0).sum() for G in s.G]
        s.told = np.array([[z+1, z+2, z+3] for z in s.zc[1:] if z >= 0], int).reshape(-1); s.weak0 = [weak(G, V, m if s.zc[b] >= 0 or b == 0 else m-m.min(), s.zc[b], s.rho, s.mu, s.circ[b], s.L[b]) for b, (G, V, m) in enumerate(zip(s.G, s.V, s.num))]
    # ----- places
    def place(s, q, v=None, bend=None):
        """q, v: (bodies, 3) places and speeds; bend: {body: (corners now, their speeds)} for grids that bend -> all world data of the compiled part"""
        q = np.vstack([np.zeros(3), np.reshape(q, (-1, 3))]); v = np.zeros_like(q) if v is None else np.vstack([np.zeros(3), np.reshape(v, (-1, 3))]); A = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in q[:, 2]]
        to = lambda X, b: X@A[b].T+q[b, :2]; sp_ = lambda Y, b: v[b, :2]+v[b, 2]*np.stack([-(Y[..., 1]-q[b, 1]), Y[..., 0]-q[b, 0]], -1)
        V = [to(X, b) for b, X in enumerate(s.V)]; S = [to(X, b) for b, X in enumerate(s.sides)]; K = [to(X, b) for b, X in enumerate(s.K)]
        dV = [sp_(X, b) for b, X in enumerate(V)]; SV = [sp_(X, b) for b, X in enumerate(S)]; c = dict(C=s.C, fC=s.fC, rim=[None]+[to(s.rim[b], b) for b in range(1, s.nb)])
        for b, (X, dX) in (bend or {}).items():
            G = s.G[b]; i = slice(s.off[b], s.off[b+1]); j = s.skin[b]; V[b], dV[b] = G.small(X), G.small(dX); S[b], SV[b], K[b] = X[j], dX[j], X[s.kn[b]]; c['rim'][b] = X[s.rims[b]]; h = 1e-5*np.sqrt(s.H**2/max((dX**2).sum(1).max(), 1e-20)); (c0, f0), (c1, f1), (c2, f2) = [s.bent(b, X+z*h*dX) for z in (0, -1, 1)]
            for n, a, d in (('C', c0, (c2-c1)/(2*h)), ('fC', f0, (f2-f1)/(2*h))): z = c[n].copy(); z[i] = a; c[n] = z; w = c.get('d'+n, np.zeros_like(z)); w[i] = d; c['d'+n] = w
        return dict(c, q=q, v=v, Vl=V, V=np.concatenate(V), dV=np.concatenate(dV), S=np.concatenate(S), SV=np.concatenate(SV), K=np.concatenate(K), circ=np.array([[*q[b, :2], R] for b, R in enumerate(s.circ)]))
    def bent(s, b, X):                                                      # table and fade of a bent grid: slopes turned by the mean of the triangles' maps (inverse transpose)
        G = s.G[b]; C = G.table(X).reshape(-1, 10, 12); d = lambda Y: np.stack([Y[G.T[:, 1]]-Y[G.T[:, 0]], Y[G.T[:, 2]]-Y[G.T[:, 0]]], 2); A = d(X)@np.linalg.inv(d(G.X)); M = np.zeros((len(X), 2, 2)); [np.add.at(M, G.T[:, i], A) for i in range(3)]; M /= np.bincount(G.T.ravel(), minlength=len(X))[:, None, None]
        f = s.F[b][:3*len(X)].reshape(-1, 3); g = np.einsum('nji,nj->ni', np.linalg.inv(M), f[:, 1:]); F = G.amounts(f[:, 0], g, X); return C, np.einsum('kij,kj->ki', C, np.repeat(F[G.loc], 3, 0))
    def pieces(s, c, theta=None, degree=None):
        V0 = c['Vl'][0]; P = np.zeros((len(V0), kn.NV, 2)); P[:, :3] = V0; nv = np.full(len(V0), 3); tag = np.full((len(V0), s.nb), -1); tag[:, 0] = np.arange(len(V0)); amin = 1e-15
        for b in range(1, s.nb): P, nv, tag = kn.cut(P, nv, tag, b, c['Vl'][b][:s.nc[b]], s.off[b], c['rim'][b], *c['q'][b, :2], amin)
        P, nv, tag = split_round(P, nv, tag, c['circ'])
        P, nv, tag = kn.film(P, nv, tag, s.fz, s.SO, c['S'], c['circ'], s.KO, c['K'], s.theta if theta is None else theta, amin)
        for b in np.flatnonzero(s.own): V = c['Vl'][b][s.nc[b]:]; m = len(V); A = np.zeros((m, kn.NV, 2)); A[:, :3] = V; t = np.full((m, s.nb), -1); t[:, b] = s.off[b]+s.nc[b]+np.arange(m); P, nv, tag = np.concatenate([P, A]), np.concatenate([nv, np.full(m, 3)]), np.concatenate([tag, t])
        o = np.lexsort(np.where(tag < 0, -1, tag//3).T); P, nv, tag = P[o], nv[o], tag[o]
        (T, (gx, gw)) = RULE[degree or s.degree]; X, W, ptr = kn.points(P, nv, tag, c['circ'], T[:, :2], T[:, 2], gx, gw); return X, W, ptr, tag, *kn.blocks(tag, s.fz, s.zc)
    def sums(s, c, pc, want, x=None, water=False):
        dC = c.get('dC'); mv = dC is not None; o = kn.sums(*pc[:4], pc[4], pc[5], c['V'], c['dV'], c['C'], dC if mv else c['C'], c['fC'], c['dfC'] if mv else c['fC'], s.fz, s.Col, s.zc, c['q'], c['v'], s.SO, c['S'], c['SV'], c['circ'], c['v'], s.second, s.own, s.rh, s.mu, want, np.zeros(s.n) if x is None else x, mv, s.n)
        if want == 8: return (o[5].sum(0), o[5][pc[3][pc[4][:-1], 0] >= 0].sum(0)) if water else o[5].sum(0)          # all matter in the grids; the water alone
        i, j = o[0], o[1]; m = lambda v: sp.csr_matrix((v, (i, j)), shape=(s.n+1, s.n+1))[:s.n, :s.n] if len(v) else None
        return m(o[2]), m(o[3]), m(o[4])
    def flow(s, c, x, P):
        """the speeds (ux, uy) of the flow x at the points P (n,2); inside a rigid body its own speed"""
        P = np.reshape(np.asarray(P, float), (-1, 2)); n = len(P); tag = np.full((n, s.nb), -1); o = np.full((n, 2), np.nan); W, H = s.K[0][2]; ok = (P >= -1e-12).all(1) & (P <= np.array([W, H])+1e-12).all(1)
        for b in range(s.nb):
            V = c['Vl'][b]; a, d, e = V[:, 0], V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]; D = d[:, 0]*e[:, 1]-d[:, 1]*e[:, 0]
            for i in range(n): r = P[i]-a; u = (r[:, 0]*e[:, 1]-r[:, 1]*e[:, 0])/D; v = (d[:, 0]*r[:, 1]-d[:, 1]*r[:, 0])/D; m = np.minimum(np.minimum(u, v), 1-u-v); k = m.argmax(); tag[i, b] = s.off[b]+k if m[k] > -1e-10 else -1
            if b and s.own[b]: tag[tag[:, b] >= s.off[b]+s.nc[b], 0] = -1
            if b and not s.own[b]:
                q = c['q'][b]; r = P-q[:2]; K = c['K'][s.KO[b]:s.KO[b+1]]
                if s.circ[b]: inn = np.hypot(*r.T) < s.circ[b]
                else: E = np.roll(K, -1, 0)-K; g = P[:, None]-K; z = E[:, 0]*g[..., 1]-E[:, 1]*g[..., 0]; inn = (z*np.sign(E[0, 0]*E[1, 1]-E[0, 1]*E[1, 0]) > 0).all(1)
                U = x[s.zc[b]+1:s.zc[b]+4]; o[inn] = np.stack([U[0]-U[2]*r[inn, 1], U[1]+U[2]*r[inn, 0]], 1); ok &= ~inn
        i = np.flatnonzero(ok); m = len(i)
        if m: g = np.arange(m+1); o[i] = kn.sums(P[i], np.ones(m), g, tag[i], g, np.zeros(m+1, np.int64), c['V'], c['dV'], c['C'], c['C'], c['fC'], c['fC'], s.fz, s.Col, s.zc, c['q'], c['v'], s.SO, c['S'], c['SV'], c['circ'], c['v'], s.second, s.own, s.rh, s.mu, 8, x, False, s.n)[5][:, -2:]
        return o
    def weakm(s, c):                                                      # R13, turned to each body's angle: (mass, loss) at strength 1
        M = []; K = []
        for b, (m, k) in enumerate(s.weak0):
            if s.own[b]: m, k = weak(s.G[b], c['Vl'][b], s.num[b]-s.num[b].min(), -1, s.rho, s.mu, 0., s.L[b], c['C'][s.off[b]:s.off[b+1]])
            elif b: a = c['q'][b, 2]; T = sp.identity(m.shape[0], format='lil'); z = 1; T[1:3, 1:3] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]; T = T.tocsr(); m, k = T.T@m@T, T.T@k@T
            M.append(m); K.append(k)
        return sp.block_diag(M, 'csr'), sp.block_diag(K, 'csr')
    def solids(s): d = np.zeros(s.n); d[s.told] = s.mass.ravel(); return sp.diags(d, format='csr')

def polyarea(P): x, y = P.T; return abs((x*np.roll(y, -1)-y*np.roll(x, -1)).sum())/2
def maker(b, N, k, B):
    if N.get('law'):
        L = b.get('L', N['L']); G = (ly.matter if 'G' in b else ly.coat)(b, N['lawn'], k, L, N['layer'])
        if 'R' in b: R = b['R']; r = np.hypot(*G.X.T); return G, gr.fade(G, r-R, G.X/r[:, None], L, B), abs(r-R) < 1e-12, np.zeros((0, 2, 2)), np.zeros((0, 2)), R, L
        w, h = b['box']; c = np.array([w, h])/2; e = np.maximum(abs(G.X)-c, 0); d = np.hypot(*e.T); gd = np.where(d[:, None] > 0, e*np.sign(G.X)/np.maximum(d, 1e-300)[:, None], 0); K = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*c
        return G, gr.fade(G, d, gd, L, B), (d < 1e-9) & (abs(abs(G.X)/c-1) < 1e-9).any(1), np.stack([K, np.roll(K, -1, 0)], 1), K, 0., L
    return maker0(b, N, k, B)
def maker0(b, N, k, B):
    """grid, fade, skin corners, sides, corners, radius: by the kind of outline, never by the law"""
    if 'R' in b:
        R = b['R']; n = int(b.get('n', N['n'] if R > .3 else N['ns'])/k); L = b.get('L', N['L'] if R > .3 else .75); G = gr.rings(R, n, b.get('sn', N['sn'] if R > .3 else .005)*k, b.get('g', N['g']), b.get('smax', .25)*k, L); r = np.hypot(*G.X.T); return G, gr.fade(G, r-R, G.X/r[:, None], L, b.get('B', B)), abs(r-R) < 1e-12, np.zeros((0, 2, 2)), np.zeros((0, 2)), R, L
    w, h = b['box']; soft = 'G' in b; L = b.get('L', .5+B if soft else N['L']); G = gr.box(w, h, (.03 if soft else N['sc'])*k, N['g'], N['smax']*k, L, soft); c = np.array([w, h])/2; e = np.maximum(abs(G.X)-c, 0); d = np.hypot(*e.T); gd = np.where(d[:, None] > 0, e*np.sign(G.X)/np.maximum(d, 1e-300)[:, None], 0); K = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*c
    return G, gr.fade(G, d, gd, L, B), (d < 1e-9) & (abs(abs(G.X)/c-1) < 1e-9).any(1), np.stack([K, np.roll(K, -1, 0)], 1), K, 0., L
def skinsides(G): t = np.zeros(len(G.E), int); np.add.at(t, G.TE.ravel(), np.repeat(G.tag, 3)); n = np.bincount(G.TE.ravel(), minlength=len(G.E)); return G.E[(t == 1) & (n == 2)]
def rimof(G, skin, idx=False):
    e = G.edge & ~skin[G.E].all(1); E = G.E[e].copy(); P = G.X[E]; f = P[:, 0, 0]*P[:, 1, 1]-P[:, 0, 1]*P[:, 1, 0] < 0; P[f] = P[f][:, ::-1]; E[f] = E[f][:, ::-1]; return E if idx else P
def split_round(P, nv, tag, circ): return kn.between(P, nv, tag, circ, 1e-15) if (circ[:, 2] > 0).sum() > 1 else (P, nv, tag)
def weak(G, V, num, zc, rho, mu, R, L, C=None):
    """R13: the water's mass and loss of a grid's own functions over the grid outside the true skin, in the grid's frame: motions and tables plain, the table of a curved skin times (D / L)^2. Motions first."""
    nt = len(V); nz = 0 if zc < 0 else 4; m = int((num >= 0).sum()); loc = np.where(num >= 0, num-(zc+4 if nz else 0)+nz, -1); T, (gx, gw) = RULE[10]; P = np.zeros((nt, kn.NV, 2)); P[:, :3] = V; X, W, ptr = kn.points(P, np.full(nt, 3), np.zeros((nt, 2), int), np.array([[0, 0, 0], [0, 0, R]], float), T[:, :2], T[:, 2], gx, gw)
    t = np.repeat(np.arange(nt), np.diff(ptr)); v = V[t]; d = (v[:, 1, 0]-v[:, 0, 0])*(v[:, 2, 1]-v[:, 0, 1])-(v[:, 1, 1]-v[:, 0, 1])*(v[:, 2, 0]-v[:, 0, 0]); g = np.stack([np.stack([v[:, i, 1]-v[:, j, 1], v[:, j, 0]-v[:, i, 0]], 1) for i, j in ((1, 2), (2, 0), (0, 1))], 1)/d[:, None, None]; lam = np.einsum('qix,qx->qi', g[:, 1:], X-v[:, 0]); lam = np.concatenate([1-lam.sum(1, keepdims=True), lam], 1)
    e = gr.POW; p = lambda i, k: np.where(k >= 0, lam[:, i][:, None]**np.maximum(k, 0), 0.); C = (G.table().reshape(-1, 10, 12) if C is None else C)[t]; J = np.zeros((6, len(X), 12)); f0 = kn.MULT*p(0, e[:, 0])*p(1, e[:, 1])*p(2, e[:, 2]); J[0] = np.einsum('qr,qri->qi', f0, C)
    for i in range(3):
        q = e.copy(); c1 = q[:, i].copy(); q[:, i] -= 1; D1 = np.einsum('qr,qri->qi', kn.MULT*c1*p(0, q[:, 0])*p(1, q[:, 1])*p(2, q[:, 2]), C); J[1] += g[:, i, :1]*D1; J[2] += g[:, i, 1:]*D1
        for j in range(3): q2 = q.copy(); c2 = c1*q2[:, j]; q2[:, j] -= 1; D2 = np.einsum('qr,qri->qi', kn.MULT*c2*p(0, q2[:, 0])*p(1, q2[:, 1])*p(2, q2[:, 2]), C); J[3] += g[:, i, :1]*g[:, j, :1]*D2; J[4] += g[:, i, :1]*g[:, j, 1:]*D2; J[5] += g[:, i, 1:]*g[:, j, 1:]*D2
    if R:                                                                # times (D / L)^2, D = r - R
        r = np.hypot(*X.T)[:, None]; n = X/r; nx, ny = n[:, :1], n[:, 1:]; D = r-R; w = (D*D/L**2, 2*D*nx/L**2, 2*D*ny/L**2, (2*nx*nx+2*D*ny*ny/r)/L**2, (2-2*D/r)*nx*ny/L**2, (2*ny*ny+2*D*nx*nx/r)/L**2)
        J = np.stack([w[0]*J[0], w[0]*J[1]+w[1]*J[0], w[0]*J[2]+w[2]*J[0], w[0]*J[3]+2*w[1]*J[1]+w[3]*J[0], w[0]*J[4]+w[1]*J[2]+w[2]*J[1]+w[4]*J[0], w[0]*J[5]+2*w[2]*J[2]+w[5]*J[0]])
    I = np.repeat(loc[G.loc], 3, 0)
    if nz: x, y = X.T; z = np.zeros((len(x), 4)); S = np.stack([z]*6); S[1, :, 2] = -1; S[1, :, 3] = -x; S[2, :, 1] = 1; S[2, :, 3] = -y; S[3, :, 3] = S[5, :, 3] = -1; J = np.concatenate([S, J], 2); I = np.concatenate([np.tile(np.arange(4), (nt, 1)), I], 1)
    out = []; k = np.diff(ptr) > 0; st = ptr[:-1][k]; i = np.repeat(I[k][:, :, None], I.shape[1], 2); j = i.transpose(0, 2, 1); ok = (i >= 0) & (j >= 0)
    for a, b, c in ((J[1], J[2], rho), (J[3]-J[5], 2*J[4], mu)): v = np.add.reduceat((c*W)[:, None, None]*(a[:, :, None]*a[:, None]+b[:, :, None]*b[:, None]), st, 0); out.append(sp.csr_matrix((v[ok], (i[ok], j[ok])), shape=(m+nz, m+nz)))
    return tuple(out)

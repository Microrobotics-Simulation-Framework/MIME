"""form.py: bodies, places, matrices, the step. Everything is a body: an outline, a grid laid once, a law (R1 to R8)."""
import numpy as np, scipy.sparse as sp
import grid as gr, kern as kn

def dunavant():                                                  # 25 points, exact to degree 10 (checked in tests.py)
    o = [[1/3, 1/3, .090817990382754]]
    for a, w in ((.485577633383657, .036725957756467), (.109481575485037, .045321059435528)): o += [[a, a, w], [a, 1-2*a, w], [1-2*a, a, w]]
    for a, b, w in ((.307939838764121, .550352941820999, .072757916845420), (.246672560639903, .728323904597411, .028327242531057), (.066803251012200, .923655933587500, .009421666963733)):
        c = 1-a-b; o += [[p, q, w] for p, q in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))]
    return np.array(o)
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def collapsed(n): x, w = gauss(n); return np.array([[a, b*(1-a), 2*u*v*(1-a)] for a, u in zip(x, w) for b, v in zip(x, w)])
RULE = {10: (dunavant(), gauss(6)), 14: (collapsed(8), gauss(8))}

LEVEL = dict(H=.25, sw=.125, smax=.125, sc=.004, g=.6, L0=1., eps=1e-5)
class Form:
    """bodies: list of dicts {R} or {box}; mass: (n,3) of free bodies or nought; free: which places are unknown."""
    def __init__(s, room, bodies, rho, mu=1., level=1., second=True, eps=None, mass=None, theta=1., degree=10, **kw):
        N = dict(LEVEL, **kw); k = level; s.N = N; s.H = N['H']*k; s.B = 2*s.H; s.eps = N['eps']*(s.H/.25)**2 if eps is None else eps; s.rho, s.mu, s.second, s.theta, s.degree = float(rho), float(mu), second, theta, degree
        W, Hh = room; s.area = W*Hh; s.nb = len(bodies)+1; g = N['g']; G = gr.room(W, Hh, s.H, N['sw']*k, g); X = G.X; c = np.array([W, Hh])/2; e = c-abs(X-c); i = e.argmin(1); d = e.min(1); gd = np.zeros_like(X); gd[range(len(X)), i] = -np.sign(X-c)[range(len(X)), i]
        s.G = [G]; s.F = [gr.fade(G, d, gd, N['L0'], s.B)]; skin = [d < 1e-12]; s.body = [None]+list(bodies); s.sides = [np.array([[[0, 0], [W, 0]], [[W, 0], [W, Hh]], [[W, Hh], [0, Hh]], [[0, Hh], [0, 0]]], float)]; s.K = [np.array([[0, 0], [W, 0], [W, Hh], [0, Hh]], float)]; s.circ = [0.]
        for b in bodies: G, F, sk, sd, K, R = maker(b, N, k, s.B); s.G.append(G); s.F.append(F); skin.append(sk); s.sides.append(sd); s.K.append(K); s.circ.append(R)
        n = 0; s.zc = np.full(s.nb, -1); s.num = []; s.col = []                              # numbers of the amounts
        for b in range(s.nb):
            G = s.G[b]
            if b: s.zc[b] = n; n += 4
            z = np.concatenate([np.repeat(skin[b], 3), skin[b][G.E].all(1) & G.edge]) if s.circ[b] == 0 else np.zeros(G.n, bool); m = np.full(G.n, -1); m[~z] = n+np.arange((~z).sum()); n += (~z).sum(); s.num.append(m); s.col.append(np.repeat(m[G.loc], 3, 0))
        s.n = n = int(n); s.off = np.concatenate([[0], np.cumsum([3*len(G.T) for G in s.G])]); s.Col = np.concatenate(s.col); s.C = np.concatenate([G.table().reshape(-1, 10, 12) for G in s.G]); s.fC = np.concatenate([np.einsum('kij,kj->ki', G.table().reshape(-1, 10, 12), np.repeat(F[G.loc], 3, 0)) for G, F in zip(s.G, s.F)])
        s.fz = np.where(abs(s.fC).max(1) < 1e-13, 0, np.where((abs(s.fC-1).max(1) < 1e-12), 2, 1)); s.V = [G.small() for G in s.G]; s.SO = np.concatenate([[0], np.cumsum([len(x) for x in s.sides])]); s.KO = np.concatenate([[0], np.cumsum([len(x) for x in s.K])])
        s.rim = [None]+[rimof(G, sk) for G, sk in zip(s.G[1:], skin[1:])]; s.mass = np.zeros((s.nb-1, 3)) if mass is None else np.array(mass, float); s.solid = [np.pi*R**2 if R else polyarea(K) for R, K in zip(s.circ[1:], s.K[1:])]
        s.told = np.array([[z+1, z+2, z+3] for z in s.zc[1:]]).reshape(-1); s.weak0 = [weak(G, V, m, s.zc[b], s.rho, s.mu, s.circ[b]) for b, (G, V, m) in enumerate(zip(s.G, s.V, s.num))]
    # ----- places
    def place(s, q, v=None, moving=False):
        """q, v: (bodies, 3) places and speeds -> all world data of the compiled part"""
        q = np.vstack([np.zeros(3), np.reshape(q, (-1, 3))]); v = np.zeros_like(q) if v is None else np.vstack([np.zeros(3), np.reshape(v, (-1, 3))]); A = [np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) for a in q[:, 2]]
        to = lambda X, b: X@A[b].T+q[b, :2]; sp_ = lambda Y, b: v[b, :2]+v[b, 2]*np.stack([-(Y[..., 1]-q[b, 1]), Y[..., 0]-q[b, 0]], -1)
        V = [to(X, b) for b, X in enumerate(s.V)]; S = [to(X, b) for b, X in enumerate(s.sides)]; K = [to(X, b) for b, X in enumerate(s.K)]
        return dict(q=q, v=v, Vl=V, V=np.concatenate(V), dV=np.concatenate([sp_(X, b) for b, X in enumerate(V)]), S=np.concatenate(S), SV=np.concatenate([sp_(X, b) for b, X in enumerate(S)]), K=np.concatenate(K), circ=np.array([[*q[b, :2], R] for b, R in enumerate(s.circ)]), C=s.C, fC=s.fC, rim=[None]+[to(s.rim[b], b) for b in range(1, s.nb)])
    def pieces(s, c, theta=None, degree=None):
        V0 = c['Vl'][0]; P = np.zeros((len(V0), kn.NV, 2)); P[:, :3] = V0; nv = np.full(len(V0), 3); tag = np.full((len(V0), s.nb), -1); tag[:, 0] = np.arange(len(V0)); amin = 1e-15
        for b in range(1, s.nb): P, nv, tag = kn.cut(P, nv, tag, b, c['Vl'][b], s.off[b], c['rim'][b], *c['q'][b, :2], amin)
        P, nv, tag = split_round(P, nv, tag, c['circ'])
        P, nv, tag = kn.film(P, nv, tag, s.fz, s.SO, c['S'], c['circ'], s.KO, c['K'], s.theta if theta is None else theta, amin); o = np.lexsort(np.where(tag < 0, -1, tag//3).T); P, nv, tag = P[o], nv[o], tag[o]
        (T, (gx, gw)) = RULE[degree or s.degree]; X, W, ptr = kn.points(P, nv, tag, c['circ'], T[:, :2], T[:, 2], gx, gw); return X, W, ptr, tag, *kn.blocks(tag, s.fz, s.zc)
    def sums(s, c, pc, want, x=None):
        dC = c.get('dC'); mv = dC is not None; o = kn.sums(*pc[:4], pc[4], pc[5], c['V'], c['dV'], c['C'], dC if mv else c['C'], c['fC'], c['dfC'] if mv else c['fC'], s.fz, s.Col, s.zc, c['q'], c['v'], s.SO, c['S'], c['SV'], c['circ'], c['v'], s.second, s.rho, s.mu, want, np.zeros(s.n) if x is None else x, mv, s.n)
        if want == 8: return o[5].sum(0)
        i, j = o[0], o[1]; m = lambda v: sp.csr_matrix((v, (i, j)), shape=(s.n+1, s.n+1))[:s.n, :s.n] if len(v) else None
        return m(o[2]), m(o[3]), m(o[4])
    def weakm(s, c):                                                      # R13, turned to each body's angle: (mass, loss) at strength 1
        M = []; K = []
        for b, (m, k) in enumerate(s.weak0):
            if b: a = c['q'][b, 2]; T = sp.identity(m.shape[0], format='lil'); z = 1; T[1:3, 1:3] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]; T = T.tocsr(); m, k = T.T@m@T, T.T@k@T
            M.append(m); K.append(k)
        return sp.block_diag(M, 'csr'), sp.block_diag(K, 'csr')
    def solids(s): d = np.zeros(s.n); d[s.told] = s.mass.ravel(); return sp.diags(d, format='csr')

def polyarea(P): x, y = P.T; return abs((x*np.roll(y, -1)-y*np.roll(x, -1)).sum())/2
def maker(b, N, k, B):
    """grid, fade, skin corners, sides, corners, radius: by the kind of outline, never by the law"""
    if 'R' in b:
        R = b['R']; n = int(b.get('n', 32 if R > .3 else 16)/k); L = b.get('L', 1. if R > .3 else .75); G = gr.rings(R, n, b.get('sn', .05 if R > .3 else .005)*k, N['g'], b.get('smax', .25)*k, L); r = np.hypot(*G.X.T); return G, gr.fade(G, r-R, G.X/r[:, None], L, B), abs(r-R) < 1e-12, np.zeros((0, 2, 2)), np.zeros((0, 2)), R
    w, h = b['box']; L = b.get('L', 1.); G = gr.box(w, h, N['sc']*k, N['g'], N['smax']*k, L, b.get('inside', False)); c = np.array([w, h])/2; e = np.maximum(abs(G.X)-c, 0); d = np.hypot(*e.T); gd = np.where(d[:, None] > 0, e*np.sign(G.X)/np.maximum(d, 1e-300)[:, None], 0); K = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*c
    return G, gr.fade(G, d, gd, L, B), d < 1e-9, np.stack([K, np.roll(K, -1, 0)], 1), K, 0.
def rimof(G, skin):
    e = G.edge & ~skin[G.E].all(1); P = G.X[G.E[e]]; f = P[:, 0, 0]*P[:, 1, 1]-P[:, 0, 1]*P[:, 1, 0] < 0; P[f] = P[f][:, ::-1]; return P
def split_round(P, nv, tag, circ): return P, nv, tag                      # two true round skins in one piece: see true skins
def weak(G, V, num, zc, rho, mu, R):
    """R13: the water's mass and loss of a grid's own functions, unweighted, whole grid, in the grid's frame; order as in the big matrices (motions first)."""
    nt = len(V); nz = 0 if zc < 0 else 4; m = (num >= 0).sum(); loc = np.where(num >= 0, num-(zc+4 if nz else 0)+nz, -1); T, _ = RULE[10]; W = np.repeat(np.array([[-1, -1]]), 1, 0)
    X = V[:, 0][:, None]+T[None, :, :1]*(V[:, 1]-V[:, 0])[:, None]+T[None, :, 1:2]*(V[:, 2]-V[:, 0])[:, None]; a = V[:, 1]-V[:, 0]; b = V[:, 2]-V[:, 0]; A = (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2; w = A[:, None]*T[:, 2]
    C = G.table().reshape(-1, 10, 12); lam = np.concatenate([1-T[:, :1]-T[:, 1:2], T[:, :2]], 1); d = 2*A; g = np.stack([np.stack([V[:, 1, 1]-V[:, 2, 1], V[:, 2, 0]-V[:, 1, 0]], 1), np.stack([V[:, 2, 1]-V[:, 0, 1], V[:, 0, 0]-V[:, 2, 0]], 1), np.stack([V[:, 0, 1]-V[:, 1, 1], V[:, 1, 0]-V[:, 0, 0]], 1)], 1)/d[:, None, None]
    p = lambda i, e: np.where(e >= 0, lam[:, i][:, None]**np.maximum(e, 0), 0); e = gr.POW; D1 = np.stack([e[:, i]*p(i, e[:, i]-1)*np.prod([p(j, e[:, j]) for j in range(3) if j != i], 0) for i in range(3)], -1)*kn.MULT[:, None]
    D2 = np.zeros((len(T), 10, 3, 3))
    for i in range(3):
        for j in range(3): f = e.copy(); c = f[:, i].copy(); f[:, i] -= 1; c = c*f[:, j]; f[:, j] -= 1; D2[:, :, i, j] = kn.MULT*c*np.prod([p(k, f[:, k]) for k in range(3)], 0)
    gr1 = np.einsum('qri,tix->tqrx', D1, g); h = np.einsum('qrij,tix,tjy->tqrxy', D2, g, g); gr1 = np.einsum('tqrx,tri->tqix', gr1, C); h = np.einsum('tqrxy,tri->tqixy', h, C)
    if nz: x, y = X[..., 0], X[..., 1]; o, z = np.ones_like(x), np.zeros_like(x); gr1 = np.concatenate([np.stack([np.stack([z, z, -o, -x], -1), np.stack([z, o, z, -y], -1)], -1), gr1], 2); hh = np.zeros((*x.shape, 4, 2, 2)); hh[..., 3, 0, 0] = hh[..., 3, 1, 1] = -1; h = np.concatenate([hh, h], 2)
    e1 = h[..., 0, 0]-h[..., 1, 1]; e2 = 2*h[..., 0, 1]; I = np.repeat(loc[G.loc], 3, 0)
    if nz: I = np.concatenate([np.tile(np.arange(4), (nt, 1)), I], 1)
    M = rho*np.einsum('tq,tqix,tqjx->tij', w, gr1, gr1, optimize=True); K = mu*(np.einsum('tq,tqi,tqj->tij', w, e1, e1, optimize=True)+np.einsum('tq,tqi,tqj->tij', w, e2, e2, optimize=True)); i = np.repeat(I[:, :, None], I.shape[1], 2); j = i.transpose(0, 2, 1); k = (i >= 0) & (j >= 0); N = m+nz
    return tuple(sp.csr_matrix((v[k], (i[k], j[k])), shape=(N, N)) for v in (M, K))

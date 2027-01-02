"""matter.py: matter that stores energy: its places, its law, the coat that follows it."""
import numpy as np, scipy.sparse as sp
import grid as gr, solve as so
from form import Stop, RULE
S6 = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])     # corners and side middles of a small triangle, in its shares
MID = S6[3:]                                                                                # the rule exact to second degree: the three side middles
N2 = lambda l: np.stack([*(l.T*(2*l.T-1)), *(4*l[:, k]*l[:, (k+1) % 3] for k in range(3))], 1)      # the six quadratics
_q = RULE[10][0]; _l = np.stack([1-_q[:, 0]-_q[:, 1], _q[:, 0], _q[:, 1]], 1); MM = np.einsum('q,qi,qj->ij', _q[:, 2], N2(_l), N2(_l))       # their products' means
def mapped(V): return np.linalg.inv(np.concatenate([V.transpose(0, 2, 1), np.ones((len(V), 1, 3))], 1))[:, :, :2]                        # slopes of the three shares
def areas(V): a, b = V[:, 1]-V[:, 0], V[:, 2]-V[:, 0]; return (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2
class Matter:
    """places X: corners and side middles of the small triangles inside body b; stored energy G/2 [(F00 - F11)^2 + (F01 + F10)^2] a unit of area at rest: quadratic in X."""
    def __init__(s, F, b, G, stretch, turned, mid):
        s.F, s.b = F, b; s.g = g = F.B[b].G; s.i = slice(F.off[b]+F.coat[b], F.off[b+1]); V = g.small()[F.coat[b]:]; P = np.einsum('ki,tix->tkx', S6, V).reshape(-1, 2); u, s.pick, inv = np.unique(np.round(P, 9), axis=0, return_index=True, return_inverse=True); s.rest = P[s.pick]; s.T = inv.reshape(-1, 6); s.N = len(u); s.area = A = areas(V); lam = mapped(V)
        s.cid = np.unique(g.T[g.tag == 1]); s.corner = np.array([np.hypot(*(s.rest-x).T).argmin() for x in g.X[s.cid]]); s.skin = np.unique(F.B[b].skin); s.free = np.setdiff1d(np.arange(len(g.X)), s.cid); s.Dn = []; r = np.repeat(np.arange(len(A)), 6); j = s.T.ravel(); s.C0 = 0
        for l in MID:                                            # slopes of the six quadratics; the law's second slopes
            d = np.zeros((6, 3)); d[:3] = np.diag(4*l-1)
            for k in range(3): c = (k+1) % 3; d[3+k, k] = 4*l[c]; d[3+k, c] = 4*l[k]
            d = np.einsum('ki,tix->tkx', d, lam); s.Dn.append(d); row = lambda x, y: sp.csr_matrix((np.concatenate([x.ravel(), y.ravel()]), (np.r_[r, r], np.r_[2*j, 2*j+1])), shape=(len(A), 2*s.N))
            for B in (row(d[:, :, 0], -d[:, :, 1]), row(d[:, :, 1], d[:, :, 0])): s.C0 = s.C0+B.T@sp.diags(A/3*G)@B
        s.C0 = sp.csr_matrix(s.C0); c, z = np.cos(turned), np.sin(turned); R = np.array([[c, -z], [z, c]]); s.X = s.rest@np.array(stretch).T@R.T+mid; T = g.T[g.tag == 0]; lam = mapped(g.X[T]); K = np.einsum('t,tix,tjx->tij', areas(g.X[T]), lam, lam); r = np.repeat(T[:, :, None], 3, 2); s.lap = sp.csr_matrix((K.ravel(), (r.ravel(), r.transpose(0, 2, 1).ravel())), shape=(len(g.X),)*2); s.lay(T, lam); s.P = g.X@R.T+mid; s.P = s.coat(s.X)
    def pull(s, X): X = np.reshape(X, (-1, 2)); return s.C0@(X-X.mean(0)).ravel()      # the law's force; from the middle, where the sums lose least
    def energy(s, X): X = np.reshape(X, (-1, 2)); return .5*(X-X.mean(0)).ravel()@s.pull(X)
    def det(s, X): return float(min(np.linalg.det(np.einsum('tkx,tky->txy', X[s.T], d)).min() for d in s.Dn))
    def speeds(s, c):
        """amounts -> the speeds of the matter's places, read at the corners and side middles of the grid's small triangles (the curl of a cubic: a quadratic, so the six places say all of it)"""
        g = np.einsum('qri,tix,trj->tqjx', gr.slopes(S6), mapped(c['V'][s.i]), c['C'][s.i], optimize=True).reshape(-1, 12, 2)[s.pick]; j = np.repeat(s.F.col[s.i][:, None], 6, 1).reshape(-1, 12)[s.pick].ravel(); i = np.repeat(np.arange(s.N), 12)
        return sp.csr_matrix((np.concatenate([g[:, :, 1].ravel(), -g[:, :, 0].ravel()]), (np.r_[2*i, 2*i+1], np.r_[j, j])), shape=(2*s.N, s.F.n))
    def products(s, A): r = np.repeat(s.T[:, :, None], 6, 2); return sp.csr_matrix(((A[:, None, None]*MM).ravel(), (r.ravel(), r.transpose(0, 2, 1).ravel())), shape=(s.N, s.N))      # integral of the product of two quadratics
    def means(s, c, V):
        """mean speeds of the matter as rows over the amounts (momentum over mass; spin: its moment over the sum of r^2), and the matter's middle"""
        W = c['V'][s.i]; A = areas(W); Y = np.einsum('ki,tix->tkx', S6, W).reshape(-1, 2)[s.pick]; m = s.products(A)@np.ones(s.N); mid = m@Y/A.sum(); Y = Y-mid; Q = s.products(A)@Y; L = np.zeros((3, 2*s.N)); L[0, ::2] = L[1, 1::2] = m/A.sum(); J = (Q*Y).sum(); L[2, ::2] = -Q[:, 1]/J; L[2, 1::2] = Q[:, 0]/J; return sp.csr_matrix(L)@V, mid
    # ----- the coat: its free corners stand where  area x |F|^2 (1 + 1/det^2) / 2  is least, F from the coat as laid
    def lay(s, T, lam):
        s.A = areas(s.g.X[T]); s.J = np.stack([2*T, 2*T+1], 2).reshape(-1, 6); s.L = L = np.zeros((len(T), 4, 6)); s.dof = np.full(2*len(s.g.X), -1); s.dof[(2*s.free[:, None]+[0, 1]).ravel()] = np.arange(2*len(s.free))
        for k in range(3):
            for a in range(2): L[:, 2*a:2*a+2, 2*k+a] = lam[:, k]
    def smooth(s, d):
        """a move d of the places, at the grid's corners: the matter's as told, the coat's spread smoothly"""
        o = np.zeros((len(s.g.X), 2)); o[s.cid] = d[s.corner] if len(d) == s.N else d; f = so.Solver(s.lap[s.free][:, s.free]); o[s.free] = -f(s.lap[s.free][:, s.cid]@o[s.cid])[0]; f.free(); return o
    def corners(s, X): P = s.P.copy(); P[s.cid] = X[s.corner]; return P
    def load(s, carried, t): return np.zeros(2*s.N) if carried is None else (s.products(s.area)@carried(t, s.rest)).ravel()      # a push per area at rest, carried by the matter
    def coat(s, X):
        """all corners of the grid when the matter lies at X; found from the last coat, the skin moved on in parts that don't fold it (the parts change the way there, not the least)"""
        new = s.corners(X); P = s.P; left = h = 1.
        while left > 1e-12:
            h = min(h, left)
            try: P = s.least(P+s.smooth((new-P)[s.cid]*(h/left))); left -= h; h *= 1.5
            except Stop:
                h /= 2
                if h < 1e-3: raise
        return P
    def slopes(s, X, clamp=True):
        """value, slope and second slope (a triangle's six places) of what the coat makes least; no value where a cell is turned over. clamp: made positive, for the search"""
        F = np.einsum('tij,tj->ti', s.L, X.ravel()[s.J]); dt = F[:, 0]*F[:, 3]-F[:, 1]*F[:, 2]; n = (F*F).sum(1); u = lambda z: z[:, None, None]
        if (dt <= 0).any(): return np.inf, None, None
        c = np.stack([F[:, 3], -F[:, 2], -F[:, 1], F[:, 0]], 1); g = F*(1+1/dt**2)[:, None]-(n/dt**3)[:, None]*c; P = np.zeros((4, 4)); P[0, 3] = P[3, 0] = 1; P[1, 2] = P[2, 1] = -1
        H = np.eye(4)*u(1+1/dt**2)-u(2/dt**3)*(F[:, :, None]*c[:, None]+c[:, :, None]*F[:, None])+u(3*n/dt**4)*c[:, :, None]*c[:, None]-u(n/dt**3)*P
        if clamp: w, Q = np.linalg.eigh(H); H = (Q*np.maximum(w, 1e-6)[:, None])@Q.transpose(0, 2, 1)
        return (s.A*n*(1+1/dt**2)/2).sum(), np.einsum('t,tij,ti->tj', s.A, s.L, g), np.einsum('t,tia,tij,tjb->tab', s.A, s.L, H, s.L, optimize=True)
    def value(s, X):
        F = np.einsum('tij,tj->ti', s.L, X.ravel()[s.J]); dt = F[:, 0]*F[:, 3]-F[:, 1]*F[:, 2]; return np.inf if (dt <= 0).any() else (s.A*(F*F).sum(1)*(1+1/dt**2)/2).sum()
    def move(s, load, H):
        """the free corners' move under a load (a triangle's six places)"""
        j = s.dof[s.J]; k = j >= 0; n = 2*len(s.free); r = np.repeat(j[:, :, None], 6, 2); c = r.transpose(0, 2, 1); m = (r >= 0) & (c >= 0); f = so.Solver(sp.csr_matrix((H[m], (r[m], c[m])), shape=(n, n))); d = np.zeros_like(s.P); d[s.free] = f(np.bincount(j[k], load[k], n))[0].reshape(-1, 2); f.free(); return d
    def least(s, X):
        for _ in range(40):
            e, g, H = s.slopes(X)
            if not np.isfinite(e): raise Stop('coat folded')
            d = s.move(-g, H); z = 1.
            while z > 1e-10 and s.value(X+z*d) > e*(1+1e-14): z /= 2
            X = X+z*d*(z > 1e-10)
            if abs(d).max() < 1e-11: return X
        raise Stop('coat not settled')
    def rate(s, P, v):
        """the grid's speed when the matter's places move with v and the coat stays the least one: the slope of that least, exactly"""
        o = np.zeros_like(P); o[s.cid] = v[s.corner]; H = s.slopes(P, False)[2]; return o+s.move(-np.einsum('tab,tb->ta', H, o.ravel()[s.J]), H)

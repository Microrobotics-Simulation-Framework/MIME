"""form.py: bodies, grids, places, matrices. Everything is a body: an outline (told as pieces), a grid laid once by one law, a law of matter (rigid, or storing energy: then its grid bends with it). The walls are body 0.
The flow is the curl of  sum over bodies of (weight x own motion + weight of the table x own table of cubics)."""
import numpy as np, scipy.sparse as sp
import collections, grid as gr, kern as kn, outline as ol

class Stop(Exception): pass
NUM = dict(H=.25, across=16, along=16, turn=64, fan=30., width=100., layer=4., L=1., B=.5, eps=2.5e-6, turnbig=64, thick=1., Lthin=1., athin=16, turnthin=64, weakM=1., weakown=1.)      # R11CMB: test keys: Lthin, athin: coat and cells across it of bodies of area under `thick`; bodies of area over `thick` get `turnbig` sides to a turn
"""H: room's cells. First cell across every skin: 1/hypot(width/D, layer/d), D = the body's least width, d = sqrt(viscosity x smallest step / density); `across` cells over the coat L; `along`: from a side's end to its middle;
turn: cells to a full turn; fan: degrees between the rays at a sharp corner. The fade falls over the last B of the coat. eps: the weak law's strength (falls with H)."""
def dunavant():                                                  # 25 points, exact to degree 10
    o = [[1/3, 1/3, .090817990382754]]
    for a, w in ((.485577633383657, .036725957756467), (.109481575485037, .045321059435528)): o += [[a, a, w], [a, 1-2*a, w], [1-2*a, a, w]]
    for a, b, w in ((.307939838764121, .550352941820999, .072757916845420), (.246672560639903, .728323904597411, .028327242531057), (.066803251012200, .923655933587500, .009421666963733)):
        c = 1-a-b; o += [[p, q, w] for p, q in ((a, b), (b, a), (a, c), (c, a), (b, c), (c, b))]
    return np.array(o)
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def collapsed(n): x, w = gauss(n); return np.array([[a, b*(1-a), 2*u*v*(1-a)] for a, u in zip(x, w) for b, v in zip(x, w)])
RULE = {10: (dunavant(), gauss(6)), 14: (collapsed(8), gauss(8))}      # the sums' points; 14: the check's

def pack(AB, v=0., corner=0., far=1.):                           # the compiled part's rows of a skin's pieces
    o = np.zeros((len(AB), 4, 2)); o[:, :2] = AB; o[:, 2, 0] = np.cos(v); o[:, 2, 1] = np.sin(v); o[abs(o) < 1e-16] = 0; o[:, 3, 0] = corner; o[:, 3, 1] = far; return o
class Body:
    """what is laid once: pieces S, grid G, fade F (amounts), corners of the grid on the skin (on), sharp corners K, true circles and sharp corners by small triangle"""
    def __init__(s, b, rho, mu, step, k):
        N = NUM; s.S = S = ol.shape(b); s.soft = 'G' in b; s.rho = b.get('rho', 0.); s.A, _, s.J = ol.moments(S); d = np.sqrt(mu*step/rho) if rho > 0 else np.inf; s.first = k/np.hypot(N['width']/ol.width(S), N['layer']/d); n = lambda m: int(round(m/k))
        thin = s.A < N['thick']; L = N['Lthin'] if thin else N['L']; depth = gr.even(s.first, n(N['athin'] if thin else N['across']), L); s.growth = (depth[2]-depth[1])/depth[1]; foot, u = ol.feet(S, s.first, n(N['along']), n(N['turnthin'] if s.A < N['thick'] else N['turnbig']), N['fan']*k, s.growth); s.G = G = gr.columns(foot, u, depth, n(N['across'])*s.soft)
        d, g = ol.dist(S, G.X); s.on = abs(d) < 1e-9; s.F = gr.fade(G, np.where(s.on, 0, d), g, L, N['B']); K = S[S[:, 5] > 0, :2]; s.kn = np.array([np.hypot(*(G.X-x).T).argmin() for x in K], int); s.K = G.X[s.kn] if s.soft else K
        wrong = sum(((d[G.T[G.tag == k]] > 0) != (k == 0))[~s.on[G.T[G.tag == k]]].sum() for k in (0, 1))       # the grid knows which corners lie in the matter (1) and which in the coat (0)
        if wrong: raise Stop('inside and outside mixed up at %d corners of a body' % wrong)
        outer = G.edge & ~s.on[G.E].all(1); E = G.E[outer]; P = G.X[E]; f = P[:, 0, 0]*P[:, 1, 1]-P[:, 0, 1]*P[:, 1, 0] < 0; E[f] = E[f][:, ::-1]; s.rim = E
        ring = np.array([np.hypot(*(G.X-x).T).argmin() for x in foot]); ring = ring[ring != np.roll(ring, 1)]; s.skin = np.stack([ring, np.roll(ring, -1)], 1)      # the grid's sides on the skin, turned left
        if s.soft: s.rows = pack(G.X[s.skin])
        else: s.rows = pack(S[:, :4].reshape(-1, 2, 2), S[:, 4], S[:, 5], 1/L**2)
        P = G.X[G.T]; m = P.mean(1); s.cap = np.zeros((len(G.T), 3, 3))                          # the true circle (middle, radius) that cuts into a small triangle; a skin that matter carries has no fixed circle: it is straight between its feet
        for p in S[S[:, 4] > 0][:0 if s.soft else None]: _, _, T, n_, R, c = ol.geom(p); q = m-c; s.cap[(abs(np.arctan2(q@T, q@n_)) < p[4]) & (abs(np.hypot(*q.T)-R) < 4*np.hypot(*np.ptp(P, 1).T)) & (G.tag == 0)] = [*c, R]
        z = np.zeros((len(G.X), 3)); z[s.kn, :2] = G.X[s.kn]; z[s.kn, 2] = 1; T = G.T[:, gr.SIDES]; s.kor = np.take_along_axis(z[T], z[T, 2].argmax(2)[..., None, None], 2).reshape(-1, 3); s.cap = s.cap.reshape(-1, 3)       # the sharp corner at one of its corners
        s.fixed = s.kn[:0] if s.soft else s.kn                   # corners of the grid without amounts
class Walls:
    def __init__(s, W, H, k):
        s.soft = False; s.rho = 0.; s.G = G = gr.room(W, H, NUM['H']*k); X = G.X; c = np.array([W, H])/2; e = c-abs(X-c); i = e.argmin(1); d = e.min(1); g = np.zeros_like(X); r = range(len(X)); g[r, i] = -np.sign(X-c)[r, i]; s.K = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
        s.F = gr.fade(G, d, g, NUM['L'], NUM['B']); s.on = d < 1e-12; s.fixed = np.flatnonzero(s.on); s.rows = pack(np.stack([s.K, np.roll(s.K, -1, 0)], 1)); s.cap = s.kor = np.zeros((3*len(G.T), 3)); s.rim = np.zeros((0, 2), int)

class Form:
    """room (W, H); bodies as the scene files tell them (R | box | shape; G, rho: matter that stores energy); step: the smallest the grids shall serve; mass (bodies, 3): mass, mass, moment of the free rigid ones."""
    def __init__(s, room, bodies, rho, mu, step, level=1., mass=None):
        s.count = collections.Counter(); s.room = W, H = room; s.area = W*H; s.rho, s.mu, s.step, s.level = float(rho), float(mu), step, level; s.eps = NUM['eps']*level; s.B = [Walls(W, H, level)]+[Body(b, rho, mu, step, level) for b in bodies]; s.nb = len(s.B); s.soft = np.array([b.soft for b in s.B], int); s.rh = np.array([rho]+[b.rho for b in s.B[1:]], float); s.rigid = np.flatnonzero(s.soft[1:] == 0)
        s.zc = np.full(s.nb, -1); s.num = []; col = []; n = 0                                    # numbers of the amounts: of every rigid body a constant and its speeds x, y, turn; then its table's
        for i, b in enumerate(s.B):
            G = b.G
            if i and not b.soft: s.zc[i] = n; n += 4
            z = np.zeros(G.n, bool); z[(3*b.fixed[:, None]+np.arange(3)).ravel()] = True
            if i == 0: z[3*len(G.X):] = G.edge
            m = np.full(G.n, -1); m[~z] = n+np.arange((~z).sum()); n += int((~z).sum()); s.num.append(m); col.append(np.repeat(m[G.loc], 3, 0))
        join = lambda f: np.concatenate([f(b) for b in s.B]); off = lambda z: np.concatenate([[0], np.cumsum([len(x) for x in z])]); s.n = n; s.col = np.concatenate(col); s.C = join(lambda b: b.G.cubics()); s.fC = join(lambda b: b.G.cubics()@np.repeat(b.F[b.G.loc], 3, 0)[..., None])[..., 0]
        s.fz = np.where(abs(s.fC).max(1) < 1e-13, 0, np.where(abs(s.fC-1).max(1) < 1e-12, 2, 1)); s.off = 3*off([b.G.T for b in s.B]); s.coat = [3*(b.G.tag == 0).sum() for b in s.B]; s.SO = off([b.rows for b in s.B]); s.KO = off([b.K for b in s.B])
        z = s.zc[s.zc >= 0]; s.con, s.told = z, (z[:, None]+np.arange(1, 4)).ravel(); s.mass = np.zeros((len(z), 3)) if mass is None else np.array(mass, float)[s.rigid]; d = np.zeros(n); d[s.told] = s.mass.ravel(); s.solid = sp.diags(d, format='csr'); s.filled = sum(b.A for b in s.B[1:] if not b.soft)
    def place(s, q, v=None, bent={}):
        """all bodies in the room: q, v (bodies, 3) places and speeds of the rigid ones' grids; bent: {body: (corners of its grid, their speeds)} -> all the compiled part's data"""
        r = s.zc >= 0; z = np.zeros((2, s.nb, 3)); z[0, r] = q; z[1, r] = 0 if v is None else v; q, v = z; o = {k: [] for k in ('Vl', 'dV', 'S', 'SV', 'K', 'rim', 'cap', 'kor')}; c = dict(C=s.C, fC=s.fC, moving=False)
        for i, b in enumerate(s.B):
            G = b.G
            if b.soft:
                X, dX = bent[i]; r = pack(X[b.skin]); w = r*0; w[:, :2] = dX[b.skin]; new = (G.small(X), G.small(dX), r, w, X[b.kn], X[b.rim]); j = slice(s.off[i], s.off[i+1]); h = 1e-5*NUM['H']*s.level/max(np.hypot(*dX.T).max(), 1e-10); A = [s.turned(b, X+z*h*dX) for z in (0, -1, 1)]; c['moving'] = True
                for k, name in enumerate(('C', 'fC')): z = c[name].copy(); z[j] = A[0][k]; c[name] = z; d = c.get('d'+name, np.zeros_like(z)); d[j] = (A[2][k]-A[1][k])/(2*h); c['d'+name] = d
                to = lambda Y: Y
            else:
                a, z = np.cos(q[i, 2]), np.sin(q[i, 2]); R = np.array([[a, -z], [z, a]]); to = lambda Y: Y@R.T+q[i, :2]; sp_ = lambda Y: v[i, :2]+v[i, 2]*np.stack([-(Y[..., 1]-q[i, 1]), Y[..., 0]-q[i, 0]], -1); V = to(G.small()); r = b.rows.copy(); r[:, :2] = to(r[:, :2]); w = r*0; w[:, :2] = sp_(r[:, :2]); new = (V, sp_(V), r, w, to(b.K), to(G.X[b.rim]))
            for k, z in zip(o, new+tuple(np.column_stack([to(z[:, :2]), z[:, 2]]) for z in (b.cap, b.kor))): o[k].append(z)
        for k in ('dV', 'S', 'SV', 'K', 'cap', 'kor'): o[k] = np.concatenate(o[k])
        return dict(c, V=np.concatenate(o['Vl']), q=q, v=v, **o)
    def turned(s, b, X):                                         # table and fade of a bent grid: the fade's slopes turned by the mean of the triangles' maps (inverse transpose)
        G = b.G; C = G.cubics(X); d = lambda Y: np.stack([Y[G.T[:, 1]]-Y[G.T[:, 0]], Y[G.T[:, 2]]-Y[G.T[:, 0]]], 2); A = d(X)@np.linalg.inv(d(G.X)); M = np.zeros((len(X), 2, 2)); [np.add.at(M, G.T[:, i], A) for i in range(3)]; M /= np.bincount(G.T.ravel(), minlength=len(X))[:, None, None]
        f = b.F[:3*len(X)].reshape(-1, 3); F = G.amounts(f[:, 0], np.einsum('nji,nj->ni', np.linalg.inv(M), f[:, 1:]), X); return C, np.einsum('kij,kj->ki', C, np.repeat(F[G.loc], 3, 0))
    def pieces(s, c, theta=1., degree=10):
        """the common cut of all grids, film pieces, and the sums' points"""
        V = c['Vl'][0]; P = np.zeros((len(V), kn.NV, 2)); P[:, :3] = V; nv = np.full(len(V), 3); tag = np.full((len(V), s.nb), -1); tag[:, 0] = np.arange(len(V))
        for b in range(1, s.nb): mid = c['q'][b, :2] if not s.B[b].soft else c['rim'][b][:, 0].mean(0); P, nv, tag = kn.cut(P, nv, tag, b, c['Vl'][b][:s.coat[b]], s.off[b], c['rim'][b], *mid)
        P, nv, tag = kn.between(P, nv, tag, c['cap']); P, nv, tag = kn.film(P, nv, tag, s.fz, s.SO, c['S'], s.KO, c['K'], theta)
        for b in np.flatnonzero(s.soft): V = c['Vl'][b][s.coat[b]:]; m = len(V); A = np.zeros((m, kn.NV, 2)); A[:, :3] = V; t = np.full((m, s.nb), -1); t[:, b] = s.off[b]+s.coat[b]+np.arange(m); P, nv, tag = np.concatenate([P, A]), np.concatenate([nv, np.full(m, 3)]), np.concatenate([tag, t])      # inside matter
        o = np.lexsort(np.where(tag < 0, -1, tag//3).T); P, nv, tag = P[o], nv[o], tag[o]; T, g = RULE[degree]; X, W, ptr = kn.points(P, nv, tag, c['cap'], c['kor'], T[:, :2], T[:, 2], *g); e = W.sum()-s.area+s.filled
        if abs(e) > 1e-9*s.area: raise Stop('area of the weights off by %.1e' % e)
        return X, W, ptr, tag, *kn.blocks(tag, s.fz, s.zc)
    def sums(s, c, pc, want, x=None):                            # want: 1 mass, 2 loss, 4 carrying by the flow x, added up; 8: totals of x
        s.count[want] += len(pc[1]); mv = c['moving']; x = np.zeros(s.n) if x is None else x; i, j, *v, tot = kn.sums(*pc, c['V'], c['dV'], c['C'], c['dC'] if mv else c['C'], c['fC'], c['dfC'] if mv else c['fC'], s.fz, s.col, s.zc, c['q'], c['v'], s.SO, c['S'], c['SV'], s.soft, s.rh, s.mu, want, x, mv, s.n)
        return tot if want == 8 else [sp.csr_matrix((z, (i, j)), shape=(s.n+1, s.n+1))[:s.n, :s.n] if len(z) else None for z in v]
    def weak(s, c):
        """the weak law at strength 1: mass and loss of every grid's own functions over the whole of the grid, alone in the water"""
        T, g = RULE[10]; o = [], [], [], []
        for b in range(s.nb):
            j = slice(s.off[b], s.off[b+1]); V = c['V'][j]; nt = len(V); P = np.zeros((nt, kn.NV, 2)); P[:, :3] = V; X, W, ptr = kn.points(P, np.full(nt, 3), np.stack([np.full(nt, -1), np.arange(nt)], 1), c['cap'][j], c['kor'][j], T[:, :2], T[:, 2], *g); z = s.zc[b]; nz = 4*(z >= 0); M, K = kn.alone(X, W, ptr, V, c['C'][j], c['S'][s.SO[b]:s.SO[b+1]] if nz else c['S'][:0], c['q'][b], s.rho, s.mu, nz)
            if nz: w = np.ones((1, M.shape[1], M.shape[1])); w[:, :nz] = w[:, :, :nz] = NUM['weakown']; M, K = M*w, K*w      # R11CMB: test key: the weak law on a body's own motion
            M = M*NUM['weakM']; n = s.col[j]; n = np.concatenate([np.tile(z+np.arange(nz), (nt, 1)), n], 1); r = np.repeat(n[:, :, None], n.shape[1], 2); q = r.transpose(0, 2, 1); k = (r >= 0) & (q >= 0)
            for l, a in zip(o, (r[k], q[k], M[k], K[k])): l.append(a)
        i, j, M, K = (np.concatenate(z) for z in o); return [sp.csr_matrix((z, (i, j)), shape=(s.n, s.n)) for z in (M, K)]
    def gaps(s, q, bent=None, near=False):
        """the least gap of every body to every wall, of every two; negative: they cross. bent None: the rigid bodies alone; else of matter that bends the grid's sides on its skin count too"""
        q = iter(np.reshape(q, (-1, 3))); flat = lambda P: np.column_stack([P.reshape(-1, 4), np.zeros((len(P), 2))]); P = [flat(bent[i][0][b.skin]) if b.soft else ol.moved(b.S, next(q)) for i, b in enumerate(s.B) if i and not (b.soft and bent is None)]
        o = [(i, j, *z) for i, p in enumerate(P) for j, z in [(-1, w) for w in ol.wall(p, *s.room)]+[(j, ol.between(p, r)) for j, r in enumerate(P[:i])]]; return o if near else np.array([z[2] for z in o])
    def slopes(s, q):
        """of the rigid bodies' gaps: the slope of every one with every body's x, y, turn (rows), and who it lies between (-1: a wall)"""
        o = s.gaps(q, near=True); J = np.zeros((len(o), len(q), 3)); r = lambda i, p, n: [*n, (p[0]-q[i, 0])*n[1]-(p[1]-q[i, 1])*n[0]]
        for k, (i, j, d, p, n) in enumerate(o):
            J[k, i] = r(i, p, n)
            if j >= 0: J[k, j] = r(j, p, -n)
        return J, [z[:2] for z in o]

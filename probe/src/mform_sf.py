"""One lean form for motion and materials (plane). solve(sc, h, off, old) as in the materials test's interface.
Every stuff: potential = sum over its outlines H_c x (motion of that outline, filled in by an average) + functions still on the outlines (quadratics of the lattice x shapes).
Outline motion: potential, speed and slopes of speed at nodes, one polynomial between two nodes (jets.py), shared by the stuffs on both sides; walls and rigid bodies carry their rigid numbers.
Two averages: weight 1/r^3 over the whole outline, and d^2/r^5 over the sides that face the point; the difference of the two counts as functions of its own.
Bodies that touch (rigid ones and walls too): potential and slopes agree at every shared point. The solve is corrected with the matrix itself; the energy found is summed again on finer points: warn."""
import math, os, numpy as np, scipy.linalg as sl
import geom, leanb as lb, unic as uk, unicf as uf
from numba import njit
from geom import cr, inpoly
from leanb import _pq, _tile_v
E_ = lambda k, d: type(d)(os.environ.get('UNI_'+k, d))
OPT = dict(dl=E_('DL', .25), deg=E_('DEG', 3), nk=E_('NK', 5), nq=E_('NQ', 12), reach=E_('REACH', 2.), pair=E_('PAIR', 2), lv=E_('LV', 6), small=E_('SMALL', .05), ridge=E_('RIDGE', 1e-13), tol=E_('TOL', 1e-3), fac=E_('FAC', 1.), thin=E_('THIN', 1), weak=E_('WEAK', 2.), nmin=E_('NMIN', 4), wq=E_('WQ', 1.), nlam=E_('NLAM', .25), D=E_('D', .12), bend=E_('BEND', .5), g=E_('G', 3.), cor=E_('COR', 2.), nf=E_('NF', 1), flat=E_('FLAT', 0), rows=E_('ROWS', 4), gr=E_('GR', .4), two=E_('TWO', 1), td=E_('TD', 3), win=E_('WIN', 0.), vb=E_('VB', 1), cg=E_('CG', 30), stop=E_('STOP', 1e-8), nkl=E_('NKL', 3), both=E_('BOTH', 1), chk=E_('CHK', 16), line=E_('LINE', .025))
import jets
class Source:
    """even source over a polygon, volume rate 1: speed, slopes, and outside the polygon the speed as an analytic function with two slopes"""
    def __init__(s, P): q = np.roll(P, -1, 0); s.A = .5*cr(P, q).sum(); s.z0 = P[:, 0]+1j*P[:, 1]; s.z1 = np.roll(s.z0, -1); d = s.z1-s.z0; s.a = np.conj(d)/d; s.b = np.conj(s.z0)-s.a*s.z0; s.d = d; s.f = 1/(2j*2*math.pi*s.A)
    def w(s, X, n=2):
        z = (X[:, 0]+1j*X[:, 1])[:, None]; u, v = 1/(z-s.z0), 1/(z-s.z1); lam = np.log(v/u*0+(z-s.z0)/(z-s.z1)); k = s.a*z+s.b; o = [s.f*(-s.a*s.d+k*lam).sum(1), s.f*(s.a*lam+k*(u-v)).sum(1)]
        if n > 1: o.append(s.f*(2*s.a*(u-v)-k*(u*u-v*v)).sum(1))
        return o
    def vel(s, X, inside): W, W1 = s.w(X, 1); i = inside/(2*s.A); return np.stack([W.real+i*X[:, 0], -W.imag+i*X[:, 1]]), np.stack([W1.real+i, -W1.imag, -W1.imag, -W1.real+i])
def polish(A, c, b, s):
    """corrects with the matrix itself; the factor with its small helper only guides. Stops when the energy won in a round is under OPT stop of the energy found; keeps what is still being won as a mark"""
    x = sl.cho_solve(c, b, check_finite=False); s.cg = getattr(s, 'cg', 0); s.left = getattr(s, 'left', 0.); e = np.maximum(abs((b*x).sum(0)), 1e-300)
    for it in range(OPT['cg']):
        r = b-A@x; z = sl.cho_solve(c, r, check_finite=False); g = abs((r*z).sum(0))/e; x += z; s.cg = max(s.cg, it+1)
        if g.max() < OPT['stop']: break
    if OPT['cg']: s.left = max(s.left, float(g.max()))
    return x
class Answer: warn = False; mark = 0.; F = None; W = 0.; P = None
def mulj(a, b): return geom.mul(a, b)
class Form:
    turn = False
    def __init__(s, sc, h, off):
        s.sc = sc; s.h = h; s.off = np.array(off, float); geom.TURN = 0.; s.G = G = geom.Geo(sc, 2*h); s.nb = nb = G.nb; s.mat = [sc['fluid']]+[b['mat'] for b in sc['bodies']]; s.giv = [None]+list(sc['given']); s.rigid = [m['mu'] is None for m in s.mat]; s.a = sc['a']; s.col = {}; s.N = 0; s.kind = []
        V = G.V; s.cen = [None]+[lb_cen(p) for p in G.B]
        for k in range(1, nb+1):
            if s.rigid[k]: s.new(('r', k), 4, -1)
        s.Q = {k: Source(G.B[k-1]) for k in range(1, nb+1) if not s.rigid[k] and (s.mat[k]['rate'] or s.mat[k]['lam'] is not None)}; s.ql = list(s.Q)
        for k in s.ql: s.new(('q', k), 1, -1)
        # who carries each edge: wall (chain), rigid body, or nothing (soft)
        s.own = {}; s.vown = {}; R = G.room; und = lambda a, b: (min(a, b), max(a, b)); edges = [e for e, x in G.side.items()]
        nx = {b: a for (a, b), x in G.side.items() if x in (-1, -2)}; first = {a: G.side[(nx[a], a)] for a in nx}      # room outline anticlockwise: a -> nx[a]; -1 wall, -2 open
        st = [a for a in nx if first[a] == -1 and first[{v: u for u, v in nx.items()}[a]] == -2] or [min(nx)]; s.chains = []
        for v in st:
            c = [v]; 
            while first[c[-1]] == -1:
                c.append(nx[c[-1]])
                if c[-1] == v: break
            s.chains.append(c)
        for i, c in enumerate(s.chains):
            for a, b in zip(c[:-1], c[1:]): s.own[und(a, b)] = ('w', i)
            for a in c: s.vown[a] = ('w', i)
            if i: s.new(('w', i), 1, -1)
        loops = list(s.chains); s.same = []
        for k in range(1, nb+1):
            if s.rigid[k]:
                E = {a: b for (a, b), x in G.side.items() if x == k}; v = min(E); c = [v, E[v]]
                while c[-1] != v: c.append(E[c[-1]])
                loops.append(c)
                for a, b in zip(c[:-1], c[1:]):
                    s.own.setdefault(und(a, b), ('r', k))
                for a in c[:-1]:
                    if a in s.vown: s.same.append((a, s.vown[a], ('r', k)))
                    else: s.vown[a] = ('r', k)
        # told points: outline points of walls and rigid bodies with minus the sources' Taylor polynomial
        s.tz = []; s.tc = []; s.told = {}; s.vtold = {}
        if s.ql:
            for i, c in enumerate(loops): s.tell(c, 1. if i < len(s.chains) else -1.)
        s.tz = np.array(s.tz, complex); s.tc = np.array(s.tc, complex).reshape(len(s.tz), max(len(s.ql), 1), 4) if s.ql else np.zeros((0, 1, 4), complex)
        s.runs(); s.reg = [None if s.rigid[r] else s.region(r) for r in range(nb+1)]
        s.Ls = [None if s.rigid[r] else lb.lengths(h, (s.mat[r]['k']+s.a*s.mat[r]['rho'])/s.mat[r]['mu']) for r in range(nb+1)]
    def new(s, key, n, kind):
        if key not in s.col: s.col[key] = s.N; s.N += n; s.kind += [kind]*n
        return s.col[key]
    def tell(s, c, side):
        """walk along a wall or a rigid outline, points so close that neighbours' polynomials agree"""
        V = s.G.V; x, w = np.polynomial.legendre.leggauss(12); x = (x+1)/2; w = w/2; psi = np.zeros(len(s.ql)); scale = [1/math.sqrt(4*math.pi*s.Q[k].A) for k in s.ql]
        def tay(p, out): return [np.array([z[0] for z in s.Q[k].w((p+1e-9*out)[None], 1)]+[0.]) for k in s.ql]
        for a, b in zip(c[:-1], c[1:]):
            p, q = V[a], V[b]; L = np.hypot(*(q-p)); t = (q-p)/L; out = side*np.array([t[1], -t[0]]); u = [0., 1.]; o = [0.]; T = {0.: tay(p+1e-9*(q-p), out), 1.: tay(q-1e-9*(q-p), out)}; todo = [1.]
            while todo:                                                        # halve until the two ends agree
                u0, u1 = o[-1], todo[-1]; dz = complex(*((u1-u0)*(q-p))); T0, T1 = T[u0], T[u1]; e = max(max(abs(A[0]+A[1]*dz-B[0]), abs(B[0]-B[1]*dz-A[0]))/z for A, B, z in zip(T0, T1, scale))
                if e > OPT['tol'] and abs(dz) > 1e-4*s.h or abs(dz) > s.h: m = .5*(u0+u1); T[m] = tay(p+m*(q-p), out); todo.append(m)
                else: o.append(todo.pop())
            ids = []
            for i, z in enumerate(o):
                if i:
                    y = p+(o[i-1]+x*(z-o[i-1]))[:, None]*(q-p)+1e-9*out
                    for j, k in enumerate(s.ql): W = s.Q[k].w(y, 1)[0]; psi[j] += L*(z-o[i-1])*float(w@(W.real*t[1]+W.imag*t[0]))      # slope of the source's stream function along t: ux ty - uy tx
                z_ = p+z*(q-p)
                if i in (0, len(o)-1) and (a, b)[i > 0] in s.vtold: ids.append(s.vtold[(a, b)[i > 0]]); continue
                ids.append(len(s.tz)); s.tz.append(complex(*z_)); s.tc.append([[-1j*psi[j], *[-v for v in T[z][j]]] for j in range(len(s.ql))])
                if i in (0, len(o)-1): s.vtold[(a, b)[i > 0]] = ids[-1]
            s.told[(a, b)] = (np.array(o), ids); s.told[(b, a)] = (1-np.array(o)[::-1], ids[::-1])
    def runs(s): jets.runs(s, OPT)
    def region(s, r):
        G = s.G; V = G.V; R = G.reg[r]; left = dict.fromkeys(range(len(R.E))); loops = []
        while left:
            k = next(iter(left)); L = []
            while k in left: del left[k]; L.append(tuple(int(x) for x in R.E[k])); k = R.nxt[k]
            loops.append(L)
        loops.sort(key=lambda L: -lb.area(V[[e[0] for e in L]])); g = type('Reg', (), {})(); g.poly = [V[[e[0] for e in L]] for L in loops]; g.flag = [np.array([x[0] in s.vown and len({s.own.get((min(y), max(y))) for y in G.side if x[0] in y}) > 1 or sum(x[0] in y for y in G.side) > 4 for x in L]) for L in loops]
        cur = []
        for L in loops:
            op = [G.side[e[::-1]] == -2 for e in L]; n = len(L)
            if not any(op): cur.append(L); continue
            for i in [i for i in range(n) if op[i]]:
                j = (i+1) % n; c = []
                while not op[j]: c.append(L[j]); j = (j+1) % n
                if c: cur.append(c)
        g.nc = len(cur); g.seg = np.array([[*V[a], *V[b]] for c in cur for a, b in c]); g.cur = np.array([i for i, c in enumerate(cur) for _ in c]); Pa, pc, pe, gp, gi, gc, tp, ti, tw = [], [], [], [0], [], [], [0], [], []; g.keys = {}; own_only = []
        def point(c, G_, T_):
            for key, w in G_: gi.append(g.keys.setdefault((c, key), len(g.keys))); gc.append(w)
            for t, w in T_: ti.append(t); tw.append(w)
            gp.append(len(gi)); tp.append(len(ti)); return len(gp)-2
        g.mono = []; g.nod = []; near = {}
        for c, L in enumerate(cur):
            os_ = {s.own.get((min(e), max(e))) for e in L}
            if len(os_) == 1 and None not in os_ and not s.ql: g.mono.append((c, next(iter(os_)))); continue
            g.mono.append(None)
            for a, b in L:
                o = s.own.get((min(a, b), max(a, b)))
                if o is None: u, H = s.pt[(a, b)]; ids = [point(c, [(k[:2] if k[0] in 'wr' else k, w) for k, w in h_], [(s.vtold[k[2]], w) for k, w in h_ if k[0] in 'wr' and s.ql]) for h_ in H]
                elif s.ql: u, T = s.told[(a, b)]; ids = [point(c, [(o, 1.)], [(t, 1.)]) for t in T]
                else: u = np.array([0., 1.]); ids = [point(c, [(o, 1.)], [])]*2
                if o is None: l_ = np.hypot(*(V[b]-V[a])); g.nod += [(V[a]+u[i]*(V[b]-V[a]), l_*min(u[i]-u[i-1], u[i+1]-u[i])) for i in range(1, len(u)-1)]
                if o is None and OPT['vb']: l_ = np.hypot(*(V[b]-V[a])); near.setdefault(a, []).append(l_*(u[1]-u[0])); near.setdefault(b, []).append(l_*(u[-1]-u[-2]))
                for i in range(len(u)-1): Pa.append([*(V[a]+u[i]*(V[b]-V[a])), *(V[a]+u[i+1]*(V[b]-V[a]))]); pc.append(c); pe.append((ids[i], ids[i+1]))
        g.nod += [(V[a], min(q)) for a, q in near.items()]
        I = lambda x: np.array(x, np.int64); g.tab = (np.array(Pa, float).reshape(-1, 4), I(pc), I(pe).reshape(-1, 2), I(gp), I(gi), np.array(gc, float), len(g.keys), I([k[0] for k in g.keys]), I(tp), I(ti), np.array(tw, float)); g.lo = np.floor((V.min(0)-s.off)/s.h).astype(int); return g
    def pol(s, X, c):
        """jets of the monomials about c up to the degree of a node"""
        d = OPT['deg']; z = .5*s.h; x, y = (X-c).T/z; o = []
        P = lambda t, n, k: np.zeros_like(t) if n < k else math.perm(n, k)*t**(n-k)/z**k
        for i in range(d+1):
            for j in range(d+1-i): o.append(np.stack([P(x, i, a)*P(y, j, b) for a, b in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))]))
        return np.stack(o, 2)
    def owner(s, o, X):
        """columns and jets of a wall's or rigid body's potential"""
        n = len(X); one = np.zeros((6, n, 1)); one[0] = 1
        if o[0] == 'w': return ([s.col[o]], one) if o[1] else ([], one[:, :, :0])
        x, y = (X-s.cen[o[1]]).T; J = np.zeros((6, n, 4)); J[0] = np.stack([y, -x, -.5*(x*x+y*y), 1+0*x], 1); J[1, :, 1] = -1; J[1, :, 2] = -x; J[2, :, 0] = 1; J[2, :, 2] = -y; J[3, :, 2] = J[5, :, 2] = -1; b = s.col[o]; return list(range(b, b+4)), J
    def cells(s, X, r):
        """(points, columns, v (2, n, m), e = exx - eyy, g = 2 exy, div or None)"""
        if s.turn and (len(s.ql) or any(M['lam'] is not None for M in s.mat[1:])): raise NotImplementedError('stretch in a body that changes volume')
        g = s.reg[r]; h = s.h; I = np.floor((X-s.off)/h).astype(int); M = s.mat[r]; bub = r > 0 and M['lam'] is not None; ns = len(s.ql)
        for grp in lb.groups(I):
            ij = I[grp[0]]
            for u in range(0, len(grp), 3000):
                p = grp[u:u+3000]; x = np.ascontiguousarray(X[p]); nk = OPT['nk']; H, S, B = uk.still(x, g.seg, g.cur, g.nc, nk, s.Ls[r], OPT['reach']*h, OPT['pair'], bub, h, min(nk, OPT['nkl'])); H = H.transpose(1, 2, 0); ix = []; J = []; pr = lambda K, Y: np.stack(list(mulj(K[:, :, None], Y)))
                tail = np.array([(a, b) for a in range(3) for b in range(3)]); key = lambda k, m: [s.new((k, r, m, int(ij[0]+a), int(ij[1]+b)), 1, (k, r, m)) for a, b in tail]
                for c, o in enumerate(g.mono):
                    if o: i_, Y = s.owner(o[1], x); ix += i_; J.append(pr(H[c], Y))
                if len(g.tab[0]):
                    K, D, iW = uk.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, ns)
                    if OPT['win']: S = np.concatenate([S]+[mulj(H[c], q).T[:, None] for c, q in jets.window(s, g, K, D, iW, x, OPT['win']*h)], 1)
                    for c, cols, Y in jets.gather(s, g, K, x): ix += cols; J.append(pr(H[c], Y))
                    if OPT['both']:                                            # the same numbers' functions filled in by the sides that face the point alone, less the first filling: still on the outline, and not blind to which side of a thin body they are on
                        for c, cols, Y in jets.gather(s, g, uf.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, 0)[0]-K, x): ix += [s.new(('f', c, i), 1, ('f',)) for i in cols]; J.append(pr(H[c], Y))
                    for (c, k), q in g.keys.items():
                        if k[0] not in 'wr': continue
                        Kq = K[:, q].T
                        i_, Y = s.owner(k, x)
                        if len(i_): ix += i_; J.append(pr(mulj(H[c], Kq), Y))
                for m in range(S.shape[1]): ix += key('z', m)
                J.append(uk.lattice(x, S, *(s.off+h*ij), h)); J = np.concatenate(J, 2); v = np.stack([J[2], -J[1]]); e = 2*J[4]; gg = J[5]-J[3]; dv = None; tn = J[5]+J[3] if s.turn else None    # tn: vx,y - vy,x, for stuffs that keep a stretch
                if ns:
                    U = [s.Q[k].vel(x, float(r == k)) for k in s.ql]; P = np.stack([sum(mulj(H[c], D[:, c, j].T) for c in range(g.nc)) if len(g.tab[0]) else np.zeros((6, len(x))) for j in range(ns)], 2); ix += [s.col[('q', k)] for k in s.ql]
                    v = np.concatenate([v, np.stack([u[0] for u in U], 2)+np.stack([P[2], -P[1]])], 2); W = np.stack([u[1] for u in U], 2); e = np.c_[e, W[0]-W[3]+2*P[4]]; gg = np.c_[gg, W[1]+W[2]+P[5]-P[3]]; dv = np.zeros_like(e); dv[:, -ns:] = W[0]+W[3]
                if bub:
                    Y = uk.lattice(x, B, *(s.off+h*ij), h); Z = 0*Y[0]
                    for d in (0, 1):
                        for m in range(B.shape[1]): ix += key('uv'[d], m)
                    v = np.concatenate([v, np.stack([Y[0], Z]), np.stack([Z, Y[0]])], 2); e = np.c_[e, Y[1], -Y[2]]; gg = np.c_[gg, Y[2], Y[1]]; dv = np.c_[dv, Y[1], Y[2]]
                ix = np.array(ix); q, iv = np.unique(ix, return_inverse=True)
                if len(q) < len(ix):                                           # columns that belong to one number are added up
                    w_ = np.argsort(iv, kind='stable'); b_ = np.flatnonzero(np.r_[True, np.diff(iv[w_]) > 0]); add_ = lambda A: np.add.reduceat(A[..., w_], b_, axis=-1); v = add_(v); e = add_(e); gg = add_(gg); tn = None if tn is None else add_(tn); dv = None if dv is None else add_(dv); ix = q
                s.tn = tn; yield p, ix, v, e, gg, dv
    def rig(s, X, k): y = X-s.cen[k]; v = np.zeros((2, len(X), 3)); v[0, :, 0] = 1; v[1, :, 1] = 1; v[0, :, 2] = -y[:, 1]; v[1, :, 2] = y[:, 0]; return s.col[('r', k)]+np.arange(3), v
    def solve(s, old=None):
        sc = s.sc; L = sc['loads']; m = len(L); a = s.a; nl = any(M['n'] != 1 for M in s.mat); F = {}; Rb = []; s.store = []; s.npt = 0; W0 = 0.; rw = {}; rr = {}; s.massr = {}
        lf = lambda l, Y: np.array(l['f0'])+(Y-np.array(l['c']))@np.array(l['A']).T
        def add(D, ix, f):
            for i, z in zip(ix, f): D[i] = D.get(i, 0.)+z
        loads = list(enumerate(L))+[(m, l) for l in sc['drive']]; K = np.zeros((4000, 4000))
        def put(ix, A):
            nonlocal K
            if s.N > len(K): Z = np.zeros((2*s.N,)*2); Z[:len(K), :len(K)] = K; K = Z
            K[np.ix_(ix, ix)] += A.T@A
        for r in range(s.nb+1):
            M = s.mat[r]; ar = a*M['rho'] if s.giv[r] is None else 0.
            if s.rigid[r]:
                X, W, _ = quad(type('o', (), dict(poly=[s.G.B[r-1]], flag=[np.zeros(len(s.G.B[r-1]), bool)])), s.off, s.h, s.h/4, 6, OPT['small'], 2.); ix, v = s.rig(X, r)
                if ar:
                    R_ = np.concatenate([v[0], v[1]])*np.sqrt(np.tile(W, 2)*ar)[:, None]; put(ix, R_); s.massr[r] = R_.T@R_
                    if old is not None: add(rw, ix, ar*np.einsum('dni,nd,n->i', v, old.flow(X)[-1], W))
                for c, l in loads:
                    if l.get('body') == r-1: add(F.setdefault(c, {}), ix, np.einsum('dni,nd,n->i', v, lf(l, X), W))
                continue
            g = s.reg[r]; X, W, _ = quad(g, s.off, s.h, min(s.Ls[r].min(), s.h/16) if len(s.Ls[r]) else s.h/16, OPT['nq'], OPT['small'], OPT['fac']); s.npt += len(W); w0 = old.flow(X)[-1] if (old is not None and ar) else None
            if M['lam'] is not None and r: W0 += M['lam']*M['rate']**2*s.Q[r].A
            for p, ix, v, e, gg, dv in s.cells(X, r):
                w = W[p]; mu = M['mu']; S = [e*np.sqrt(w)[:, None], gg*np.sqrt(w)[:, None]]
                if dv is not None and r and r in s.Q: S.append(dv*np.sqrt(w)[:, None])
                if nl and M['n'] != 1: s.store.append((ix, S, M, w))
                else: put(ix, np.concatenate(S)*math.sqrt(mu))
                if M['k']+ar: put(ix, np.concatenate([v[0], v[1]])*np.sqrt(np.tile(w, 2)*(M['k']+ar))[:, None])
                if M['lam'] is not None and r: put(ix, dv*np.sqrt(w*M['lam'])[:, None]); add(rr, ix, M['rate']*M['lam']*(dv.T@w))
                for c, l in loads:
                    if l.get('body') == r-1: add(F.setdefault(c, {}), ix, np.einsum('dni,nd,n->i', v, lf(l, X[p]), w))
                if w0 is not None: add(rw, ix, ar*np.einsum('dni,nd,n->i', v, w0[p], w))
        for c, l in enumerate(L):
            if 'side' in l:
                if s.ql: raise NotImplementedError('pressure on an open side beside a body that changes volume')
                R = s.G.room; i = l['side']; n = lambda p: int(np.hypot(*(s.G.V-p).T).argmin())
                for v, sg in ((n(R[i]), 1.), (n(R[(i+1) % len(R)]), -1.)):
                    o = s.vown[v]
                    if o[1]: add(F.setdefault(c, {}), [s.col[o]], [sg*l['p']])
        N = s.N; K = K if N <= len(K) else np.pad(K, (0, N-len(K))); K = K[:N, :N]; Fm = np.zeros((N, m+1)); vec = lambda D: (lambda z: (z.__setitem__(list(D), list(D.values())), z)[1])(np.zeros(N)) if D else np.zeros(N)
        for c, D in F.items(): Fm[:, c] = vec(D)
        rw, rr = vec(rw), vec(rr); Fm[:, m] += rw+rr; x0 = np.zeros(N); pres = []
        for k in s.ql:
            if s.mat[k]['lam'] is None: x0[s.col[('q', k)]] = s.mat[k]['rate']*s.Q[k].A; pres.append(s.col[('q', k)])
        for k in range(1, s.nb+1):
            if s.rigid[k] and s.giv[k] is not None: c = s.col[('r', k)]; x0[c:c+3] = s.giv[k]; pres += [c, c+1, c+2]
        fq = [s.col[('q', k)] for k in s.ql if s.col[('q', k)] not in pres]; ties = []
        if fq and not sc['open']:                                              # sealed room: changes of volume add to nothing
            ties.append({s.col[('q', k)]: 1. for k in s.ql})
        for a, o, k in s.same:
            (i1, J1), (i2, J2) = (s.owner(o_, s.G.V[a][None]) for o_ in (o, k))
            for q in range(3): ties.append({**{i: float(z)*s.h**(q > 0) for i, z in zip(i1, J1[q, 0])}, **{i: -float(z)*s.h**(q > 0) for i, z in zip(i2, J2[q, 0])}})
        tied = np.array(sorted({i for q in ties for i in q}-set(pres)), int); T = np.eye(N)
        if ties:                                                               # numbers that must agree: solved for once, so the matrix stays symmetric and positive
            C = np.zeros((len(ties), N))
            for i, q in enumerate(ties): C[i, list(q)] = list(q.values())
            U_, S_, Vt = np.linalg.svd(C[:, tied]); n_ = int((S_ > 1e-9*max(S_.max(initial=0), 1e-300)).sum()); b_ = -C@x0; y_ = Vt[:n_].T@((U_.T@b_)[:n_]/S_[:n_])
            if abs(C[:, tied]@y_-b_).max() > 1e-9*max(1., abs(x0).max()): raise ValueError('the told speeds pull touching bodies apart')
            x0[tied] = y_; T[np.ix_(tied, tied)] = 0; T[np.ix_(tied, tied[:len(tied)-n_])] = Vt[n_:].T; pres += tied[len(tied)-n_:].tolist()
        free = np.setdiff1d(np.arange(N), pres); last = np.zeros(m+1); last[m] = 1; kinds = {}; kd = np.array([kinds.setdefault(k, len(kinds)) for k in s.kind])
        def lin(K, F_, last):
            k = T.T@K@T if ties else K; b = F_-(K@x0)[:, None]*last; b = T.T@b if ties else b
            k = k[np.ix_(free, free)]; b = b[free]; d = np.diag(k).copy(); top = np.zeros(len(kinds)); np.maximum.at(top, kd[free], d); ok = d > 1e-22*d.max(); q = 1/np.sqrt(d[ok]); kf = kd[free][ok]; rg = OPT['ridge']*np.where(kf > 1, np.maximum(1, top[kf]*q**2), 1.); rg[kf == kinds.get(-1, -9)] = 0
            A = k[np.ix_(ok, ok)]*q*q[:, None]; c = sl.cho_factor(A+np.diag(rg), lower=True, check_finite=False); y = polish(A, c, b[ok]*q[:, None], s); z = np.zeros((N, b.shape[1])); z[free[ok]] = q[:, None]*y
            if ties: z = T@z
            return z+x0[:, None]*last
        s.it = 0
        if not s.store: Z = lin(K, Fm, last); Kt = K
        else:
            Z = np.zeros((N, m+1)); Kt = K
            for c in range(m+1):
                if c == m and not (abs(x0).any() or abs(Fm[:, m]).any()): continue
                z = None
                for it in range(60):
                    Kt = K.copy()
                    for ix, S, M, w in s.store:
                        G2 = 0. if z is None else sum((A@z[ix])**2 for A in S)/w; q = np.sqrt(M['mu']*(1+G2/M['g0']**2)**((M['n']-1)/2)*np.ones(len(w)))[:, None]
                        for A in S: B = A*q; Kt[np.ix_(ix, ix)] += B.T@B
                    zn = lin(Kt, Fm[:, [c]], last[[c]])[:, 0]; dz = 1 if z is None else math.sqrt(abs((zn-z)@(K+Kt)@(zn-z))/abs(zn@(K+Kt)@zn)); z = zn
                    if dz < 1e-5: break
                Z[:, c] = z; s.it = max(s.it, it)
        s.Z = Z; o = Answer(); o.form = s; s.again = s.reread(K) if OPT['chk'] and not nl else 0.; o.mark = max(s.again, s.left); o.warn = bool(s.left > 1e-4 or s.again > OPT['line']); o.flow = s.flow; o.P = Fm[:, :m].T@Z[:, :m]; z = Z[:, m]; o.W = float(z@(Kt@z)-z@rw-2*z@rr+W0); o.F = np.zeros((s.nb, 3)); q = Kt@z-Fm[:, m]
        for k in range(1, s.nb+1):
            if s.rigid[k] and s.giv[k] is not None: c = s.col[('r', k)]; o.F[k-1] = q[c:c+3]
        o.info = dict(unknowns=N, points=s.npt, stored=int(np.count_nonzero(K)+N)//2, told=len(s.tz), nodes=len(s.mas), own=6*len(s.mas)+s.extra, helpers=len(s.at), cg=s.cg, again=float('%.2g' % s.again), left=float('%.2g' % s.left)); return o
    def reread(s, K):
        """the energy of the flows found, summed again on finer points: the largest change over all mixtures of columns. A sum gone wrong shows here"""
        Z = s.Z; A = Z.T@(K@Z); B = np.zeros_like(A)
        for r in range(s.nb+1):
            M = s.mat[r]; ar = s.a*M['rho'] if s.giv[r] is None else 0.
            if s.rigid[r]: continue
            X, W, _ = quad(s.reg[r], s.off, s.h, min(s.Ls[r].min(), s.h/16) if len(s.Ls[r]) else s.h/16, OPT['chk'], OPT['small'], OPT['fac'])
            for p, ix, v, e, gg, dv in s.cells(X, r):
                k = ix < len(Z); w = W[p][:, None]; z = Z[ix[k]]; f = lambda a, c: (lambda q: q.T@(q*w*c))(a[:, k]@z)
                B += f(e, M['mu'])+f(gg, M['mu'])
                if dv is not None and r and r in s.Q: B += f(dv, M['mu']+(M['lam'] or 0.))
                if M['k']+ar: B += f(v[0], M['k']+ar)+f(v[1], M['k']+ar)
        for r in range(1, s.nb+1):                                             # a rigid body's own mass is summed exactly already
            if s.rigid[r] and s.giv[r] is None and s.a: c = s.col[('r', r)]; G = s.massr[r]; B += Z[c:c+3].T@G@Z[c:c+3]
        d = np.sqrt(np.maximum(np.diag(A), 1e-300)); i = np.flatnonzero(d > 1e-9*d.max(initial=0)); A = (A/d/d[:, None])[np.ix_(i, i)]; B = (B/d/d[:, None])[np.ix_(i, i)]; w, V = np.linalg.eigh(A); q = w > 1e-7; Q = V[:, q]/np.sqrt(w[q]); return float(abs(np.linalg.eigvalsh(Q.T@B@Q)-1).max(initial=0))
    def flow(s, Y):
        Y = np.asarray(Y, float); o = np.zeros((s.Z.shape[1], len(Y), 2)); R = s.G.where(Y); out = ~inpoly(Y, s.G.room)
        for i in s.sc['open']:
            a, b = s.G.room[i], np.roll(s.G.room, -1, 0)[i]; out &= segd(Y, a, b) > 1e-6
        for r in range(s.nb+1):
            j = np.flatnonzero((R == r) & ~out)
            if not len(j): continue
            if s.rigid[r]: ix, v = s.rig(Y[j], r); o[:, j] = np.einsum('dni,im->mnd', v, s.Z[ix]); continue
            for p, ix, v, _, _, _ in s.cells(Y[j], r): k = ix < len(s.Z); o[:, j[p]] = np.einsum('dni,im->mnd', v[:, :, k], s.Z[ix[k]], optimize=True)
        return o
def segd(X, a, b): t = np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1); return np.hypot(*(X-a-t[:, None]*(b-a)).T)
def lb_cen(P): q = np.roll(P, -1, 0); c = cr(P, q); return ((P+q)*c[:, None]).sum(0)/(3*c.sum())
def corners(g, h, small):
    """as in form B; a point where three stuffs meet counts as a corner; points that touch have distance to the next side, not zero"""
    V, lam = [], []; P = g.poly; S = [(a, b) for Q in P for a, b in zip(Q, np.roll(Q, -1, 0))]; A = np.array(S)
    for Q, fl in zip(P, g.flag):
        n = len(Q)
        for k in range(n):
            u, w = Q[k]-Q[k-1], Q[(k+1) % n]-Q[k]; lu, lw = np.hypot(*u), np.hypot(*w); tu = abs(math.atan2(u[0]*w[1]-u[1]*w[0], u@w)); V.append(Q[k])
            if tu < .3 and not fl[k]: lam.append(OPT['weak']*min(lu, lw)); continue
            a, b = A[:, 0], A[:, 1]; e = b-a; t = np.clip(((Q[k]-a)*e).sum(1)/(e*e).sum(1), 0, 1); d = np.hypot(*(Q[k]-a-t[:, None]*e).T); d = d[d > 1e-9]; lam.append(small*min(d.min(), h, lu, lw) if len(d) else small*min(h, lu, lw))
    for p, l in getattr(g, 'nod', []): V.append(p); lam.append(OPT['nlam']*l)          # the filling changes its slope at a node
    return np.array(V), np.array(lam)
@njit(cache=True)
def split(T0, V, lam, seg, sgn, lay, fac):
    """halve pieces until each is small against its distance to every corner, and thin against its distance to every wall plus the thinnest layer"""
    st = [T0[i].copy() for i in range(len(T0))]; out = []; tiny = 0
    while len(st):
        z = st.pop(); x0, x1, a, b, c, d = z[0], z[1], z[2], z[3], z[4], z[5]; xm = .5*(x0+x1); hy = (c+d*xm)-(a+b*xm); sx = (x1-x0)*math.sqrt(1+max(b*b, d*d)); sl = min(abs(b), abs(d)) if b*d > 0 else 0.; sy = hy/math.sqrt(1+sl*sl); wx = wy = 0.
        for i in range(len(V)):
            r = fac*max(_tile_v(x0, x1, a, b, c, d, V[i, 0], V[i, 1]), lam[i]); wx = max(wx, sx/r); wy = max(wy, sy/r)
        P = ((x0, a+b*x0), (x1, a+b*x1), (x0, c+d*x0), (x1, c+d*x1))
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; L = math.hypot(bx-ax, by-ay); nx, ny = -(by-ay)/L*sgn[e], (bx-ax)/L*sgn[e]; lo = 1e300; hi = -1e300; r = 1e300
            for x, y in P: q = (x-ax)*nx+(y-ay)*ny; lo = min(lo, q); hi = max(hi, q); r = min(r, _pq(x, y, ax, ay, bx, by))
            if hi <= 0: continue
            r = min(r, _tile_v(x0, x1, a, b, c, d, ax, ay), _tile_v(x0, x1, a, b, c, d, bx, by))
            if hi-lo > 3*lay+fac*r:
                k = (hi-lo)/(3*lay+fac*r); ex = abs((x1-x0)*(nx+.5*(b+d)*ny)); ey = abs(hy*ny)
                if ex > ey: wx = max(wx, k)
                else: wy = max(wy, k)
        if max(wx, wy) <= 1 or z[6] > 60: q = np.zeros(8); q[:6] = z[:6]; q[6] = wx; q[7] = wy; out.append(q); continue
        if wx > wy:
            for p, q in ((x0, xm), (xm, x1)): w = z.copy(); w[0] = p; w[1] = q; w[6] += 1; st.append(w)
        else: w = z.copy(); w[4] = .5*(a+c); w[5] = .5*(b+d); w[6] += 1; st.append(w); w = z.copy(); w[2] = .5*(a+c); w[3] = .5*(b+d); w[6] += 1; st.append(w)
    o = np.zeros((len(out), 8))
    for i in range(len(out)): o[i] = out[i]
    return o
def quad(g, off, h, lay, nq, small, fac):
    """points, weights, lattice cell of each"""
    P = g.poly; E = [(a, b) for Q in P for a, b in zip(Q, np.roll(Q, -1, 0))]; lo = np.min([p for Q in P for p in Q], 0); hi = np.max([p for Q in P for p in Q], 0); xs = [p[0] for Q in P for p in Q]; gx = [off[0]+h*i for i in range(math.floor((lo[0]-off[0])/h), math.ceil((hi[0]-off[0])/h)+1)]; gy = [off[1]+h*i for i in range(math.floor((lo[1]-off[1])/h), math.ceil((hi[1]-off[1])/h)+1)]; xs += [x for x in gx if lo[0] < x < hi[0]]; L = []
    for a, b in E:
        if a[0] > b[0]: a, b = b, a
        if b[0]-a[0] < 1e-13: continue
        s = (b[1]-a[1])/(b[0]-a[0]); L.append((a[0], b[0], a[1]-s*a[0], s))
        for y in gy:
            if min(a[1], b[1]) < y < max(a[1], b[1]): xs.append(a[0]+(y-a[1])/s)
    xs = np.array(sorted(xs)); xs = xs[np.r_[True, np.diff(xs) > 1e-12]]; L = np.array(L); T = []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        m = .5*(x0+x1); q = L[(L[:, 0] < m) & (L[:, 1] > m)]; y = q[:, 2]+q[:, 3]*m; o = np.argsort(y); q = q[o]; y = y[o]
        for i in range(0, len(q)-1, 2):
            c = [(y[i], q[i, 2], q[i, 3])]+[(g, g, 0.) for g in gy if y[i]+1e-12 < g < y[i+1]-1e-12]+[(y[i+1], q[i+1, 2], q[i+1, 3])]
            for u, w in zip(c[:-1], c[1:]):
                if w[0]-u[0] > 1e-13: T.append((x0, x1, u[1], u[2], w[1], w[2], 0.))
    V, lam = corners(g, h, small); seg = np.array([[*a, *b] for a, b in E]); T = split(np.array(T), V, lam, seg, np.ones(len(seg)), lay, fac); n = [np.clip(np.ceil(nq*1.763/np.arccosh(1+2/np.maximum(T[:, k]*OPT['wq'], 1e-9))), OPT['nmin'], nq).astype(int) if OPT['thin'] else np.full(len(T), nq) for k in (6, 7)]; o = []
    for nx, ny in {(int(a), int(b)) for a, b in zip(*n)}:                      # fewer points in pieces much smaller than they need to be: the same error
        t = T[(n[0] == nx) & (n[1] == ny)]; u, w = np.polynomial.legendre.leggauss(nx); v, z = np.polynomial.legendre.leggauss(ny); u = (u+1)/2; v = (v+1)/2; w = w/2; z = z/2
        x = t[:, 0, None]+(t[:, 1]-t[:, 0])[:, None]*u; a = t[:, 2, None]+t[:, 3, None]*x; b = t[:, 4, None]+t[:, 5, None]*x; o.append(np.stack([np.repeat(x[:, :, None], ny, 2), a[:, :, None]+(b-a)[:, :, None]*v, (t[:, 1]-t[:, 0])[:, None, None]*w[:, None]*z*(b-a)[:, :, None]], 3).reshape(-1, 3))
    o = np.concatenate(o); o = o[o[:, 2] > 0]; X = o[:, :2]; return X, o[:, 2], np.floor((X-off)/h).astype(int)
def solve(sc, h=1., off=(.37, .21), old=None): return Form(sc, h, off).solve(old)

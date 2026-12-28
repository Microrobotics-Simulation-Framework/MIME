"""One field on the outlines of a scene. Kinds: 'flow' (a potential, its curl, and the faces' own motion), 'plain' (one number a point: a value on faces, a kink across them).
'rest' functions (a vector, 0 on faces: change of volume inside a stuff) go to a flow in the stuffs whose laws ask for them.
Who holds a face is asked for each (face, field). hold: {('side', i) of the room or ('stuff', k): answer}
  'shared'  numbers on the outline, the same for both sides (default between stuffs)
  'free'    nothing held: the functions end there as they like (default for the room's sides named in ends)
  'still'   flow only: no motion (default for the room's other sides)
  'move'    flow only: the stuff moves in one piece, its three speeds are solved for; ('move', (vx, vy, w)): told
  ('one', name) one number for all faces of that name, solved for; ('one', name, value): told. plain only"""
import math, numpy as np
from . import fill as uk
from .kern import lengths, groups
from .opt import OPT
from .far import Source
from .outline import mul, inv, cen
und = lambda a, b: (min(a, b), max(a, b))
class Field:
    def __init__(s, name, kind, source=(), hold=None, where=None, net=None): s.name, s.kind, s.source, s.hold, s.where, s.net = name, kind, tuple(source), dict(hold or {}), where, net
class Bound:
    """a field bound to a scene: its numbers and functions. sp: numbering shared by all fields"""
    def __init__(s, F, sp, rest, net, scale):
        """rest: stuffs with rest functions; net: stuffs whose total volume may change; scale[r]: weight on the value over weight on slopes"""
        s.F, s.sp, s.G, s.h, s.off = F, sp, sp.G, sp.h, sp.off; G = s.G; s.nb = G.nb; s.flow = F.kind == 'flow'; s.rest = rest; s.live = [F.where is None or r in F.where for r in range(s.nb+1)]; s.cen = [None]+[cen(p) for p in G.B]; H = lambda r: F.hold.get(('stuff', r), 'shared') if r else 'shared'
        s.piece = [H(r) == 'move' or H(r)[0] in ('move', 'one') for r in range(s.nb+1)]; s.fix = {}
        for r in range(1, s.nb+1):
            if s.piece[r] and s.flow and s.live[r]:
                c = s.new(('r', r), 4, None)
                if H(r)[0] == 'move': s.fix.update({c+i: v for i, v in enumerate(H(r)[1])})
        # net change of volume: felt far off if some stuff keeps its volume, else carried by the rest functions next to it
        s.Q = {k: Source(G.B[k-1]) for k in net}; far = any(s.live[r] and not s.piece[r] and r not in rest for r in range(s.nb+1)); s.ql = list(net) if far else []; s.nl = [] if far else list(net)
        for k in net: s.new(('q', k), 1, None)
        s.holders(H); s.tz = []; s.tc = []; s.told = {}; s.vtold = {}
        if s.ql:
            for c, z in s.solid: s.tell(c, z)
        s.tz = np.array(s.tz, complex); s.tc = np.array(s.tc, complex).reshape(len(s.tz), max(len(s.ql), 1), 4) if s.ql else np.zeros((0, 1, 4), complex)
        s.runs(); s.has = [s.live[r] and not s.piece[r] for r in range(s.nb+1)]; s.reg = [s.region(r) if s.has[r] else None for r in range(s.nb+1)]; s.Ls = [lengths(s.h, scale[r]) if s.has[r] else None for r in range(s.nb+1)]
    def new(s, key, n, kind): return s.sp.new((s.F.name, *key), n, kind if kind is None else (s.F.name, *kind))
    def col(s, key): return s.sp.col[(s.F.name, *key)]
    def holders(s, H):
        """own[side], vown[point]: key of the holder; missing: shared. free: sides where nothing is held. solid: walks along held outlines"""
        G = s.G; nx = G.next; s.own = {}; s.vown = {}; s.free = set(); s.solid = []; ask = lambda a: s.F.hold.get(('side', G.rside[(a, nx[a])]), 'free' if G.rside[(a, nx[a])] in s.sp.ends else 'still' if s.flow else 'free'); how = {a: ask(a) for a in nx}; pv = {b: a for a, b in nx.items()}
        def put(D, k, v):
            if k in D and D[k] != v: raise NotImplementedError('two holders meet on one face or point')
            D[k] = v
        for a in nx:
            if how[a] == 'free': s.free.add(und(a, nx[a]))
        if s.flow:                                                             # each unbroken wall holds one number of the potential; the first is 0
            st = [a for a in nx if how[a] != 'free' and how[pv[a]] == 'free'] or [a for a in [min(nx)] if how[a] != 'free']
            for i, v in enumerate(st):
                c = [v]
                while how[c[-1]] != 'free':
                    c.append(nx[c[-1]])
                    if c[-1] == v: break
                for a, b in zip(c[:-1], c[1:]): s.own[und(a, b)] = ('w', i)
                for a in c: s.vown[a] = ('w', i)
                if i: s.new(('w', i), 1, None)
                s.solid.append((c, 1.))
        else:
            for a in nx:
                if how[a] == 'free': continue
                k = s.one(how[a]); put(s.own, und(a, nx[a]), k); put(s.vown, a, k); put(s.vown, nx[a], k)
        for r in range(1, s.nb+1):
            if not (s.piece[r] and s.live[r]): continue
            k = ('r', r) if s.flow else s.one(H(r)); L = G.loops[r][0]; c = [e[0] for e in L]+[L[0][0]]; s.solid.append((c, -1.))
            for a, b in zip(c[:-1], c[1:]):
                if s.flow and (und(a, b) in s.own or a in s.vown and s.vown[a] != k): raise NotImplementedError('two stuffs that move in one piece, or one and a wall, touch')
                put(s.own, und(a, b), k); put(s.vown, a, k)
    def one(s, h):
        k = ('g', h[1]); c = s.new(k, 1, None)
        if len(h) > 2: s.fix[c] = h[2]
        return k
    def tell(s, c, side):
        """walk along a held outline: minus the far sources' Taylor polynomials, points so close that neighbours agree"""
        V = s.G.V; x, w = np.polynomial.legendre.leggauss(12); x = (x+1)/2; w = w/2; psi = np.zeros(len(s.ql)); scale = [1/math.sqrt(4*math.pi*s.Q[k].A) for k in s.ql]
        def tay(p, out): return [np.array([z[0] for z in s.Q[k].w((p+1e-9*out)[None], 1)]+[0.]) for k in s.ql]
        for a, b in zip(c[:-1], c[1:]):
            p, q = V[a], V[b]; L = np.hypot(*(q-p)); t = (q-p)/L; out = side*np.array([t[1], -t[0]]); o = [0.]; T = {0.: tay(p+1e-9*(q-p), out), 1.: tay(q-1e-9*(q-p), out)}; todo = [1.]
            while todo:                                                        # halve until the two ends agree
                u0, u1 = o[-1], todo[-1]; dz = complex(*((u1-u0)*(q-p))); T0, T1 = T[u0], T[u1]; e = max(max(abs(A[0]+A[1]*dz-B[0]), abs(B[0]-B[1]*dz-A[0]))/z for A, B, z in zip(T0, T1, scale))
                if e > OPT['tol'] and abs(dz) > 1e-4*s.h or abs(dz) > s.h: m = .5*(u0+u1); T[m] = tay(p+m*(q-p), out); todo.append(m)
                else: o.append(todo.pop())
            ids = []
            for i, z in enumerate(o):
                if i:
                    y = p+(o[i-1]+x*(z-o[i-1]))[:, None]*(q-p)+1e-9*out
                    for j, k in enumerate(s.ql): W = s.Q[k].w(y, 1)[0]; psi[j] += L*(z-o[i-1])*float(w@(W.real*t[1]+W.imag*t[0]))
                z_ = p+z*(q-p)
                if i in (0, len(o)-1) and (a, b)[i > 0] in s.vtold: ids.append(s.vtold[(a, b)[i > 0]]); continue
                ids.append(len(s.tz)); s.tz.append(complex(*z_)); s.tc.append([[-1j*psi[j], *[-v for v in T[z][j]]] for j in range(len(s.ql))])
                if i in (0, len(o)-1): s.vtold[(a, b)[i > 0]] = ids[-1]
            s.told[(a, b)] = (np.array(o), ids); s.told[(b, a)] = (1-np.array(o)[::-1], ids[::-1])
    def runs(s):
        """shared outlines joined end to end; nodes at even arc length. s.pt[(a, b)] = points along the side: (place 0..1, list of (key, weight))"""
        G = s.G; V = G.V; soft = {}; s.at = {}; s.pt = {}; on = lambda x: x >= 0 and s.live[x]
        for (a, b), x in G.side.items():
            if a < b and (a, b) not in s.own and (a, b) not in s.free and (on(x) or on(G.side[(b, a)])): soft.setdefault(a, []).append(b); soft.setdefault(b, []).append(a)
        deg = {v: len(l) for v, l in soft.items()}; inner = lambda v: deg[v] == 2 and v not in s.vown; left = {und(a, b) for a in soft for b in soft[a]}; k = 0
        for v0 in sorted(soft, key=lambda v: (inner(v), v)):
            for b in soft[v0]:
                if und(v0, b) not in left: continue
                c = [v0]; v = b
                while True:
                    left.discard(und(c[-1], v)); p = c[-1]; c.append(v)
                    if not inner(v) or v == v0: break
                    v = [w for w in soft[v] if w != p][0]
                    if und(c[-1], v) not in left: break
                closed = c[0] == c[-1] and inner(v0); P = V[c]; l = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; L = l[-1]; n = max(3 if closed else 1, int(math.floor(L/(OPT['dl']*s.h)+.5))); d = L/n
                Y = np.arange(n+1)*d
                if not closed and OPT['lv']: z = d*.5**np.arange(OPT['lv'], 0, -1); Y = np.r_[0, z, Y[1:-1], L-z[::-1], L] if n > 1 else np.r_[0, z, L-z[-2::-1], L]; n = len(Y)-1      # closer and closer to a point where three stuffs meet
                def hat(u):
                    j = min(int(np.searchsorted(Y, u+1e-12*d, side='right'))-1, n-1); f = (u-Y[j])/(Y[j+1]-Y[j]); o = []
                    for i, w in ((j, 1-f), (j+1, f)):
                        if w < 1e-12: continue
                        if closed: key = ('n', k, i % n); s.at.setdefault(key, np.array([np.interp(Y[i % n], l, P[:, m]) for m in (0, 1)]))
                        elif i in (0, n): e = c[0 if i == 0 else -1]; key = s.vown.get(e, ('v', e)); s.at.setdefault(key, V[e]) if key[0] == 'v' else None; key = key if key[0] == 'v' else key+(e,)
                        else: key = ('n', k, i); s.at.setdefault(key, np.array([np.interp(Y[i], l, P[:, m]) for m in (0, 1)]))
                        o.append((key, w))
                    return o
                for i in range(len(c)-1):
                    y = Y[(Y > l[i]+1e-3*d) & (Y < l[i+1]-1e-3*d)]; y = np.r_[l[i], y, l[i+1]]; u = (y-l[i])/(l[i+1]-l[i]); H = [hat(z) for z in y]; s.pt[(c[i], c[i+1])] = (u, H); s.pt[(c[i+1], c[i])] = (1-u[::-1], H[::-1])
                k += 1
        s.npo = (OPT['deg']+1)*(OPT['deg']+2)//2
        for key in s.at: s.new(key, s.npo, ('node',))
    def region(s, r):
        """curves that stuff r sees, cut where nothing is held, and what each of their points carries"""
        G = s.G; V = G.V; loops = G.loops[r]; g = type('Reg', (), {})(); g.flag = [np.array([x[0] in s.vown and len({s.own.get(und(*y)) for y in G.touch[x[0]]}) > 1 or len(G.touch[x[0]]) > 4 for x in L]) for L in loops]; cur = []
        for L in loops:
            op = [und(*e) in s.free for e in L]; n = len(L)
            if not any(op): cur.append(L); continue
            for i in [i for i in range(n) if op[i]]:
                j = (i+1) % n; c = []
                while not op[j]: c.append(L[j]); j = (j+1) % n
                if c: cur.append(c)
        g.nc = len(cur); g.seg = np.array([[*V[a], *V[b]] for c in cur for a, b in c]).reshape(-1, 4); g.cur = np.array([i for i, c in enumerate(cur) for _ in c], int); Pa, pc, pe, gp, gi, gc, tp, ti, tw = [], [], [], [0], [], [], [0], [], []; g.keys = {}
        g.beside = [{G.side[e[::-1]] for e in c} for c in cur]
        def point(c, G_, T_):
            for key, w in G_: gi.append(g.keys.setdefault((c, key), len(g.keys))); gc.append(w)
            for t, w in T_: ti.append(t); tw.append(w)
            gp.append(len(gi)); tp.append(len(ti)); return len(gp)-2
        g.mono = []; g.nod = []
        for c, L in enumerate(cur):
            os_ = {s.own.get(und(*e)) for e in L}
            if len(os_) == 1 and None not in os_ and not s.ql: g.mono.append((c, next(iter(os_)))); continue
            g.mono.append(None)
            for a, b in L:
                o = s.own.get(und(a, b))
                if o is None: u, H = s.pt[(a, b)]; ids = [point(c, [(k[:2] if k[0] in 'wrg' else k, w) for k, w in h_], [(s.vtold[k[2]], w) for k, w in h_ if k[0] in 'wr' and s.ql]) for h_ in H]
                elif s.ql: u, T = s.told[(a, b)]; ids = [point(c, [(o, 1.)], [(t, 1.)]) for t in T]
                else: u = np.array([0., 1.]); ids = [point(c, [(o, 1.)], [])]*2
                if o is None: l_ = np.hypot(*(V[b]-V[a])); g.nod += [(V[a]+u[i]*(V[b]-V[a]), l_*min(u[i]-u[i-1], u[i+1]-u[i])) for i in range(1, len(u)-1)]
                for i in range(len(u)-1): Pa.append([*(V[a]+u[i]*(V[b]-V[a])), *(V[a]+u[i+1]*(V[b]-V[a]))]); pc.append(c); pe.append((ids[i], ids[i+1]))
        I = lambda x: np.array(x, np.int64); g.tab = (np.array(Pa, float).reshape(-1, 4), I(pc), I(pe).reshape(-1, 2), I(gp), I(gi), np.array(gc, float), len(g.keys), I([k[0] for k in g.keys]), I(tp), I(ti), np.array(tw, float)); return g
    def pol(s, X, c):
        """jets of the monomials about c up to the degree of a node"""
        d = OPT['deg']; z = .5*s.h; x, y = (X-c).T/z; o = []; P = lambda t, n, k: np.zeros_like(t) if n < k else math.perm(n, k)*t**(n-k)/z**k
        for i in range(d+1):
            for j in range(d+1-i): o.append(np.stack([P(x, i, a)*P(y, j, b) for a, b in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))]))
        return np.stack(o, 2)
    def owner(s, o, X):
        """columns and jets of a holder's numbers"""
        n = len(X); one = np.zeros((6, n, 1)); one[0] = 1
        if o[0] == 'g' or o[0] == 'w' and o[1]: return [s.col(o)], one
        if o[0] == 'w': return [], one[:, :, :0]
        x, y = (X-s.cen[o[1]]).T; J = np.zeros((6, n, 4)); J[0] = np.stack([y, -x, -.5*(x*x+y*y), 1+0*x], 1); J[1, :, 1] = -1; J[1, :, 2] = -x; J[2, :, 0] = 1; J[2, :, 2] = -y; J[3, :, 2] = J[5, :, 2] = -1; b = s.col(o); return list(range(b, b+4)), J
    def at_points(s, x, r, ij):
        """columns, values and slopes at points of one cell. flow: (2, n, m), (2, 2, n, m) with slope[i, j] = d v_i / d x_j; plain: (n, m), (2, n, m)"""
        if not s.live[r]: return None
        if s.piece[r]:
            if not s.flow: ix, J = s.owner(s.own[und(*s.G.loops[r][0][0])], x); return np.array(ix), J[0], J[1:3]
            y = x-s.cen[r]; v = np.zeros((2, len(x), 3)); v[0, :, 0] = 1; v[1, :, 1] = 1; v[0, :, 2] = -y[:, 1]; v[1, :, 2] = y[:, 0]; D = np.zeros((2, 2, len(x), 3)); D[0, 1, :, 2] = -1; D[1, 0, :, 2] = 1; return s.col(('r', r))+np.arange(3), v, D
        g = s.reg[r]; h = s.h; bub = s.flow and r in s.rest; ns = len(s.ql); ix = []; J = []; org = s.off+h*ij; tail = [(a, b) for a in range(3) for b in range(3)]; key = lambda k, m: [s.new((k, r, m, int(ij[0]+a), int(ij[1]+b)), 1, (k, r, m)) for a, b in tail]; pr = lambda K, Y: np.stack(list(mul(K[:, :, None], Y)))
        if g.nc: H, S, B = uk.still(x, g.seg, g.cur, g.nc, OPT['nk'], s.Ls[r], OPT['reach']*h, OPT['pair'], bub or not s.flow, h); H = H.transpose(1, 2, 0)
        else: H = np.zeros((0, 6, len(x))); S = B = np.zeros((len(x), 1, 6)); S[:, 0, 0] = 1         # no face in sight: the plain lattice
        if not s.flow:
            S = B
            if g.nc: q = inv(H.sum(0)); H = np.stack([mul(a, q) for a in H])                       # shares add to one: an even field stays even
        T = None
        for c, o in enumerate(g.mono):
            if o: i_, Y = s.owner(o[1], x); ix += i_; J.append(pr(H[c], Y))
        if len(g.tab[0]):
            K, T = uk.fill(x, g.nc, *g.tab[:9], *g.tab[9:], s.tz, s.tc, ns)
            for (c, k), q in g.keys.items():
                Kq = K[:, q].T
                if k[0] in 'wrg': i_, Y = s.owner(k, x)
                else: b = s.col(k); i_, Y = list(range(b, b+s.npo)), s.pol(x, s.at[k])
                if len(i_): ix += i_; J.append(pr(mul(H[c], Kq), Y))
        for m in range(S.shape[1]): ix += key('z', m)
        J.append(uk.lattice(x, S, *org, h)); J = np.concatenate(J, 2)
        if not s.flow: v, D = J[0], J[1:3]
        else:
            v = np.stack([J[2], -J[1]]); D = np.stack([np.stack([J[4], J[5]]), np.stack([-J[3], -J[4]])])
            for k in s.ql+s.nl:                                                # total volume of stuff k
                ix.append(s.col(('q', k))); u, W = s.far(k, x, r, H, T) if s.ql else s.near(k, x, r, H); v = np.concatenate([v, u[:, :, None]], 2); D = np.concatenate([D, W[..., None]], 3)
            if bub:
                Y = uk.lattice(x, B, *org, h); Z = 0*Y[0]
                for d in (0, 1):
                    for m in range(B.shape[1]): ix += key('uv'[d], m)
                v = np.concatenate([v, np.stack([Y[0], Z]), np.stack([Z, Y[0]])], 2); Z = 0*Y[1:3]; D = np.concatenate([D, np.stack([Y[1:3], Z]), np.stack([Z, Y[1:3]])], 3)
        ix = np.array(ix); q, iv = np.unique(ix, return_inverse=True)
        if len(q) < len(ix): M = np.zeros((len(ix), len(q))); M[np.arange(len(ix)), iv] = 1; v = v@M; D = D@M; ix = q
        return ix, v, D
    def far(s, k, x, r, H, T):
        """volume rate 1 in stuff k: an even source, its speed on held outlines taken back by the told points"""
        j = s.ql.index(k); u, W = s.Q[k].vel(x, float(r == k)); P = sum(mul(H[c], T[:, c, j].T) for c in range(len(H))) if T is not None else np.zeros((6, len(x)))
        return u+np.stack([P[2], -P[1]]), W.reshape(2, 2, -1)+np.stack([np.stack([P[4], P[5]]), np.stack([-P[3], -P[4]])])
    def near(s, k, x, r, H):
        """volume rate 1 in stuff k: its faces move straight outwards, and the stuffs beside it give way"""
        g = s.reg[r]; y = (x-s.cen[k]).T/(2*s.Q[k].A); h = np.zeros((6, len(x)))
        for c, z in enumerate(g.beside):
            if r == k or z == {k}: h = h+H[c]
            elif k in z: raise NotImplementedError('total volume change of a stuff that touches others')
        return h[0]*y, y[:, None]*h[1:3][None]+np.eye(2)[:, :, None]*h[0]/(2*s.Q[k].A)

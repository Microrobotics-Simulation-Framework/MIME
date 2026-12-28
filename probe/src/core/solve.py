"""scene -> numbers -> points -> sums -> solve -> reading. Knows fields, holders, rows and named quantities; no material, no physics.
scene: dict(room, ends (room sides where nothing is held), polys (stuffs 1..), laws (a list for each stuff, 0 first), fields, rate = 1 / step, cases = number of load cases, faces = [(face, stuff to stand in, laws)])
face: ('side', i) of the room or ('stuff', k)"""
import math, numpy as np, scipy.linalg as sl
from .opt import OPT
from .outline import Geo, inpoly, segd
from .field import Bound
from .kern import groups
from .points import quad
from .law import At, LOSS
class Space:
    def __init__(s, sc, h=1., off=(.37, .21), foot=None):
        s.sc = sc; s.h = h; s.off = np.array(off, float); s.col = {}; s.wide = {}; s.N = 0; s.kind = []; s.ends = set(sc.get('ends', ())); s.G = Geo(sc['room'], sc['polys']); s.nb = s.G.nb; s.laws = [list(l) for l in sc['laws']]; s.rate = sc.get('rate', 0.); s.foot = foot or (lambda X, r: X); s.F = {}
        for f in sc['fields']:
            on = [r for r in range(s.nb+1) if f.where is None or r in f.where]; rest = {r for r in on if any(l.wants().get(f.name) == 'rest' for l in s.laws[r])}; H = lambda r: f.hold.get(('stuff', r), 'shared'); loose = lambda r: H(r) == 'shared'
            rest = {r for r in rest if loose(r)}; net = [r for r in on if r and loose(r) and (r in rest or f.net and any(f.net in l.names for l in s.laws[r]))]; sums = [[sum(x) for x in zip((0., 0.), *[l.scale(s.rate).get(f.name, (0., 0.)) for l in L])] for L in s.laws]
            s.F[f.name] = Bound(f, s, rest, net, [a/b if b else 0. for a, b in sums])
    def new(s, key, n, kind):
        if key not in s.col: s.col[key] = s.N; s.wide[s.N] = n; s.N += n; s.kind += [kind]*n
        return s.col[key]
    # ---- points
    def points(s, r):
        """points and weights of stuff r; few where no field has functions of its own. None if nothing lives there"""
        B = [b for b in s.F.values() if b.has[r]]; g = type('o', (), {})(); V = s.G.V; g.poly = [V[[e[0] for e in L]] for L in s.G.loops[r]]; g.flag = [np.zeros(len(p), bool) for p in g.poly]; g.nod = []
        if not B: X, W, _ = quad(g, s.off, s.h, s.h/4, 6, OPT['small'], 2.); return X, W
        for b in B: g.flag = [a | c for a, c in zip(g.flag, b.reg[r].flag)]; g.nod += [n for n in b.reg[r].nod if not any(n[1] == m[1] and (n[0] == m[0]).all() for m in g.nod)] if g.nod else b.reg[r].nod
        X, W, _ = quad(g, s.off, s.h, min([s.h/16]+[b.Ls[r].min() for b in B if len(b.Ls[r])]), OPT['nq'], OPT['small'], OPT['fac']); return X, W
    def face(s, face, r):
        """points just inside stuff r on a face, weights (lengths) and the normal out of r"""
        V = s.G.V; x, w = np.polynomial.legendre.leggauss(OPT['nq']); x = (x+1)/2; w = w/2; o = []
        for (a, b), k in s.G.side.items():
            if k != r or not (face[0] == 'side' and s.G.rside.get((a, b)) == face[1] or face[0] == 'stuff' and s.G.side[(b, a)] == face[1]): continue
            cut = {0., 1., .5, *(.5**j for j in range(2, 24)), *(1-.5**j for j in range(2, 24))}; L = np.hypot(*(V[b]-V[a])); t = (V[b]-V[a])/L; n = np.array([t[1], -t[0]]); m = max(1, int(4*L/s.h)); cut |= {i/m for i in range(m+1)}
            for j in (0, 1):                                                   # where it crosses cells
                if abs(V[b][j]-V[a][j]) > 1e-12: u = (V[[a, b], j]-s.off[j])/s.h; cut |= {float((i-u[0])/(u[1]-u[0])) for i in range(math.ceil(u.min()), math.floor(u.max())+1)}
            for f in s.F.values():
                if (a, b) in getattr(f, 'pt', {}): cut |= {float(u) for u in f.pt[(a, b)][0]}
            cut = sorted(cut); cut = [c for c, d in zip(cut, [-1.]+cut[:-1]) if c-d > 1e-12]
            for p, q in zip(cut[:-1], cut[1:]): u = p+(q-p)*x; o.append(np.column_stack([V[a]+u[:, None]*(V[b]-V[a])-OPT['eps']*s.h*n, w*(q-p)*L, np.tile(n, (len(u), 1))]))
        o = np.concatenate(o); return o[:, :2], o[:, 2], o[:, 3:]
    def cells(s, X, r, names=None, beyond=None):
        """groups of points in one cell: (indices, {field: (columns, values, slopes)}). beyond: for faces, the stuff across; fields that do not live in r are read there"""
        I = np.floor((X-s.off)/s.h).astype(int)
        for grp in groups(I):
            for u in range(0, len(grp), 3000):
                p = grp[u:u+3000]; x = np.ascontiguousarray(X[p]); B = {}
                for f, b in s.F.items():
                    if names is None or f in names:
                        v = b.at_points(x, r if b.live[r] or beyond is None else beyond, I[grp[0]])
                        if v is not None: B[f] = v
                yield p, B
    # ---- sums
    def batches(s, old):
        for r in range(s.nb+1):
            if not s.laws[r]: continue
            X, W = s.points(r); s.npt += len(W)
            for p, B in s.cells(X, r): yield s.laws[r], At(s, r, X[p], W[p], B, old)
        for face, r, laws in s.sc.get('faces', ()):
            X, W, n = s.face(face, r); k = face[1] if face[0] == 'stuff' else None
            for p, B in s.cells(X, r, None, k): q = At(s, r, X[p], W[p], B, old, n[p]); yield laws, q
    def gather(s, laws, q, F, T, put=None, keep=None):
        """one group of points: named quantities first, then rows. F[case], last = the run; T: pulls and squares of targets, a law each"""
        m = s.m; q.sum = {}; by = {}
        for l in laws:
            for k, v in l.gives(q).items(): D = q.sum if l.case is None else by.setdefault(l.case, {}); D[k] = D.get(k, 0.)+v
        if q.lossy:
            v = 0.
            for l in laws:
                if l.role == 'dissipation':
                    R = l.rows(q); y = [s.at(a, q)-(0. if a.to is None else a.to) for a in R]; f = 1. if l.again is None or q.z is None else l.again(y); v = v+sum(a.w*f*b*b for a, b in zip(R, y))
            q.sum[LOSS] = q.sum.get(LOSS, 0.)+v
        for c, D in [(m, q.sum), *by.items()]:
            for f, (ix, v, _) in q.B.items():
                for k in s.F[f].F.source:
                    if k in D: d = D[k]*np.ones(v.shape[:-1]); np.add.at(F[c], ix, np.einsum('dni,dn,n->i', v, d, q.w) if v.ndim == 3 else v.T@(d*q.w))
        for f, b in s.F.items():                                               # total volume told: the amount given in the stuff
            if q.n is None and b.flow and q.r in b.Q and q.r not in b.rest: s.x0[b.col(('q', q.r))] += float((q.read(b.F.net)*np.ones(len(q.w)))@q.w)
        lin = []
        for l in laws:
            R = l.rows(q)
            if not R: continue
            if put is not None:
                if l.again is None: lin += R
                else: keep.append((l, R, q))
            t = T.setdefault(l, [np.zeros(len(F[m])), 0.])
            for a in R:
                if a.to is None: continue
                y = a.w*q.w*a.to; t[1] += float(np.sum(y*a.to))
                for f, A in a.A.items(): np.add.at(t[0], q.B[f][0], A.T@(y*np.ones(len(q.w))))
        if lin: put(*s.stack(lin, q))
    def at(s, a, q): return sum(A@q.z[q.B[f][0]] if q.z is not None else np.zeros(len(q.w)) for f, A in a.A.items())
    def stack(s, R, q, f=1.):
        """rows of one group as one matrix over all fields' columns"""
        names = [f_ for f_ in q.B if any(f_ in a.A for a in R)]; at = np.cumsum([0]+[len(q.B[n][0]) for n in names]); M = np.zeros((len(R)*len(q.w), at[-1])); u = len(q.w)
        for i, a in enumerate(R):
            z = np.sqrt(a.w*q.w*f)
            for n, c in zip(names, at):
                if n in a.A: M[i*u:(i+1)*u, c:c+len(q.B[n][0])] = a.A[n]*(z[:, None] if np.ndim(z) else z)
        k = abs(M).max(1) > 0; return np.concatenate([q.B[n][0] for n in names]), M[k]
    # ---- solve
    def build(s, old=None, split=False):
        s.m = s.sc.get('cases', 0); s.npt = 0; s.K = np.zeros((4000, 4000)); big = 40000; s.x0 = np.zeros(big); F = np.zeros((s.m+1, big)); T = {}; s.curved = []; s.live = []; live = [any(l.live for l in L) for L in s.laws]
        s.taps = [any(b.live[r] and LOSS in b.F.source for b in s.F.values()) for r in range(s.nb+1)]
        def put(ix, A):
            if s.N > len(s.K): Z = np.zeros((int(1.5*s.N),)*2); Z[:len(s.K), :len(s.K)] = s.K; s.K = Z
            s.K[np.ix_(ix, ix)] += A.T@A
        F1 = np.zeros((s.m+1, big)); T1 = {}; x1 = np.zeros(big)
        for laws, q in s.batches(old):
            q.lossy = q.n is None and s.taps[q.r]; q.z = None
            if q.lossy or any(l.live for l in laws): s.live.append((laws, q)); x, s.x0 = s.x0, x1; s.gather(laws, q, F1, T1, put, s.curved); s.x0 = x
            else: s.gather(laws, q, F, T, put, s.curved)
        if s.N > big: raise MemoryError('too many numbers')
        N = s.N; s.K = s.K[:N, :N]; s.F0 = F[:, :N].T.copy(); s.T0 = {l: (t[:N].copy(), c) for l, (t, c) in T.items()}; s.x0 = s.x0[:N]; return s
    def right(s, z):
        """right sides, told numbers and target sums at the present answer z (only groups that read the answer are done again)"""
        N = s.N; F = np.zeros((s.m+1, N)); T = {}; x, s.x0 = s.x0, np.zeros(N)
        for laws, q in s.live: q.z = z; q.tmp = {k: v for k, v in q.tmp.items() if k[0] == 'old'}; s.gather(laws, q, F, T)
        x1, s.x0 = s.x0, x; F = s.F0+F.T; x0 = s.x0+x1; o = {}
        for D in (s.T0, T):
            for l, (t, c) in D.items(): a = o.get(l, (0., 0.)); o[l] = (a[0]+t, a[1]+c)
        F[:, s.m] += sum((t for t, _ in o.values()), np.zeros(N)); return F, x0, o
    def told(s, x0):
        """columns with told values, and sealed rooms: total changes of volume add to nothing"""
        pres = []; ties = []
        for b in s.F.values():
            for c, v in b.fix.items(): x0[c] = v; pres.append(c)
            if not b.ql: continue
            q = {k: b.col(('q', k)) for k in b.ql}; pres += [q[k] for k in b.ql if k not in b.rest]; fq = [q[k] for k in b.ql if k in b.rest]
            if fq and not b.free: x0[fq[0]] = -sum(x0[c] for c in q.values()); pres.append(fq[0]); ties.append((fq[0], fq[1:]))
            elif not fq and not b.free and abs(sum(x0[c] for c in q.values())) > 1e-9*max(abs(x0[c]) for c in q.values()): raise ValueError('sealed room and a told net change of volume')
        return x0, pres, ties
    def factor(s, K):
        """free numbers, scaled; a ridge for near-repeats, none on single numbers of holders"""
        full = K; N = s.N; _, pres, ties = s.told(np.zeros(N)); free = np.setdiff1d(np.arange(N), pres); T = None
        if any(o for _, o in ties):
            T = np.eye(N)
            for t, o in ties: T[t, o] = -1
            K = T.T@K@T
        names = {}; kd = np.array([-1 if k is None else names.setdefault(k, len(names)) for k in s.kind]); node = np.array([k is not None and k[1] == 'node' for k in s.kind]); d = np.diag(K)[free].copy(); ok = d > 1e-22*d.max(); i = free[ok]; q = 1/np.sqrt(d[ok]); top = np.zeros(len(names)+1); np.maximum.at(top, kd[i], d[ok]); rg = OPT['ridge']*np.where(node[i], 1., np.maximum(1, top[kd[i]]*q**2)); rg[kd[i] < 0] = 0; s.helper = np.zeros(N); s.helper[i] = rg
        A = K[np.ix_(i, i)]*q*q[:, None]; c = sl.cho_factor(A+np.diag(rg), lower=True, check_finite=False)
        def go(F, x0, last):
            b = F-(full@x0)[:, None]*last; b = T.T@b if T is not None else b; z = np.zeros((N, b.shape[1])); z[i] = q[:, None]*sl.cho_solve(c, b[i]*q[:, None], check_finite=False); z = T@z if T is not None else z; return z+x0[:, None]*last
        return go
    def moved(s, z, y):
        """change of the answer, each field in its own energy, the largest"""
        o = 0.; name = np.array([n for n, w in zip([k[0] for k in s.col], s.wide.values()) for _ in range(w)])
        for f in s.F: i = np.flatnonzero(name == f); K = s.K[np.ix_(i, i)]; d = (z-y)[i]; o = max(o, math.sqrt(max(d@(K@d), 0.)/max(z[i]@(K@z[i]), 1e-300)))
        return o
    def weigh(s, z):
        """matrix with the weights that depend on the answer, at answer z"""
        K = s.K.copy()
        for l, R, q in s.curved: q.z = z; f = l.again([s.at(a, q) for a in R]); ix, A = s.stack(R, q, f); K[np.ix_(ix, ix)] += A.T@A
        return K
    def solve(s, old=None):
        s.build(old); s.left = 1e300; N, m = s.N, s.m; s.loops = 0; last = np.zeros(m+1); last[m] = 1
        if not s.curved:
            s.now = s.K; go = s.factor(s.K); F, x0, T = s.right(None); x0 = s.told(x0)[0]; Z = go(F, x0, last)
            for s.loops in range(1, 61 if s.live else 1):                      # quantities that read the answer: again until nothing moves
                F, x0, T = s.right(Z[:, m]); x0 = s.told(x0)[0]; z = go(F[:, [m]], x0, last[[m]])[:, 0]; e = s.moved(z, Z[:, m]); Z[:, m] = z; best, s.left = s.left, e
                if e < 1e-13 or e < 1e-9 and e > .5*best: break                # the floor of the sums
        else:
            Z = np.zeros((N, m+1)); F, x0, T = s.right(None); x0 = s.told(x0)[0]
            for c in range(m+1):
                if c == m and not s.live and not (abs(x0).any() or abs(F[:, m]).any()): s.now = s.K; continue
                z = None
                for it in range(60):
                    if c == m and s.live: F, x0, T = s.right(z); x0 = s.told(x0)[0]
                    s.now = s.weigh(z); zn = s.factor(s.now)(F[:, [c]], x0, last[[c]])[:, 0]; dz = 1 if z is None else math.sqrt(abs((zn-z)@(s.K+s.now)@(zn-z))/abs(zn@(s.K+s.now)@zn)); z = zn
                    if dz < 1e-5: break
                Z[:, c] = z; s.loops = max(s.loops, it)
        s.x0now = x0; return Answer(s, Z, F, T)
    def count(s, b, Z, most=200):
        """iterative solve of the last equations for right sides b (a column each): the square of the error in energy against the direct answers Z, as a share of the work, after every step"""
        from .steps import Sweep
        pres = s.told(np.zeros(s.N))[1]; free = np.setdiff1d(np.arange(s.N), pres); w = Sweep(s, s.now, free, s.helper[free]); return [w.steps(b[free, j], Z[free, j], most) for j in range(b.shape[1])]
class Answer:
    """memory: {(stuff, name): function of place} of numbers that a stuff stores and no field carries"""
    def __init__(o, s, Z, F, T): o.sp, o.Z, o.F, o.T, o.memory = s, Z, F, T, {}; o.pull = s.now@Z[:, -1]-F[:, -1]       # pull on told numbers
    def value(o, f, X, r=None, what='value'):
        """a field at any points: (cases + 1, points[, 2[, 2]]). r: stand in this stuff (for points on a face); else by place; 0 outside the room"""
        s = o.sp; X = np.asarray(X, float); b = s.F[f]; tail = ((2,) if b.flow else ())+((2,) if what == 'slope' else ()); y = np.zeros((o.Z.shape[1], len(X), *tail))
        if r is None:
            R = s.G.where(X); out = ~inpoly(X, s.G.room)
            for i in s.ends: a, c = s.G.room[i], np.roll(s.G.room, -1, 0)[i]; out &= segd(X, a, c) > 1e-6
        else: R = np.full(len(X), r); out = np.zeros(len(X), bool)
        for k in range(s.nb+1):
            j = np.flatnonzero((R == k) & ~out)
            if not len(j) or not b.live[k]: continue
            for p, B in s.cells(X[j], k, (f,)):
                ix, v, D = B[f]; i = ix < len(o.Z); A = v if what == 'value' else D; y[:, j[p]] = np.moveaxis(A[..., i]@o.Z[ix[i]], -1, 0) if A.ndim == 2 else np.moveaxis(A[..., i]@o.Z[ix[i]], (-1, -2), (0, 1))
        return y
    def recall(o, f, X, r, what):
        y = o.value(f, X, None, what)[-1]; return np.moveaxis(y, 0, -1) if y.ndim > 1 else y
    def rows(o, law):
        """the matrix of one law alone (energy books)"""
        s = o.sp; K = np.zeros((s.N, s.N))
        for laws, q in s.batches(None):
            if law in laws:
                q.z = o.Z[:, -1]; R = law.rows(q)
                if R: ix, A = s.stack(R, q, 1. if law.again is None else law.again([s.at(a, q) for a in R])); K[np.ix_(ix, ix)] += A.T@A
        return K

"""The outline's motion from few numbers. Node = potential, two slopes, three second slopes (6). Between two nodes one polynomial Pi(xi along the chord, eta across)
= quintic + cubic x eta + linear x eta^2 / 2 that has both nodes' jets. Helper points along the outline carry Pi's own cubic there; the 1/r^3 average of r6uni does the rest."""
import math, numpy as np
from numba import njit
MON = [(i, j) for i in range(4) for j in range(4-i)]                          # as Form.pol: x^i y^j
def shape():
    """coefficients of xi^p, eta^q from the 12 numbers (psi, a, b, aa, ab, bb at xi = 0; the same at xi = 1)"""
    C = np.zeros((6, 3, 12)); V5 = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 0], [1]*6, [0, 1, 2, 3, 4, 5], [0, 0, 2, 6, 12, 20]], float); C[:, 0][:, [0, 1, 3, 6, 7, 9]] = np.linalg.inv(V5)
    V3 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [1]*4, [0, 1, 2, 3]], float); C[:4, 1][:, [2, 4, 8, 10]] = np.linalg.inv(V3); C[0, 2, 5] = .5; C[1, 2, 5] = -.5; C[1, 2, 11] = .5; return C
SH = shape()
def turn(e, c, z):
    """jets in x, y (scaled by z) -> jets in chord frame (scaled by c)"""
    ex, ey = e; nx, ny = -ey, ex; a, b = c/z, (c/z)**2; T = np.zeros((6, 6)); T[0, 0] = 1; T[1, 1:3] = a*ex, a*ey; T[2, 1:3] = a*nx, a*ny; T[3, 3:] = b*ex*ex, 2*b*ex*ey, b*ey*ey; T[4, 3:] = b*ex*nx, b*(ex*ny+ey*nx), b*ey*ny; T[5, 3:] = b*nx*nx, 2*b*nx*ny, b*ny*ny; return T
def cubic(e, c, z, xi, eta, td=3):
    """12 numbers -> Pi's Taylor cubic at (xi, eta) as coefficients of Form.pol's monomials"""
    ex, ey = e; nx, ny = -ey, ex; o = np.zeros((10, 12)); r = z/c
    for a in range(4):
        for b in range(min(3, td+1-a)):
            d = np.zeros(12)
            for p in range(a, 6):
                for q in range(b, 3): d = d+math.comb(p, a)*math.comb(q, b)*xi**(p-a)*eta**(q-b)*SH[p, q]
            for i in range(a+1):                                               # (r (ex X + ey Y))^a (r (nx X + ny Y))^b
                for j in range(b+1): o[MON.index((i+j, a+b-i-j))] += r**(a+b)*math.comb(a, i)*ex**i*ey**(a-i)*math.comb(b, j)*nx**j*ny**(b-j)*d
    return o
def place(P, l, s0, s1, D, bend):
    """places of nodes in (s0, s1]: where the outline leaves the chord by more than the slope bend, seen from either end, split at its farthest point"""
    at = lambda s: np.array([np.interp(s, l, P[:, m]) for m in (0, 1)]); a, b = at(s0), at(s1); c = np.hypot(*(b-a)); i = np.flatnonzero((l > s0+1e-9) & (l < s1-1e-9))
    if len(i):
        t = np.clip(((P[i]-a)@(b-a))/max(c*c, 1e-30), 0, 1); d = np.hypot(*(P[i]-a-t[:, None]*(b-a)).T); k = int(np.argmax(d-1e-9*np.arange(len(d))))
        r = np.minimum(np.hypot(*(P[i]-a).T), np.hypot(*(P[i]-b).T))
        if c < 1e-12 or (d/np.maximum(r, 1e-30)).max() > bend: return place(P, l, s0, l[i[k]], D, bend)+place(P, l, l[i[k]], s1, D, bend)
    return [s1]
def grade(P, l, Y, D, g, closed, cor):
    """a stretch beside a corner is shorter, none longer than about g times its neighbour (a thin tip thus gets nodes at its own scale) or than about D"""
    Y = list(Y); pos = lambda s: np.array([np.interp(s, l, P[:, m]) for m in (0, 1)]); go = g > 0
    if cor:                                                                    # next to a vertex that turns by th: no stretch longer than about D / (1 + cor th)
        e = np.diff(P, axis=0); e = np.r_[e, e[:1]] if closed else e; th = np.abs(np.arctan2(e[:-1, 0]*e[1:, 1]-e[:-1, 1]*e[1:, 0], (e[:-1]*e[1:]).sum(1))); tn = {round(x, 9): v for x, v in zip(l[1:], th)}
        if closed: tn[0.] = th[-1]
        else: tn[0.] = tn[round(l[-1], 9)] = math.pi/2                         # a point where three stuffs meet counts as a right-angled corner
        lim = [D/(1+cor*tn.get(round(s, 9), 0.)) for s in Y]; o = []
        for i in range(len(Y)-1):
            u, w = Y[i], Y[i+1]; a, b = lim[i], lim[i+1]; o.append(u); n = int(math.floor((w-u)/max(a, b)+.5))
            if n > 1: o += [.5*(u+w)] if w-u < 2.5*max(a, b) else [y for y, c in ((u+a, a), (w-b, b)) if c < .999*D]
        Y = o+[Y[-1]]
    while go:
        go = False; n = len(Y)-1; X = [pos(s) for s in Y]; C = [np.hypot(*(X[i+1]-X[i])) for i in range(n)]
        for i in sorted(range(n), key=lambda i: C[i]):
            for d in (-1, 1):
                k = i+d
                if closed: k %= n
                if not 0 <= k < n or k == i or C[k] <= 1.5*g*C[i]: continue
                a = (g*C[i]/C[k] if C[k] > 3*g*C[i] else .5)*(Y[k+1]-Y[k]); Y.insert(k+1, Y[k]+a if d > 0 else Y[k+1]-a); go = True; break
            if go: break
    o = Y[:1]
    for u, w in zip(Y[:-1], Y[1:]): n = max(1, int(math.floor((w-u)/D+.5))); o += list(np.linspace(u, w, n+1)[1:])
    return o
def shift(t):
    """jet of a quadratic carried from a point to another one t away (scaled)"""
    a, b = t; return np.array([[1, a, b, a*a/2, a*b, b*b/2], [0, 1, 0, a, b, 0], [0, 0, 1, 0, a, b], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1.]])
def tied(K, X, node, closed, z):
    """the same functions in a basis without loss of digits: a node's numbers count from the quadratic of the nearest node placed before it (farthest places first)"""
    n = len(K)-1; todo = list(range(n)) if closed else list(range(1, n)); done = [todo.pop(0)] if closed else [0, n]; o = {i: node(K[i], X[i]) for i in done}
    while todo:
        d = [min((np.hypot(*(X[i]-X[j])), j) for j in done) for i in todo]; k = max(range(len(todo)), key=lambda k: d[k][0]); i = todo.pop(k); j = d[k][1]; c, J = o[j]; own, I = node(K[i], X[i]); o[i] = (list(c)+list(own), np.c_[shift((X[i]-X[j])/z)@J, I]); done.append(i)
    if closed: o[n] = o[0]
    return [(K[i], *o[i]) for i in range(n+1)]
def runs(s, O):
    """soft outlines joined end to end, nodes, helper points. s.pt[(a, b)] = points along the edge (place 0..1, [(key, 1)]); s.map[key] = [(columns, 10 x columns)]"""
    G = s.G; V = G.V; soft = {}; s.at = {}; s.pt = {}; s.mas = {}; s.map = {}; s.extra = 0; z = .5*s.h; s.npo = 10
    for (a, b), x in G.side.items():
        if a < b and x != -2 and G.side[(b, a)] != -2 and (a, b) not in s.own: soft.setdefault(a, []).append(b); soft.setdefault(b, []).append(a)
    deg = {v: len(q) for v, q in soft.items()}; inner = lambda v: deg[v] == 2 and v not in s.vown; left = {(min(a, b), max(a, b)) for a in soft for b in soft[a]}; k = 0
    def node(key, X):
        """columns and 6 x columns: the scaled jet of a node"""
        if key[0] in 'wr':
            c, Y = s.owner(key[:2], X[None]); J = Y[:, 0]*np.array([1, z, z, z*z, z*z, z*z])[:, None]; c = list(c)
            if s.ql:
                for j, q in enumerate(s.ql): c0, c1, c2, _ = s.tc[s.vtold[key[2]], j]; c.append(s.col[('q', q)]); J = np.c_[J, [c0.imag, z*c1.imag, z*c1.real, z*z*c2.imag, z*z*c2.real, -z*z*c2.imag]]
            return c, J
        if key not in s.mas: s.mas[key] = X; s.new(key, 6, 0)
        return list(range(s.col[key], s.col[key]+6)), np.eye(6)
    for v0 in sorted(soft, key=lambda v: (inner(v), v)):
        for b in soft[v0]:
            if (min(v0, b), max(v0, b)) not in left: continue
            c = [v0]; v = b
            while True:
                left.discard((min(c[-1], v), max(c[-1], v))); p = c[-1]; c.append(v)
                if not inner(v) or v == v0: break
                v = [w for w in soft[v] if w != p][0]
                if (min(c[-1], v), max(c[-1], v)) not in left: break
            closed = c[0] == c[-1] and inner(v0); P = V[c]; l = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; L = l[-1]; Y = grade(P, l, [0.]+place(P, l, 0., L, O['D']*s.h, O['bend']), O['D']*s.h, O['g'], closed, O['cor']); Y[-1] = L
            if not closed:
                q = [O['gr']**i for i in range(int(O['rows']), 0, -1)]
                if len(Y) == 2: Y = [0.]+[.5*L*x for x in q]+[.5*L]+[L-.5*L*x for x in q[::-1]]+[L]
                else: Y = [0.]+[Y[1]*x for x in q]+Y[1:-1]+[L-(L-Y[-2])*x for x in q[::-1]]+[L]
            Y = np.array(Y); n = len(Y)-1; X = np.stack([np.interp(Y, l, P[:, m]) for m in (0, 1)], 1); N = []
            for i in range(n+1):
                if closed: key = ('n', k, i % n)
                elif i in (0, n): e = c[0 if i == 0 else -1]; key = s.vown.get(e, ('v', e)); key = key if key[0] == 'v' else key+(e,)
                else: key = ('n', k, i)
                N.append(key)
            N = tied(N, X, node, closed, z)
            NL, NR = list(N), list(N); turn_ = np.zeros(n+1)                        # start and end of a stretch: at a corner or a meeting point the second slopes differ from side to side
            if O['two']:
                e_ = np.diff(P, axis=0); e_ = np.r_[e_, e_[:1]] if closed else e_; th = np.abs(np.arctan2(e_[:-1, 0]*e_[1:, 1]-e_[:-1, 1]*e_[1:, 0], (e_[:-1]*e_[1:]).sum(1)))
                for v_, q_ in zip(l[1:], th): j = int(np.argmin(abs(Y-v_))); turn_[j] = max(turn_[j], q_*(abs(Y[j]-v_) < 1e-9))
                if closed: turn_[0] = turn_[n]
                own3 = lambda i, w: (lambda r: (r[0], list(r[1])+list(range(s.new(('c', k, i, w), 3, 0), s.col[('c', k, i, w)]+3)), np.c_[r[2], np.eye(6)[:, 3:]]))(N[i]); s.extra += 0
                for i in range(n+1):
                    if not closed and i in (0, n): (NL if i == 0 else NR)[i] = own3(i, 0); s.extra += 3
                    elif turn_[i] > .3 and not (closed and i == 0): NL[i] = own3(i, 1); s.extra += 3
                if closed: NL[0] = NL[n]; NR[0] = NR[n]
            H = {}                                                             # helper points: every vertex, and between them so that a stretch has at least nf parts
            for i in range(n):
                y = np.r_[Y[i], l[(l > Y[i]+1e-9) & (l < Y[i+1]-1e-9)], Y[i+1]]; w = min(O['D']*s.h, Y[i+1]-Y[i])/O['nf']; y = np.concatenate([np.linspace(a_, b_, max(1, int(math.ceil((b_-a_)/w-1e-6)))+1)[:-1] for a_, b_ in zip(y[:-1], y[1:])]+[[Y[i+1]]])
                d = X[i+1]-X[i]; C = np.hypot(*d); e = d/C; T = turn(e, C, z); A_, B_ = NL[i], NR[i+1]; cols = list(A_[1])+list(B_[1]); B = np.zeros((12, len(cols))); B[:6, :len(A_[1])] = T@A_[2]; B[6:, len(A_[1]):] = T@B_[2]
                split = lambda j: O['two'] and (turn_[j] > .3 or not closed and j in (0, n))
                for u in y:
                    x = np.array([np.interp(u, l, P[:, m]) for m in (0, 1)]); q = (x-X[i])/C; j = i if u == Y[i] else i+1 if u == Y[i+1] else -1; side = 0 if j < 0 or not split(j) else 1 if j == i else -1; f = .5 if j >= 0 and not side and (closed or 0 < u < L) else 1.; u_ = (0. if closed and u == L else float(u), side)
                    if O['flat']:                                              # control: flat steps between the nodes' own quadratics
                        v_ = (u-Y[i])/(Y[i+1]-Y[i]); w_ = v_*v_*(3-2*v_); M = np.zeros((10, len(cols)))
                        for g_, m_, x_ in ((1-w_, 0, X[i]), (w_, 1, X[i+1])):
                            t = (x-x_)/z; S = np.zeros((10, 6)); mm = MON.index; S[mm((0, 0))] = 1, t[0], t[1], t[0]**2/2, t[0]*t[1], t[1]**2/2; S[mm((1, 0))] = 0, 1, 0, t[0], t[1], 0; S[mm((0, 1))] = 0, 0, 1, 0, t[0], t[1]; S[mm((2, 0)), 3] = .5; S[mm((1, 1)), 4] = 1; S[mm((0, 2)), 5] = .5; r = (A_, B_)[m_]; o = 0 if m_ == 0 else len(A_[1]); M[:, o:o+len(r[1])] += g_*S@r[2]
                    else: M = cubic(e, C, z, q@e, q@[-e[1], e[0]], int(O['td']))@B
                    q_, iv = np.unique(cols, return_inverse=True); M_ = np.zeros((10, len(q_))); np.add.at(M_.T, iv, M.T); H.setdefault(u_, (x, []))[1].append((q_.tolist(), f*M_))
            us = np.array(sorted({u for u, _ in H})); wrap = lambda u: 0. if closed and abs(u-L) < 1e-9 else u
            def key_of(u, side):
                u = float(us[np.argmin(abs(us-wrap(u)))]); r = next(((u, w) for w in (side, 0) if (u, w) in H)); key = ('h', k, *r)
                if key not in s.at: s.at[key], s.map[key] = H[r]
                return [(key, 1.)]
            ua = np.r_[us, L] if closed else us
            for i in range(len(c)-1):
                y = np.r_[l[i], ua[(ua > l[i]+1e-9) & (ua < l[i+1]-1e-9)], l[i+1]]; u = (y-l[i])/(l[i+1]-l[i]); h = [key_of(q_, 1 if m_ == 0 else -1) for m_, q_ in enumerate(y)]; s.pt[(c[i], c[i+1])] = (u, h); s.pt[(c[i+1], c[i])] = (1-u[::-1], h[::-1])
            k += 1
@njit(cache=True)
def spread(x, K, q, at, z, M, ix, m):
    """sum over helper points of (share K) x (cubic about the point) x (coefficients M: 10 x columns), with slopes: (6, points, m)"""
    n = len(x); o = np.zeros((6, n, m)); p = np.zeros((6, 10)); Y = np.zeros((6, 10)); X = np.zeros((3, 4)); T = np.zeros((3, 4)); nc = M.shape[2]; R = np.zeros(nc)
    for i in range(n):
        for h in range(len(q)):
            k0, k1, k2, k3, k4, k5 = K[i, q[h]]
            if k0 == 0 and k1 == 0 and k2 == 0 and k3 == 0 and k4 == 0 and k5 == 0: continue
            for t, A in (((x[i, 0]-at[h, 0])/z, X), ((x[i, 1]-at[h, 1])/z, T)):
                A[0, 0] = 1.; A[0, 1] = t; A[0, 2] = t*t; A[0, 3] = t*t*t; A[1, 1] = 1/z; A[1, 2] = 2*t/z; A[1, 3] = 3*t*t/z; A[2, 2] = 2/z**2; A[2, 3] = 6*t/z**2
            c = 0
            for a in range(4):
                for b in range(4-a):
                    f = X[0, a]*T[0, b]; fx = X[1, a]*T[0, b]; fy = X[0, a]*T[1, b]
                    Y[0, c] = k0*f; Y[1, c] = k1*f+k0*fx; Y[2, c] = k2*f+k0*fy; Y[3, c] = k3*f+2*k1*fx+k0*X[2, a]*T[0, b]; Y[4, c] = k4*f+k1*fy+k2*fx+k0*X[1, a]*T[1, b]; Y[5, c] = k5*f+2*k2*fy+k0*X[0, a]*T[2, b]; c += 1
            for d in range(6):
                R[:] = 0.
                for c in range(10):
                    v = Y[d, c]
                    for l in range(nc): R[l] += v*M[h, c, l]
                for l in range(nc):
                    if ix[h, l] >= 0: o[d, i, ix[h, l]] += R[l]
    return o
def gather(s, g, K, x):
    """for each outline curve: columns of the nodes and the jets of their functions at points x"""
    if not hasattr(g, 'spr'):
        out = {}
        for (c, k), q in g.keys.items():
            if k[0] in 'wr': continue
            idx, o = out.setdefault(c, ({}, []))
            for cols, M in s.map[k]: o.append((q, s.at[k], M, [idx.setdefault(j, len(idx)) for j in cols]))
        g.spr = []
        for c, (idx, o) in out.items():
            w = max(len(e[3]) for e in o); M = np.zeros((len(o), 10, w)); I = -np.ones((len(o), w), np.int64)
            for h, e in enumerate(o): M[h, :, :len(e[3])] = e[2]; I[h, :len(e[3])] = e[3]
            g.spr.append((c, list(idx), np.array([e[0] for e in o]), np.array([e[1] for e in o], float), M, I))
    for c, cols, q, at, M, I in g.spr: yield c, cols, spread(x, K, q, at, .5*s.h, M, I, len(cols)).copy()
def mul(a, B):
    a = a[:, :, None]; return np.stack([a[0]*B[0], a[0]*B[1]+a[1]*B[0], a[0]*B[2]+a[2]*B[0], a[0]*B[3]+2*a[1]*B[1]+a[3]*B[0], a[0]*B[4]+a[1]*B[2]+a[2]*B[1]+a[4]*B[0], a[0]*B[5]+2*a[2]*B[2]+a[5]*B[0]])
def window(s, g, K, D, iW, x, R):
    """the average only over helper points within R, the lattice's own functions taking part with weight (distance / R)^2 : changes K, D in place, gives (curve, share of the lattice)"""
    o = {}
    for (c, k), q in g.keys.items():
        if k[0] in 'wr': continue
        y = (x-s.at[k])/R; t = np.maximum(1-(y*y).sum(1), 0); a, b = y.T; f = np.stack([t**3, -6*a*t*t/R, -6*b*t*t/R, (24*a*a*t-6*t*t)/R**2, 24*a*b*t/R**2, (24*b*b*t-6*t*t)/R**2]); z = one(K[:, q].T, f); K[:, q] = z.T; o.setdefault(c, []).append(q)
    for c, qs in o.items():
        al = [q for (c_, k), q in g.keys.items() if c_ == c]; e = 2*iW[:, c].T/R**2; den = e+K[:, al].sum(1).T; i = 1/den[0]; v = np.stack([i, -i*i*den[1], -i*i*den[2], -i*i*den[3]+2*i**3*den[1]**2, -i*i*den[4]+2*i**3*den[1]*den[2], -i*i*den[5]+2*i**3*den[2]**2])
        for q in al: K[:, q] = one(K[:, q].T, v).T
        for j in range(D.shape[2]): D[:, c, j] = one(D[:, c, j].T, v).T
        yield c, one(e, v)
def one(a, b): return np.stack([a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[2]*b[0], a[0]*b[3]+2*a[1]*b[1]+a[3]*b[0], a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0], a[0]*b[5]+2*a[2]*b[2]+a[5]*b[0]])

"""The outline's motion from few numbers. Node = potential, two slopes, three second slopes (6). Between two nodes one polynomial Pi(xi along the chord, eta across)
= quintic + cubic x eta + linear x eta^2 / 2 that has both nodes' jets. Helper points along the outline carry Pi's own cubic there; the 1/r^3 average of r6uni does the rest."""
import math, numpy as np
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
def runs(s, O):
    """soft outlines joined end to end, nodes, helper points. s.pt[(a, b)] = points along the edge (place 0..1, [(key, 1)]); s.map[key] = [(columns, 10 x columns)]"""
    G = s.G; V = G.V; soft = {}; s.at = {}; s.pt = {}; s.mas = {}; s.map = {}; z = .5*s.h; s.npo = 10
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
                N.append((key, *node(key, X[i])))
            H = {}                                                             # helper points: every vertex, and between them so that a stretch has at least nf parts
            for i in range(n):
                y = np.r_[Y[i], l[(l > Y[i]+1e-9) & (l < Y[i+1]-1e-9)], Y[i+1]]; w = min(O['D']*s.h, Y[i+1]-Y[i])/O['nf']; y = np.concatenate([np.linspace(a_, b_, max(1, int(math.ceil((b_-a_)/w-1e-6)))+1)[:-1] for a_, b_ in zip(y[:-1], y[1:])]+[[Y[i+1]]])
                d = X[i+1]-X[i]; C = np.hypot(*d); e = d/C; T = turn(e, C, z); cols = N[i][1]+N[i+1][1]; B = np.zeros((12, len(cols))); B[:6, :len(N[i][1])] = T@N[i][2]; B[6:, len(N[i][1]):] = T@N[i+1][2]
                for u in y:
                    x = np.array([np.interp(u, l, P[:, m]) for m in (0, 1)]); q = (x-X[i])/C; end = u == Y[i] or u == Y[i+1]; f = .5 if end and (closed or 0 < u < L) else 1.; u_ = 0. if closed and u == L else float(u)
                    if O['flat']:                                              # control: flat steps between the nodes' own quadratics
                        v_ = (u-Y[i])/(Y[i+1]-Y[i]); w_ = v_*v_*(3-2*v_); M = np.zeros((10, len(cols)))
                        for g_, m_, x_ in ((1-w_, 0, X[i]), (w_, 1, X[i+1])):
                            t = (x-x_)/z; S = np.zeros((10, 6)); mm = MON.index; S[mm((0, 0))] = 1, t[0], t[1], t[0]**2/2, t[0]*t[1], t[1]**2/2; S[mm((1, 0))] = 0, 1, 0, t[0], t[1], 0; S[mm((0, 1))] = 0, 0, 1, 0, t[0], t[1]; S[mm((2, 0)), 3] = .5; S[mm((1, 1)), 4] = 1; S[mm((0, 2)), 5] = .5; r = N[i+m_]; o = 0 if m_ == 0 else len(N[i][1]); M[:, o:o+len(r[1])] += g_*S@r[2]
                    else: M = cubic(e, C, z, q@e, q@[-e[1], e[0]], int(O['td']))@B
                    q_, iv = np.unique(cols, return_inverse=True); M_ = np.zeros((10, len(q_))); np.add.at(M_.T, iv, M.T); H.setdefault(u_, (x, []))[1].append((q_.tolist(), f*M_))
            us = sorted(H)
            def key_of(u, a=None):
                u = 0. if closed and abs(u-L) < 1e-12 else u; j = min(range(len(us)), key=lambda j: abs(us[j]-u)); u = us[j]
                if not closed and j in (0, len(us)-1): r = N[0 if j == 0 else -1][0]
                else: r = ('h', k, j)
                if r[0] not in 'wr' and r not in s.at:
                    s.at[r] = H[u][0]
                    if r[0] == 'v': s.map[r] = [(N[0 if j == 0 else -1][1], np.eye(10)[:, [MON.index(m_) for m_ in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))]]*[1, 1, 1, .5, 1, .5])]
                    else: s.map[r] = H[u][1]
                return [(r, 1.)]
            ua = np.array(us+[L] if closed else us)
            for i in range(len(c)-1):
                y = np.r_[l[i], ua[(ua > l[i]+1e-9) & (ua < l[i+1]-1e-9)], l[i+1]]; u = (y-l[i])/(l[i+1]-l[i]); h = [key_of(q_) for q_ in y]; s.pt[(c[i], c[i+1])] = (u, h); s.pt[(c[i+1], c[i])] = (1-u[::-1], h[::-1])
            k += 1
def gather(s, g, K, x):
    """for each outline curve: columns of the nodes and the jets of their functions at points x"""
    out = {}
    for (c, k), q in g.keys.items():
        if k[0] in 'wr': continue
        Kq = K[:, q].T; Y = s.pol(x, s.at[k]); Y = mul(Kq, Y); idx, o = out.setdefault(c, ({}, []))
        for cols, M in s.map[k]: o.append(([idx.setdefault(j, len(idx)) for j in cols], Y@M))
    for c, (idx, o) in out.items():
        Z = np.zeros((6, len(x), len(idx)))
        for p, Y in o: Z[:, :, p] += Y                                        # columns differ within one entry
        yield c, list(idx), Z
def mul(a, B):
    a = a[:, :, None]; return np.stack([a[0]*B[0], a[0]*B[1]+a[1]*B[0], a[0]*B[2]+a[2]*B[0], a[0]*B[3]+2*a[1]*B[1]+a[3]*B[0], a[0]*B[4]+a[1]*B[2]+a[2]*B[1]+a[4]*B[0], a[0]*B[5]+2*a[2]*B[2]+a[5]*B[0]])

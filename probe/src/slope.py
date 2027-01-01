"""slope.py: an add-on after the freeze; it only reads the frozen files. The EXACT slope of a told run (rigid bodies, plain rule): the chain rule through cuts, points, weights, matrices, both passes of stage 1 and the core, carried forward beside the run.
How: everything that hangs on the places is done once more in complex numbers, places = v + i 1e-30 v', so imaginary parts are slopes along v'. The rate inside stage 1 (there the frozen program uses the imaginary part) is written out: what is fixed to a body moves as -(its speed) . grad.
What does not move with v': which cell is cut by which, how often a cell is halved. A slope of the program where none of that changes."""
import inspect, json, sys, time, numpy as np, scipy.sparse as sp
from numba import njit
import table as tb, way as wy, cut as ct, form as fm, step as st, march
EP = wy.EPSI; im = lambda a: np.asarray(a).imag/EP
# ---- the frozen cutter in complex numbers: the same text, decisions by real parts
def _again(f, name, swaps, env):
    s = inspect.getsource(f); s = s.replace('def '+f.__name__+'(', 'def '+name+'(').replace('cache=True', '')
    for a, b, n in swaps: assert s.count(a) == n, (name, a, s.count(a)); s = s.replace(a, b)
    exec(s, env); return env[name]
_E = dict(np=np, njit=njit, MV=ct.MV, _bins=ct._bins)
_E['_half'] = _again(ct._half, '_half', [('(sp > 0 and sq < 0) or (sp < 0 and sq > 0)', '(sp.real > 0 and sq.real < 0) or (sp.real < 0 and sq.real > 0)', 1), ('if sp >= 0', 'if sp.real >= 0', 1)], _E)
_E['_area'] = _again(ct._area, '_area', [('s = 0.', 's = 0j', 1)], _E)
_cut = _again(ct._cut, '_cutc', [('P[p, :n, %d].min()' % a, 'P[p, :n, %d].real.min()' % a, 1) for a in (0, 1)]+[('P[p, :n, %d].max()' % a, 'P[p, :n, %d].real.max()' % a, 1) for a in (0, 1)]+[('hull[:, %d].min()' % a, 'hull[:, %d].real.min()' % a, 1) for a in (0, 1)]+[('hull[:, %d].max()' % a, 'hull[:, %d].real.max()' % a, 1) for a in (0, 1)]+[('_bins(S,', '_bins(S.real,', 1), ('MV, 2))', 'MV, 2), np.complex128)', 3), ('np.empty((MV+4, 2))', 'np.empty((MV+4, 2), np.complex128)', 2),
    ('if (b[0]-a[0])*(P[p, q, 1]-a[1])-(b[1]-a[1])*(P[p, q, 0]-a[0]) >', 'if ((b[0]-a[0])*(P[p, q, 1]-a[1])-(b[1]-a[1])*(P[p, q, 0]-a[0])).real >', 1), ('if (b[0]-a[0])*(A[q, 1]-a[1])-(b[1]-a[1])*(A[q, 0]-a[0]) <', 'if ((b[0]-a[0])*(A[q, 1]-a[1])-(b[1]-a[1])*(A[q, 0]-a[0])).real <', 1), ('_area(C, c) > tiny', '_area(C, c).real > tiny', 1), ('_area(A, m) <= tiny', '_area(A, m).real <= tiny', 1), ('_area(A, m) > tiny', '_area(A, m).real > tiny', 1)], _E)
@njit
def _ang(y, x): return complex(np.arctan2(y.real, x.real), (x.real*y.imag-y.real*x.imag)/(x.real**2+y.real**2))
@njit
def _acos(z): return complex(np.arccos(z.real), -z.imag/np.sqrt(1-z.real**2))
@njit
def _strips(T, m, R, gx, gw):                       # cut._strips in complex numbers
    n = len(gx); cap = 16*len(T); X = np.empty((cap*n*n, 2), np.complex128); W = np.empty(cap*n*n, np.complex128); O = np.empty(cap*n*n, np.int64); k = 0; pn, an, ph = np.empty(3, np.complex128), np.empty(3, np.complex128), np.empty(3, np.complex128); A = np.empty(9, np.complex128)
    for t in range(len(T)):
        P = T[t]-m; c = P[0]+P[1]+P[2]; ref = np.arctan2(c[1].real, c[0].real); cr_, sr = np.cos(ref), np.sin(ref); na = 0
        for i in range(3): ph[i] = _ang(cr_*P[i, 1]-sr*P[i, 0], cr_*P[i, 0]+sr*P[i, 1]); A[na] = ph[i]; na += 1
        for i in range(3):
            j = (i+1) % 3; ex, ey = P[j, 0]-P[i, 0], P[j, 1]-P[i, 1]; l = np.sqrt(ex*ex+ey*ey); nx, ny = ey/l, -ex/l; p = P[i, 0]*nx+P[i, 1]*ny
            if p.real < 0: p, nx, ny = -p, -nx, -ny
            pn[i] = p; an[i] = _ang(cr_*ny-sr*nx, cr_*nx+sr*ny); lo, hi = min(ph[i].real, ph[j].real), max(ph[i].real, ph[j].real)
            if p.real < R:
                z = _acos(p/R)
                for a in (an[i]-z, an[i]+z):
                    a = a+((a.real+np.pi) % (2*np.pi)-np.pi-a.real)
                    if a.real > lo and a.real < hi: A[na] = a; na += 1
        for i in range(1, na):                      # in order of their real parts
            q = i; a = A[i]
            while q > 0 and A[q-1].real > a.real: A[q] = A[q-1]; q -= 1
            A[q] = a
        for q in range(na-1):
            a0, a1 = A[q], A[q+1]
            if (a1-a0).real < 1e-13: continue
            am = (a0+a1).real/2; r0, r1, i0, i1 = 1e99, -1., -1, -1
            for i in range(3):
                j = (i+1) % 3; lo, hi = min(ph[i].real, ph[j].real), max(ph[i].real, ph[j].real)
                if am > lo and am < hi:
                    r = pn[i].real/np.cos(am-an[i].real)
                    if r < r0: r0 = r; i0 = i
                    if r > r1: r1 = r; i1 = i
            if r1 <= R or i0 == i1: continue
            for u in range(n):
                a = a0+(a1-a0)*gx[u]; lo_ = R+0j if r0 < R else pn[i0]/np.cos(a-an[i0]); hi_ = pn[i1]/np.cos(a-an[i1]); d = hi_-lo_; ca, sa = np.cos(a), np.sin(a); ca, sa = cr_*ca-sr*sa, sr*ca+cr_*sa
                if d.real < 1e-15: continue
                for v in range(n): r = lo_+d*gx[v]; X[k, 0] = m[0]+r*ca; X[k, 1] = m[1]+r*sa; W[k] = gw[u]*gw[v]*(a1-a0)*d*r; O[k] = t; k += 1
    return X[:k].copy(), W[:k].copy(), O[:k].copy()
AREA = [0.]                                         # largest slope of the water's area seen: nought when every cut follows
def pieces(s, v, dv, still=False, beside=1e-9):
    """form.pieces with the places' slope dv along: points X and weights w in complex numbers. still: cuts and points do not follow (the planted fault).
    beside: the slope is taken 1e-9 beside the place, always: where a side lies exactly ON another grid's side a cell of no area is about to open, the cutter rightly drops it, and its slope would be lost."""
    v = np.ravel(v)+beside*np.tile([.618, .414, 0.], s.nb-1); g = s.geo(v, dv); cs = g['cs']; put = lambda X, c: np.stack([c[0]*X[..., 0]-c[1]*X[..., 1]+c[2], c[1]*X[..., 0]+c[0]*X[..., 1]+c[3]], -1)
    R = s.b[0].G.small(); P = np.zeros((len(R), ct.MV, 2), complex); P[:, :3] = R; N = np.full(len(R), 3); G = np.full((len(R), s.nb), -1); G[:, 0] = np.arange(len(R))
    for i in range(1, s.nb): b = s.b[i]; P, N, G = _cut(P, N, G, i, put(b.G.small(), cs[i]), s.first[i], b.live.astype(int), put(b.G.hull, cs[i]), .06, 1e-15)
    T, K = [], []                                   # cut.fan
    for n in range(3, N.max()+1):
        q = np.flatnonzero(N == n)
        for i in range(1, n-1): T.append(P[q][:, [0, i, i+1]]); K.append(q)
    T, K = np.concatenate(T), np.concatenate(K); u, w = T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; k = (u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0]).real > 1e-16; T, K = T[k], K[k]; G = G[K]; act = (G >= 0)&~s.nil[np.maximum(G, 0)]; gr = s.geo(v); cr = gr['cs']; rounds = [(cr[i, 2:], b.skin.R) for i, b in enumerate(s.b) if b.skin.curved]
    Z, K = ct.refine(T.real, np.arange(len(T)), act, [(lambda x, i=i, b=b: b.skin.way0(x, cr[i])) if b.skin.curved else (lambda x, i=i: wy.way0(x, s.sides(gr, i))) for i, b in enumerate(s.b)], [np.zeros((0, 2)) if b.skin.curved else s.sides(gr, i)[:, 0] for i, b in enumerate(s.b)], s.theta, s.tenth, rounds)
    B = T[K]; a, b_, c = (B[:, j][:, None] for j in range(3)); D = tb.cr((b_-a).real, (c-a).real); l1 = tb.cr(Z-a.real, (c-a).real)/D; l2 = tb.cr((b_-a).real, Z-a.real)/D; q = 2.**40; l1, l2 = np.where(D > 1e-9, np.round(l1*q)/q, l1), np.where(D > 1e-9, np.round(l2*q)/q, l2)           # halvings: whole parts of a power of two
    T = Z+1j*(a+l1[..., None]*(b_-a)+l2[..., None]*(c-a)).imag; G, act = G[K], act[K]; code = (act*2**np.arange(s.nb)).sum(1); key = np.c_[code, np.where(G >= 0, G//3, -1)]; r = np.lexsort(key.T[::-1]); T, G, act, key, code = T[r], G[r], act[r], key[r], code[r]
    if still: T = T.real+0j
    near = np.full(len(T), -1)
    for i, b in enumerate(s.b):
        if b.skin.curved: near[ct.reaches(T.real, cr[i, 2:], b.skin.R)] = i
    pt, pw = s.tri; gx, gw = np.polynomial.legendre.leggauss(s.strip); k = np.flatnonzero(near < 0); S = T[k]; O = [((S[:, None, 0]+pt[None, :, :1]*(S[:, None, 1]-S[:, None, 0])+pt[None, :, 1:]*(S[:, None, 2]-S[:, None, 0])).reshape(-1, 2), (tb.cr(S[:, 1]-S[:, 0], S[:, 2]-S[:, 0])[:, None]/2*pw).ravel(), np.repeat(k, len(pw)))]
    for i in np.unique(near[near >= 0]): k = np.flatnonzero(near == i); X, w, o = _strips(T[k], cs[i, 2:]+0j if not still else cr[i, 2:]+0j, s.b[i].skin.R, (gx+1)/2, gw/2); O.append((X, w, k[o]))
    X, w, o = (np.concatenate(z) for z in zip(*O)); r = np.argsort(o, kind='stable'); X, w, own = X[r], w[r], o[r]; AREA[0] = max(AREA[0], abs(im(w).sum())); k = key[own]; new = np.r_[True, (k[1:] != k[:-1]).any(1)]
    return dict(X=X, w=w, own=own, tags=G, act=act, grp=np.r_[np.flatnonzero(new), len(own)], code=code[own], mat=np.zeros(len(T), int), g=g, v=v, moves=(T.imag != 0).any((1, 2)))
# ---- weights with their rates
def _adv(q, a, w): o = np.empty((3, q.shape[1]), complex); o[0] = -(a[0]*q[1]+a[1]*q[2]); o[1] = -(a[0]*2*q[3]+a[1]*q[4]+w*q[2]); o[2] = -(a[0]*q[4]+a[1]*2*q[5]-w*q[1]); return o     # the rate of what is fixed to a moving body, seen at a fixed point
def _mul(a, b): return wy.mul(a[0], b[0]), wy.mul(a[1], b[0])+wy.mul(a[0], b[1])
def _add(a, b, k=1.): return a[0]+k*b[0], a[1]+k*b[1]
def _inv(a): r = wy.inv(a[0]); return r, -wy.mul(wy.mul(r, r), a[1])
def _om(a): return wy.one_minus(a[0]), -a[1]
def _h(t): return wy.h(t[0]), 6*wy.mul(wy.mul(t[0], wy.one_minus(t[0])), t[1])
def weights(s, X, own, tags, act, g, V):
    """form.weights, value and rate; V: speeds of all bodies, the room first"""
    A = list(np.flatnonzero(act)); n = len(X); O = [b for b in A if b > 0]; cs = g['cs']; W, Wt, WT, Wr = (np.zeros((k, m, n), complex) for k, m in ((s.nb, 6), (s.nb, 3), (len(s.tab), 6), (len(s.tab), 3)))
    vel = [((V[b, 0]-V[b, 2]*(X[:, 1]-cs[b, 3]), V[b, 1]+V[b, 2]*(X[:, 0]-cs[b, 2])), V[b, 2]) for b in range(s.nb)]; pair = lambda q, b: (q, _adv(q, *vel[b]) if V[b].any() else np.zeros((3, n), complex)); f = {b: pair(fm._fade(X, own, tags[:, b], g['F'], g['L'], g['cs'][b], s.one, 6), b) for b in A}
    G = [i for i, k in enumerate(s.kind) if k == 'g' and s.tab[i] in O]; D = {b: pair(s.way(g, b, X, 6).astype(complex), b) for b in (range(s.nb) if G else A if len(A) > 1 else [])}; W[0, 0] = 1
    for b in O:
        w = f[b]
        for c in A:
            if c != b: w = _mul(w, _om(_mul(f[c], _h(_mul(D[b], _inv(_add(D[b], D[c])))))))
        W[b], Wt[b] = w; W[0] -= w[0]; Wt[0] -= w[1]
    for i, k in enumerate(s.kind):
        if k == 'w': WT[i], Wr[i] = W[s.tab[i]], Wt[s.tab[i]]
    for i in G:
        b = s.tab[i]; q = [_inv(_add(D[b], D[c])) for c in range(s.nb) if c != b]; w = _mul((sum(z[0] for z in q), sum(z[1] for z in q)), (W[b], Wt[b]))
        if s.b[b].skin.curved: w = _mul(w, _mul(D[b], D[b]))
        for c in range(s.nb):
            if c != b: v = _mul(D[b], _inv(_add(D[b], D[c]))); v = 2*v[0], 2*v[1]; v[0][0] += 1; w = _mul(w, _inv(v))
        WT[i], Wr[i] = w
    if len(O) == 1 and len(A) == 1: q = s.one[tags[own, O[0]]]; W[0][:, q] = 0; WT[0][:, q] = 0; Wt[0][:, q] = 0; Wr[0][:, q] = 0
    return WT, W, Wr, Wt
@njit(nogil=True)
def _mats(X, wt, own, tags, grp, C, L, tab, dof, zd, cs, WT, WS, Wr, Wt, one, V, uc, ti, bo, rho, mu, kind):
    """form._mats in complex numbers, the rate written out. kind 0: M, K; 1: M, N. ti, bo: the table and the body of every amount."""
    ng = len(grp)-1; mx = 12*len(tab)+4*len(zd); cap = ng*400+mx*mx; I, J, S, Q = np.empty(cap, np.int32), np.empty(cap, np.int32), np.empty(cap, np.complex128), np.empty(cap, np.complex128); c = 0; ids, idg = np.empty(mx, np.int64), np.empty(mx, np.int64); out, mono, pr = np.empty((mx, 6), np.complex128), np.empty((10, 6), np.complex128), np.empty((1, 6), np.complex128); z0 = 0j
    for g in range(ng):
        n0, n1 = grp[g], grp[g+1]; m = n1-n0; nf = 0; A, B, W = np.zeros((mx, 2*m), np.complex128), np.zeros((mx, 2*m), np.complex128), np.empty(2*m, np.complex128)
        for p in range(n0, n1):
            q = 2*(p-n0); W[q] = W[q+1] = wt[p]; t = tags[own[p]]
            for part in range(3 if kind else 1):
                k = _shapes(part, X[p, 0], X[p, 1], t, C, L, tab, dof, zd, cs, WT, WS, Wr, Wt, one, p, ids, out, mono)
                for f in range(k):
                    z = -1
                    for y in range(nf):
                        if idg[y] == ids[f]: z = y; break
                    if z < 0:
                        if part: continue
                        z = nf; idg[nf] = ids[f]; nf += 1
                    o = out[f]
                    if part == 0:
                        A[z, q] = o[1]; A[z, q+1] = o[2]
                        if kind: B[z, q] += uc[0, p]*2*o[3]+uc[1, p]*o[4]; B[z, q+1] += uc[0, p]*o[4]+uc[1, p]*2*o[5]
                        else: B[z, q] = 2*(o[3]-o[5]); B[z, q+1] = 2*o[4]
                    elif part == 1: B[z, q] += o[1]; B[z, q+1] += o[2]
                    else:
                        b = bo[ids[f]]; i = ti[ids[f]]; r = V[b, 2] if i >= 0 else 0.; ax, ay = V[b, 0]-r*(X[p, 1]-cs[b, 3]), V[b, 1]+r*(X[p, 0]-cs[b, 2]); a0, a1, a2 = -(ax*o[1]+ay*o[2]), -(ax*2*o[3]+ay*o[4]+r*o[2]), -(ax*o[4]+ay*2*o[5]-r*o[1]); fm._times(WT[i] if i >= 0 else WS[b], p, 3, a0, a1, a2, z0, z0, z0, pr, 0); B[z, q] += pr[0, 1]; B[z, q+1] += pr[0, 2]
        A1, B1 = A[:nf], B[:nf]; M = (A1*W)@A1.T*rho; K = (A1*W)@B1.T*rho if kind else (B1*W)@B1.T*mu
        if c+nf*nf > len(I): z = 2*len(I)+nf*nf; I = np.concatenate((I, np.empty(z, np.int32))); J = np.concatenate((J, np.empty(z, np.int32))); S = np.concatenate((S, np.empty(z, np.complex128))); Q = np.concatenate((Q, np.empty(z, np.complex128)))
        for i in range(nf):
            for j in range(nf): I[c] = idg[i]; J[c] = idg[j]; S[c] = M[i, j]; Q[c] = K[i, j]; c += 1
    return I[:c].copy(), J[:c].copy(), S[:c].copy(), Q[:c].copy()
@njit(nogil=True)
def _shapes(part, px, py, t, C, L, tab, dof, zd, cs, WT, WS, Wr, Wt, one, p, ids, out, mono):
    if part == 0: return fm._shape(px, py, t, C, L, tab, dof, zd, cs, WT, WS, p, 6, ids, out, mono)
    if part == 1: return fm._shape(px, py, t, C, L, tab, dof, zd, cs, Wr, Wt, p, 3, ids, out, mono)
    return fm._shape(px, py, t, C, L, tab, dof, zd, cs, one[:len(tab)], one[:len(zd)], p, 6, ids, out, mono)
def mats(s, p, V=None, c=None, full=False):
    """slopes of form.mats along the places' slope, c and V held; full: also the values themselves (the control), else pieces that stay as they are are left out"""
    g = p['g']; own, tags = p['own'], p['tags']; ti, bo = np.full(s.n, -1), np.zeros(s.n, int)
    for i, b in enumerate(s.tab): d = s.dof[i][s.dof[i] >= 0]; ti[d] = i; bo[d] = b
    for b in range(s.nb):
        if s.zd[b, 0] >= 0: bo[s.zd[b]] = b; ti[s.zd[b]] = -1
    V_ = np.zeros((s.nb, 3)) if V is None else np.r_[np.zeros((1, 3)), np.reshape(V, (-1, 3))]; kind = int(c is not None); ca = None if c is None else c+0j
    def one(k):
        a, b, grp = k; act = p['act'][own[a]]; o = own[a:b]
        if not full and act.sum() == 1 and act[0]:  # room alone: only groups with a moving corner
            q = np.logical_or.reduceat(p['moves'][o], grp[:-1])
            if not q.any(): return None
            keep = np.repeat(q, np.diff(grp)); grp = np.r_[0, np.cumsum(np.diff(grp)[q])]
        else: keep = slice(None)
        X, w, o = p['X'][a:b][keep], p['w'][a:b][keep], o[keep]; WT, WS, Wr, Wt = weights(s, X, o, tags, act, g, V_); fix = (g['C'], g['L'], s.tab, s.dof, s.zd, g['cs']); u = np.zeros((2, len(X)), complex); un = np.zeros((max(len(s.tab), s.nb), 6, len(X)), complex); un[:, 0] = 1
        if kind: z = fm._field(X, o, tags, *fix[:5], g['cs'], WT, WS, 3, ca); u = np.stack([z[2], -z[1]])
        return _mats(X, w, o, tags, grp, *fix, WT, WS, Wr, Wt, un, V_, u, ti, bo, s.rho, s.mu, kind)
    o = [z for z in fm.POOL.map(one, s._chunks(p)) if z is not None]; I, J, S, Q = (np.concatenate(z) for z in zip(*o)); mk = lambda d: sp.coo_matrix((d, (I, J)), shape=(s.n, s.n)).tocsr(); return [mk(im(S)), mk(im(Q))]+([mk(S.real), mk(Q.real)] if full else [])
def weak(s, v, dv):                                 # the weak law turns with the body
    q, d = (np.reshape(z, (-1, 3)) for z in (v, dv)); M = sp.csr_matrix((s.n, s.n)); K = M
    for i in range(1, s.nb):
        if not d[i-1, 2]: continue
        z = s.zd[i]; a = q[i-1, 2]; c, e = np.cos(a), np.sin(a); k = np.delete(np.arange(s.n), z[1:3]); ij = (np.r_[z[1], z[1], z[2], z[2]], np.r_[z[1], z[2], z[1], z[2]]); D = sp.csr_matrix((d[i-1, 2]*np.array([-e, c, -c, -e]), ij), shape=(s.n, s.n)); R = sp.csr_matrix((np.array([c, e, -e, c]), ij), shape=(s.n, s.n))+sp.csr_matrix((np.ones(s.n-2), (k, k)), shape=(s.n, s.n))
        for O, t in ((s.own[i].real, 'M'), (s.own[i].imag, 'K')):
            A = D.T@O@R; A = A+A.T
            if t == 'M': M = M+A*s.eps*s.rho
            else: K = K+A*s.eps*s.mu
    return M, K
class Slope(st.Sim):
    """a told run and its slope side by side: dpose(t), drate(t): slopes of places and speeds by the chosen number"""
    def __init__(s, F, v, dv, still=False, **k): super().__init__(F, v, [True]*(F.nb-1), **k); s.still = still; s.dx = np.zeros(s.n); s.dold = np.zeros(s.n); s.dM0 = s.slopes(v, dv)[0]; s.sec = [0., 0.]
    def slopes(s, v, dv): p = pieces(s.F, np.ravel(v), np.ravel(dv), s.still); M, K = mats(s.F, p); a, b = weak(s.F, v, dv); return M+a, K+b
    def go(s, dt, pose, rate, dpose, drate, t0):
        """one step: the frozen step's own text for told rigid bodies, each line followed by its slope"""
        t1 = time.time(); F, n = s.F, s.n; s.new = e = s.places(pose(t0+dt)); s.sec[0] += time.time()-t1; t1 = time.time(); dM1, dK1 = s.slopes(pose(t0+dt), dpose(t0+dt)); s.sec[1] += time.time()-t1
        M0, M1, x0, dx0 = s.end['M'], e['M'], s.x, s.dx; rig = s.z[:, 0] >= 0; zs = s.z[rig, 1:].ravel(); d = np.r_[s.t, s.t+n]; fr = np.setdiff1d(np.arange(2*n), d); y0, y1, dy0, dy1 = x0, 2*x0-s.old, dx0, 2*dx0-s.dold; G = []
        for g in st.GT:
            t = t0+g*dt; v, V, dv, dV = (np.ravel(f(t)) for f in (pose, rate, dpose, drate)); t1 = time.time(); P = F.pieces(v); w = F.weak(v)[0]+s.I; s.sec[0] += time.time()-t1; t1 = time.time(); G.append((g, v, V, dv, dV, P, w, pieces(F, v, dv, s.still), weak(F, v, dv)[0])); s.sec[1] += time.time()-t1
        for k in range(s.passes):
            aa, ab, ba, bb = M0/2, 0, 0, M1/2; da, db, dc_, dd = s.dM0/2, 0, 0, dM1/2
            for g, v, V, dv, dV, P, w, Pc, dw in G:
                c = y0+g*(y1-y0); c[zs] = V; dc = dy0+g*(dy1-dy0); dc[zs] = dV; t1 = time.time(); M, N = F.mats(P, V, c); s.sec[0] += time.time()-t1; t1 = time.time(); dM, dN = mats(F, Pc, V, c); dN = dN+F.mats(P, dV, dc)[1]; s.sec[1] += time.time()-t1; M = M+w; dM = dM+dw
                S, dS = ((A-A.T)/2*dt for A in (N, dN)); aa = aa+(1-g)**2/2*S; ab = ab+M/4+g*(1-g)/2*S; ba = ba-M/4+g*(1-g)/2*S; bb = bb+g*g/2*S; da = da+(1-g)**2/2*dS; db = db+dM/4+g*(1-g)/2*dS; dc_ = dc_-dM/4+g*(1-g)/2*dS; dd = dd+g*g/2*dS
            t1 = time.time(); A = sp.bmat([[aa, ab], [ba, bb]], format='csr'); dA = sp.bmat([[da, db], [dc_, dd]], format='csr'); R = np.r_[M0@x0, np.zeros(n)]; dR = np.r_[M0@dx0+s.dM0@x0, np.zeros(n)]; Y = np.zeros(2*n); dY = np.zeros(2*n); Y[s.t] = Y[s.t+n] = x0[s.t]; dY[s.t] = dY[s.t+n] = dx0[s.t]; A_ = A[fr]; D = st.Direct(A_[:, fr].tocsr(), False); Y[fr] = D(R[fr]-A_[:, d]@Y[d]); s.sec[0] += time.time()-t1; t1 = time.time()
            q = dR-dA@Y; dY[fr] = D(q[fr]-A_[:, d]@dY[d]); D.free(); s.sec[1] += time.time()-t1; r = A@Y-R; dr = A@dY-q; y0, y1, dy0, dy1 = Y[:n], Y[n:], dY[:n], dY[n:]
        b, db_ = y1, dy1; V1 = np.ravel(rate(t0+dt)); dV1 = np.ravel(drate(t0+dt)); f = np.setdiff1d(np.arange(n), s.t); t1 = time.time(); A = (M1+dt*e['K']).tocsr(); x = np.zeros(n); dx = np.zeros(n); x[s.t] = V1; dx[s.t] = dV1; h = M1@b; D = st.Direct(A[f][:, f].tocsr(), True); x[f] = D(h[f]-A[f][:, s.t]@V1); s.sec[0] += time.time()-t1; t1 = time.time(); q = M1@db_+dM1@b-dM1@x-dt*(dK1@x); dx[f] = D(q[f]-A[f][:, s.t]@dV1); D.free(); s.sec[1] += time.time()-t1
        fo = (r[:n]+r[n:]+A@x-h)[s.z[:, 1:]]/dt; df = (dr[:n]+dr[n:]+A@dx-q)[s.z[:, 1:]]/dt; s.old, s.x, s.dold, s.dx, s.end, s.dM0 = s.x, x, s.dx, dx, e, dM1; s.k += 1; return fo.ravel(), df.ravel()
def run(d, rho, dt, H, steps, by, body=0, hard=False, still=False, shift=0., slope=True):
    """by: 'x', 'y', 'turn' (the body's start place) or 'speed' (1 + number times the path's speed). shift: the number itself. -> forces, slopes by step, seconds"""
    F = march.build(d, H, rho, hard=hard); q0, V = np.array(d['q0'], float), np.array(d['move']['V'], float); e = np.zeros_like(q0)
    if by != 'speed': e[body, ('x', 'y', 'turn').index(by)] = 1
    sp_ = by == 'speed'; q = q0+shift*e; U = V*(1+shift*sp_); r = march.ramp; pose = lambda t: q+r(t)[0]*U; rate = lambda t: r(t)[1]*U; dpose = lambda t: e+r(t)[0]*V*sp_; drate = lambda t: r(t)[1]*V*sp_; f, g = [], []
    if slope:
        S = Slope(F, q, dpose(0.), still)
        for k in range(steps): a, b = S.go(dt, pose, rate, dpose, drate, k*dt); f.append(a); g.append(b)
        return np.array(f), np.array(g), S.sec
    S = st.Sim(F, q, [True]*len(q))
    for k in range(steps): a, _ = S.step(dt, pose((k+1)*dt), rate((k+1)*dt), lambda z: (pose((k+z)*dt).ravel(), rate((k+z)*dt).ravel())); S.accept(); f.append(a.ravel())
    return np.array(f), None, None
if __name__ == '__main__':
    import argparse; a = argparse.ArgumentParser(); a.add_argument('scene'); a.add_argument('--point', default='FLAGSHIP'); a.add_argument('--by', default='x'); a.add_argument('--body', type=int, default=0); a.add_argument('--steps', type=int, default=6); a.add_argument('--dt', type=float, default=.05); a.add_argument('--H', type=float, default=.25); a.add_argument('--h', default='1e-4,1e-5'); a.add_argument('--still', action='store_true'); a.add_argument('--out', default='out.json'); z = a.parse_args()
    fn, _, n = z.scene.partition(':'); d = json.load(open(fn))[n]; rho = d['rho'][z.point]; k = dict(d=d, rho=rho, dt=z.dt, H=z.H, steps=z.steps, by=z.by, body=z.body, hard=z.point == 'HARD'); t = time.time(); F, g, sec = run(**k, still=z.still); t = time.time()-t; o = dict(vars(z), F=F.tolist(), slope=g.tolist(), sec=sec, area=AREA[0], diff={}); show = lambda q: np.array2string(np.asarray(q), precision=9, max_line_width=250); push = g.sum(0)*z.dt
    print('%s by %s, %d steps: %.0f s, of it the run %.0f, the slope %.0f' % (n, z.by, z.steps, t, *sec)); print('largest slope of the water area (0 is right): %.1e' % AREA[0]); print('end force', show(F[-1])); print('its slope', show(g[-1])); print('push slope', show(push), flush=True); w = time.time(); F0 = run(**k, slope=False)[0]; print('frozen program: %.0f s, largest difference of any force %.1e of %.1e' % (time.time()-w, abs(F0-F).max(), abs(F0).max()), flush=True); o['frozen_s'] = time.time()-w
    for h in [float(q) for q in z.h.split(',') if q]: D = (run(**k, slope=False, shift=h)[0]-run(**k, slope=False, shift=-h)[0])/2/h; o['diff'][str(h)] = D.tolist(); print('differences %.0e: end %s off %s %% | push off %s %%' % (h, show(D[-1]), np.array2string(100*(D[-1]-g[-1])/abs(g[-1]).max(), precision=2), np.array2string(100*(D.sum(0)*z.dt-push)/abs(push).max(), precision=2)), flush=True)
    json.dump(o, open(z.out, 'w'))

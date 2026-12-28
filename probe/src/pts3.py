"""Integration points in 3-D for level boxes, from the lengths the functions declare (the plane rule of pts.py, one direction at a time), and the second reading.
A stretch of a piece along axis i sees: edges of the bodies not along i (way r); the far face of a body behind it (way r); faces square to i in front (layers exp(-b y), way r). It is no longer than r (or 3 layers + r in front of a face), and gets
n = max(q/2, count) + ln(1/eps) / (2 asinh(2 r / L)), at least the layers' own need."""
import math, time, numpy as np
from numba import njit
import dist, lean, quad


@njit(cache=True)
def _gap(a, b):
    """way between two level boxes (lo, hi); flat ones allowed"""
    s = 0.
    for i in range(3):
        d = max(a[i]-b[3+i], b[i]-a[3+i], 0.); s += d*d
    return math.sqrt(s)


@njit(cache=True)
def _sees(t, B, walls, lay, floor, r, y0, front):
    """for each axis: shortest way r to a singular place; way y0 to the nearest face in front (1e300: none); room walls count as faces in front"""
    e = np.empty(6)
    for i in range(3): r[i] = 1e300; y0[i] = 1e300; front[i] = 1e300
    for b in range(len(B)):
        for a in range(3):                                          # edges along a
            j, k = (a+1) % 3, (a+2) % 3
            for u in (0, 3):
                for v in (0, 3):
                    e[a] = B[b, a]; e[3+a] = B[b, 3+a]; e[j] = e[3+j] = B[b, j+u]; e[k] = e[3+k] = B[b, k+v]; d = max(_gap(t, e), floor)
                    r[j] = min(r[j], d); r[k] = min(r[k], d)
        for i in range(3):                                          # faces square to i
            for u in (0, 3):
                for m in range(6): e[m] = B[b, m]
                e[i] = e[3+i] = B[b, i+u]; d = _gap(t, e); y = B[b, i]-t[3+i] if u == 0 else t[i]-B[b, 3+i]
                if y > -1e-12: front[i] = min(front[i], d); y0[i] = min(y0[i], max(y, 0.))
                else: r[i] = min(r[i], max(d, floor))
    for i in range(3):
        y = max(min(t[i]-walls[i], walls[3+i]-t[3+i]), 0.); front[i] = min(front[i], y); y0[i] = min(y0[i], y)


@njit(cache=True)
def _split(T, B, walls, lay, floor, tmax):
    st = np.empty((4000, 6)); out = np.empty((tmax, 6)); own = np.empty(tmax, np.int64); no = 0; r = np.empty(3); y0 = np.empty(3); fr = np.empty(3)
    for c in range(len(T)):
        st[0] = T[c]; ns = 1
        while ns:
            ns -= 1; t = st[ns].copy(); cut = False
            for b in range(len(B)):                                 # cut at the faces of a body it straddles
                if all_in(t, B[b]):
                    for i in range(3):
                        for u in (0, 3):
                            v = B[b, i+u]
                            if t[i]+1e-10 < v < t[3+i]-1e-10: st[ns] = t; st[ns, 3+i] = v; st[ns+1] = t; st[ns+1, i] = v; ns += 2; cut = True; break
                        if cut: break
                if cut: break
            if cut: continue
            _sees(t, B, walls, lay, floor, r, y0, fr); w = 1+1e-9; k = -1
            for i in range(3):
                l = t[3+i]-t[i]; z = max(l/r[i], l/(3*lay+fr[i]))
                if z > w: w = z; k = i
            if k >= 0: m = .5*(t[k]+t[3+k]); st[ns] = t; st[ns, 3+k] = m; st[ns+1] = t; st[ns+1, k] = m; ns += 2; continue
            out[no] = t; own[no] = c; no += 1
            if no == tmax: return out, own, -1
    return out[:no], own[:no], no


@njit(cache=True)
def all_in(t, b):
    for i in range(3):
        if t[3+i] <= b[i]+1e-10 or t[i] >= b[3+i]-1e-10: return False
    return True


@njit(cache=True)
def _need(T, B, walls, bs, lay, floor, le, b0, nmax, end):
    N = np.empty((len(T), 3), np.int64); r = np.empty(3); y0 = np.empty(3); fr = np.empty(3); lg = np.zeros(4*nmax+4)
    for i in range(2, len(lg)): lg[i] = lg[i-1]+math.log(i)
    for t in range(len(T)):
        _sees(T[t], B, walls, lay, floor, r, y0, fr)
        for i in range(3):
            l = T[t, 3+i]-T[t, i]; m = b0[t]+.5; r[i] = min(r[i], end[t, i])
            if r[i] < 1e299: m = max(m, b0[t]+le/(2*math.asinh(2*r[i]/l)))
            n = int(math.ceil(m-1e-9))
            for b in bs:
                if y0[i] < 1e299 and b*l > 1e-3:
                    while n < nmax and (2*n+1)*math.log(b*l)+4*lg[n]-math.log(2*n+1)-3*lg[2*n]-b*y0[i] > -le: n += 1
            N[t, i] = min(n, nmax)
    return N


def level(body):
    return getattr(body, "half", None) is not None and np.abs(np.abs(body.R).max(1)-1).max() < 1e-14


def spread(T, N):
    """points and weights of one group of pieces with the same counts"""
    x = []; w = []
    for i in range(3): t, q = quad.gauss01(int(N[i])); l = (T[:, 3+i]-T[:, i])[:, None]; x.append(T[:, i, None]+l*t); w.append(l*q)
    n = [len(q[0]) for q in x]; X = np.empty((len(T), *n, 3)); X[..., 0] = x[0][:, :, None, None]; X[..., 1] = x[1][:, None, :, None]; X[..., 2] = x[2][:, None, None, :]
    return X.reshape(-1, 3), (w[0][:, :, None, None]*w[1][:, None, :, None]*w[2][:, None, None, :]).ravel()


class March(lean.March):
    """the lean form unchanged; only the points are chosen by the rule. eps: one number; q2: half the degree of the energy"""

    def __init__(self, *a, eps=1e-2, q2=4., nmax=24, end=False, **k):
        super().__init__(*a, **k); self.eps, self.q2, self.nmax, self.end = eps, q2, nmax, end

    def alive(self, sp_, cells):
        """functions alive in the cells: 54 a field on the room's lattice, 54 a carried field and carried cell, 64 film, 6 rigid (upper count)"""
        n = 0; nw = sum(f[0] == "w" for f in sp_.fields); nb = sum(sp_.carried(f) for f in sp_.fields); o = []
        for lo, hi in cells:
            near = np.linalg.norm(np.maximum(np.maximum(lo-sp_.body.c-sp_.body.reach(), sp_.body.c-sp_.body.reach()-hi), 0)) < sp_.far
            wall = np.minimum(lo-self.room.lo, self.room.hi-hi).min() < sp_.D
            o.append(54*(1+nw*wall)+(54*nb+70)*near)
        return np.array(o, float)

    def pieces(self, new, old, tmax=400000):
        room, h = self.room, self.h; bodies = [new.body]+([old.body] if old is not None else []); assert all(level(b) for b in bodies)
        B = np.array([[*(b.c-b.reach()), *(b.c+b.reach())] for b in bodies]); walls = np.r_[room.lo, room.hi].astype(float); lay = min(self.arg["layers"], default=h/16)
        gaps = [2*new.body.reach().min(), h]+[g for b in B for g in (*(b[:3]-room.lo), *(room.hi-b[3:]))]; floor = math.sqrt(self.eps)*max(min(gaps), 1e-6)
        cells, boxes = [], []; own = [[q[3]/q[i] for q in new.cuts() if abs(q[i]) > .5] for i in range(3)]; C0 = []; T0 = []
        for c in new.cells():
            lo, hi = new.box(c)
            if np.any(hi-lo < 1e-9*h): continue
            near = min(np.linalg.norm(np.maximum(np.maximum(lo-s.c-s.reach(), s.c-s.reach()-hi), 0)) for s in bodies) < new.far
            b = [quad.breaks(lo[i], hi[i], room.lo[i], room.hi[i], (), own[i] if near else ()) for i in range(3)]; k = len(cells); cells.append(c); boxes.append((lo, hi))
            for x in range(len(b[0])-1):
                for y in range(len(b[1])-1):
                    for z in range(len(b[2])-1): T0.append([b[0][x], b[1][y], b[2][z], b[0][x+1], b[1][y+1], b[2][z+1]]); C0.append(k)
        T, o, n = _split(np.array(T0), B, walls, lay, floor, tmax); assert n >= 0, "too many pieces"
        end = np.full((n, 3), 1e300)
        if self.end:                                                # end of the reach: the functions run out over the stretch in which the smooth distance runs through D
            T, o, end = self.ending(new, T, o)
        o = np.array(C0)[o]; cnt = np.bincount(o, minlength=len(cells)); b0 = np.maximum(self.q2, (self.alive(new, boxes)/6/np.maximum(cnt, 1))[o]**(1/3))
        N = _need(T, B, walls, 2/np.array(self.arg["layers"] or [h/16]), lay, floor, math.log(1/self.eps), b0, self.nmax, end); m = (T[:, :3]+T[:, 3:])/2; inb = np.all(np.abs(m-new.body.c) < new.body.reach(), 1)
        return cells, T, o, N, inb

    def ending(self, sp_, T, o):
        """length of the body's functions along each axis where they run out: D / |slope of the smooth distance| (3 cells at a flat wall, less round a small body); pieces are cut down to it"""
        D, b = sp_.D, sp_.body; done, od, le = [], [], []
        while len(T):
            c, h = (T[:, :3]+T[:, 3:])/2, (T[:, 3:]-T[:, :3])/2; g = np.zeros((len(T), 3)); near = np.linalg.norm(np.maximum(np.abs(c-b.c)-h-b.reach(), 0), axis=1) < sp_.far
            for e in [(0, 0, 0)]+[(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]:
                X = c+.999*h*np.array(e); k = np.nonzero(near & ~b.inside(X))[0]
                if len(k): f = dist.slopes(b.smooth(X[k])); s = np.abs(f[1]@b.R.T)*(f[0] < D)[:, None]; g[k] = np.maximum(g[k], s)
            l = D/np.maximum(g, 1e-12); w = 2*h/l; i = w.argmax(1); cut = w.max(1) > 1+1e-9
            done.append(T[~cut]); od.append(o[~cut]); le.append(l[~cut]); A, i, o = T[cut], i[cut], o[cut]; U, V = A.copy(), A.copy(); q = np.arange(len(A)); m = (A[q, i]+A[q, 3+i])/2; U[q, 3+i] = m; V[q, i] = m; T = np.concatenate([U, V]); o = np.concatenate([o, o])
        return np.concatenate(done), np.concatenate(od), np.concatenate(le)

    def ballpoints(self, new, old, add):
        """ball in a round room: the same rays and breaks as before; along each ray the stretches are cut and counted by the rule; a slanted ray meets the sum of the lattice degrees 1 + 2 + 2, not 2 (layers and gap in front, centre behind, end of the reach)"""
        room, b, h, D = self.room, new.body, self.h, new.D; lay = min(self.arg["layers"], default=h/16); le = math.log(1/self.eps)
        ct, wt = np.polynomial.legendre.leggauss(self.nang); ph = (np.arange(2*self.nang)+.37)*np.pi/self.nang; st = np.sqrt(1-ct**2); e = np.stack([(st[:, None]*np.cos(ph)).ravel(), (st[:, None]*np.sin(ph)).ravel(), np.repeat(ct, 2*self.nang)], 1); wa = np.repeat(wt, 2*self.nang)*np.pi/self.nang

        def hits(c, a): q = b.c-c; B, C = e@q, q@q-a*a; s = np.sqrt(np.maximum(B*B-C, 0)); return -B-s, -B+s
        far = hits(room.ball.c, room.ball.a)[1]; br = [np.full(len(e), b.a), far]+([v for v in hits(old.body.c, old.body.a)] if old is not None else [])
        for i in range(3):
            for k in range(int(np.ceil((room.hi[i]-new.o[i])/h))+1): br.append(np.nan_to_num((new.o[i]+k*h-b.c[i])/e[:, i], nan=0, posinf=0, neginf=0))
        for q in new.cuts():
            with np.errstate(divide="ignore", invalid="ignore"): br.append(np.nan_to_num((q[3]-b.c@q[:3])/(e@np.array(q[:3])), nan=0, posinf=0, neginf=0))
        br = np.sort(np.clip(np.stack(br, 1), 0 if old is not None else b.a, far[:, None]), 1); j, c = np.nonzero(np.diff(br, axis=1) > 1e-10*h); u, v = br[j, c], br[j, c+1]
        rr = np.linspace(b.a*1.0001, 2*room.ball.a, 3000); f = dist.slopes(b.smooth(b.c+rr[:, None]*np.array([[0., 0, 1.]]))); fade = np.where(f[0] < D, D/np.abs(f[1][:, 2]), 1e300)
        J, U, V, N = [], [], [], []
        while len(j):
            L = v-u; y0 = np.where(u >= b.a-1e-9, u-b.a, 1e300); y1 = far[j]-v; end = np.minimum(np.interp(u, rr, fade), np.interp(v, rr, fade)); r = np.minimum(np.maximum(u, b.a), end)
            cut = np.maximum(L/r, np.maximum(L/(3*lay+np.abs(np.minimum(y0, 1e9))), L/(3*lay+y1))) > 1+1e-9
            k = ~cut; q2 = self.q2+3; n = np.maximum(q2+.5, q2+le/(2*np.arcsinh(2*r[k]/L[k]))); n = np.ceil(n-1e-9).astype(int); y = np.minimum(y0, y1)[k]
            for q in range(len(n)):
                for bb in 2/np.array(self.arg["layers"] or [h/16]):
                    z = bb*L[k][q]
                    while z > 1e-3 and n[q] < self.nmax and (2*n[q]+1)*math.log(z)+4*math.lgamma(n[q]+1)-math.log(2*n[q]+1)-3*math.lgamma(2*n[q]+1)-bb*y[q] > -le: n[q] += 1
            J.append(j[k]); U.append(u[k]); V.append(v[k]); N.append(n); m = (u[cut]+v[cut])/2; j, u, v = np.r_[j[cut], j[cut]], np.r_[u[cut], m], np.r_[m, v[cut]]
        J, U, V, N = map(np.concatenate, (J, U, V, N)); X, W, I = [], [], []
        for n in np.unique(N):
            p = N == n; t, w = quad.gauss01(int(n)+add); r = U[p][:, None]+(V[p]-U[p])[:, None]*t; X.append((b.c+r[:, :, None]*e[J[p]][:, None]).reshape(-1, 3)); W.append((wa[J[p]][:, None]*(V[p]-U[p])[:, None]*w*r**2).ravel()); I.append(np.repeat((U[p]+V[p])/2 < b.a, len(t)))
        X, W, I = np.concatenate(X), np.concatenate(W), np.concatenate(I); k = np.clip(np.floor((X-new.o)/h).astype(int), 0, new.nc-1); key = (k[:, 0]*new.nc[1]+k[:, 1])*new.nc[2]+k[:, 2]; o = np.argsort(key, kind="stable")
        for q in np.split(o, np.nonzero(np.diff(key[o]))[0]+1):
            for a in range(0, len(q), 150000): z = q[a:a+150000]; self.last = np.zeros(len(z), int); yield tuple(int(w) for w in k[z[0]]), X[z], W[z], I[z], False

    def points(self, new, old, add=0):
        if self.room.round: yield from self.ballpoints(new, old, add); return
        cells, T, o, N, inb = self.pieces(new, old); self.info.update(pieces=len(T)); s = np.argsort(o, kind="stable")
        w = np.prod(N+add, axis=1)
        for q in np.split(s, np.nonzero(np.diff(o[s]))[0]+1):
            if old is None: q = q[~inb[q]]
            if not len(q): continue
            for u in np.split(q, np.nonzero(np.diff(np.cumsum(w[q])//150000))[0]+1):           # a cell in portions: memory
                X, W, I, J = [], [], [], []
                for n in np.unique(N[u], axis=0):
                    p = u[(N[u] == n).all(1)]; x, v = spread(T[p], n+add); X.append(x); W.append(v); I.append(np.repeat(inb[p], len(v)//len(p))); J.append(np.repeat(p, len(v)//len(p)))
                self.last = np.concatenate(J); yield cells[o[u[0]]], np.concatenate(X), np.concatenate(W), np.concatenate(I), False

    def reading(self, sp_, x, al=0., add=0, old=None): return reading(self, self.points(sp_, old, add), sp_, x, al)


def reading(self, points, sp_, x, al=0.):
    """energy 2 D:D + al |u|^2 of the solved flows x (functions x k) at the solve's points (add=0) or at more: k x k, and by piece"""
    import fast
    k = x.shape[1]; E = np.zeros((k, k)); R = sp_.body.R; Q6 = lean.turn(R); by = {}; npt = 0
    for c, X, w, inb, far in points:
        if X is None: continue
        f = ~inb; X, w, J = X[f], w[f], self.last[f] if hasattr(self, "last") and len(self.last) == len(inb) else np.zeros(f.sum(), int); npt += len(X)
        for g in sp_.groups(X):
            for a in range(0, len(g), 1500):
                o = g[a:a+1500]; Y = X[o]; (S, Z), film, H, ids = sp_.fieldlists(c, Y); q = np.sqrt(w[o])
                B, C = fast.rows((Y-sp_.o)/sp_.h-np.array(c), sp_.h, *S, film, H[1], H[2], q, 0); z = np.concatenate(ids[0]); y = B@x[z]; v = C@x[z]
                if len(Z[0]): B, C = fast.rows(sp_.own(Y)[1], sp_.h, *Z, False, H[1], H[2], q, 0); z = np.concatenate(ids[1]); y = y+np.matmul(Q6, B@x[z]); v = v+np.matmul(R, C@x[z])
                if np.any(H[0]):
                    U, G = sp_.rigid(Y, H); z = x[-6:]
                    for i in range(3):
                        j, m = (i+1) % 3, (i+2) % 3; v[:, i] += U[i]*q[:, None]@z; y[:, i] += np.sqrt(2.)*G[i, i]*q[:, None]@z; y[:, 3+i] += (G[j, m]+G[m, j])*q[:, None]@z
                e = np.einsum('pai,paj->ij', y, y)+al*np.einsum('pai,paj->ij', v, v); E += e; d = np.einsum('pai,pai->p', y, y)+al*np.einsum('pai,pai->p', v, v)
                u, inv = np.unique(J[o], return_inverse=True); t = np.bincount(inv, d)
                for p, s in zip(u, t): by[p] = by.get(p, 0.)+s
    return E, by, npt

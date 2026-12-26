"""Plane power cells: one implicit step in several discrete forms. Small dense code."""
import numpy as np
from scipy.spatial import Delaunay, ConvexHull
from numpy.linalg import solve, eigvalsh, lstsq

def cells(X, box, kind, w=None):
    """X seeds; kind 'per' or 'wall'. Returns faces: i, j (owner of other side), wall flag, A, r, n, c, plus triangles."""
    X = np.asarray(X, float); N = len(X); Lx, Ly = box
    w = np.zeros(N) if w is None else w
    P = [X]; own = [np.arange(N)]; gh = [np.zeros(N, int)]; ids = [np.arange(N)]
    if kind == 'per':
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                if a or b: P.append(X+[a*Lx, b*Ly]); own.append(np.arange(N)); gh.append(np.full(N, 2))
    else:
        for k, (ax, v) in enumerate([(0, 0.), (0, Lx), (1, 0.), (1, Ly)]):
            Q = X.copy(); Q[:, ax] = 2*v-Q[:, ax]; P.append(Q); own.append(np.arange(N)); gh.append(np.full(N, 3))
    P = np.concatenate(P); own = np.concatenate(own); gh = np.concatenate(gh); W = np.tile(w, len(P)//N)
    lo = -np.array([3.2, 3.2])*1.0; hi = np.array(box)+3.2
    k = np.where(((P > lo) & (P < hi)).all(1) | (np.arange(len(P)) < N))[0]
    P, own, gh, W = P[k], own[k], gh[k], W[k]
    if (W == 0).all(): T = Delaunay(P).simplices
    else:
        c0 = P.mean(0); Z = ((P-c0)**2).sum(1)-W
        H = ConvexHull(np.c_[P, Z]); T = H.simplices[H.equations[:, 2] < -1e-12]
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    ar = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    f = ar < 0; T[f] = T[f][:, [0, 2, 1]]; T = T[np.abs(ar) > 1e-13]
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    d1, d2 = b-a, c-a; ar = d1[:, 0]*d2[:, 1]-d1[:, 1]*d2[:, 0]
    s1 = ((d1**2).sum(1)+W[T[:, 0]]-W[T[:, 1]])/2; s2 = ((d2**2).sum(1)+W[T[:, 0]]-W[T[:, 2]])/2
    C = a+np.c_[(s1*d2[:, 1]-s2*d1[:, 1])/ar, (d1[:, 0]*s2-d2[:, 0]*s1)/ar]
    E = {}
    for t in range(len(T)):
        for e in range(3):
            p, q = T[t, e], T[t, (e+1) % 3]; E.setdefault((min(p, q), max(p, q)), []).append((t, p < q))
    F = []
    for (p, q), L in E.items():
        if len(L) != 2 or p >= N: continue
        i, j = p, own[q]
        if gh[q] == 2 and not (p < own[q] or (p == own[q] and tuple(P[q]) > tuple(P[p]))): continue
        if gh[q] == 3 and own[q] != p: continue   # only the own mirror image makes a wall face
        (t1, o1), (t2, o2) = L
        if not o1: t1, t2 = t2, t1                # t1 lies left of p->q
        r = P[q]-P[p]; R = np.hypot(*r); n = r/R; tt = np.array([-n[1], n[0]])
        F.append((i, j, gh[q] == 3, (C[t1]-C[t2])@tt, R, n, (C[t1]+C[t2])/2, P[p], P[q], t1, t2, p, q))
    return F, T, C, P, own, gh, E

def geom(X, box, kind, w=None):
    F, *rest = cells(X, box, kind, w); N = len(X)
    G = dict(i=np.array([f[0] for f in F]), j=np.array([f[1] for f in F]), wall=np.array([f[2] for f in F], bool), A=np.array([f[3] for f in F]),
             r=np.array([f[4] for f in F]), n=np.array([f[5] for f in F]), c=np.array([f[6] for f in F]), xi=np.array([f[7] for f in F]), xj=np.array([f[8] for f in F]), t1=[f[9] for f in F], t2=[f[10] for f in F])
    V = np.zeros(N); di = ((G['c']-G['xi'])*G['n']).sum(1); dj = G['r']-di
    np.add.at(V, G['i'], G['A']*di/2); m = ~G['wall']; np.add.at(V, G['j'][m], (G['A']*dj/2)[m]); G['V'] = V; G['di'] = di
    Lb = np.array(box); X = np.asarray(X)
    G['pairs'] = frozenset((int(a), int(b), *(np.round((d-e-X[b]+X[a])/Lb).astype(int) if kind == 'per' else ())) for a, b, d, e, A in zip(G['i'], G['j'], G['xj'], G['xi'], G['A']) if A > 1e-9)
    G['rest'] = rest; return G

def ops(G, form, beta=1.):
    """K (2N x 2N, energy v.K v/2 = int D:D), rows B, mass m, for velocities a cell, walls at rest."""
    N = len(G['V']); K = np.zeros((2*N, 2*N)); B = np.zeros((N, 2*N)); V = G['V']
    Gr = np.zeros((N, 2, 2, 2*N)) if form == 'F2' else None
    for i, j, wl, A, r, n, c, xi, xj in zip(*(G[k] for k in ('i', 'j', 'wall', 'A', 'r', 'n', 'c', 'xi', 'xj'))):
        if form != 'F2':
            k = A/r*(2 if wl else 1)
            for a in (0, 1):
                K[2*i+a, 2*i+a] += k
                if not wl: K[2*j+a, 2*j+a] += k; K[2*i+a, 2*j+a] -= k; K[2*j+a, 2*i+a] -= k
        if not wl:
            if form == 'F1a': bi, bj = A*n/2, A*n/2
            else: bi, bj = -A/r*(xi-c), A/r*(xj-c)
            for a in (0, 1):
                B[i, 2*i+a] += bi[a]; B[i, 2*j+a] += bj[a]; B[j, 2*i+a] -= bi[a]; B[j, 2*j+a] -= bj[a]
        if form == 'F2':
            q = c-(xi+xj)/2
            for a in (0, 1):
                for b in (0, 1):
                    cj, ci = A*(q[b]/r+n[b]/2), A*(-q[b]/r+n[b]/2)
                    if wl: Gr[i, a, b, 2*i+a] += ci-cj
                    else:
                        Gr[i, a, b, 2*j+a] += cj; Gr[i, a, b, 2*i+a] += ci
                        q_, n_ = q, -n; cj, ci = A*(q_[b]/r+n_[b]/2), A*(-q_[b]/r+n_[b]/2)
                        Gr[j, a, b, 2*i+a] += cj; Gr[j, a, b, 2*j+a] += ci
    if form == 'F2':
        Gr /= V[:, None, None, None]; D = (Gr+Gr.transpose(0, 2, 1, 3))/2
        K += 2*np.einsum('k,kabx,kaby->xy', V, D, D)
        for i, j, wl, A, r, n in zip(*(G[k] for k in ('i', 'j', 'wall', 'A', 'r', 'n'))):
            Gm = Gr[i] if wl else (Gr[i]+Gr[j])/2; R = -np.einsum('abx,b->ax', Gm, r*n)
            for a in (0, 1):
                R[a, 2*i+a] -= 2 if wl else 1
                if not wl: R[a, 2*j+a] += 1
            K += beta*A/r*R.T@R*(.5 if wl else 1)
    return K, B, np.repeat(V, 2)

def kkt(H, g, B, rhs, gauge=True, C=None):
    """least v.Hv/2 - g.v with B v = rhs"""
    n, m = len(H), len(B); s = np.sqrt(np.diag(H)); s[s == 0] = 1
    Hs = H/s/s[:, None]; Bs = B/s; q = np.linalg.norm(Bs, axis=1); q[q == 0] = 1; Bs = Bs/q[:, None]
    M = np.block([[Hs, Bs.T], [Bs, np.zeros((m, m)) if C is None else -C/q/q[:, None]]]); y = lstsq(M, np.r_[g/s, rhs/q], rcond=1e-13)[0] if gauge == 'ls' else None
    if y is None:
        z = q/np.linalg.norm(q); M[n:, n:] -= np.outer(z, z); y = solve(M, np.r_[g/s, rhs/q])   # the sum of the rows is zero: one gauge
    return y[:n]/s, y[n:]/q

def stepcell(X, box, kind, form, wf, a=1e4, w=None, body=None, U=None, gauge=True):
    G = geom(X, box, kind, w); K, B, m = ops(G, form); N = len(X)
    W = wf(X).ravel(); v = np.zeros(2*N)
    fr = np.ones(2*N, bool); rows = np.ones(N, bool)
    if body is not None: fr[np.repeat(body, 2)] = False; rows[body] = False; v[~fr] = U[body].ravel(); W[~fr] = v[~fr]
    H = K+a*np.diag(m); g = a*m*W-H[:, ~fr]@v[~fr]
    v[fr], p = kkt(H[np.ix_(fr, fr)], g[fr], B[np.ix_(rows, fr)], -B[np.ix_(rows, ~fr)]@v[~fr], gauge)
    d = v-W; return a/2*(m*d*d).sum()+v@K@v/2, v.reshape(-1, 2), G, B[:, fr][rows], K, m, p

def stepboth(X, box, wf, a=1e4, w=None, fr='F2'):
    """Cell velocities plus one extra normal speed a face that carries the flux (eliminated here)."""
    G = geom(X, box, 'per', w); K, B, m = ops(G, fr)
    if fr == 'F1b': B = ops(G, 'F1a')[1]
    else: B = ops(dict(G), 'F1a')[1]
    A, r, n, i, j = (G[k] for k in ('A', 'r', 'n', 'i', 'j')); N = len(X); W2 = wf(X)
    w0 = (wf(G['c'])*n).sum(1)-((W2[i]+W2[j])/2*n).sum(1); ha = a*r/2; hv = 4/r; h = ha+hv      # each times A
    D = np.zeros((N, len(A))); f = np.arange(len(A)); np.add.at(D, (i, f), A); np.add.at(D, (j, f), -A); D1 = np.zeros_like(D); np.add.at(D1, (i, f), 1.); np.add.at(D1, (j, f), -1.)
    C = (D/h)@D1.T; w1 = ha*w0/h; W = W2.ravel()
    v, p = kkt(K+a*np.diag(m), a*m*W, B, -D@w1, True, C); wn = w1-(D1.T@p)/h; d = v-W
    E = a/2*(m*d*d).sum()+v@K@v/2+(A*ha/2*(wn-w0)**2+A*hv/2*wn**2).sum()
    G['flux'] = np.abs(B@v+D@wn).max(); G['C'] = C; return E, v, G, B, K, m, p

def stepflux(X, box, wf, a=1e4, w=None, fr='F2'):
    """One normal speed a face; cell velocities are read from the faces and used for friction only."""
    G = geom(X, box, 'per', w); K, B0, m0 = ops(G, fr); A, r, n, i, j, c = (G[k] for k in ('A', 'r', 'n', 'i', 'j', 'c')); N = len(X); nf = len(A); f = np.arange(nf); V = G['V']
    R = np.zeros((N, 2, nf))
    for b in (0, 1): np.add.at(R[:, b], (i, f), A*(c-G['xi'])[:, b]/V[i]); np.add.at(R[:, b], (j, f), -A*(c-G['xj'])[:, b]/V[j])
    R = R.reshape(2*N, nf); Q = np.eye(nf); Q -= sum(n[:, b:b+1]*(R[2*i+b]+R[2*j+b])/2 for b in (0, 1))
    KK = R.T@K@R+Q.T@((4*A/r)[:, None]*Q); B = np.zeros((N, nf)); np.add.at(B, (i, f), A); np.add.at(B, (j, f), -A); m = A*r; W = (wf(c)*n).sum(1)
    u, p = kkt(KK+a*np.diag(m), a*m*W, B, np.zeros(N)); d = u-W; G['R'] = R
    return a/2*(m*d*d).sum()+u@KK@u/2, u, G, B, KK, m, p

def stepface(X, box, wf, a=1e4, w=None):
    """Periodic: one normal speed a face; rows a cell; spin a triangle."""
    G = geom(X, box, 'per', w); A, r, n = G['A'], G['r'], G['n']; nf = len(A); N = len(X)
    T, C, P, own, gh, E = G['rest']; key = {}
    L = np.array(box)
    def kk(p, q):
        i, j = own[p], own[q]; s = np.round((P[q]-P[p]-(X[j]-X[i]))/L).astype(int)
        return i, j, s[0], s[1]
    for f in range(nf):
        s = np.round((G['xj'][f]-G['xi'][f]-(X[G['j'][f]]-X[G['i'][f]]))/L).astype(int); i, j = G['i'][f], G['j'][f]
        key[(i, j, s[0], s[1])] = (f, 1); key[(j, i, -s[0], -s[1])] = (f, -1)
    seen = {}; K = np.zeros((nf, nf))
    for t in range(len(T)):
        c = P[T[t]].mean(0)
        if (c < -1e-9).any() or (c >= L-1e-9).any(): continue
        g = np.zeros(nf)
        for e in range(3):
            f, s = key[kk(T[t, e], T[t, (e+1) % 3])]; g[f] += s*r[f]
        x = P[T[t]]; ar = ((x[1]-x[0])[0]*(x[2]-x[0])[1]-(x[1]-x[0])[1]*(x[2]-x[0])[0])/2
        K += np.outer(g, g)/ar
    B = np.zeros((N, nf)); np.add.at(B, (G['i'], np.arange(nf)), A); np.add.at(B, (G['j'], np.arange(nf)), -A)
    W = (wf(G['c'])*n).sum(1); m = A*r; H = K+a*np.diag(m)
    u, p = kkt(H, a*m*W, B, np.zeros(N)); d = u-W
    return a/2*(m*d*d).sum()+u@K@u/2, u, G, B, K, m, p

def steptri(X, box, wf, a=1e4):
    """Control: edge velocities (2 numbers an edge), a row a triangle, on the triangles of the seeds."""
    G = geom(X, box, 'per'); T, C, P, own, gh, E = G['rest']; L = np.array(box); X = np.asarray(X); key = {}; mids = []; tr = []
    for t in range(len(T)):
        x = P[T[t]]; c = x.mean(0)
        if (c < -1e-9).any() or (c >= L-1e-9).any(): continue
        ee = []
        for e in range(3):
            q = (x[(e+1) % 3]+x[(e+2) % 3])/2; k = tuple(np.round(np.mod(q+1e-7, L), 5))
            if k not in key: key[k] = len(mids); mids.append(np.mod(q, L))
            ee.append(key[k])
        tr.append((ee, x))
    n = len(mids); K = np.zeros((2*n, 2*n)); m = np.zeros(2*n); B = np.zeros((len(tr), 2*n))
    for t, (ee, x) in enumerate(tr):
        ar = ((x[1]-x[0])[0]*(x[2]-x[0])[1]-(x[1]-x[0])[1]*(x[2]-x[0])[0])/2
        g = np.array([[(x[(e+1) % 3]-x[(e+2) % 3])[1], -(x[(e+1) % 3]-x[(e+2) % 3])[0]] for e in range(3)])/(2*ar)*-2
        for p in range(3):
            for b in (0, 1):
                m[2*ee[p]+b] += ar/3; B[t, 2*ee[p]+b] += ar*g[p, b]
                for q in range(3): K[2*ee[p]+b, 2*ee[q]+b] += ar*g[p]@g[q]
    W = wf(np.array(mids)).ravel(); v, p = kkt(K+a*np.diag(m), a*m*W, B, np.zeros(len(B))); d = v-W
    return a/2*(m*d*d).sum()+v@K@v/2, v, G, B, K, m, p

def energy(form, X, box, wf, a=1e4, w=None):
    if form == 'F3': return stepface(X, box, wf, a, w)
    if form in ('F4', 'F4s'): return stepboth(X, box, wf, a, w, 'F2' if form == 'F4' else 'F1b')
    if form in ('F5', 'F5s'): return stepflux(X, box, wf, a, w, 'F2' if form == 'F5' else 'F1b')
    if form == 'T': return steptri(X, box, wf, a)
    return stepcell(X, box, 'per', form, wf, a, w)

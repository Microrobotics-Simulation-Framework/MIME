"""Closed room 9 x 6, box 2.4 x 1.6 along x. Seeds in and round the box ride with it, the others are stirred. args: form m a"""
import numpy as np, sys
from vor import *
form, m_, a = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); H = .8/m_; L = (9., 6.); c0 = np.array([4., 3.02])
np.set_printoptions(precision=3, linewidth=170); rng = np.random.default_rng(4); still = form.endswith('L'); form = form.rstrip('L')
nx, ny = 3*m_, 2*m_
g = np.stack(np.meshgrid((np.arange(nx+2)-(nx+1)/2)*H, (np.arange(ny+2)-(ny+1)/2)*H), -1).reshape(-1, 2)
inb = (np.abs(g) < [1.2, .8]).all(1); mx, my = round(9/H), round(6/H); q = np.stack(np.meshgrid((np.arange(mx)+.5)*9/mx, (np.arange(my)+.5)*6/my), -1).reshape(-1, 2)
q = q+rng.uniform(-.25, .25, q.shape)*H; far = ~(np.abs(q-c0) < [1.2+1.35*H, .8+1.35*H]).all(1)
if still: X0 = q; body0 = None
else: X0 = np.r_[c0+g, q[far]]; ng = len(g)
R1 = np.hypot(1.2+H/2, .8+H/2)+.02; R2 = 2.9
def disp(x, s):   # curl of y chi(r)
    d = x-c0-[s, 0]; r = np.hypot(*d.T)+1e-300; t = np.clip((r-R1)/(R2-R1), 0, 1); ch = 1-t**3*(10-15*t+6*t*t); dc = -30*t*t*(1-t)**2/(R2-R1)
    return np.c_[ch+d[:, 1]*dc*d[:, 1]/r, -d[:, 1]*dc*d[:, 0]/r]
def pos(s):
    if still: return X0
    x = X0.copy(); K = max(1, int(np.ceil(abs(s)*32)))*1; h = s/32/K if s else 0
    K = 32; h = s/K
    for i in range(K):
        t = i*h; A = disp(x, t); B = disp(x+h/2*A, t+h/2); C = disp(x+h/2*B, t+h/2); D = disp(x+h*C, t+h); x = x+h/6*(A+2*B+2*C+D)
    x[:ng] = c0+g+[s, 0]; return x
def bmask(X, s): return (np.abs(X-c0-[s, 0]) < [1.2, .8]).all(1) if still else np.r_[inb, np.zeros(len(X)-ng, bool)]
def swirl(x):
    X, Y = x[:, 0], x[:, 1]; f = X*(9-X)*Y*(6-Y); return np.c_[2*f*X*(9-X)*(6-2*Y), -2*f*Y*(6-Y)*(9-2*X)]/3700.
def solve_(s, U, w0, a=a):
    X = pos(s); b = bmask(X, s); G = geom(X, L, 'wall'); N = len(X); i, j, A, r, n, wl = (G[k] for k in ('i', 'j', 'A', 'r', 'n', 'wall'))
    G['key'] = G['pairs'] | frozenset(np.where(b)[0]+10**6); U = np.asarray(U, float); W = np.zeros((N, 2)) if not w0 else swirl(X)
    if form == 'F3': return face(X, b, G, U, w0, a)
    K = np.zeros((N, N)); B = np.zeros((N, N, 2)); g1 = np.zeros((N, 2)); rh = np.zeros(N); e0 = 0; CC = np.zeros((N, N)); fl = []; w0_ = w0
    for f in range(len(i)):
        p, q = i[f], j[f]
        if b[p] and (wl[f] or b[q]): continue
        k = A[f]/r[f]; nn = n[f]
        if wl[f]: K[p, p] += 2*k; continue
        if b[p]: p, q, nn = q, p, -nn
        if b[q]: K[p, p] += 2*k; g1[p] += 2*k*U; e0 += k*U@U; rh[p] -= A[f]*nn@U; continue
        K[p, p] += k; K[q, q] += k; K[p, q] -= k; K[q, p] -= k
        if form in ('F1a', 'F4s'): bp = bq = A[f]*nn/2
        else: bp, bq = -k*(X[p]-G['c'][f]), k*(X[q]-G['c'][f])
        if form == 'F4s':
            W2 = W; h = a*r[f]/2+4/r[f]; w0 = (swirl(G['c'][f:f+1])[0]-(W[p]+W[q])/2)@nn if w0_ else 0.; w1 = a*r[f]/2*w0/h; c = A[f]/h
            CC[p, p] += c; CC[q, q] += c; CC[p, q] -= c; CC[q, p] -= c; rh[p] -= A[f]*w1; rh[q] += A[f]*w1; fl.append((p, q, A[f], r[f], h, w0, w1))
        B[p, p] += bp; B[p, q] += bq; B[q, p] -= bp; B[q, q] -= bq
    if form == 'F5s':
        F = ~b; idF = np.cumsum(F)-1; ff = [f for f in range(len(i)) if A[f] > 1e-13 and not wl[f] and not b[i[f]] and not b[j[f]]]; fb = [f for f in range(len(i)) if not wl[f] and b[i[f]] != b[j[f]]]
        nq = len(ff); R = np.zeros((N, 2, nq)); R0 = np.zeros((N, 2)); BB = np.zeros((N, nq)); rh = np.zeros(N); eb = 0.; cc = G['c']; V = G['V']
        for t, f in enumerate(ff):
            p, q = i[f], j[f]; R[p, :, t] += A[f]*(cc[f]-X[p])/V[p]; R[q, :, t] -= A[f]*(cc[f]-X[q])/V[q]; BB[p, t] += A[f]; BB[q, t] -= A[f]
        for f in fb:
            p, q, s_ = (i[f], j[f], 1.) if b[j[f]] else (j[f], i[f], -1.); un = s_*n[f]@U; R0[p] += A[f]*un*(cc[f]-X[p])/V[p]; rh[p] -= A[f]*un; ww = swirl(cc[f:f+1])[0] if w0 else np.zeros(2); eb += a/2*A[f]*r[f]/2*(un-s_*n[f]@ww)**2
        ff = np.array(ff); A_, r_, n_ = A[ff], r[ff], n[ff]; W_ = (swirl(cc[ff])*n_).sum(1) if w0 else np.zeros(nq); pi, qi = i[ff], j[ff]
        Qm = np.eye(nq)-sum(n_[:, d:d+1]*(R[pi, d]+R[qi, d])/2 for d in (0, 1)); q0 = -(n_*(R0[pi]+R0[qi])/2).sum(1); h = 4*A_/r_
        Rf = R[F].reshape(-1, nq); Rc = R0[F].ravel(); Kc = np.kron(K[np.ix_(F, F)], np.eye(2)); KK = Rf.T@Kc@Rf+Qm.T@(h[:, None]*Qm); M = A_*r_
        g = Rf.T@(g1[F].ravel()-Kc@Rc)-Qm.T@(h*q0)+a*M*W_; u, p = kkt(KK+a*np.diag(M), g, BB[F], rh[F]); vv = Rf@u+Rc; mis = Qm@u+q0
        E = a/2*(M*(u-W_)**2).sum()+eb+vv@Kc@vv/2-g1[F].ravel()@vv+e0+(h*mis**2).sum()/2; allv = np.zeros((N, 2)); allv[F] = vv.reshape(-1, 2); allv[b] = U; return E, allv, G, BB, M
    F = ~b; nf = F.sum(); V = G['V'][F]; KK = np.kron(K[np.ix_(F, F)]+a*np.diag(V), np.eye(2)); BB = B[np.ix_(F, F)].reshape(nf, -1)
    gg = (g1[F]+a*V[:, None]*W[F]).ravel(); v, p = kkt(KK, gg, BB, rh[F], True, CC[np.ix_(F, F)]); vv = v.reshape(-1, 2)
    E = a/2*(V[:, None]*(vv-W[F])**2).sum()+np.einsum('ia,ij,ja', vv, K[np.ix_(F, F)], vv)/2-(g1[F]*vv).sum()+e0; pa = np.zeros(N); pa[F] = p
    for P_, Q_, A_, r_, h_, w0, w1 in fl: wn = w1-(pa[P_]-pa[Q_])/h_; E += A_*(a*r_/4*(wn-w0)**2+2/r_*wn**2)
    allv = np.zeros((N, 2)); allv[F] = vv; allv[b] = U; return E, allv, G, BB, np.repeat(V, 2)
def face(X, b, G, U, w0, a):
    T, C, P, own, gh, Ed = G['rest']; N = len(X); idx = {}; mass = []; ws = []; rows = []; cs = {}
    for f in range(len(G['i'])):
        if not G['wall'][f] and not (b[G['i'][f]] and b[G['j'][f]]): cs[(G['i'][f], G['j'][f])] = f
    def new(key):
        if key not in idx: idx[key] = len(idx)
        return idx[key]
    for (p, q), f in cs.items():
        if not b[p] and not b[q]: new((p, q))
    def val(p, q):    # circulation along p->q: ({unknown: coefficient}, constant)
        e = P[q]-P[p]; rp, rq = gh[p] == 0, gh[q] == 0; op, oq = own[p], own[q]
        if rp and rq:
            if b[p] and b[q]:
                for d in ((H, 0), (-H, 0), (0, H), (0, -H)):
                    if abs(np.dot(d, e)) < 1e-9*H:
                        k1 = np.argmin(((X-P[p]-d)**2).sum(1)); k2 = np.argmin(((X-P[q]-d)**2).sum(1))
                        if not b[k1] and not b[k2]: cc, k = val(k1, k2); return {x: -y for x, y in cc.items()}, 2*U@e-k
                return {}, U@e
            if (b[p] or b[q]) and abs(np.abs(e).max()-H) < 1e-9 and np.abs(e).min() < 1e-9: return ({}, U@e)
            if b[p] or b[q]: k = new(('z', min(p, q), max(p, q))); return {k: 1. if p < q else -1.}, 0.
            if (p, q) in idx: return {idx[(p, q)]: np.hypot(*e)}, 0.
            if (q, p) in idx: return {idx[(q, p)]: -np.hypot(*e)}, 0.
            raise RuntimeError('edge')
        if not rp and not rq:
            if op != oq and ((p-0, q) and abs(np.linalg.norm(P[p]-P[q])-np.linalg.norm(X[op]-X[oq])) < 1e-12):
                cc, k = val(op, oq); return {x: -y for x, y in cc.items()}, -k
        elif op == oq: return {}, 0.
        k = new(('z', min(p, q), max(p, q))); return {k: 1. if p < q else -1.}, 0.
    terms = []
    for t in T:
        if (gh[t] > 0).all() or (gh[t] > 0).sum()+sum(gh[x] == 0 and b[own[x]] for x in t) == 3: continue
        x = P[t]; ar = ((x[1]-x[0])[0]*(x[2]-x[0])[1]-(x[1]-x[0])[1]*(x[2]-x[0])[0])/2; cc = {}; k0 = 0.
        for e in range(3):
            c1, k1 = val(t[e], t[(e+1) % 3]); k0 += k1
            for k, y in c1.items(): cc[k] = cc.get(k, 0)+y
        nb = sum(gh[z] == 0 and b[own[z]] for z in t); ng_ = (gh[t] > 0).sum(); wt = .5 if ng_ or nb == 2 else 1.
        if nb == 1:   # on a side (half) or at a corner (three quarters)
            z = [z for z in t if gh[z] == 0 and b[own[z]]][0]; loc = np.abs(P[z]-c0-[S0[0], 0]); wt = .75 if (loc > [1.2-.6*H, .8-.6*H]).all() else .5
        terms.append((cc, k0, wt/ar))
    n = len(idx); K = np.zeros((n, n)); g1 = np.zeros(n); e0 = 0.; mass = np.zeros(n); W = np.zeros(n); B = np.zeros((N, n)); rh = np.zeros(N); eb = 0.
    for cc, k0, s in terms:
        kk = list(cc); y = np.array([cc[k] for k in kk]); K[np.ix_(kk, kk)] += s*np.outer(y, y); g1[kk] -= s*k0*y; e0 += s*k0*k0/2
    for (p, q), f in cs.items():
        A, r, nn = G['A'][f], G['r'][f], G['n'][f]
        if b[p] or b[q]:
            o, sg = (q, -1) if b[p] else (p, 1); rh[o] -= sg*A*nn@U; ww = swirl(G['c'][f:f+1])[0]@nn if w0 else 0.; eb += a/2*A*r/2*(U@nn-ww)**2; continue
        k = idx[(p, q)]; mass[k] = A*r; W[k] = swirl(G['c'][f:f+1])[0]@nn if w0 else 0.; B[p, k] += A; B[q, k] -= A
    F = ~b; v, p = kkt(K+a*np.diag(mass)+1e-13*np.eye(n), g1+a*mass*W, B[F], rh[F]); d = v-W
    E = a/2*(mass*d*d).sum()+v@K@v/2-g1@v+e0+eb; u = np.zeros((N, 2))
    for (p, q), f in cs.items():
        A = G['A'][f]; nn = G['n'][f]; un = U@nn if (b[p] or b[q]) else v[idx[(p, q)]]; u[p] += A*un*(G['c'][f]-X[p]); u[q] -= A*un*(G['c'][f]-X[q])
    u /= G['V'][:, None]; u[b] = U; return E, u, G, B, mass
S0 = [0.]
Q = [((1, 0), 0), ((0, 1), 0), ((0, 0), 1)]
def y(s): S0[0] = s; r = [solve_(s, U, w) for U, w in Q]; return np.array([z[0] for z in r]), np.concatenate([z[1] for z in r])
def key(s): X = pos(s); b = bmask(X, s); return geom(X, L, 'wall')['pairs'] | frozenset(np.where(b)[0]+10**6)
S = np.linspace(0, 1, 65) if m_ < 4 else np.array([.1, .43, .77]); ys = np.array([y(s)[0] for s in S]); mean = ys.mean(0); sl = np.sqrt(np.mean((np.diff(ys, axis=0)*(len(S)-1)/mean)**2, 0))
print(f'{sys.argv[1:]} seeds {len(X0)} energies (box x, box y, swirl) mean', mean, 'range/mean', np.ptp(ys, axis=0)/mean, 'typical slope/mean', sl)
if a > 0 and len(sys.argv) > 4:
    ev = []; ks = [key(s) for s in S]
    for l, r, kl, kr in zip(S, S[1:], ks, ks[1:]):
        if len(ev) >= int(sys.argv[4]): break
        if kl == kr: continue
        for _ in range(50):
            c = (l+r)/2; kc = key(c)
            if kc == kl: l = c
            else: r = c
        ev.append((l+r)/2)
    out = []
    for s in ev:
        o = []
        for d in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
            e1, v1 = y(s+d); e0, v0 = y(s-d); o += [np.abs((e1-e0)/mean).max(), np.abs(v1-v0).max()]
        d = 1e-4; e = [y(s+t*d)[0]/mean for t in (-2, -1, -1e-4, 1e-4, 1, 2)]; F0 = (3*e[2]-4*e[1]+e[0])/(2*d); F1 = (-3*e[3]+4*e[4]-e[5])/(2*d); o.append(np.abs(F1-F0)[0]); out.append(o)
    out = np.array(out)
    if len(out): print('  changes', len(ev), '|dE|/mean 1e-2..1e-6 median', np.median(out[:, 0:10:2], 0), 'max', out[:, 0:10:2].max(0), '\n  |dv| median', np.median(out[:, 1:10:2], 0), 'max', out[:, 1:10:2].max(0), '\n  force step (box x) at a change: median %.3f max %.3f of the mean energy a unit length' % (np.median(out[:, -1]), out[:, -1].max()))

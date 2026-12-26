"""Shares and splines in 3-D (copied from the attacker's code; own shape a solid added): square plate 2 x 2 x .5 level over the floor of a room of 8, gap g. Quarter by mirror, lattice symmetric about the plate's axis.
python s3.py h g centre(0 node,1 cell mid) offz mode(min|sum) G phi(0,1,2) D p small q"""
import sys, os, json, time, numpy as np
PD = int(os.environ.get('DEG', 3)); FLAT = int(os.environ.get('FLAT', 0))      # degree; FLAT = m: film scalar on a plane lattice fixed to the plate (h/m2), times 1, z .. z^(m-1)
from scipy.linalg import cho_factor, cho_solve
IX = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]; HI = np.zeros((3, 3), int)
for n, (i, j) in enumerate(IX): HI[i, j] = HI[j, i] = 4+n
def fun(p, f, f1, f2):
    o = np.empty_like(p); o[0] = f; o[1:4] = f1*p[1:4]
    for n, (i, j) in enumerate(IX): o[4+n] = f1*p[4+n]+f2*p[1+i]*p[1+j]
    return o
def mul(p, q):
    o = np.empty(np.broadcast(p, q).shape); o[0] = p[0]*q[0]
    for i in range(3): o[1+i] = p[1+i]*q[0]+p[0]*q[1+i]
    for n, (i, j) in enumerate(IX): o[4+n] = p[4+n]*q[0]+p[1+i]*q[1+j]+p[1+j]*q[1+i]+p[0]*q[4+n]
    return o
def dplane(X, ax, c, sg): o = np.zeros((10, X.shape[1])); o[0] = sg*(X[ax]-c); o[1+ax] = sg; return o
def dbox(X, lo, hi):       # distance to a (possibly flat) box
    lo, hi = np.array(lo)[:, None], np.array(hi)[:, None]; v = X-np.clip(X, lo, hi); act = (v != 0)*1.; r = np.sqrt((v*v).sum(0)); o = np.empty((10, X.shape[1])); o[0] = r; n = v/r; o[1:4] = n
    for m, (i, j) in enumerate(IX): o[4+m] = ((act[i] if i == j else 0)-n[i]*n[j])/r
    return o
def shares(X, D, g, mode, uG):
    f0 = [dplane(X, d, 0., 1.) for d in range(3)]+[dplane(X, d, 8., -1.) for d in range(3)]; lo, hi = [3., 3., g], [5., 5., g+.5]
    if mode == 'min': f1 = [dbox(X, lo, hi)]
    else:
        f1 = []
        for d in range(3):
            for c in (lo[d], hi[d]): a, b = list(lo), list(hi); a[d] = b[d] = c; f1.append(dbox(X, a, b))
    W = []
    for fs in (f0, f1):
        w = np.zeros((10, X.shape[1]))
        for d in fs: q = d[0]; w += np.where(q < D, fun(d, 1/q-2/D+q/D**2, -1/q**2+1/D**2, 2/q**3), 0.)
        W.append(w)
    s = W[0]+W[1]; s[0] += 1/D; r = fun(s, 1/s[0], -1/s[0]**2, 2/s[0]**3); S = [mul(w, r) for w in W]
    H = [fun(s, s[0]**2*(3-2*s[0]), 6*s[0]*(1-s[0]), 6-12*s[0]) for s in S]; G = sum(fun(s, (s[0]*(1-s[0]))**2, 2*s[0]*(1-s[0])*(1-2*s[0]), 2-12*s[0]+12*s[0]**2) for s in S); chi = -H[0]-H[1]; chi[0] += 1
    if uG < 2: return H, ([chi, G] if uG else [chi])
    F = [chi]+[fun(s, (s[0]*(1-s[0]))**2, 2*s[0]*(1-s[0])*(1-2*s[0]), 2-12*s[0]+12*s[0]**2) for s in S]      # one shape a solid
    if uG >= 4: F += [mul(q, s) for q, s in zip(F[1:3], S)]                                                      # times its share
    if uG in (3, 5):                                                                                                 # and the inverse gap, once
        V = [sum(fun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3) for d in fs) for fs in (f0, f1)]; t = V[0]+V[1]; K = D*mul(mul(*V), fun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3)); k = K[0]
        F.append(mul(G, fun(K, k*k/(1+k), 1-1/(1+k)**2, 2/(1+k)**3)))
    return H, F
def b3(t): u = 1-t; return np.array([[u**3/6, (3*t**3-6*t**2+4)/6, (3*u**3-6*u**2+4)/6, t**3/6], [-u*u/2, (3*t*t-4*t)/2, -(3*u*u-4*u)/2, t*t/2], [u, 3*t-2, 3*u-2, t]])
def b2(t): u = 1-t; o = 1+0*t; return np.array([[u*u/2, .5+t*u, t*t/2], [-u, 1-2*t, t], [o, -2*o, o]])
def b1(t): o = 1+0*t; return np.array([[1-t, t], [-o, o], [0*t, 0*t]])
PH = int(os.environ.get('PHI', PD)); bp = b3 if PH == 3 else b2     # degree of the film scalar
if PD == 2: b3, b2 = b2, b1
R2 = 2**.5
def scurl(k, A):           # strain vector of curl(A e_k); A jets (..., 10 first axis)
    l, m = (k+1) % 3, (k+2) % 3; o = np.zeros((6,)+A.shape[1:]); f = lambda i, j: A[HI[i, j]]      # u_l = d_m A, u_m = -d_l A
    o[l] = R2*f(l, m); o[m] = -R2*f(l, m); sh = lambda i, j: HI[i, j]-4; o[sh(k, l)] = f(k, m); o[sh(k, m)] = -f(k, l); o[sh(l, m)] = f(m, m)-f(l, l); return o
def scross(P, H):          # strain of grad P x grad H
    g = lambda i, l: sum(e*(P[HI[l, j]]*H[1+k]+P[1+j]*H[HI[k, l]]) for j, k, e in (((i+1) % 3, (i+2) % 3, 1), ((i+2) % 3, (i+1) % 3, -1)))
    return np.stack([R2*g(0, 0), R2*g(1, 1), R2*g(2, 2), g(0, 1)+g(1, 0), g(0, 2)+g(2, 0), g(1, 2)+g(2, 1)])
def tens(tx, ty, tz, h):   # jets of all products
    f = lambda a, b, c: (tx[a][:, None, None]*ty[b][None, :, None]*tz[c][None, None]).reshape(-1, tx.shape[-1])/h**(a+b+c)
    return np.stack([f(0, 0, 0), f(1, 0, 0), f(0, 1, 0), f(0, 0, 1), f(2, 0, 0), f(0, 2, 0), f(0, 0, 2), f(1, 1, 0), f(1, 0, 1), f(0, 1, 1)])
def graded(a, b, sp, small, q, extra):
    P = sorted({p for p in sp if a <= p <= b} | {a, b}); o = set(P)
    for i in range(len(P)-1):
        l = P[i+1]-P[i]; s = l/2; o.add(P[i]+s)
        while s > small: s *= q; (P[i] in sp) and o.add(P[i]+s); (P[i+1] in sp) and o.add(P[i+1]-s)
    o = np.unique(np.r_[sorted(o), [e for e in extra if a < e < b]]); return o[np.r_[True, np.diff(o) > 1e-9]]
SEC = {'approach': ((1, 1), [2]), 'slide+tilt': ((-1, 1), [0, 4]), 'spin': ((-1, -1), [5])}
def main(h, g, mid, oz, mode, uG, nphi, D, p, small, q):
    t0 = time.time(); C = np.array([round(12/h)+(.5 if mid else 0)]*2); off = np.array([4-C[0]*h, 4-C[1]*h, -oz*h-2*round(2/h)*h]); Dl = D*h
    lat = lambda d: off[d]+h*np.arange(int(40/h)); ex = [Dl, 8-Dl, 3-Dl, 5+Dl]; bx = graded(4., 8., [5.], small*g, q, list(lat(0))+ex); bz = graded(0., 8., [0., g, g+.5], small*g, q, list(lat(2))+[Dl, 8-Dl, g+.5+Dl, g-Dl])
    bz = np.unique(np.r_[bz, g*np.array([.25, .75])]); gx, gw = np.polynomial.legendre.leggauss(p); gx = (gx+1)/2; gw = gw/2
    mk = lambda b: ((b[:-1, None]+np.diff(b)[:, None]*gx).ravel(), (np.diff(b)[:, None]*gw).ravel()); x, wx = mk(bx); z, wz = mk(bz); c = np.array([4., 4., g+.25]); base = np.array([4., 4., g])
    cx = np.floor((x-off[0])/h).astype(int); cz = np.floor((z-off[2])/h).astype(int); ids = {}; blocks = []; npt = 0
    for ci in np.unique(cx):
        for cj in np.unique(cx):
            for ck in np.unique(cz):
                X, Y, Z = np.meshgrid(x[cx == ci], x[cx == cj], z[cz == ck], indexing='ij'); W = (wx[cx == ci][:, None, None]*wx[cx == cj][None, :, None]*wz[cz == ck]).ravel(); P = np.stack([X.ravel(), Y.ravel(), Z.ravel()])
                k = ~((P[0] < 5) & (P[1] < 5) & (P[2] > g) & (P[2] < g+.5)); P, W = P[:, k], W[k]; npt += len(W)
                if not len(W): continue
                K = 0
                for s in range(0, len(W), 3000):
                    X, w = P[:, s:s+3000], np.sqrt(W[s:s+3000]); H, FF = shares(X, Dl, g, mode, uG); T = (X-off[:, None])/h-np.array([ci, cj, ck])[:, None]; c3 = [b3(t) for t in T]; c2 = [b2(t) for t in T]; B = []; n = X.shape[1]
                    r = X-base[:, None]
                    for m in range(6):     # rigid motions as potentials
                        tot = 0
                        if m < 3: U = np.eye(3)[m]; om = None
                        else: om = np.eye(3)[m-3]; U = np.cross(om, base-c)
                        for kk in range(3):
                            i, j = (kk+1) % 3, (kk+2) % 3; A = np.zeros((10, n)); A[0] = .5*(U[i]*r[j]-U[j]*r[i]); A[1+j] = .5*U[i]; A[1+i] = -.5*U[j]
                            if om is not None and om[kk]: A[0] -= .5*(r*r).sum(0); A[1:4] -= r; A[4:7] -= 1.
                            if A.any(): tot = tot+scurl(kk, mul(H[1], A))
                        B.append(tot[:, None])
                    for F in FF:
                        for kk in range(3): N = tens(*[c2[d] if d == kk else c3[d] for d in range(3)], h); B.append(scurl(kk, mul(F[:, None], N)))
                    c3 = [bp(t) for t in T]
                    if FLAT:
                        ze = X[2]-(g+.25); o = 1+0*ze; tz = np.array([[o, ze, ze*ze][:FLAT], [0*o*h, o*h, 2*ze*h][:FLAT], [0*o, 0*o, 2*o*h*h][:FLAT]]); c3 = [c3[0], c3[1], tz]
                    N = tens(*c3, h)
                    for b in range(nphi): B.append(scross(N, H[1-b][:, None]))
                    B = np.concatenate(B, 1)*w; B = B.transpose(1, 0, 2).reshape(B.shape[1], -1); K = K+B@B.T
                col = [('m', m) for m in range(6)]; ijk = (ci, cj, ck)
                for F in 'abcdef'[:uG+1]:
                    for kk in range(3): nn = [PD if d == kk else PD+1 for d in range(3)]; col += [(F, kk, ci+i, cj+j, ck+l) for i in range(nn[0]) for j in range(nn[1]) for l in range(nn[2])]
                for b in range(nphi): col += [('p%d' % b, 3, ci+i, cj+j, l if FLAT else ck+l) for i in range(PH+1) for j in range(PH+1) for l in range(FLAT or PH+1)]
                blocks.append((K, col))
    out = {}; tot = 0
    for name, (sg, ms) in SEC.items():
        ids = {}; L = []
        for K, col in blocks:
            ix = np.full(len(col), -1); sn = np.zeros(len(col))
            for q_, cc in enumerate(col):
                if cc[0] == 'm':
                    if cc[1] in ms: ix[q_] = ids.setdefault(cc, len(ids)); sn[q_] = 1
                    continue
                F, kk, *m = cc; s = 1
                for d in range(2):
                    par = sg[d] if kk == d else -sg[d]; mm = int(round(2*C[d]+(PH-1 if kk == 3 else PD-2 if kk == d else PD-1)-m[d]))
                    if mm == m[d] and par < 0: s = 0
                    elif mm < m[d]: m[d] = mm; s *= par
                if s and K[q_, q_] > 0: ix[q_] = ids.setdefault((F, kk, *m), len(ids)); sn[q_] = s
            L.append((ix, sn))
        n = len(ids); A = np.zeros((n, n))
        for (K, col), (ix, sn) in zip(blocks, L): k = ix >= 0; np.add.at(A, (ix[k][:, None], ix[k][None, :]), 4*K[np.ix_(k, k)]*sn[k][:, None]*sn[k][None, :])
        mi = np.array([ids[('m', m)] for m in ms]); fr = np.setdiff1d(np.arange(n), mi); d = np.sqrt(np.diag(A)[fr]); Kf = A[np.ix_(fr, fr)]/d[:, None]/d; Lf = A[np.ix_(fr, mi)]/d[:, None]; M = A[np.ix_(mi, mi)]; del A; r = {}
        for rid in (1e-9, 1e-11, 1e-13):
            try: S = Kf.copy(); S[np.diag_indices_from(S)] += rid; f = cho_factor(S, lower=True, overwrite_a=True); y = cho_solve(f, Lf); r[rid] = np.diag(M-2*Lf.T@y+y.T@(Kf@y)).tolist()
            except np.linalg.LinAlgError: r[rid] = None
        out[name] = r; tot += len(fr); out['n_'+name] = len(fr)
    REF = {.1: dict(approach=[8807.8], spin=[69.4493]), .01: dict(approach=[6.9229e6], spin=[332.086])}; REF[.1]['slide+tilt'] = [79.0974, 1138.11]; REF[.01]['slide+tilt'] = [462.544, 771859]
    s = 'h%g g%g mid%d oz%g %s G%d phi%d D%g p%d small%g q%g |' % (h, g, mid, oz, mode, uG, nphi, D, p, small, q)
    for name in SEC: s += ' %s ' % name+' ; '.join(str(None if v is None else [round(100*(a/b-1), 3) for a, b in zip(v, REF[g][name])]) for v in out[name].values())+' |'
    print(s, 'unknowns by sector', [out['n_'+k] for k in SEC], 'pts', 4*npt, '%.0fs' % (time.time()-t0), flush=True)
a = sys.argv[1:]; main(float(a[0]), float(a[1]), int(a[2]), float(a[3]), a[4], int(a[5]), int(a[6]), float(a[7]), int(a[8]), float(a[9]), float(a[10]))

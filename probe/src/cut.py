"""A flat wall at x = q uncovers a line of the lattice; room [q,6] x periodic 4. Velocity = weight * Q2, exact rows, one implicit step."""
import sys, json, numpy as np
from sb import gauss, vert, mid, hat
XR, NY = 6, 4
def fx(kind, ids, x, q):
    d, e = x-q, XR-x; W = d/(1+d)*e/(1+e); W1 = e/(1+e)/(1+d)**2-d/(1+d)/(1+e)**2; o = []
    for i in ids:
        if kind == 'q2': a = (vert(x-i//2) if i % 2 == 0 else mid(x-i//2)); o.append((W*a[0], W1*a[0]+W*a[1]))
        elif kind == 'hat': a = hat(x-i); o.append((a[0], a[1]))
        else:
            l = max(q, i); w = i+1-l; t = (x-l)/w; m = (t > 0) & (t < 1)
            if kind == 'bub': o.append((4*t*(1-t)*m, (4-8*t)/w*m))
            if kind == 'p0': o.append((1.*m, 0*t))
            if kind == 'p1': o.append(((2*t-1)*m, 2/w*m))
            if kind == 'face': r = (x >= i+1) & (x < i+2); o.append((t*m+(i+2-x)*r, m/w-1.*r))
    o = np.array(o); return o[:, 0].T, o[:, 1].T
def fy(kind, y):
    o = []
    for i in range(2*NY if kind == 'q2' else NY):
        t = (y-(i//2 if kind == 'q2' else i)+NY/2) % NY-NY/2
        if kind == 'q2': a = vert(t) if i % 2 == 0 else mid(t)
        elif kind == 'hat': a = hat(t)
        elif kind == 'bub': a = mid(t)
        elif kind == 'odd': b = mid(t); a = (b[0]*(2*t-1), b[1]*(2*t-1)+2*b[0])
        else: m = (t > 0) & (t < 1); a = (1.*m, 0*t) if kind == 'p0' else ((2*t-1)*m, 2.*m)
        o.append((a[0], a[1]))
    o = np.array(o); return o[:, 0].T, o[:, 1].T
def solve(q, arm, a, n=12):
    q = float(q); c0 = int(np.floor(q)); x, wx = gauss(np.r_[q, np.arange(c0+1, XR+1)], n); y, wy = gauss(np.arange(NY+1), n); cells = range(c0, XR)
    Q = (('q2', range(2*c0-0, 2*XR+1)), 'q2'); U, V = [Q], [Q]
    if arm in ('PRb', 'PRf', 'PRg'): U.append((('bub', cells), 'bub')); V.append((('bub', cells), 'bub'))
    if arm in ('PRf', 'PRg'): U.append((('face', range(c0, XR-1)), 'bub'))
    if arm == 'PRg': U.append((('face', range(c0, XR-1)), 'odd'))
    P = [(('hat', range(c0, XR+1)), 'hat')] if arm == 'HT' else [(('p0', cells), 'p0'), (('p1', cells), 'p0'), (('p0', cells), 'p1')]
    ev = lambda G: [(fx(*g[0], x, q), fy(g[1], y)) for g in G]
    U, V, P = ev(U), ev(V), ev(P)
    def g(A, m, k, B, mm, kk): return np.block([[np.kron((i[0][m]*wx[:, None]).T @ j[0][mm], (i[1][k]*wy[:, None]).T @ j[1][kk]) for j in B] for i in A])
    k = 2*np.pi/NY; X = (x-1)**2*(XR-x)**2/20; X1 = (2*(x-1)*(XR-x)**2-2*(x-1)**2*(XR-x))/20; Y = np.sin(k*y+.4)+.5*np.cos(2*k*y+1); Y1 = k*np.cos(k*y+.4)-k*np.sin(2*k*y+1)
    T1 = [((X[:, None],), (Y1[:, None],))]; T2 = [((-X1[:, None],), (Y[:, None],))]
    M = lambda G: g(G, 0, 0, G, 0, 0)
    xy = g(U, 0, 1, V, 1, 0)
    A = np.block([[a*M(U)+2*g(U, 1, 0, U, 1, 0)+g(U, 0, 1, U, 0, 1), xy], [xy.T, a*M(V)+2*g(V, 0, 1, V, 0, 1)+g(V, 1, 0, V, 1, 0)]])
    B = np.c_[g(P, 0, 0, U, 1, 0), g(P, 0, 0, V, 0, 1)]; b = a*np.r_[g(U, 0, 0, T1, 0, 0)[:, 0], g(V, 0, 0, T2, 0, 0)[:, 0]]; ww = a*(M(T1)+M(T2))[0, 0]
    s = A.diagonal(); s = np.where(s > 0, s, 1)**-.5*(A.diagonal() > 0); kp = s > 0; A = (A*s*s[:, None])[kp][:, kp]; b = (b*s)[kp]; B = (B*s)[:, kp]
    l, Qm = np.linalg.eigh(A); ok = l > 1e-13; Z = Qm[:, ok]/l[ok]**.5; BZ = B @ Z; r = np.linalg.norm(BZ, axis=1); kr = r > 1e-200; BZ = BZ[kr]/r[kr][:, None]; bz = Z.T @ b
    _, S, Vt = np.linalg.svd(BZ, full_matrices=False); rk = S > 1e-10*S[0]; z = Vt[rk] @ bz
    free = ww/2-bz @ bz/2; return free+z @ z/2, z @ z/2, (int(kp.sum()), int(ok.sum()), int(kr.sum()), int(rk.sum()), float(S[rk][-1]))
if __name__ == '__main__':
    for a in (1e4, 1.):
        for arm in ('PR', 'PRb', 'PRf', 'PRg', 'HT'):
            E0 = solve(1.03, arm, a)[0]; r = []
            for m in 10.0**-np.arange(1, 8): p, q = solve(1-m/2, arm, a), solve(1+m/2, arm, a); r.append((p[0]-q[0])/E0)
            ts = np.linspace(.3, 1.3, 65); E = np.array([solve(t, arm, a)[0] for t in ts]); d = np.abs(np.diff(E))
            m0 = [(solve(.7-m/2, arm, a)[0]-solve(.7+m/2, arm, a)[0])/E0 for m in (1e-3, 1e-6)]
            print(arm, 'a', a, 'E', '%.4g' % E0, 'dE/E at m=.1..1e-7:', ' '.join('%.1e' % v for v in r), '| off event 1e-3,1e-6: %.1e %.1e' % tuple(m0), '| S scan %.1f' % (d.max()/np.median(d)), p[2], q[2], flush=True)

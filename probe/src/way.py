"""push.py (R10APS): friction along the way of a step, from the text of the rule. Own film law for any convex outline (discs, polygons, flat walls).
Bodies: ('disc', R), ('poly', corners in the body's frame), ('wall', n, e): room side n . x <= e. Places (x, y, angle)."""
import numpy as np
GX, GW = np.polynomial.legendre.leggauss(10); G16 = np.polynomial.legendre.leggauss(16)
rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
cross = lambda a, b: a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]
def world(b, q): return b[1]@rot(q[2]).T+q[:2]
def onseg(p, P):                                          # nearest point of a polygon's rim to p
    e = np.roll(P, -1, 0)-P; t = np.clip(((p-P)*e).sum(1)/(e*e).sum(1), 0, 1); z = P+t[:, None]*e; return z[np.hypot(*(z-p).T).argmin()]
def near(A, a, B, b):
    """nearest points of A and B, unit vector from A to B, signed gap"""
    if B[0] == 'wall':
        n = np.array(B[1], float)
        if A[0] == 'disc': p = a[:2]+A[1]*n
        else: P = world(A, a); p = P[(P@n).argmax()]
        g = B[2]-p@n; return p, p+g*n, n, g
    if A[0] == B[0] == 'disc': r = b[:2]-a[:2]; d = np.hypot(*r); n = r/d; return a[:2]+A[1]*n, b[:2]-B[1]*n, n, d-A[1]-B[1]
    if A[0] == 'disc': z = onseg(a[:2], world(B, b)); r = z-a[:2]; d = np.hypot(*r); n = r/d; return a[:2]+A[1]*n, z, n, d-A[1]
    if B[0] == 'disc': p, z, n, g = near(B, b, A, a); return z, p, -n, g
    P, Q = world(A, a), world(B, b); L = [(onseg(q, P), q) for q in Q]+[(p, onseg(p, Q)) for p in P]; p, z = min(L, key=lambda v: np.hypot(*(v[1]-v[0]))); d = np.hypot(*(z-p)); return p, z, (z-p)/d, d
def grad(A, a, B, b):
    """gap and its slope by the six speeds (A's x, y, turn, B's x, y, turn)"""
    p, z, n, g = near(A, a, B, b); G = np.zeros(6); G[:2] = -n; G[2] = -cross(p-a[:2], n)
    if B[0] != 'wall': G[3:5] = n; G[5] = cross(z-b[:2], n)
    return g, G
def size(A): return A[1] if A[0] == 'disc' else np.sqrt((A[1]**2).sum(1).mean()/2) if A[0] == 'poly' else 1.
def secant(A, B, d, dg, G):
    """what the slope G lacks so that it gives exactly the change of gap dg for the way d: put along the pair's RELATIVE way (a common travel stays blind)"""
    v = np.r_[d[:2]-d[3:5], size(A)**2*d[2], d[3:5]-d[:2], size(B)**2*d[5]]; m = (v[3:5]@v[3:5])+size(A)**2*d[2]**2+size(B)**2*d[5]**2; return np.zeros(6) if m < 1e-30 else (dg-G@d)/m*v
def height(A, a, o, t, n, side):                          # outline as height along n over x along t
    if A[0] == 'wall': return (lambda x: 0*x), -3., 3., []
    if A[0] == 'disc': r = a[:2]-o; c, h = r@t, r@n; return (lambda x: h+side*np.sqrt(np.maximum(A[1]**2-(x-c)**2, 0))), c-A[1], c+A[1], []
    P = world(A, a)-o; X, Y = P@t, P@n; m = len(X)
    def f(x):
        y = np.full(len(x), -np.inf*side)
        for i in range(m):
            j = (i+1) % m; w = X[j]-X[i]
            if abs(w) < 1e-13: continue
            s = (x-X[i])/w; k = (s > -1e-12) & (s < 1+1e-12); z = Y[i]+s*(Y[j]-Y[i]); y = np.where(k, np.maximum(y, z) if side > 0 else np.minimum(y, z), y)
        return y
    return f, X.min(), X.max(), list(X)
def film(A, a, B, b, g=None, extra=None):
    """the law's friction table (6 x 6): through-flow 12 (D - h u_mean)^2 / h^3 with its constant least, and shear^2 / h less the turning both share. g: gap put in place of the outlines' own; extra: row added to the opening speed"""
    p, z, n, g0 = near(A, a, B, b); g = g0 if g is None else g; t = np.array([n[1], -n[0]]); fa, la, ha, ka = height(A, a, p, t, n, 1); fb, lb, hb, kb = height(B, b if B[0] != 'wall' else None, z, t, n, -1); lo, hi = max(la, lb, -3.), min(ha, hb, 3.)
    m = g*2.**np.arange(-1, 24, 1.5); K = np.array([lo, hi]+[v for c in [0.]+ka+kb for v in np.r_[c-m, c, c+m] if lo < v < hi]); K = np.sort(K); K = K[np.r_[True, np.diff(K) > 1e-12]]; x = ((K[1:]+K[:-1])[:, None]/2+np.diff(K)[:, None]/2*GX).ravel(); w = (np.diff(K)[:, None]/2*GW).ravel()
    ya = fa(x); yb = fb(x)+g; h = yb-ya; D = np.zeros((6, len(x))); um = D.copy(); S = D.copy()
    for k, c, y, s in ((0, a[:2]-p, ya, -1.), (3, (b[:2]-z+g*n if B[0] != 'wall' else np.zeros(2)), yb, 1.)):
        X, Y = x-c@t, y-c@n; psi = np.stack([t[0]*Y-n[0]*X, t[1]*Y-n[1]*X, -(X*X+Y*Y)/2]); u = np.stack([t[0]+0*x, t[1]+0*x, -Y]); D[k:k+3] = s*psi; um[k:k+3] = u/2; S[k:k+3] = s*u; S[k+2] += h/2
    if extra is not None: D = D-np.outer(extra, x)
    if B[0] == 'wall': D[3:] = um[3:] = S[3:] = 0
    e = 12*w/h**3; D = D-h*um; D = D-((D@e)/e.sum())[:, None]; return (D*e)@D.T+(S*(w/h))@S.T
def mean(A, a0, a1, B, b0, b1, fault=None):
    """the table's mean while the pair's gap runs evenly from start to end (places even in log of the gap); the pair is moved apart or together along its own gap's slope from the straight way"""
    wall = B[0] == 'wall'; z6 = lambda a, b: np.r_[a, np.zeros(3) if wall else b]; g0, g1 = near(A, a0, B, b0)[3], near(A, a1, B, b1)[3]; d = z6(a1, b1)-z6(a0, b0); L = np.log(g1/g0); u, w = (G16[0]+1)/2, G16[1]/2
    if abs(L) < 1e-9: s = u; g = g0+u*(g1-g0)
    else: g = g0*np.exp(L*u); s = (g-g0)/(g1-g0); w = w*np.exp(L*u)*L/np.expm1(L)
    M = 0.
    for si, gi, wi in zip(s, g, w):
        a = a0+si*(a1-a0); b = None if wall else b0+si*(b1-b0)
        for _ in range(6):
            gg, G = grad(A, a, B, b); r = gi-gg
            if abs(r) < 1e-4*gi: break
            if wall: a = a.copy(); a[:2] += r*G[:2]
            else: a, b = a.copy(), b.copy(); a[:2] += r*G[:2]/2; b[:2] += r*G[3:5]/2
        M = M+wi*film(A, a, B, b, gi, None if fault == 'nosecant' else secant(A, B, d, g1-g0, grad(A, a, B, b)[1]))
    return M
class Way:
    """all bodies of a form F (b >= 1) with its walls"""
    def __init__(s, F): s.B = [('disc', float(R)) if R else ('poly', np.array(K, float)) for R, K in zip(F.circ[1:], F.K[1:])]; W, H = F.K[0][2]; s.W = [('wall', (-1., 0.), 0.), ('wall', (1., 0.), W), ('wall', (0., -1.), 0.), ('wall', (0., 1.), H)]; s.n = len(s.B); s.P = [(i, j) for i in range(s.n) for j in range(i)]
    def each(s, *Q):                                       # (rows, A, its places, B, its places)
        for i, j in s.P: yield np.r_[3*i:3*i+3, 3*j:3*j+3], s.B[i], [q[i] for q in Q], s.B[j], [q[j] for q in Q]
        for i in range(s.n):
            for w in s.W: yield np.r_[3*i:3*i+3], s.B[i], [q[i] for q in Q], w, [None]*len(Q)
    def gaps(s, q): return np.array([near(A, a[0], B, b[0])[3] for _, A, a, B, b in s.each(q)])
    def slopes(s, q):
        J = []
        for k, A, a, B, b in s.each(q): r = np.zeros(3*s.n); r[k] = grad(A, a[0], B, b[0])[1][:len(k)]; J.append(r)
        return np.array(J)
    def table(s, q): R = np.zeros((3*s.n,)*2); [R.__setitem__(np.ix_(k, k), R[np.ix_(k, k)]+film(A, a[0], B, b[0])[:len(k), :len(k)]) for k, A, a, B, b in s.each(q)]; return R
    def mean(s, q0, q1, fault=None): R = np.zeros((3*s.n,)*2); [R.__setitem__(np.ix_(k, k), R[np.ix_(k, k)]+mean(A, a[0], a[1], B, b[0], b[1], fault)[:len(k), :len(k)]) for k, A, a, B, b in s.each(q0, q1)]; return R
    def at(s, q0, q1, u, fixed=()):
        """W: the places at part u of the step: gaps nearest, each on its own scale, to an even run from start to end; turning runs evenly; fixed bodies stay on their straight way"""
        q = q0+u*(q1-q0); g = s.gaps(q0)+u*(s.gaps(q1)-s.gaps(q0)); ix = [3*b+k for b in range(s.n) if b not in fixed for k in (0, 1)]
        for _ in range(12):
            r = (g-s.gaps(q))/g; d = np.linalg.lstsq(s.slopes(q)[:, ix]/g[:, None], r, rcond=1e-12)[0]; q = q.copy(); q.reshape(-1)[ix] += d; s.left = abs((s.gaps(q)-g)/g).max()
            if abs(d).max() < 1e-15 or s.left < 1e-9: break
        return q
    def rate(s, q0, q1, u, fixed=()): h = 1e-4; return (s.at(q0, q1, u+h, fixed)-s.at(q0, q1, u-h, fixed))/(2*h)
    def turned(s, q0, q1, q):
        """T: the speeds q_end as read at the places q: least change (near gaps first) so that every gap opens at the rate the whole way gives"""
        J = s.slopes(q); g = s.gaps(q); D = []; d = (q1-q0).ravel(); dg = s.gaps(q1)-s.gaps(q0)
        for r, h, (k, A, a, B, b) in zip(J, dg, s.each(q0)): e = np.zeros(6); e[:len(k)] = d[k]; G = np.zeros(6); G[:len(k)] = r[k]; z = np.zeros(3*s.n); z[k] = secant(A, B, e, h, G)[:len(k)]; D.append(z)
        return np.eye(3*s.n)+np.linalg.lstsq(J/g[:, None], np.array(D)/g[:, None], rcond=1e-12)[0]
def weights3(rho):
    """start, middle (gap = geometric mean), end: exact for the powers 0, -1/2, -3/2 of a gap running evenly; rho = start / end gap. -> part of the way of the middle, weights"""
    r = np.sqrt(rho)
    if abs(rho-1) < 1e-3: return .5, np.array([1, 4, 1])/6.
    g = np.array([rho, r, 1.]); return (rho-r)/(rho-1), np.linalg.solve(np.stack([g**0, g**-.5, g**-1.5]), [1., 2/(r+1), 2/(r*(r+1))])

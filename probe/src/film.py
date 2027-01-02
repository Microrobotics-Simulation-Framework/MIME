"""film.py: the closed law of a thin film between two skins, as a friction matrix in the speeds of the two bodies. It only helps to read or to integrate; the form's own friction stays the friction.
A body here = {'R': r} or {'box': [w, h]} or {'poly': corners}; a wall = (direction n towards the wall, distance c: the wall is n . x = c)."""
import numpy as np
X6, W6 = np.polynomial.legendre.leggauss(8); X6, W6 = (X6+1)/2, W6/2; X20, W20 = np.polynomial.legendre.leggauss(20); X20, W20 = (X20+1)/2, W20/2
def corners(b, q): P = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*np.array(b['box'])/2 if 'box' in b else np.array(b['poly'], float); c, s = np.cos(q[2]), np.sin(q[2]); return P@np.array([[c, s], [-s, c]])+q[:2]
def shadow(b, q, t, n, top):
    """the skin seen along n: -> breaks along t, function x -> height along n (top: the far side)"""
    if 'R' in b: c, e, R = q[:2]@t, q[:2]@n, b['R']; sg = 1 if top else -1; return [c-R, c+R], lambda x: e+sg*np.sqrt(np.maximum(R*R-(x-c)**2, 0))
    P = corners(b, q); x, y = P@t, P@n; k = x.argsort(kind='stable'); lo, hi = x.min(), x.max(); E = [(x[i], y[i], x[(i+1) % len(x)], y[(i+1) % len(x)]) for i in range(len(x)) if abs(x[i]-x[(i+1) % len(x)]) > 1e-13]
    def f(z): v = np.stack([np.where((z >= min(a, c)-1e-13)&(z <= max(a, c)+1e-13), b_+(d-b_)*(z-a)/(c-a), -np.inf if top else np.inf) for a, b_, c, d in E]); return v.max(0) if top else v.min(0)
    return list(np.unique(x[k])), f
def pair(a, qa, b, qb, n, mu=1., near=None):
    """films between body a (below, along n) and b (a body, or a number: the wall at that height along n) -> 6 x 6 (wall: 3 x 3) in (U, V, turning) of a, then b; room axes"""
    n = np.asarray(n, float); t = np.array([n[1], -n[0]]); B, f = shadow(a, qa, t, n, True); wall = not isinstance(b, dict)
    if wall: g = lambda x: np.full_like(x, b)
    else: B2, g = shadow(b, qb, t, n, False); lo, hi = max(B[0], B2[0]), min(B[-1], B2[-1]); B = [lo, hi]+[x for x in B+B2 if lo < x < hi]
    lo, hi = min(B), max(B)
    if not hi > lo: return np.zeros((3, 3) if wall else (6, 6))
    if near is None: z = np.unique(np.r_[B, np.linspace(lo, hi, 9)]); near = z[(g(z)-f(z)).argmin()] if 'R' not in a and (wall or 'R' not in b) else qa[:2]@t if 'R' in a else qb[:2]@t
    e = (hi-lo)*.5**np.arange(21); z = np.unique(np.clip(np.r_[B, near, near-e, near+e], lo, hi)); z = z[np.r_[True, np.diff(z) > 1e-13]]; x = (z[:-1, None]+np.diff(z)[:, None]*X6).ravel(); w = (np.diff(z)[:, None]*W6).ravel(); ya, yb = f(x), g(x); h = yb-ya
    def skin(q, y): cx, cy = q[:2]@t, q[:2]@n; o = np.ones_like(x); return np.stack([y-cy, -(x-cx), -((x-cx)**2+(y-cy)**2)/2]), np.stack([o, 0*o, -(y-cy)])
    pa, ua = skin(qa, ya); flow, mean, diff, turn = -pa, ua/2, -ua, np.array([0, 0, .5])
    if not wall: pb, ub = skin(qb, yb); flow, mean, diff, turn = np.r_[flow, pb], np.r_[mean, ub/2], np.r_[diff, ub], np.array([0, 0, .5, 0, 0, .5])
    r = flow-h*mean; W = 12*mu*w/h**3; r = r-((r@W)/W.sum())[:, None]; s = diff/h+turn[:, None]; A = (r*W)@r.T+(s*(mu*w*h))@s.T
    C = np.eye(len(A)); [C.__setitem__((slice(k, k+2), slice(k, k+2)), np.stack([t, n])) for k in range(0, len(A), 3)]; return C.T@A@C
def nearest(a, qa, b, qb):
    """-> direction from a to b, gap, the vector between the nearest points kept long by the radii (RULE B.3's r)"""
    if 'R' in a and 'R' in b: r = (qb-qa)[:2]; d = np.hypot(*r); return r/d, d-a['R']-b['R'], r
    def to(P, x):
        E = np.roll(P, -1, 0)-P; u = np.clip(((x-P)*E).sum(1)/(E*E).sum(1), 0, 1); y = P+u[:, None]*E; k = np.hypot(*(x-y).T).argmin(); return y[k]
    if 'R' in a: y = to(corners(b, qb), qa[:2]); r = y-qa[:2]; d = np.hypot(*r); return r/d, d-a['R'], r
    if 'R' in b: y = to(corners(a, qa), qb[:2]); r = qb[:2]-y; d = np.hypot(*r); return r/d, d-b['R'], r
    P, Q = corners(a, qa), corners(b, qb); c = [(to(Q, p)-p) for p in P]+[q-to(P, q) for q in Q]; d = [np.hypot(*v) for v in c]; k = int(np.argmin(d)); return c[k]/d[k], d[k], c[k]
class Films:
    """every pair and every wall of the scene"""
    def __init__(s, bodies, room, mu=1.): s.b, s.mu, s.n = bodies, mu, len(bodies); W, H = room; s.walls = [(np.array([-1., 0]), 0.), (np.array([1., 0]), W), (np.array([0, -1.]), 0.), (np.array([0, 1.]), H)]; s.list = [(i, j) for i in range(s.n) for j in range(i)]
    def put(s, A, k, R):
        d = np.concatenate([np.arange(3*i, 3*i+3) for i in k]); A[np.ix_(d, d)] += R
    def at(s, q):
        q = np.asarray(q, float).reshape(-1, 3); A = np.zeros((3*s.n, 3*s.n))
        for i in range(s.n):
            for n, c in s.walls: s.put(A, (i,), pair(s.b[i], q[i], c, None, n, s.mu))
        for i, j in s.list: n, g, r = nearest(s.b[i], q[i], s.b[j], q[j]); s.put(A, (i, j), pair(s.b[i], q[i], s.b[j], q[j], n, s.mu))
        return A
    def _way(s, g0, g1):                            # places even in the logarithm of the gap: gaps, part of the step, weights
        L = np.log(g1/g0)
        if abs(L) < 1e-2: return g0+X20*(g1-g0), X20, W20
        g = g0*np.exp(L*X20); return g, (g-g0)/(g1-g0), W20*g*L/(g1-g0)
    def mean(s, q0, q1):
        """the law's mean over the step, every gap running evenly from start to end"""
        q0, q1 = (np.asarray(q, float).reshape(-1, 3) for q in (q0, q1)); A = np.zeros((3*s.n, 3*s.n))
        for i in range(s.n):
            b = s.b[i]
            for n, c in s.walls:
                far = lambda q: c-(q[:2]@n+b['R'] if 'R' in b else (corners(b, q)@n).max()); g0, g1 = far(q0[i]), far(q1[i])
                for g, u, w in zip(*s._way(g0, g1)): q = q0[i]+u*(q1[i]-q0[i]); q[:2] += n*(far(q)-g); s.put(A, (i,), w*pair(b, q, c, None, n, s.mu))
        for i, j in s.list:
            a, b = s.b[i], s.b[j]; n0, g0, r0 = nearest(a, q0[i], b, q0[j]); n1, g1, r1 = nearest(a, q1[i], b, q1[j]); n = (r0+r1)/(np.hypot(*r0)+np.hypot(*r1)); both = 'R' in a and 'R' in b
            for g, u, w in zip(*s._way(g0, g1)):
                p, q = q0[i]+u*(q1[i]-q0[i]), q0[j]+u*(q1[j]-q0[j])
                if both: m = (p+q)[:2]/2; nn = n/np.hypot(*n); d = (g+a['R']+b['R'])*nn; p[:2], q[:2] = m-d/2, m+d/2; R = pair(a, p, b, q, nn, s.mu)
                else: nn, gg, r = nearest(a, p, b, q); q[:2] += nn*(g-gg); R = pair(a, p, b, q, nn, s.mu)
                s.put(A, (i, j), w*R)
        return A
def gaps(bodies, room, q):
    """gaps of every body to every wall and of every pair, with slopes in the places: round bodies, real or complex"""
    W, H = room; n = len(bodies); g, J = [], []
    for i, b in enumerate(bodies):
        for k, sg, c in ((0, 1, 0.), (0, -1, W), (1, 1, 0.), (1, -1, H)): d = np.zeros(3*n, q.dtype); d[3*i+k] = sg; g.append(sg*(q[i, k]-c)-b['R']); J.append(d)
        for j in range(i): r = q[i, :2]-q[j, :2]; l = np.sqrt((r*r).sum()); d = np.zeros(3*n, q.dtype); d[3*i:3*i+2] = r/l; d[3*j:3*j+2] = -r/l; g.append(l-b['R']-bodies[j]['R']); J.append(d)
    return np.array(g), np.array(J)
def even_way(bodies, room, q0, q1, free, told_at, s, V1=None):
    """places at the part s of the step, each gap nearest (on its own scale) to the even run from start to end; turning even; told bodies where they are told to be. -> places, rate d/ds (exact: by an imaginary step)"""
    if not all('R' in b for b in bodies): return None
    q0, q1 = q0.astype(complex), q1.astype(complex); z = s+1e-30j; G0, G1 = gaps(bodies, room, q0)[0], gaps(bodies, room, q1)[0]; g = G0+z*(G1-G0); q = q0+z*(q1-q0)
    if told_at is not None: Q, U = told_at(s); q[~free] = (Q+1e-30j*U)[~free]
    d = np.flatnonzero((free[:, None]&np.array([1, 1, 0], bool)).ravel())
    for it in range(60):
        h, J = gaps(bodies, room, q); r = h/g-1; A = J[:, d]/g[:, None]; m = np.linalg.solve(A.T@A, -A.T@r); q.reshape(-1)[d] += m
        if abs(m.real).max() < 1e-15 and abs(m.imag).max() < 1e-44 or it > 40: break
    return q.real, q.imag/1e-30

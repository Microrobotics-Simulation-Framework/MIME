"""cells from the outline alone: the wet outline of all solids together as closed curves, each point asks for a size"""
import numpy as np, p4rule4 as p4rule, p4look
from geo import *
from p4place import cellmin
NUM = dict(rho=1.2, gamma=1, kappa=5, eps=2, beta=.7)
def inside(b, X, tol=0.):
    """strictly inside the solid by tol"""
    if isinstance(b, Disc): r = np.hypot(*(X-b.c).T); return r > b.a+tol if b.outer else r < b.a-tol
    s = np.max([(X-V)@N*(-1 if b.outer else 1) for V, N in zip(b.V, b.N)], 0)
    return s > tol if b.outer else s < -tol
def portions(bodies, ib):
    """wet parts of each straight side of body ib: (P, Q, normal into the fluid)"""
    b = bodies[ib]; R = []
    for V, T, L, N in zip(b.V, b.T, b.L, b.N):
        c = [0., L]
        for j, a in enumerate(bodies):
            if j == ib: continue
            if isinstance(a, Disc):
                D = V-a.c; B = D@T; q = B*B-(D@D-a.a**2)
                if q > 0: c += [-B-np.sqrt(q), -B+np.sqrt(q)]
            else:
                for V2, T2, L2, N2_ in zip(a.V, a.T, a.L, a.N):
                    e = T@N2_
                    if abs(e) < 1e-12: continue
                    t = ((V2-V)@N2_)/e; s = (V+t*T-V2)@T2
                    if -1e-13 <= s <= L2+1e-13: c.append(t)
        c = np.unique(np.clip(c, 0, L))
        for u, v in zip(c[:-1], c[1:]):
            if v-u < 1e-12: continue
            m = V+T*(u+v)/2+N*(-1 if b.outer else 1)*1e-9        # a hair into the fluid, so that a side shared by two parts is no wall
            if not any(inside(a, m[None], 0)[0] for j, a in enumerate(bodies) if j != ib): R.append((V+T*u, V+T*v, N*(-1 if b.outer else 1)))
    J = []
    for r in R:                                            # join parts that go straight on
        if J and np.hypot(*(J[-1][1]-r[0])) < 1e-13 and np.allclose(J[-1][2], r[2], atol=1e-12): J[-1] = (J[-1][0], r[1], r[2])
        else: J.append(r)
    return J
def curves(bodies):
    S = []; out = []
    for i, b in enumerate(bodies):
        if isinstance(b, Disc):
            z = np.linspace(0, 2*np.pi, 3); out.append([[1, 0, *b.c, b.a, z[k], z[k+1], -1. if b.outer else 1.] for k in (range(2) if not b.outer else (1, 0))])
        else: S += [(A, B) if not b.outer else (B, A) for A, B, _ in portions(bodies, i)]
    while S:
        L = [S.pop()]
        while np.hypot(*(L[-1][1]-L[0][0])) > 1e-9:
            j = int(np.argmin([np.hypot(*(q[0]-L[-1][1])) for q in S])); assert np.hypot(*(S[j][0]-L[-1][1])) < 1e-9; L.append(S.pop(j))
        out.append([[0, 0, *a, *b, 0, 0] for a, b in L])
    return [(L, k) for k, L in enumerate(out)]
class Cells:
    """want(X, H): cells to be split; count of the cells asked"""
    def __init__(s, bodies, h, f=1.):
        n = dict(NUM); n.update(rho=NUM['rho']/f, eps=NUM['eps']/f, kappa=NUM['kappa']/f, gamma=NUM['gamma']/f); s.w = p4rule.Wanted(curves(bodies), h, 16, n)
    def __call__(s, X, H):
        r = np.zeros(len(X), bool)
        for v in np.unique(H): m = H == v; r[m] = cellmin(s.w.Y, s.w.S, s.w.beta, X[m], v) < v*(1-1e-9)
        return r
class Ratio:
    """asked size of any square cell: its edge over the least size the walls ask there; f scales every size alike"""
    def __init__(s, bodies, h, f=1., fine=6.):
        n = dict(NUM); n.update(rho=NUM['rho']/f, eps=NUM['eps']/f, kappa=NUM['kappa']/f, gamma=NUM['gamma']/f); s.h, s.num, s.cv = h, n, curves(bodies); s.w = p4rule.Wanted(s.cv, h, 16, n, fine=fine, margin=0.)
    def __call__(s, X, H):
        r = np.zeros(len(X))
        for v in np.unique(H): m = H == v; r[m] = v/np.maximum(cellmin(s.w.Y, s.w.S, s.w.beta, X[m], v), 1e-300)
        return r
    def corners(s, part=.01):
        """x, y of every corner of the wet outline and the least box edge there, a part of its distance to the next wall"""
        return np.array([[x, y, part*min(e, 1.)] for x, y, e in s.w.edges]).reshape(-1, 3)
    def look(s, X, H):
        """second search, by dense points on the walls: cells larger than it asks by over a quarter; worst ratio"""
        k = p4look.Look(s.cv, s.h, s.num); q = np.empty(len(X))
        for v in np.unique(H): m = H == v; q[m] = v/cellmin(k.Y, k.S, k.beta, X[m], v)
        return int((q > p4look.TOL).sum())+k.cusps, float(q.max())

"""second-order jets and exact fields for tests with a known answer"""
import numpy as np
class J:
    """value, x, y, xx/2, xy, yy/2"""
    __array_priority__ = 9
    def __init__(s, a): s.a = a
    @staticmethod
    def lin(c, gx, gy): a = np.zeros((6, len(c))); a[0] = c; a[1] = gx; a[2] = gy; return J(a)
    def _j(s, o): return o if isinstance(o, J) else J(np.concatenate([np.broadcast_to(np.asarray(o, float), s.a.shape[1:])[None], np.zeros_like(s.a[1:])]))
    def __add__(s, o): return J(s.a+s._j(o).a)
    __radd__ = __add__
    def __neg__(s): return J(-s.a)
    def __sub__(s, o): return J(s.a-s._j(o).a)
    def __rsub__(s, o): return s._j(o)-s
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.a*o)
        a, b = s.a, o.a; return J(np.stack([a[0]*b[0], a[0]*b[1]+a[1]*b[0], a[0]*b[2]+a[2]*b[0], a[0]*b[3]+a[1]*b[1]+a[3]*b[0], a[0]*b[4]+a[1]*b[2]+a[2]*b[1]+a[4]*b[0], a[0]*b[5]+a[2]*b[2]+a[5]*b[0]]))
    __rmul__ = __mul__
    def f(s, g, g1, g2): a = s.a; return J(np.stack([g, g1*a[1], g1*a[2], g1*a[3]+g2/2*a[1]**2, g1*a[4]+g2*a[1]*a[2], g1*a[5]+g2/2*a[2]**2]))
    def inv(s): v = 1/s.a[0]; return s.f(v, -v*v, 2*v**3)
    def __truediv__(s, o): return s*(o.inv() if isinstance(o, J) else 1/o)
    def __rtruediv__(s, o): return s.inv()*o
    def sqrt(s): v = np.sqrt(np.maximum(s.a[0], 1e-300)); return s.f(v, .5/v, -.25/v**3)
    def sin(s): v, c = np.sin(s.a[0]), np.cos(s.a[0]); return s.f(v, c, -v)
def atan2(y, x):
    r = x*x+y*y; z = np.arctan2(y.a[0], x.a[0]); q = 1/r.a[0]; g = lambda i: (x.a[0]*y.a[i]-y.a[0]*x.a[i])*q       # slopes by the closed form, second ones from (x dy - y dx) / r
    t1 = lambda i: g(i); ax, ay = t1(1), t1(2); fx, fy, gx, gy = x.a, x.a, y.a, y.a
    d = lambda i, k, two: q*(x.a[k]*y.a[i]-y.a[k]*x.a[i]+(x.a[0]*y.a[two]*(2 if two != 4 else 1)-y.a[0]*x.a[two]*(2 if two != 4 else 1)))-g(i)*r.a[k]*q
    return J(np.stack([z, ax, ay, d(1, 1, 3)/2, d(1, 2, 4), d(2, 2, 5)/2]))
def ramp(t, lo, hi):
    """1 below lo, 0 above hi, smooth"""
    z = np.clip((t.a[0]-lo)/(hi-lo), 0, 1); w = 1/(hi-lo); return t.f(1-z**3*(10-15*z+6*z*z), -30*z*z*(1-z)**2*w, -60*z*(1-z)*(1-2*z)*w*w)
def curl(p): a = p.a; return np.stack([a[2], -a[1]]), np.stack([a[4], -a[4], 2*a[5]-2*a[3]])
def vec(p, q): return np.stack([p.a[0], q.a[0]]), np.stack([p.a[1], q.a[2], p.a[2]+q.a[1]])
def add(*F): return sum(f[0] for f in F), sum(f[1] for f in F)
L, H, PHI, CEN = 7.2, 5., .3, np.array([4.6, 3.4]); C_, S_ = np.cos(PHI), np.sin(PHI)
def st(X): x, y = X[:, 0]-CEN[0], X[:, 1]-CEN[1]; return J.lin(C_*x+S_*y+L/2, C_, S_), J.lin(-S_*x+C_*y+H/2, -S_, C_)
def back(s, t): return CEN+np.array([C_*(s-L/2)-S_*(t-H/2), S_*(s-L/2)+C_*(t-H/2)])
ROOM = [back(0, 0).tolist(), back(L, 0).tolist(), back(L, H).tolist(), back(0, H).tolist()]
def walls(X): s, t = st(X); return [s, L-s, t, H-t]
def disc(X, c, R): x = J.lin(X[:, 0]-c[0], 1, 0); y = J.lin(X[:, 1]-c[1], 0, 1); r = (x*x+y*y).sqrt(); return x, y, r, r-R
# ---- slab: layers across the room, lower one of thickness CUT with viscosity m and drag 1/kap
CUT = .437*H
class Slab:
    def __init__(s, m=1., kap=None):
        s.m, s.k = m, kap; c = CUT; P = np.polynomial.polynomial
        if kap is None:                      # m u' = t^2/2 - t0 t + A: unknowns t0, A, B (upper constant)
            u = lambda q, t: (t**3/6-q[0]*t*t/2+q[1]*t)*1.; low = [lambda t: t**3/6/m, lambda t: -t*t/2/m, lambda t: t/m, lambda t: 0*t]; up = [lambda t: t**3/6, lambda t: -t*t/2, lambda t: t, lambda t: 1+0*t]
            il = [c**4/24/m, -c**3/6/m, c*c/2/m, 0.]; iu = [(H**4-c**4)/24, -(H**3-c**3)/6, (H*H-c*c)/2, H-c]
            M = np.array([[up[i](H) for i in range(4)], [up[i](c)-low[i](c) for i in range(4)], [il[i]+iu[i] for i in range(4)]]); q = np.linalg.solve(M[:, 1:], -M[:, 0]); s.q = np.r_[1., q]
        else:
            d = s.d = np.sqrt(kap); e = np.exp(-c/d)          # below: -kap (t - t0) + A exp(-(c-t)/d) + B exp(-t/d); above: t^3/6 - t0 t^2/2 + C t + D
            M = np.array([[kap, e, 1, 0, 0], [-H*H/2, 0, 0, H, 1], [-c*c/2-kap, -1, -e, c, 1], [-c, -1/d, e/d, 1, 0], [kap*c-(H**3-c**3)/6, d*(1-e), d*(1-e), (H*H-c*c)/2, H-c]]); s.q = np.linalg.solve(M, -np.array([0, H**3/6, c**3/6+kap*c, c*c/2+kap, -kap*c*c/2+(H**4-c**4)/24]))
        s.sc = 1/max(abs(s.prof(np.linspace(0, H, 400))[1]))
    def prof(s, t):
        lo = t < CUT; q = s.q; c = CUT; d3 = lambda a, b, C, D, m, t: ((t**4/24+a*t**3/6+b*t*t/2)/m+C*t+D, (t**3/6+a*t*t/2+b*t)/m+C, (t*t/2+a*t+b)/m)
        if s.k is None:
            Y = np.array(d3(-q[1], q[2], 0, 0, s.m, t)); Y1 = np.array(d3(-q[1], q[2], q[3], 0, 1., t)); Yc = d3(-q[1], q[2], 0, 0, s.m, c)[0]-d3(-q[1], q[2], q[3], 0, 1., c)[0]; Y1[0] += Yc; return np.where(lo, Y, Y1)
        t0, A, B, C, D = q; k, d = s.k, s.d; ea, eb = np.exp(-np.maximum(c-t, 0)/d), np.exp(-t/d); f = lambda t, ea, eb: np.array([-k*(t*t/2-t0*t)+A*d*(ea-np.exp(-c/d))+B*d*(1-eb), -k*(t-t0)+A*ea+B*eb, -k+A/d*ea-B/d*eb]); g = lambda t: np.array([t**4/24-t0*t**3/6+C*t*t/2+D*t, t**3/6-t0*t*t/2+C*t+D, t*t/2-t0*t+C])
        G = g(t); G[0] += f(c, 1., np.exp(-c/d))[0]-g(c)[0]; return np.where(lo, f(t, ea, eb), G)
    def field(s, X):
        x, t = st(X); w = (x*(np.pi/L)).sin(); Y = s.prof(t.a[0])*s.sc; return curl(w*w*t.f(*Y))
    def low(s, X): return st(X)[1].a[0] < CUT
    def line(s): return [back(-3, CUT), back(L+3, CUT), back(L+3, -3), back(-3, -3)]              # polygon that covers the lower layer
# ---- bodies
D1 = (back(3.1, 2.3), 1.1); U1 = np.array([1., .4, .5])
def rig(x, y, U): return y*U[0]-x*U[1]-(x*x+y*y)*(U[2]/2)
WARP = 0.
def shares(ds, X=None):
    if WARP and X is not None: ds = [d*(1+WARP*J.lin((2-.5*k)*X[:, 0]+(k-1.3)*X[:, 1], 2-.5*k, k-1.3).sin()) for k, d in enumerate(ds)]          # other distances, same edges
    q = [1/(d*d) for d in ds]; T = sum(q[1:], q[0]); return [a/T for a in q], 1/T
def body_field(X, lam=None):
    x, y, r, d = disc(X, *D1); W = walls(X); S, P = shares([d]+W, X); s, t = st(X); F = [curl(S[0]*rig(x, y, U1)+P*(.5+.25*(s-L/2))*1.6)]
    if lam is not None: T = 1/sum([1/w for w in W], 1/d); a = min(1., 1/lam)*1.5; F.append(vec(T*(.8+.2*(t-H/2))*a, T*(-.4+.3*(s-L/2))*a))
    return add(*F)
DD = [(back(2.1, 2.2), 1.), (back(4.9, 2.7), .8)]; MOD = np.array([[.5, .2, .3, .5, -.3, .4], [-.3, .4, -.5, -.4, .3, 0]]); MOD[1, 5] = -MOD[0, 5]          # x, y, spin, two stretches, swelling (flow out / 2 pi)
def modes(x, y, R): return [y, -x, (x*x+y*y)*-.5, x*y/R, (y*y-x*x)/(2*R)]                         # potentials of the five that keep volume
def seen(x1, y1, x2, y2): return atan2(x2*y1-x1*y2, x1*x2+y1*y2)                                    # angle at which two points are seen; jumps by 2 pi on the line between them only
SIDE = [(back(0, 0), np.array([C_, S_])), (back(L, 0), -np.array([C_, S_])), (back(0, 0), np.array([-S_, C_])), (back(0, H), -np.array([-S_, C_]))]
def sides(X):
    """on every side of the room: the pair's own potential, continued straight inwards"""
    (c1, _), (c2, _) = DD; o = []
    for p, n in SIDE:
        d = J.lin((X-p)@n, *n); q = X-((X-p)@n)[:, None]*n; fx = J.lin(q[:, 0], 1-n[0]*n[0], -n[0]*n[1]); fy = J.lin(q[:, 1], -n[0]*n[1], 1-n[1]*n[1]); A = [(fx-c[0], fy-c[1]) for c in (c1, c2)]; dn = [(x*n[1]-y*n[0])/(x*x+y*y) for x, y in A]; o.append((d, seen(*A[0], *A[1])+d*(dn[0]-dn[1])))
    return o
def foot(X, k):
    """on disc k: the other source's potential, continued straight outwards"""
    (c, R), (o, _) = DD[k], DD[1-k]; x, y, r, d = disc(X, c, R); fx, fy = x/r*R, y/r*R; e = np.array(c)-o; f = np.hypot(*e); e = e/f; u, v = fx+(c[0]-o[0]), fy+(c[1]-o[1]); p, q = u*e[0]+v*e[1], v*e[0]-u*e[1]; q2 = p*p+q*q
    nx, ny = x/r, y/r; np_, nq = nx*e[0]+ny*e[1], ny*e[0]-nx*e[1]; return atan2(q, p)+d*((p*nq-q*np_)/q2)
def swell(X, S, R):
    """volume passes from disc 0 to disc 1: outflow 2 pi there, that much in here, right on both edges, nothing on the room. S: shares of the discs, R: of the four sides"""
    A = [disc(X, *q) for q in DD]; return seen(*A[0][:2], *A[1][:2])+S[0]*foot(X, 0)-S[1]*foot(X, 1)-sum([r*e for r, (_, e) in list(zip(R, sides(X)))[1:]], R[0]*sides(X)[0][1])
def cutoff(X, S, lo=.15, hi=.8):
    """control: the same with a cut-off of fixed shape between the discs' hull and the room instead of the walls' own shares"""
    (c1, R1), (c2, R2) = DD; e = np.array(c2)-c1; D = np.hypot(*e); e = e/D; a = np.clip((X-c1)@e, 0, D); A = [disc(X, *q) for q in DD]; x1, y1, r1, _ = A[0]; r2 = A[1][2]; al = x1*e[0]+y1*e[1]; b = y1*e[0]-x1*e[1]; z = np.where(al.a[0] < 0, 1, np.where(al.a[0] > D, 2, 0))
    ds = np.where(z == 1, r1.a, np.where(z == 2, r2.a, (b*np.where(b.a[0] < 0, -1., 1.)).a))-np.where(z == 0, (al*((R2-R1)/D)+R1).a, 0); ds[0] -= np.where(z == 1, R1, np.where(z == 2, R2, 0)); ds = J(ds*(ds[0] > 0)); W = walls(X); t = ds*sum([1/w for w in W[1:]], 1/W[0]); t = t/(1+t)
    return ramp(t, lo, hi)*seen(*A[0][:2], *A[1][:2])+S[0]*foot(X, 0)-S[1]*foot(X, 1)
def pair_field(X):
    A = [disc(X, *q) for q in DD]; W = walls(X); S, P = shares([a[3] for a in A]+W, X); s, t = st(X); p = P*(.5+.25*(s-L/2))*1.6+swell(X, S[:2], S[2:])*MOD[0, 5]
    for k in (0, 1): p = p+S[k]*sum([m*c for m, c in zip(modes(*A[k][:2], DD[k][1]), MOD[k][:5])][1:], modes(*A[k][:2], DD[k][1])[0]*MOD[k][0])
    return curl(p)
def inner(k, G, lam):
    """energy matrix of a disc's own uniform stretches and swelling: 2 G D:D + lam div^2"""
    a = np.pi*DD[k][1]**2; R = DD[k][1]; return np.diag([0, 0, 0, a*4*G/R**2, a*4*G/R**2, a*(4*G+4*lam)/R**4])
if __name__ == '__main__':
    rng = np.random.default_rng(1); X = np.array([back(*q) for q in rng.random((400, 2))*[L, H]]); e = 1e-5
    for n, F, sol in (('slab 10', Slab(10.).field, 1), ('porous', Slab(1., .01).field, 1), ('body', body_field, 1), ('gas', lambda X: body_field(X, 1.), 0), ('pair', pair_field, 1)):
        Y = X[[all(np.hypot(*(x-c)) > R+.02 for c, R in ([D1] if n in ('body', 'gas') else DD if n == 'pair' else []))for x in X]]; u, E = F(Y); g = [(F(Y+d)[0]-F(Y-d)[0])/2/e for d in (np.array([e, 0]), np.array([0, e]))]; print(n, len(Y), 'strain', abs(np.stack([g[0][0], g[1][1], g[1][0]+g[0][1]])-E).max(), 'size', abs(u).max(), abs(E).max(), 'div', abs(E[0]+E[1]).max())
    a = np.linspace(0, 6.28, 50); b = np.stack([np.cos(a), np.sin(a)], 1)
    for k in (0, 1): c, R = DD[k]; y = b*(R+1e-7); u = pair_field(c+y)[0]; M = MOD[k]; print('edge', k, abs(u-np.stack([M[0]-M[2]*y[:, 1]+M[3]*y[:, 0]/R+M[4]*y[:, 1]/R+M[5]*y[:, 0]/R**2, M[1]+M[2]*y[:, 0]-M[3]*y[:, 1]/R+M[4]*y[:, 0]/R+M[5]*y[:, 1]/R**2])).max())
    print('room', max(abs(pair_field(np.array([back(q, 1e-7) for q in np.linspace(.1, 7, 30)]))[0]).max(), abs(body_field(np.array([back(1e-7, q) for q in np.linspace(.1, 4.9, 30)]), 1.)[0]).max()))

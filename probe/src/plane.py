"""Plane check: stream function = lift + (cut-offs that turn over in D cells) x cubic splines; disc in a round room; drag at rest."""
import sys, json, numpy as np, scipy.sparse as sp
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
R0 = .35
def mul(a, b): return np.array([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3],
                                a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def chain(a, f, f1, f2): return np.array([f, f1*a[1], f1*a[2], f1*a[3]+f2*a[1]**2, f1*a[4]+f2*a[1]*a[2], f1*a[5]+f2*a[2]**2])
def inv(a): return chain(a, 1/a[0], -1/a[0]**2, 2/a[0]**3)
def poly(a, c):
    P = np.polynomial.Polynomial(c); return chain(a, P(a[0]), P.deriv()(a[0]), P.deriv(2)(a[0]))
def dist(x, y, cx, r, sg, exact):
    X = x - cx; q = np.hypot(X, y); d = np.array([exact, sg*X/q, sg*y/q, sg*y*y/q**3, -sg*X*y/q**3, sg*X*X/q**3]); return d
class Grid:                               # conformal annulus map, so both circles are grid lines whatever the gap
    def __init__(s, gap, nx=60, nt=100, g=6):
        e = 1 - R0 - gap; a1, a2 = e - R0, e + R0       # body crosses the axis here; find al with images +-rho
        S = a1 + a2; Q = a1 * a2
        al = ((1 + Q) - np.sqrt((1 + Q)**2 - S**2)) / S if S else 0.
        rho = (a2 - al) / (1 - al * a2); s.x0 = np.log(rho)
        z, w = leggauss(g)
        def P(a, b, n): t = np.linspace(a, b, n + 1); H = (b - a) / n / 2; return ((t[:-1] + t[1:])[:, None] / 2 + H * z).ravel(), np.tile(w * H, n)
        X, wx = P(s.x0, 0, nx); T, wt = P(0, 2 * np.pi, nt); X, T = np.meshgrid(X, T, indexing='ij'); s.X = X.ravel(); s.T = T.ravel()
        W = np.exp(s.X + 1j * s.T); den = 1 + al * W; Z = (W + al) / den; s.z = Z
        J = W * (1 - al**2) / den**2                     # dz/dzeta
        s.w = np.outer(wx, wt).ravel() * abs(J)**2; s.e = e
        s.a = 1 / J; s.b = -(1 - al * W) / den / J**2    # dzeta/dz and its z-derivative: -J'/J^3, J'/J = (1-al W)/(1+al W)
        # distances without cancellation
        s.d0 = -np.expm1(2 * s.X) * (1 - al**2) / abs(den)**2 / (1 + abs(Z))
        # |z-e|^2 - R0^2 is proportional to (|W|^2 - rho^2)/|den|^2
        k = ((1 - e) ** 2 - R0**2) * (1 + al)**2 / (1 - rho**2)
        s.d1 = k * (rho**2) * np.expm1(2 * (s.X - s.x0)) / abs(den)**2 / (abs(Z - e) + R0)
def modes(g):                             # lifts of the body: stream values of the motions towards the wall, along it, spin, constant
    x, y = g.z.real, g.z.imag; o = np.zeros_like(x); i = o + 1; X = x - g.e
    return [np.array([y, o, i, o, o, o]), np.array([-X, -i, o, o, o, o]), np.array([-(X*X + y*y)/2, -X, -y, -i, o, -i]), np.array([i, o, o, o, o, o])]
def ff(J): return np.concatenate([(J[3] - J[5]), 2 * J[4]])
def solve(F, L, cut):                     # least energy over F for the first three lifts, constant free
    d = np.sqrt((F**2).sum(0)) if not sp.issparse(F) else np.sqrt(np.asarray(F.multiply(F).sum(0)).ravel())
    ok = d > 1e-9 * d.max()               # nothing with a wet part this small matters to nine digits
    F = F[:, ok]; d = d[ok]; K = F.T @ F; K = K.toarray() if sp.issparse(K) else K; K = K / np.outer(d, d); r = (F.T @ L) / d[:, None]
    w, V = np.linalg.eigh(K); k = w > cut * w[-1]; y = V[:, k].T @ r; S = L.T @ L - y.T @ (y / w[k][:, None])
    return S[:3, :3] - np.outer(S[:3, 3], S[3, :3]) / S[3, 3], int(k.sum()), float(w[k].min() / w[-1])
def ref(gap, K, N):
    g = Grid(gap, 12, 60, 10); t = (g.X - g.x0) / -g.x0; sw = np.sqrt(np.tile(g.w, 2)); q = -g.x0
    def cplx(f, fx, ft, fxx, fxt, ftt):
        fz = (fx - 1j * ft) / 2; fzz = (fxx - ftt - 2j * fxt) / 4; v = 4 * (fzz * g.a**2 + fz * g.b); return np.concatenate([v.real, -v.imag])
    F = []
    from numpy.polynomial import Polynomial as Po, Legendre as Le
    for n in range(N):
        p = Po([0, 0, 1, -2, 1]) * Le.basis(n, [0, 1]).convert(kind=Po); a, b, c = p(t), p.deriv()(t)/q, p.deriv(2)(t)/q**2
        for k in range(K):
            for C, S, si in ((np.cos(k*g.T), np.sin(k*g.T), -1), (np.sin(k*g.T), np.cos(k*g.T), 1)):
                if k == 0 and si == 1: continue
                F.append(cplx(a*C, b*C, si*k*a*S, c*C, si*k*b*S, -k*k*a*C) * sw)
    F = np.array(F).T; s = 1 - t; L = []
    x, y = g.z.real, g.z.imag; h = np.array([s*s*(3-2*s)]); H = [s*s*(3-2*s), -6*s*(1-s)/q, 6*(1-2*s)/q**2]
    for m in modes(g):                    # lift in the strip's coordinates by the chain rule on H, body value fixed in z
        Hz = np.array([H[1]/2 * g.a]).ravel(); Hzz = H[2]/4 * g.a**2 + H[1]/2 * g.b
        mz = (m[1] - 1j*m[2])/2; mzz = (m[3] - m[5] - 2j*m[4])/4
        v = 4*(Hzz*m[0] + 2*Hz*mz + H[0]*mzz); L.append(np.concatenate([v.real, -v.imag]) * sw)
    return solve(F, np.array(L).T, 1e-13)
def lattice(gap, n, arm, D, off=(.37, .21), nx=60, nt=100, p=3):
    g = Grid(gap, nx, nt); h = 1. / n; Dl = D * h if D > 0 else -D; x, y = g.z.real, g.z.imag; sw = np.sqrt(np.tile(g.w, 2))
    ds = [dist(x, y, 0., 1., -1., g.d0), dist(x, y, g.e, R0, 1., g.d1)]; o = np.zeros((6, len(x))); W = []
    for d in ds:
        v = inv(d) + d / Dl**2; v[0] -= 2 / Dl; W.append(np.where(d[0] < Dl, v, 0.))      # (1 - d/D)^2 / d: slope 0 at D
    T = sum(W); T[0] = T[0] + 1 / Dl; T = inv(T); s = [mul(w, T) for w in W]
    H = [poly(a, [0, 0, 3, -2]) for a in s]; chi = -sum(H); chi[0] = 0
    s0 = T.copy() / Dl
    # value of 1 - S(s0') - S(s1') without cancellation is not needed: only derivatives and products enter to double accuracy
    chi[0] = 1 - H[0][0] - H[1][0]; G = sum(poly(a, [0, 0, 1, -2, 1]) for a in s)
    X = x / h + 200 + off[0]; Y = y / h + 200 + off[1]; ix = np.floor(X).astype(int); iy = np.floor(Y).astype(int); b = BSpline.basis_element(np.arange(p + 2.))
    bx = [[b.derivative(d)(X - ix + k) if d else b(X - ix + k) for d in range(3)] for k in range(p + 1)]; by = [[b.derivative(d)(Y - iy + k) if d else b(Y - iy + k) for d in range(3)] for k in range(p + 1)]
    rows, cols, vals = [], [], []; m = len(x); prof = {'c': [chi], 'cg': [chi, G]}[arm]
    for c, P in enumerate(prof):
        for i in range(p + 1):
            for j in range(p + 1):
                B = np.array([bx[i][0]*by[j][0], bx[i][1]*by[j][0]/h, bx[i][0]*by[j][1]/h, bx[i][2]*by[j][0]/h**2, bx[i][1]*by[j][1]/h**2, bx[i][0]*by[j][2]/h**2])
                v = ff(mul(P, B)) * sw; q = (ix - i) * 1000 + (iy - j) + c * 10**6; vals.append(v); cols.append(np.tile(q, 2)); rows.append(np.arange(2 * m))
    cols = np.concatenate(cols); u, cols = np.unique(cols, return_inverse=True)
    F = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), cols)), shape=(2 * m, len(u)))
    L = np.array([ff(mul(H[1], M)) * sw for M in modes(g)]).T
    return solve(F, L, 1e-12)
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:]); out = []
    for gp in kw['gap'].split(','):
        for n in map(int, kw['n'].split(',')):
            gap = float(gp[:-1]) / n if gp.endswith('h') else float(gp)
            K, N = int(kw.get('K', 24)), int(kw.get('N', 8)); Sr, _, _ = ref(gap, K, N); S2, _, _ = ref(gap, K - 6, N - 2)
            for arm in kw.get('arm', 'c,cg').split(','):
                for D in map(float, kw.get('D', '2').split(',')):
                    S, u, lo = lattice(gap, n, arm, D, nx=int(kw.get('nx', 60)), nt=int(kw.get('nt', 100)))
                    o = dict(gap=gp, n=n, arm=arm, D=D, err=[float('%.3g' % (100*(S[i,i]/Sr[i,i]-1))) for i in range(3)], ref_err=float('%.1e' % (100*max(abs(S2[i,i]/Sr[i,i]-1) for i in range(3)))), ref=[float('%.7g' % Sr[i,i]) for i in range(3)], used=u, lo=float('%.1e' % lo))
                    out.append(o); print(*o.values(), flush=True); json.dump(out, open(sys.argv[1], 'w'))

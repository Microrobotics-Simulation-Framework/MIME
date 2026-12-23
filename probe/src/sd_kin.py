"""SOFT25: carrying a body through GIVEN velocity fields, no solve.
frozen rules (softmove.py):   x <- x + dt u_n(x);  markers the same;  F <- (1 + dt grad u_(n+1)(x_new)) F
read-outs:  markers' area (frozen geo.from_points), sum w J of the points, the area and the J of the points' OWN motion (triangles between first places),
            and one candidate's kinematics: the reference place xi(x) as a Q2 lattice field, read along the motion.
python sd_kin.py OUT.json [quick]"""
import sys, json, time, numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import Delaunay
import geo as G
R = 6.; OFF = np.array([.37, .21]); I2 = np.eye(2)
def smooth(q): q = np.clip(q, 0, 1); return q ** 3 * (10 - 15 * q + 6 * q * q), 30 * q * q * (1 - q) ** 2
class Affine:
    def __init__(f, L, V=(0., 0.), name=''): f.L = np.array(L, float); f.V = np.array(V, float); f.name = name
    def u(f, x, t): return x @ f.L.T + f.V
    def gu(f, x, t): return np.broadcast_to(f.L, (len(x), 2, 2))
    def area(f, T): return float(np.exp(np.trace(f.L) * T))
class Vortex:
    name = 'vortex'
    def u(f, x, t): w = .6 * np.exp(-(x ** 2).sum(1) / 16); return np.stack([-w * x[:, 1], w * x[:, 0]], 1)
    def gu(f, x, t):
        w = .6 * np.exp(-(x ** 2).sum(1) / 16); dw = -w[:, None] * x / 8; g = np.zeros((len(x), 2, 2)); g[:, 0, 0] = -dw[:, 0] * x[:, 1]; g[:, 0, 1] = -dw[:, 1] * x[:, 1] - w; g[:, 1, 0] = dw[:, 0] * x[:, 0] + w; g[:, 1, 1] = dw[:, 1] * x[:, 0]; return g
    def area(f, T): return 1.
class Pattern:
    """drift V plus a squeeze-and-stretch along x of rate a and wavelength L inside r < 3.5 (zero from 5 on).  bound 'body': the pattern travels with the body; 'lattice': it stays in space, its window travels"""
    def __init__(f, L, a=2., bound='body', V=(2., 1.)): f.L, f.a, f.bound, f.V = L, a, bound, np.array(V); f.name = 'pattern a%g L%g %s' % (a, L, bound)
    def _p(f, x, t):
        z = x - f.V * t; r = np.hypot(*z.T); s, ds = smooth((5 - r) / 1.5); win = s; dwin = -ds / 1.5; ph = (z[:, 0] if f.bound == 'body' else x[:, 0]) * 2 * np.pi / f.L; g = f.a * f.L / (2 * np.pi) * np.sin(ph); dg = f.a * np.cos(ph); return z, np.maximum(r, 1e-300), win, dwin, g, dg
    def u(f, x, t): z, r, win, dwin, g, dg = f._p(x, t); u = np.tile(f.V, (len(x), 1)); u[:, 0] += g * win; return u
    def gu(f, x, t): z, r, win, dwin, g, dg = f._p(x, t); G_ = np.zeros((len(x), 2, 2)); G_[:, 0, 0] = dg * win + g * dwin * z[:, 0] / r; G_[:, 0, 1] = g * dwin * z[:, 1] / r; return G_
    def area(f, T): return 1.
def q2(s): return np.stack([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)], -1), np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1], -1)
class Lat:
    """the Q2 lattice interpolant of a field (cell h, nodes h / 2): continuous, its gradient jumps on the lattice lines"""
    def __init__(f, fld, h): f.f, f.h = fld, h; f.name = fld.name + ' via Q2 h%g' % h; f.area = fld.area
    def _b(f, x, t):
        c = np.floor((x - OFF) / f.h); s = (x - OFF) / f.h - c; Nx, Dx = q2(s[:, 0]); Ny, Dy = q2(s[:, 1]); nod = (c[:, None, None, :] + np.stack(np.meshgrid([0, .5, 1], [0, .5, 1], indexing='ij'), -1)[None]) * f.h + OFF; U = f.f.u(nod.reshape(-1, 2), t).reshape(len(x), 3, 3, 2); return U, Nx, Dx, Ny, Dy
    def u(f, x, t): U, Nx, Dx, Ny, Dy = f._b(x, t); return np.einsum('pa,pb,pabi->pi', Nx, Ny, U)
    def gu(f, x, t): U, Nx, Dx, Ny, Dy = f._b(x, t); return np.stack([np.einsum('pa,pb,pabi->pi', Dx, Ny, U), np.einsum('pa,pb,pabi->pi', Nx, Dy, U)], 2) / f.h
def points(h, mp):
    t, w = leggauss(mp); t = (t + 1) / 2; w = w / 2; i = np.arange(np.floor((-R - 1) / h), np.ceil((R + 1) / h)); x1 = ((i[:, None] + t) * h).ravel(); w1 = np.tile(w * h, len(i)); X = np.stack(np.meshgrid(x1 + OFF[0], x1 + OFF[1], indexing='ij'), -1).reshape(-1, 2); W = np.outer(w1, w1).ravel(); m = np.hypot(*X.T) < R; return X[m], W[m]
def tri(X):
    T = Delaunay(X).simplices; a = area3(X, T); T = T[abs(a) > 1e-9]; a = area3(X, T); T[a < 0] = T[a < 0][:, ::-1]; return T
def area3(P, T): a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; return .5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
def frozen(f, T, dt, mp=6, ds=.4, hp=1.):
    X, W = points(hp, mp); x = X.copy(); F = np.tile(I2, (len(X), 1, 1)); n = int(np.ceil(2 * np.pi * R / ds)); th = 2 * np.pi * np.arange(n) / n; mk = R * np.stack([np.cos(th), np.sin(th)], 1); A0 = G.area_moments(np.asarray(G.from_points(mk)))[0]; N = int(round(T / dt)); Tr = tri(X); a0 = area3(X, Tr)
    for k in range(N): t = k * dt; x = x + dt * f.u(x, t); mk = mk + dt * f.u(mk, t); F = (I2 + dt * f.gu(x, t + dt)) @ F
    J = np.linalg.det(F); xn = x + dt * f.u(x, N * dt); a1 = area3(xn, Tr); Jm = a1 / a0; Jc = J[Tr].mean(1) * np.linalg.det(I2 + dt * f.gu(X, 0.))[Tr].mean(1); r = Jm / Jc
    return dict(field=f.name, dt=dt, mp=mp, ds=ds, truth=f.area(T), markers=float(G.area_moments(np.asarray(G.from_points(mk)))[0] / A0), points=float((W * J).sum() / W.sum()), motion=float(area3(x, Tr).sum() / a0.sum()), Jmin=float(J.min()), Jmax=float(J.max()), ratio_med=float(np.median(r)), ratio_1=float(np.quantile(r, .01)), ratio_99=float(np.quantile(r, .99)), off5=int((abs(r - 1) > .05).sum()), ntri=len(Tr), folded=int((a1 < 0).sum()))
class RefMap:
    """candidate: xi(x), the reference place, on Q2 nodes (h / 2 apart) of a box; each step xi_new(node) = xi_old(node - dt u_(n+1)(node)) (read along the motion, first order).  Body = {|xi| < R}."""
    def __init__(m, h, lo=(-17., -17.), hi=(21., 19.)):
        m.h = h; m.lo = np.floor((np.array(lo) - OFF) / h) * h + OFF; n = np.ceil((np.array(hi) - m.lo) / h).astype(int); m.n = n; gx = m.lo[0] + np.arange(2 * n[0] + 1) * h / 2; gy = m.lo[1] + np.arange(2 * n[1] + 1) * h / 2; m.X = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1); m.xi = m.X.copy()
    def ev(m, x, grad=False):
        z = (x - m.lo) / m.h; c = np.clip(np.floor(z), 0, m.n - 1).astype(int); s = np.clip(z - c, 0, 1); Nx, Dx = q2(s[:, 0]); Ny, Dy = q2(s[:, 1]); i = 2 * c[:, 0, None, None] + np.arange(3)[None, :, None]; j = 2 * c[:, 1, None, None] + np.arange(3)[None, None, :]; U = m.xi[i, j]; v = np.einsum('pa,pb,pabi->pi', Nx, Ny, U)
        return (v, np.stack([np.einsum('pa,pb,pabi->pi', Dx, Ny, U), np.einsum('pa,pb,pabi->pi', Nx, Dy, U)], 2) / m.h) if grad else v
    def step(m, f, t, dt): P = m.X.reshape(-1, 2); m.xi = m.ev(P - dt * f.u(P, t + dt)).reshape(m.X.shape)
    def read(m, c, nth=720, nr=48):
        """area of {|xi| < R} (star-shaped about c: bisection on rays) and the mass, the integral of det grad xi over it"""
        th = 2 * np.pi * (np.arange(nth) + .5) / nth; e = np.stack([np.cos(th), np.sin(th)], 1); a = np.zeros(nth); b = np.full(nth, 2.5 * R)
        for _ in range(50): r = .5 * (a + b); ins = np.hypot(*m.ev(c + r[:, None] * e).T) < R; a = np.where(ins, r, a); b = np.where(ins, b, r)
        r = .5 * (a + b); t, w = leggauss(nr); t = (t + 1) / 2; w = w / 2; rr = r[:, None] * t; P = (c + rr[:, :, None] * e[:, None]).reshape(-1, 2); _, g = m.ev(P, True); d = np.linalg.det(g).reshape(nth, nr); return float((.5 * r * r).sum() * 2 * np.pi / nth), float((d * rr * r[:, None] * w).sum() * 2 * np.pi / nth), float(d.min()), float(d.max())
def refmap(f, T, dt, h):
    m = RefMap(h); N = int(round(T / dt)); c = np.zeros((1, 2))
    for k in range(N): c = c + dt * f.u(c, k * dt); m.step(f, k * dt, dt)
    A, Ms, dmin, dmax = m.read(c[0]); A0 = np.pi * R * R; return dict(field=f.name, dt=dt, h=h, truth=f.area(T), area=A / A0, mass=Ms / A0, detmin=dmin, detmax=dmax)
if __name__ == '__main__':
    out = sys.argv[1]; T = 2.; res = dict(frozen=[], refmap=[]); t0 = time.time(); more = len(sys.argv) > 2
    aff = [Affine([[0, -.3], [.3, 0]], name='turn 0.3'), Affine([[.4, 0], [0, -.4]], name='strain 0.4'), Affine([[0, .4], [0, 0]], name='shear 0.4'), Affine([[.1, 0], [0, .1]], name='growth 0.2'), Affine([[.4, -.3], [.3, -.4]], (2., 1.), name='start field (drift, turn, strain)')]
    runs = [(f, dt, 6, .4) for f in aff + [Vortex()] for dt in (.04, .02)] + [(Vortex(), .04, 6, .2), (Vortex(), .04, 12, .4), (Lat(Vortex(), 1.), .04, 6, .4), (Lat(Vortex(), 1.), .04, 12, .4), (Lat(Vortex(), .5), .04, 6, .4), (Lat(aff[4], 1.), .04, 6, .4)]
    runs += [(Pattern(L, bound=b), .04, mp, .4) for b in ('body', 'lattice') for L in (12., 4., 2., 1.) for mp in (6, 12)] + [(Pattern(2., bound='body'), .02, 6, .4), (Lat(Pattern(2., bound='body'), 1.), .04, 6, .4), (Lat(Pattern(2., bound='body'), .5), .04, 6, .4), (Lat(Pattern(2., bound='body'), .5), .04, 12, .4)]
    if more: runs = [(Pattern(L, a=.5, bound='body'), .04, mp, .4) for L in (12., 4., 2., 1.) for mp in (6, 12)] + [(Lat(Pattern(2., a=.5, bound='body'), 1.), .04, 6, .4)]
    for f, dt, mp, ds in runs:
        r = frozen(f, T, dt, mp, ds); res['frozen'].append(r); print('%-38s dt %.2f mp %2d ds %.1f | truth %.5f markers %.5f points %.5f motion %.5f | J %.3g %.3g | motion/carried med %.4f 1%% %.3f 99%% %.3f off>5%% %d of %d folded %d' % (r['field'], dt, mp, ds, r['truth'], r['markers'], r['points'], r['motion'], r['Jmin'], r['Jmax'], r['ratio_med'], r['ratio_1'], r['ratio_99'], r['off5'], r['ntri'], r['folded']), flush=True)
    json.dump(res, open(out, 'w'), indent=0)
    for f, dt, h in ([(aff[1], .04, 1.), (aff[1], .02, 1.), (aff[4], .04, 1.), (aff[4], .02, 1.), (aff[4], .04, .5)] + [(Pattern(L, a=.5, bound='body'), .04, h) for L in (4., 2., 1.) for h in (1., .5)]) if more else [(a, .04, 1.) for a in aff] + [(Vortex(), .04, 1.), (Vortex(), .04, .5), (Vortex(), .02, .5), (Vortex(), .02, 1.)] + [(Pattern(L, bound='body'), .04, h) for L in (12., 4., 2., 1.) for h in (1., .5)] + [(Lat(Pattern(2., bound='body'), 1.), .04, 1.), (Pattern(2., bound='lattice'), .04, 1.)]:
        r = refmap(f, T, dt, h); res['refmap'].append(r); print('refmap %-38s dt %.2f h %.2f | truth %.5f area %.5f mass %.5f | det grad xi %.3g %.3g' % (r['field'], dt, h, r['truth'], r['area'], r['mass'], r['detmin'], r['detmax']), flush=True)
    json.dump(res, open(out, 'w'), indent=0); print('seconds', round(time.time() - t0))

"""1-D model: an elastic bar with its own mesh in a constant-density viscous medium on a fixed lattice of hats, periodic line.
Rules: U (bar with own node velocities, lattice only in the medium, tied at the edge, old field carried by the edge map),
A (as U, no map: flux through the edge, new medium takes the bar's velocity), C (one lattice field, density by volume),
V (one lattice field, bar's inertia on its own node velocities read at the nodes).
python e1.py rule law k rho0 nu h H dt steps [len] [variant]   -> one json line"""
import sys, json, numpy as np
LBOX = 32.0
def law(kind, k):
    if kind == 'soft': return (lambda s: .5 * k * (s - 1) ** 2), (lambda s: k * (s - 1)), (lambda s: k + 0 * s)
    g = 1.4   # gas-like: pressure k / g * s^-g against an outer pressure k / g
    return (lambda s: k / g * (s ** (1 - g) / (g - 1) + s - g / (g - 1))), (lambda s: k / g * (1 - s ** -g)), (lambda s: k * s ** (-g - 1))
class Bar:
    def __init__(b, x0, length, H, rho0, kind, k):
        m = max(1, int(round(length / H))); b.m = m; b.x = x0 + length * np.arange(m + 1) / m; b.L0 = np.full(m, length / m); b.W, b.W1, b.W2 = law(kind, k); b.k = k
        b.M = np.zeros((m + 1, m + 1))
        for e in range(m): b.M[e:e + 2, e:e + 2] += rho0 * b.L0[e] / 6 * np.array([[2, 1], [1, 2.]])
    def pot(b, x): return float(np.sum(b.L0 * b.W(np.diff(x) / b.L0)))
    def grad(b, x): f = b.W1(np.diff(x) / b.L0); g = np.zeros(b.m + 1); g[1:] += f; g[:-1] -= f; return g
    def hess(b, x):
        c = b.W2(np.diff(x) / b.L0) / b.L0; Hs = np.zeros((b.m + 1, b.m + 1)); i = np.arange(b.m); Hs[i, i] += c; Hs[i + 1, i + 1] += c; Hs[i, i + 1] -= c; Hs[i + 1, i] -= c; return Hs
def newton(A, rhs, G, bar, dt, z):
    """minimise z A z / 2 - z rhs + pot(x + dt G z); A symmetric positive definite, pot convex"""
    F = lambda z: .5 * z @ A @ z - z @ rhs + bar.pot(bar.x + dt * G @ z) if np.all(np.diff(bar.x + dt * G @ z) > 0) else np.inf
    f = F(z); it = 0
    if not np.isfinite(f): z = 0 * z; f = F(z)
    for it in range(60):
        x = bar.x + dt * G @ z; g = A @ z - rhs + dt * G.T @ bar.grad(x); Hm = A + dt * dt * G.T @ bar.hess(x) @ G; d = -np.linalg.solve(Hm, g); t = 1.
        if np.abs(g).max() < 1e-13 * (np.abs(rhs).max() + 1e-300): break
        if np.abs(d).max() < 1e-14 * (1 + np.abs(z).max()): break
        while t > 1e-12:
            f1 = F(z + t * d)
            if f1 <= f + 1e-14 * abs(f): break
            t *= .5
        z = z + t * d; f = f1
    x = bar.x + dt * G @ z; g = A @ z - rhs + dt * G.T @ bar.grad(x)
    return z, it, float(np.abs(g).max())
def el2(l): return l / 6 * np.array([[2, 1], [1, 2.]])
def prod(a, b, fa, fb, ga, gb): return (b - a) / 6 * (2 * fa * ga + fa * gb + fb * ga + 2 * fb * gb)
class Seg:
    """a piecewise linear function, jumps allowed: arrays a, b, fa, fb"""
    def __init__(s, a, b, fa, fb): k = np.argsort(a); s.a, s.b, s.fa, s.fb = (np.asarray(v, float)[k] for v in (a, b, fa, fb))
    def sq(s): return float(np.sum(prod(s.a, s.b, s.fa, s.fb, s.fa, s.fb)))
    def at(s, x):
        i = np.clip(np.searchsorted(s.a, x, side='right') - 1, 0, len(s.a) - 1); return s.fa[i] + (s.fb[i] - s.fa[i]) * (x - s.a[i]) / (s.b[i] - s.a[i])
    def cut(s, pts):
        """the same function on the finer pieces made by pts too"""
        p = np.unique(np.concatenate([s.a, s.b[-1:], pts[(pts > s.a[0]) & (pts < s.b[-1])]])); a, b = p[:-1], p[1:]; m = .5 * (a + b); i = np.clip(np.searchsorted(s.a, m, side='right') - 1, 0, len(s.a) - 1); sl = (s.fb[i] - s.fa[i]) / (s.b[i] - s.a[i]); return Seg(a, b, s.fa[i] + sl * (a - s.a[i]), s.fa[i] + sl * (b - s.a[i]))
def skewN(P, c):
    n = len(P); N = np.zeros((n, n)); i = np.arange(n - 1); v = (c[:-1] + c[1:]) / 4; N[i, i + 1] = v; N[i + 1, i] = -v; return N
def massP(P):
    n = len(P); M = np.zeros((n, n))
    for e in range(n - 1): M[e:e + 2, e:e + 2] += el2(P[e + 1] - P[e])
    return M
# ---------------------------------------------------------------- rules U and A
def run_fit(rule, kind, k, rho0, nu, h, H, dt, steps, length, variant, tout):
    rf = 1.; bar = Bar(8.0 + .37 * h, length, H, rho0, kind, k); u0 = lambda x: .6 + .4 * np.sin(2 * np.pi * x / LBOX); vs = u0(bar.x); m = bar.m
    def chain(x):
        A, B = x[-1], x[0] + LBOX; ks = np.arange(int(np.floor(A / h)) + 1, int(np.ceil(B / h))); ks = ks[(ks * h > A) & (ks * h < B)]; return np.concatenate([[A], ks * h, [B]])
    P = chain(bar.x); old = Seg(P[:-1], P[1:], u0(P[:-1]), u0(P[1:])); out = dict(rise=0, maxrise=-1e9, hand=0., handmax=0., handabs=0., fit=0., newt=0, res=0., births=0, deaths=0, series=[], fits=[]); E0 = Eprev = None; t = 0.; nprev = None
    for n in range(steps):
        P = chain(bar.x); nf = len(P) - 2; idx = np.concatenate([[nf + m], np.arange(nf), [nf]]); nz = nf + m + 1; Mm = np.zeros((nz, nz)); Kv = np.zeros((nz, nz)); rhs = np.zeros(nz)
        ksn = set(np.round(P[1:-1] / h).astype(int) % int(round(LBOX / h)))
        if nprev is not None: out['births'] += len(ksn - nprev); out['deaths'] += len(nprev - ksn)
        nprev = ksn
        for e in range(nf + 1):
            l = P[e + 1] - P[e]; ii = idx[e:e + 2]; Mm[np.ix_(ii, ii)] += rf * el2(l); Kv[np.ix_(ii, ii)] += nu / l * np.array([[1, -1], [-1, 1.]])
        o = old.cut(P)
        if variant.startswith('gq'):   # the load by Gauss points on the new pieces only, not cut where the old field has its kinks
            gt, gw = np.polynomial.legendre.leggauss(int(variant[2:])); gt = .5 * (gt + 1); gw = .5 * gw
            for e in range(nf + 1):
                l = P[e + 1] - P[e]; f = old.at(P[e] + l * gt); rhs[idx[e]] += rf * l * np.sum(gw * f * (1 - gt)); rhs[idx[e + 1]] += rf * l * np.sum(gw * f * gt)
        else:
          for a, b, fa, fb in zip(o.a, o.b, o.fa, o.fb):
            e = min(max(np.searchsorted(P, .5 * (a + b)) - 1, 0), nf); l = P[e + 1] - P[e]; ga, gb = (a - P[e]) / l, (b - P[e]) / l; rhs[idx[e]] += rf * prod(a, b, fa, fb, 1 - ga, 1 - gb); rhs[idx[e + 1]] += rf * prod(a, b, fa, fb, ga, gb)
        Kold = .5 * rf * old.sq() + .5 * vs @ bar.M @ vs; Mm[nf:, nf:] += bar.M; rhs[nf:] += bar.M @ vs; G = np.zeros((m + 1, nz)); G[:, nf:] = np.eye(m + 1)
        z0 = np.concatenate([old.at(P[1:-1]), vs]); z, it, res = newton(Mm + dt * Kv, rhs, G, bar, dt, z0); out['newt'] = max(out['newt'], it); out['res'] = max(out['res'], res)
        fit = Kold - .5 * rhs @ np.linalg.solve(Mm, rhs); vs = z[nf:]; xn = bar.x + dt * vs; E = .5 * z @ Mm @ z + bar.pot(xn)
        if E0 is None: E0 = Kold + bar.pot(bar.x); Eprev = E0
        out['fit'] += fit / E0; out['fits'].append(fit / E0); out['fitmin'] = min(out.get('fitmin', 1.), fit / E0); out['fitneg'] = out.get('fitneg', 0) + int(fit < -1e-13 * E0); r = (E - Eprev) / E0; out['maxrise'] = max(out['maxrise'], r); out['rise'] += int(r > 1e-12); Eprev = E
        uc = z[idx]; Mc = massP(P); Kf = .5 * rf * uc @ Mc @ uc; A, B = P[0], P[-1]; A1, B1 = xn[-1], xn[0] + LBOX
        if rule == 'U':
            w = vs[-1] + (vs[0] - vs[-1]) * (P - A) / (B - A); c = uc - w
            if variant == 'notr': up = uc
            else: N = skewN(P, c); up = np.linalg.solve(Mc + .5 * dt * N, (Mc - .5 * dt * N) @ uc)
            s = (B - A) / (B1 - A1); q = up * (1. if variant == 'nosqrt' else np.sqrt(s)); p = A1 + (P - A) / s; p[0], p[-1] = A1, B1; old = Seg(p[:-1], p[1:], q[:-1], q[1:])
        else:   # A: full field, flux through the edge; then the function of the whole line: transported medium, bar's velocity in the bar
            N = skewN(P, uc); N[0, 0] -= .5 * uc[0]; N[-1, -1] += .5 * uc[-1]; up = np.linalg.solve(Mc + .5 * dt * N, (Mc - .5 * dt * N) @ uc)
            a = np.concatenate([P[:-1], bar.x[:-1] + LBOX, P[:-1] + LBOX, bar.x[:-1], P[:-1] - LBOX, bar.x[:-1] - LBOX]); b = np.concatenate([P[1:], bar.x[1:] + LBOX, P[1:] + LBOX, bar.x[1:], P[1:] - LBOX, bar.x[1:] - LBOX]); fa = np.concatenate([up[:-1], vs[:-1], up[:-1], vs[:-1], up[:-1], vs[:-1]]); fb = np.concatenate([up[1:], vs[1:], up[1:], vs[1:], up[1:], vs[1:]])
            g = Seg(a, b, fa, fb).cut(np.array([A1, B1])); kk = (g.a >= A1 - 1e-15) & (g.b <= B1 + 1e-15); old = Seg(g.a[kk], g.b[kk], g.fa[kk], g.fb[kk])
        hd = (.5 * rf * old.sq() - Kf) / E0; out['hand'] += hd; out['handabs'] += abs(hd); out['handmax'] = max(out['handmax'], hd); bar.x = xn; t += dt
        if bar.x[0] > LBOX: bar.x = bar.x - LBOX; old = Seg(old.a - LBOX, old.b - LBOX, old.fa, old.fb)
        if any(abs(t - T) < .5 * dt for T in tout): out['series'].append([round(t, 6), float(.5 * (bar.x[0] + bar.x[-1]) % LBOX), float(bar.x[-1] - bar.x[0]), float(vs.mean())])
    out['E_end'] = E / E0; out['E0'] = E0; out['hsolid'] = 0.; out['fitlast'] = float(np.sum(out.pop('fits')[-10:])); return out
# ---------------------------------------------------------------- rules C and V: one lattice field
def run_lat(rule, kind, k, rho0, nu, h, H, dt, steps, length, variant, tout):
    rf = 1.; N = int(round(LBOX / h)); bar = Bar(8.0 + .37 * h, length, H, rho0, kind, k); u0 = lambda x: .6 + .4 * np.sin(2 * np.pi * x / LBOX); a = u0(np.arange(N) * h); m = bar.m
    M1 = np.zeros((N, N)); i = np.arange(N); M1[i, i] = 2 * h / 3; M1[i, (i + 1) % N] += h / 6; M1[(i + 1) % N, i] += h / 6
    def geom(x):
        """lattice matrices from the pieces: fluid mass, solid mass by volume, viscosity, the stabiliser, the read at the nodes"""
        A, B = x[0], x[0] + LBOX; ks = np.arange(int(np.floor(A / h)) + 1, int(np.ceil(B / h))); p = np.unique(np.concatenate([x, ks * h, [B]])); Mf = np.zeros((N, N)); Ms = np.zeros((N, N)); Kv = np.zeros((N, N)); S = np.zeros((N, N)); R = np.zeros((m + 1, N))
        for j, xj in enumerate(x): kc = int(np.floor(xj / h)); th = xj / h - kc; R[j, kc % N] += 1 - th; R[j, (kc + 1) % N] += th
        for pa, pb in zip(p[:-1], p[1:]):
            if pb - pa < 1e-15: continue
            mid = .5 * (pa + pb); kc = int(np.floor(mid / h)); ii = [kc % N, (kc + 1) % N]; ga, gb = pa / h - kc, pb / h - kc; mm = np.array([[prod(pa, pb, 1 - ga, 1 - gb, 1 - ga, 1 - gb), prod(pa, pb, 1 - ga, 1 - gb, ga, gb)], [0, prod(pa, pb, ga, gb, ga, gb)]]); mm[1, 0] = mm[0, 1]
            if mid < x[-1]:
                e = min(max(np.searchsorted(x, mid) - 1, 0), m - 1); le = x[e + 1] - x[e]; Ms[np.ix_(ii, ii)] += rho0 * bar.L0[e] / le * mm; d = (R[e] - R[e + 1]) / le; d[ii[0]] -= 1 / h; d[ii[1]] += 1 / h; S += (pb - pa) * np.outer(d, d)
            else: Mf[np.ix_(ii, ii)] += rf * mm; Kv[np.ix_(ii, ii)] += nu * (pb - pa) / h ** 2 * np.array([[1, -1], [-1, 1.]])
        return Mf, Ms, Kv, S, R
    Mf, Ms, Kv, S, R = geom(bar.x); vs = R @ a; at = a.copy(); out = dict(rise=0, maxrise=-1e9, hand=0., handmax=0., handabs=0., hsolid=0., fit=0., newt=0, res=0., births=0, deaths=0, series=[]); t = 0.
    Kold = .5 * a @ Mf @ a + (.5 * a @ Ms @ a if rule == 'C' else .5 * vs @ bar.M @ vs); E0 = Eprev = Kold + bar.pot(bar.x)
    for n in range(steps):
        if rule == 'C': Mi = Mf + Ms; rhs = Mi @ at
        else: Mi = Mf + R.T @ bar.M @ R; rhs = Mf @ at + R.T @ bar.M @ vs
        z, it, res = newton(Mi + dt * Kv + dt * dt * bar.k * S, rhs, R, bar, dt, at.copy()); out['newt'] = max(out['newt'], it); out['res'] = max(out['res'], res); a = z; xn = bar.x + dt * R @ a; vs = R @ a
        E = .5 * a @ Mf @ a + (.5 * a @ Ms @ a if rule == 'C' else .5 * vs @ bar.M @ vs) + bar.pot(xn); r = (E - Eprev) / E0; out['maxrise'] = max(out['maxrise'], r); out['rise'] += int(r > 1e-12); Eprev = E
        Nn = np.zeros((N, N)); v = (a + np.roll(a, -1)) / 4; i = np.arange(N); Nn[i, (i + 1) % N] += v; Nn[(i + 1) % N, i] -= v; at = np.linalg.solve(M1 + .5 * dt * Nn, (M1 - .5 * dt * Nn) @ a)
        Mf2, Ms2, Kv, S, R = geom(xn); hf = .5 * (at @ Mf2 @ at - a @ Mf @ a) / E0; hs = .5 * (at @ Ms2 @ at - a @ Ms @ a) / E0 if rule == 'C' else 0.; out['hand'] += hf; out['handabs'] += abs(hf); out['handmax'] = max(out['handmax'], hf); out['hsolid'] += hs; Mf, Ms = Mf2, Ms2; bar.x = xn; t += dt
        if bar.x[0] > LBOX: bar.x = bar.x - LBOX
        if any(abs(t - T) < .5 * dt for T in tout): out['series'].append([round(t, 6), float(.5 * (bar.x[0] + bar.x[-1]) % LBOX), float(bar.x[-1] - bar.x[0]), float(vs.mean())])
    out['E_end'] = E / E0; out['E0'] = E0; out['fitlast'] = 0.; return out
def run(rule, kind, k, rho0, nu, h, H, dt, steps, length=8., variant='', tout=(1., 2., 3., 4.)):
    f = run_fit if rule in 'UA' else run_lat; o = f(rule, kind, float(k), float(rho0), float(nu), float(h), float(H), float(dt), int(steps), float(length), variant, tout); o.update(rule=rule, law=kind, k=float(k), rho0=float(rho0), nu=float(nu), h=float(h), H=float(H), dt=float(dt), steps=int(steps), length=float(length), variant=variant); return o
if __name__ == '__main__':
    a = sys.argv[1:]; print(json.dumps(run(*a[:9], *(a[9:10] and [a[9]]), *(a[10:11] and [a[10]]))))

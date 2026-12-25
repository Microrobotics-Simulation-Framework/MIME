"""(With one addition: a second disc of radius R2, modulus G2 in place of the wall.)
1-D thin-film reference: exact linear Green function of a plane-strain disc under normal pressure, Reynolds film on its lower face, closing-gap law.  No mesh of the solid, no lattice.
python film1.py OUT.json key=value"""
import numpy as np, json, sys
DEF = dict(R=6., G=1., nu=.3, bR=.2, sig=.1, p0r=10., g0d=1., mu=1., dt0=.01, grow_t=1.2, dtmax=1e9, dtev=1e9, tend=4., release=0., pull=.2, gopen=14., reach=.7, n=160, rule=.5, half=0, outer=0, law=1, sub=1, tang=1, shear=0, fix=0, R2=0., G2=0.)
def par(o):
    Es = 2 * o['G'] / (1 - o['nu']); b = o['bR'] * o['R']; P = np.pi * b * b * Es / (4 * o['R']); pm = 2 * P / (np.pi * b); dep = b * b / (2 * o['R']); s = o['sig'] * dep; return b, P, pm, dep, s, o['p0r'] * pm, 4 * o['mu'] * b ** 3 / (P * (2.4 * s) ** 2)
def grid(o):
    b = par(o)[0]; R = o['R']; T = np.arcsin(o['reach']); a = o['bR']; n = o['n']; f = lambda t: 1 / np.hypot(.25 * a + .12 * abs(t - 0) * 0 + .15 * np.maximum(abs(t) - 1.3 * a, 0), 1e-9); t = np.linspace(0, T, 20001); I = np.r_[0, np.cumsum(.5 * (f(t)[1:] + f(t)[:-1]) * np.diff(t))]; u = np.interp(np.linspace(0, I[-1], n + 1), I, t); return np.r_[-u[:0:-1], u]
def kern(o, th):
    """K: nodal pressure (hats in angle) -> outward gap change by the disc's own flattening; terms of the uniform and of the rigid kind kept/dropped as in the text"""
    R, G = o['R'], o['G']; ka = 3 - 4 * o['nu']; A = R / (4 * G) / np.pi; d = np.diff(th); N = len(th); K = np.zeros((N, N))
    def F(x): x = np.where(x == 0, 1e-300, x); return x * np.log(abs(x)) - x                    # int ln|x|
    def H(x): x = np.where(x == 0, 1e-300, x); return .5 * x * x * np.log(abs(x)) - .25 * x * x    # int x ln|x|
    def rem(p):
        a = np.maximum(abs(p), 1e-14)
        if o['half']: return 0 * a
        L = -np.log(2 * np.sin(a / 2)); S1 = np.cos(a) * L - .5 - np.cos(a) / 4; S2 = .5 + np.cos(a) / 4 - np.sin(a) * (np.pi - a) / 2; return (ka - 1) * R / (4 * G) / (2 * np.pi) + A * ((ka + 1) * S1 + (1 - ka) * S2) + A * (ka + 1) * np.log(a)
    z, w = np.polynomial.legendre.leggauss(6); z = .5 * (z + 1); w = .5 * w
    for e in range(N - 1):
        x0, x1 = th[e] - th, th[e + 1] - th; I0 = F(x1) - F(x0); I1 = (H(x1) - H(x0) - x0 * I0) / d[e]; r = rem(th[e] + z * d[e] - th[:, None]) * w * d[e]; K[:, e] += -A * (ka + 1) * (I0 - I1) + r @ (1 - z); K[:, e + 1] += -A * (ka + 1) * I1 + r @ z
    return K
def kernt(o, th):
    """the same for the shift along the face"""
    R, G = o['R'], o['G']; ka = 3 - 4 * o['nu']; A = R / (4 * G) / np.pi; d = np.diff(th); N = len(th); K = np.zeros((N, N)); z, w = np.polynomial.legendre.leggauss(12); z = .5 * (z + 1); w = .5 * w
    for e in range(N - 1):
        f = th[:, None] - (th[e] + z * d[e]); a = abs(f); L = -np.log(2 * np.sin(a / 2)); S = (np.pi - a) / 2; k = (ka - 1) * (np.cos(a) * S - np.sin(a) / 4) - (ka + 1) * np.sin(a) * (L + .25); r = A * np.sign(f) * k * w * d[e]; K[:, e] += r @ (1 - z); K[:, e + 1] += r @ z
    return K
def exact(e):
    """rigid disc, half-plane of fluid, gap e (over R): resistances over 4 pi mu: closing, sliding (turning held), turning x R^2"""
    a = np.arccosh(1 + e); return 1 / (a - np.tanh(a)), 1 / a, 1 / np.tanh(a)
def run(o):
    b, P, pm, dep, s, p0, ts = par(o); R, mu = o['R'], o['mu']; th = grid(o); N = len(th); K = kern(o, th); x = R * (th if o['half'] else np.sin(th)); sh = R * (th ** 2 / 2 if o['half'] else 1 - np.cos(th)); C = np.ones(N) if o['half'] else np.cos(th); dth = np.diff(th); w = np.zeros(N); w[:-1] += R * dth / 2; w[1:] += R * dth / 2; dx = np.diff(x); wx = np.zeros(N); wx[:-1] += dx / 2; wx[1:] += dx / 2; i = np.arange(1, N - 1); n = len(i); Kt = kernt(o, th) * (o['tang'] and not o['half']); KC = C[:, None] * K - np.sin(th)[:, None] * Kt; KQ = KC.copy()
    if o['R2']: t2 = np.arcsin(x / o['R2']); o2 = dict(o, R=o['R2'], G=o['G2'] or o['G']); C2 = np.cos(t2); K2 = kern(o2, t2); KC2 = C2[:, None] * K2 - np.sin(t2)[:, None] * kernt(o2, t2); sh = sh + o['R2'] * (1 - C2); KQ = KQ + KC2 * (C2 / C) ** 2; KC = KC + KC2
    X0 = x.copy(); wx0 = wx.copy(); dx0 = dx.copy(); xo = x.copy(); wo = wx.copy()
    def law(h): z = np.minimum(h / s, 700); q = p0 / np.expm1(z) * o['law']; return q, -(q + q * q / p0 if o['law'] else 0 * q) / s
    def flux(p, h, dx):
        a, c = h[:-1], h[1:]; g = 2 * a * a * c * c / (a + c) / (12 * mu * dx); d = np.diff(p); return -g * d, g, -d * g * (2 / a - 1 / (a + c)), -d * g * (2 / c - 1 / (a + c))
    def dout(c): return 4 * np.pi * mu * (exact(c / R)[0] - lubr(c / R)) if o['outer'] else 0.
    z_ = np.linspace(-np.arcsin(o['reach']), np.arcsin(o['reach']), 4001)
    def lubr(e): xx = np.sin(np.sinh(np.linspace(-1, 1, 8001) * np.arcsinh(np.arcsin(o['reach']) / np.sqrt(e))) * np.sqrt(e)); hh = 1 + e - np.sqrt(1 - xx * xx); pp = -12 * xx / hh ** 3; q = np.r_[0, np.cumsum(.5 * (pp[1:] + pp[:-1]) * np.diff(xx))]; return (np.trapezoid(q, xx) + o['shear'] * np.trapezoid(6 * xx * xx / hh ** 2 / np.sqrt(1 - xx * xx), xx)) / (4 * np.pi)
    et = np.geomspace(1e-5, .5, 80); ft = np.array([exact(e)[0] / lubr(e) for e in et]) if o['fix'] else None      # fix=1: viscosity of the film x (exact / film) of the rigid disc at the least gap: exact in the rigid limit, 1 for small gaps
    c = o['g0d'] * dep; h = c + sh; p = np.zeros(N); t = 0.; dt = o['dt0'] * ts; out = []; done = 0; k = 0; v = 0.
    while True:
        if k:
            ev = o['release']; nt = ev if ev > t / ts + 1e-12 else 0.; dt = min(dt * o['grow_t'], (o['dtev'] if done else o['dtmax']) * ts)
            if ev and not done and t / ts >= ev - 1e-12: dt = o['dt0'] * ts; done = 1
            elif nt and t + dt > nt * ts * (1 - 1e-9): dt = nt * ts - t
        t += dt; load = P if not o['release'] or t <= o['release'] * ts * (1 + 1e-12) else -o['pull'] * P; h0, c0 = h.copy(), c; xo, wo = x.copy(), wx.copy(); J_ = wx / wx0; lp = 0
        for it in range(400):
            q, dq = law(h); hm = o['rule'] * h0 + (1 - o['rule']) * h; f, g, fa, fc = flux(p, hm, np.diff(o['rule'] * xo + (1 - o['rule']) * x)); al = 1 - o['rule']; fa_ = 1. if ft is None else float(np.interp(np.log(max(hm.min(), 1e-5 * R) / R), np.log(et), ft)); f, g, fa, fc = f / fa_, g / fa_, fa / fa_, fc / fa_; f = f - .25 * (hm[1:] + hm[:-1]) * .5 * ((x - xo)[1:] + (x - xo)[:-1]) / dt; D = dout(max(min(hm), 1e-9)) if o['outer'] else 0.
            r1 = h - c - sh - KC @ (J_ * p) - KQ @ (C * q); r2 = ((wx * h - wo * h0) / dt)[i] + f[i] - f[i - 1]; sv = np.zeros(N) if not o['shear'] else (lambda e_: np.r_[0, e_] - np.r_[e_, 0])(-.25 * (hm[1:] + hm[:-1]) * np.diff(hm) / np.diff(x)); r3 = (wx + sv) @ p + w @ q - load - D * (c - c0) / dt
            J = np.zeros((n + N + 1,) * 2); J[:N, :n] = -KC[:, i] * J_[i]; J[:N, n:n + N] = np.eye(N) - KQ * (C * dq); J[:N, -1] = -1; a = np.arange(n); J[N + a, a] = g[i] + g[i - 1]; J[N + a[:-1], a[:-1] + 1] = -g[i[:-1]]; J[N + a[1:], a[1:] - 1] = -g[i[1:] - 1]; J[N + a, n + i] += wx[i] / dt + al * (fa[i] - fc[i - 1]); J[N + a, n + i + 1] += al * fc[i]; J[N + a, n + i - 1] -= al * fa[i - 1]; J[-1, :n] = (wx + sv)[i]; J[-1, n:n + N] = w * dq; J[-1, -1] = -D / dt
            d = np.linalg.solve(J, -np.r_[r1, r2, r3]); dh = d[n:n + N]; m = dh < 0; st = min(1., .7 * float((h[m] / -dh[m]).min()) if m.any() else 1., 2 * s / max(abs(dh[abs(x) < 2 * b]).max(), 1e-300) if o['law'] else 1.); h = h + st * dh; p[i] += st * d[:n]; c += st * d[-1]
            if st == 1 and abs(dh).max() < (1e-9 if lp else 1e-5) * s:
                T_ = J_ * p + C * law(h)[0]; xn = X0 - (np.sin(th)[:, None] * K + C[:, None] * Kt) @ T_ if o['tang'] and not o['half'] else x; mv = abs(xn - x).max() / s; x = xn; dx = np.diff(x); wx = np.zeros(N); wx[:-1] += dx / 2; wx[1:] += dx / 2; J_ = wx / wx0; lp += 1
                if mv < 1e-7: break
        else: print('no convergence', k); break
        q = law(h)[0]; F = w @ q; xb = abs(x) < .3 * b; r = dict(t=t / ts, dt=dt / ts, share=float(F / P), film=float(wx @ p / P), gc=float(h[N // 2] / s), gmin=float(h.min() / s), c=float(c / R), V=float((c - c0) / dt), pc=float(q[N // 2] / pm), beff=float(2 * np.sqrt(w @ (q * x * x) / F) / b - 1) if F > 1e-200 else 0., its=it); out.append(r); k += 1
        if t > o['tend'] * ts * (1 - 1e-9) or (done and r['gmin'] > o['gopen']) or k > 6000: break
    T = np.array([a['t'] for a in out]); Y = np.array([a['share'] for a in out]); tt = {str(a): next((float(T[j - 1] + (T[j] - T[j - 1]) * (a - Y[j - 1]) / (Y[j] - Y[j - 1])) for j in range(1, len(T)) if Y[j] >= a > Y[j - 1]), None) for a in (.5, .9, .99)}
    return dict(times=tt, steps=k, end=out[-1], hist=out, opt=o, x=x.tolist(), h=h.tolist())
def rolling(o, h, out=1, schur=0, th=None, vert=1):
    """steady small side load F = 1 acting at the wall's level (no moment about the lowest point) on the settled face h: -> U, Om R (turning seen as in the lattice, counter-clockwise positive), lab frame"""
    b, P, pm, dep, s, p0, ts = par(o); R, mu = o['R'], o['mu']; rig = th is not None; th = grid(o) if th is None else th; N = len(th); K = kern(o, th) * (not rig); x = R * np.sin(th); C = np.cos(th); dth = np.diff(th); w = np.zeros(N); w[:-1] += R * dth / 2; w[1:] += R * dth / 2; i = np.arange(1, N - 1); n = len(i); KC = C[:, None] * K; q = p0 / np.expm1(h / s) if o['law'] else 0 * h; dq = -(q + q * q / p0) / s; dx = np.diff(x); A, Cc = h[:-1], h[1:]; g = 2 * A * A * Cc * Cc / (A + Cc) / (12 * mu * dx); I2 = dx / (A * Cc); hs = I2 / (dx * (A + Cc) / (2 * A * A * Cc * Cc)); cm = np.cos(.5 * (th[1:] + th[:-1])); il = np.log(Cc / A) / np.where(Cc == A, 1, Cc - A) * dx; il = np.where(abs(Cc / A - 1) < 1e-6, dx * 2 / (A + Cc), il); wx = np.zeros(N); wx[:-1] += dx / 2; wx[1:] += dx / 2
    # unknowns: p(i), dh(N), dc=0, U, W = Om R.  element flux Q: Q int 1/h^3 = -dp/12mu + (W c - U)/2 int 1/h^2
    M = np.zeros((n + N + 2,) * 2); r = np.zeros(n + N + 2); a = np.arange(n); M[:N, :n] = -KC[:, i]; M[:N, n:n + N] = np.eye(N) - KC * (C * dq)
    M[N + a, a] = g[i] + g[i - 1]; M[N + a[:-1], a[:-1] + 1] = -g[i[:-1]]; M[N + a[1:], a[1:] - 1] = -g[i[1:] - 1]; M[N + a, -2] = -.5 * (hs[i] - hs[i - 1]); M[N + a, -1] = .5 * (hs[i] * cm[i] - hs[i - 1] * cm[i - 1])
    # shear on the face - mu V/h - h p'/2, V = U + W c ; pressure - p dh/dx
    sl = np.diff(h); hb = .5 * (A + Cc); Fp = np.zeros(N); Fp[:-1] += hb / 2 - sl / 2; Fp[1:] += -hb / 2 - sl / 2; M[-2, :n] = Fp[i]; M[-2, -2] = -mu * il.sum(); M[-2, -1] = -mu * (il * cm).sum(); r[-2] = -1.
    tn = np.tan(.5 * (th[1:] + th[:-1])); xm = .5 * (x[1:] + x[:-1]); lev = xm * tn - hb; Mp = wx * x; Mq = w * x * dq; Mp = Mp.copy(); e = lev * -hb / (2 * dx) * dx; Mp[1:] += e; Mp[:-1] -= e; Mp[:-1] += hb * sl / 2; Mp[1:] += hb * sl / 2; M[-1, :n] = Mp[i]; M[-1, n:n + N] = Mq; M[-1, -2] = -mu * (il * lev).sum(); M[-1, -1] = -mu * (il * cm * lev).sum()
    if vert == 0: M[-1, :n] -= (lambda q: q[i])(np.r_[0, xm * tn * -hb / 2] - np.r_[xm * tn * -hb / 2, 0]); M[-1, -2] += mu * (il * xm * tn).sum(); M[-1, -1] += mu * (il * cm * xm * tn).sum()
    if schur: k = n + N; return M[k:, k:] - M[k:, :k] @ np.linalg.solve(M[:k, :k], M[:k, k:])
    if out:                                                               # what the film leaves out: the rigid disc's exact values less the film's own at the same least gap
        e = float(h.min()) / R; th_ = GR(e, o['reach']); E = exact(e); Fe = -4 * np.pi * mu * E[1]; Te = -4 * np.pi * mu * R * E[2]; M[-2:, -2:] += np.array([[Fe, 0.], [-R * Fe, Te]]) - rolling(dict(o, law=0), R * (1 + e - np.cos(th_)), 0, 1, th_)
    d = np.linalg.solve(M, r); return float(d[-2]), float(d[-1])
def GR(e, reach, n=250): u = np.linspace(-1, 1, 2 * n + 1); return np.sinh(u * np.arcsinh(np.arcsin(reach) / np.sqrt(e))) * np.sqrt(e)
def args(a):
    o = dict(DEF)
    for q in a: k, v = q.split('='); o[k] = type(o[k])(float(v))
    return o
if __name__ == '__main__': o = args(sys.argv[2:]); r = run(o); json.dump(r, open(sys.argv[1], 'w')); print(r['times'], r['steps'], r['end'])

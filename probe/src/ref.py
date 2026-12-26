"""Own reference: thin film (cell averages between moving face points) + closing-gap law + linear elastic disc by its Fourier series (Muskhelishvili), symmetric half.
Radial load N cos(n th) without shear on a disc, plane strain, k = 3 - 4 nu, R / 2G in front:  u_r = [k/(2(n+1)) + 1/(2(n-1))] cos,  u_t = [k/(2(n+1)) - 1/(2(n-1))] sin  (n > 1);  n = 1 with the uniform body force that balances it: (k-1)/4 both;  n = 0: u_r = (k-1)/2.
Backward Euler; two step sizes and two grids are combined and compared.   python ref.py OUT.json key=value"""
import numpy as np, json, sys
D = dict(R=6., G=1., nu=.3, bR=.2, sig=.1, p0r=10., g0d=1., mu=1., tend=2.4, release=0., pull=.2, gopen=11., reach=.7, n=120, dt=.02, R2=0., G2=0., half=0, side=0., law=1)
M = 1 << 21; TAB = {}
def table(nu):
    if nu in TAB: return TAB[nu]
    k = 3 - 4 * nu; n = np.arange(M // 2 + 1, dtype=float); r = np.zeros(M // 2 + 1); t = r.copy(); r[2:] = .5 * (k / (n[2:] + 1) + 1 / (n[2:] - 1)); t[2:] = .5 * (k / (n[2:] + 1) - 1 / (n[2:] - 1)); r[1] = t[1] = (k - 1) / 4; r[1:] /= n[1:]; t[1:] /= n[1:]; r[-1] = t[-1] = 0
    A = np.fft.irfft(-1j * r, M) * M / 2; C = np.fft.irfft(t, M) * M / 2; TAB[nu] = np.r_[A, A[0]], np.r_[C, C[0]], (k - 1) / 4; return TAB[nu]
def kern(R, G, nu, e):
    "cells with edges e (angles from 0 up): outward gap change and forward shift at centres and edges from the pressure of each cell and its mirror"
    A, C, k0 = table(nu); g = np.linspace(0, 2 * np.pi, M + 1); f = R / (2 * G) / np.pi
    fa = lambda z: np.interp(z % (2 * np.pi), g, A) + k0 * z; fc = lambda z: np.interp(z % (2 * np.pi), g, C); c = .5 * (e[1:] + e[:-1]); out = []
    for q in (c, e):
        ur = ut = 0
        for a, b in ((e[:-1], e[1:]), (-e[1:], -e[:-1])): ur = ur - f * (fa(q[:, None] - a) - fa(q[:, None] - b)); ut = ut - f * (fc(q[:, None] - b) - fc(q[:, None] - a))
        S, K = np.sin(q)[:, None], np.cos(q)[:, None]; out.append((-ur * K + ut * S, ur * S + ut * K))
    return out[0][0], out[0][1], out[1][1]                     # height at centres, shift at centres, shift at edges
def par(o): Es = 2 * o['G'] / (1 - o['nu']); b = o['bR'] * o['R']; P = np.pi * b * b * Es / (4 * o['R']); dep = b * b / (2 * o['R']); s = o['sig'] * dep; return b, P, dep, s, o['p0r'] * 2 * P / (np.pi * b), 4 * o['mu'] * b ** 3 / (P * (2.4 * s) ** 2)
def grid(o):
    a, T, n = o['bR'], np.arcsin(o['reach']), o['n']; z = np.linspace(0, T, 40001); f = 1 / (.02 * a * 1.0 + .035 * np.maximum(z - 1.6 * a, 0)); I = np.r_[0, np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(z))]; return np.interp(np.linspace(0, I[-1], n + 1), I, z)
def law(h, s, p0): z = np.minimum(h / s, 700.); q = p0 / np.expm1(z); return q, -(q + q * q / p0) / s
def solve(o, dtf):
    b, P, dep, s, p0, ts = par(o); p0 *= o['law'] or 1e-30; R, mu = o['R'], o['mu']; e = grid(o); n = len(e) - 1; c = .5 * (e[1:] + e[:-1]); w = R * np.diff(e); H, X, Xe = kern(R, o['G'], o['nu'], e); H2 = 0 * H; Xe2 = 0 * Xe; sh = R * (1 - np.cos(c)); x0e = R * np.sin(e); dx0 = np.diff(x0e)
    if o['R2']: e2 = np.arcsin(x0e / o['R2']); H2, _, Xe2 = kern(o['R2'], o['G2'], o['nu'], e2); sh = sh + o['R2'] * (1 - np.cos(.5 * (e2[1:] + e2[:-1])))
    HH = H + H2; g = o['g0d'] * dep; h = g + sh; p = np.zeros(n); T = np.zeros(n); xe = x0e.copy(); x2 = x0e.copy(); t = 0.; out = []; I = np.eye(n)
    dS = lambda h: law(h, s, p0)
    while 1:
        rel = o['release'] * ts
        # step a smooth function of time, so that halving it is clean
        if rel and t >= rel * (1 - 1e-12): L = -o['pull'] * P; dt = dtf * ts * .2 * min(1., ((t - rel) / ts + .01) / .15)
        else:
            L = P; dt = dtf * ts * min(1., (t / ts + .02) / .4)
            if rel and t + 1.3 * dt > rel: dt = rel - t
        h0, xo, xo2, g0 = h, xe, x2, g; h = h.copy(); w0 = np.diff(xo); lam = 0
        for it in range(500):
            q, dq = law(h, s, p0); dx = np.diff(xe); xc = .5 * (xe[1:] + xe[:-1]); dc = np.diff(xc); a, d = h[:-1], h[1:]; m = 2 * a * a * d * d / (a + d) / (12 * mu * dc); gr = np.diff(p); Q = np.zeros(n + 1); Q[1:-1] = -m * gr; ma, md = m * (2 / a - 1 / (a + d)), m * (2 / d - 1 / (a + d)); hn, dn = h[-1], xe[-1] - xc[-1]; mn = hn ** 3 / (12 * mu * dn); Q[-1] = mn * p[-1]
            slip = .5 * ((x2 - xo2) - (xe - xo)) / dt; he = np.r_[0, .5 * (a + d), hn]; r2 = (h * dx - h0 * w0) / dt + np.diff(Q + slip * he); JJ = dx / dx0; r1 = h - g - sh - HH @ (JJ * p + q); r3 = 2 * (dx @ p + w @ q) - L
            J = np.zeros((2 * n + 1,) * 2); J[:n, :n] = -HH * JJ; J[:n, n:-1] = I - HH * dq; J[:n, -1] = -1
            B = np.zeros((n + 1, n)); k = np.arange(1, n); B[k, k - 1] = m; B[k, k] = -m; B[-1, -1] = mn; E = np.zeros((n + 1, n)); E[k, k - 1] = -ma * gr + .5 * slip[1:-1]; E[k, k] = -md * gr + .5 * slip[1:-1]; E[-1, -1] = 3 * mn / hn * p[-1] + slip[-1]; J[n:-1, :n] = np.diff(B, axis=0); J[n:-1, n:-1] = np.diff(E, axis=0) + np.diag(dx / dt); J[-1, :n] = 2 * dx; J[-1, n:-1] = 2 * w * dq
            sc = np.r_[np.full(n, 1 / s), dt / (dx * s), 1 / P]; cs = np.r_[np.full(n, P / b), np.full(n + 1, s)]; z = -cs * np.linalg.solve(sc[:, None] * J * cs, sc * np.r_[r1, r2, r3]); dh = z[n:-1]; neg = dh < 0; st = min(1., .7 * float((h[neg] / -dh[neg]).min()) if neg.any() else 1.); st = min(st, 3 * s / max(abs(dh[c < 1.5 * o['bR']]).max(), 1e-300)); p = p + st * z[:n]; h = h + st * dh; g = g + st * z[-1]
            if st == 1 and abs(dh).max() < 1e-5 * s:
                F = JJ * p + law(h, s, p0)[0]; xn = x0e + Xe @ F; xm = x0e - 0 * F.sum() + (Xe2 @ F if o['R2'] else 0) if o['R2'] else x0e; mv = max(abs(xn - xe).max(), abs(xm - x2).max()) / b; xe, x2 = xn, (xm if o['R2'] else x2); lam += 1
                if mv < 1e-8: break
        else: raise RuntimeError('not settled')
        t += dt; q = law(h, s, p0)[0]; xc = .5 * (xe[1:] + xe[:-1]); S = 2 * w @ q; out.append([t / ts, S / P, 2 * np.diff(xe) @ p / P, h.min() / s, h[0] / s, g / dep, 2 * np.sqrt(2 * w @ (q * xc ** 2) / max(S, 1e-300)) / b])
        if (rel and t > rel * (1 + 1e-9) and h.min() / s > o['gopen'] * 1.05) or (not rel and t >= o['tend'] * ts) or len(out) > 40000: break
    return np.array(out), (o, e, h, xe, H, ts, P, s, p0, b)
def cross(T, Y, a):
    for j in range(1, len(T)):
        if Y[j] >= a > Y[j - 1]: return float(T[j - 1] + (T[j] - T[j - 1]) * (a - Y[j - 1]) / (Y[j] - Y[j - 1]))
def roll(S):
    "small side load f at the wall's level on the settled face: speed U of the centre and Om R, a unit f"
    o, e, h, xe, H, ts, P, s, p0, b = S; R, mu = o['R'], o['mu']; n = len(h); w = R * np.diff(e); A, C, k0 = table(o['nu']); g_ = np.linspace(0, 2 * np.pi, M + 1); f = R / (2 * o['G']) / np.pi; fa = lambda z: np.interp(z % (2 * np.pi), g_, A) + k0 * z; fc = lambda z: np.interp(z % (2 * np.pi), g_, C); c = .5 * (e[1:] + e[:-1]); q_ = c[:, None]; ur = ut = 0
    for a, d, sg in ((e[:-1], e[1:], 1), (-e[1:], -e[:-1], -1)): ur = ur - sg * f * (fa(q_ - a) - fa(q_ - d)); ut = ut - sg * f * (fc(q_ - d) - fc(q_ - a))
    K = -ur * np.cos(q_) + ut * np.sin(q_); dq = law(h, s, p0)[1]; x = .5 * (xe[1:] + xe[:-1]); dx = np.diff(xe)
    # unknown p (antisymmetric, cells), dh, U, W; flux in the frame of the contact: -h^3 p'/12mu + h (W - U)/2 + settled gap's change of flux (settled p = 0) = constant q0
    N = 2 * n + 3; J = np.zeros((N, N)); r = np.zeros(N); J[:n, :n] = -K; J[:n, n:2 * n] = np.eye(n) - K * dq; hh = np.r_[h[0], .5 * (h[1:] + h[:-1]), h[-1]]; dd = np.r_[x[0], np.diff(x), xe[-1] - x[-1]]; m = np.r_[h[0] ** 3, 2 * h[1:] ** 2 * h[:-1] ** 2 / (h[1:] + h[:-1]), h[-1] ** 3] / (12 * mu * dd)
    for i in range(n + 1):                                     # edges 0 .. n: flux - q0 = 0; at the centre p = 0 by antisymmetry
        k = n + n + 2 if i == n else n + i; k = n + i if i < n else 2 * n
        if i > 0: J[k, i - 1] += m[i]
        if i < n: J[k, i] -= m[i]
        J[k, 2 * n] -= hh[i] / 2; J[k, 2 * n + 1] += hh[i] / 2; J[k, 2 * n + 2] = -1
    dp = np.zeros((n + 1, n)); k = np.arange(n + 1); dp[k[:-1], k[:-1]] = 1; dp[k[1:], k[1:] - 1] -= 1
    J[2 * n + 1, :n] = -(hh[:, None] * dp).sum(0); J[2 * n + 1, 2 * n] = J[2 * n + 1, 2 * n + 1] = 2 * mu * (dx / h).sum(); r[2 * n + 1] = 1.
    J[2 * n + 2, :n] = 2 * x * dx; J[2 * n + 2, n:2 * n] = 2 * x * w * dq; z = np.linalg.solve(J, r); return float(z[2 * n]), float(z[2 * n + 1])
def times(o, dtf):
    r, S = solve(o, dtf); T = r[:, 0]
    if o['release']: i = T > o['release'] * (1 - 1e-9); return [cross(T[i], r[i, 3], z) - o['release'] for z in (3, 6, 10)] + [r[~i, 1][-1]], r, S
    return [cross(T, r[:, 1], a) for a in (.25, .5, .75, .9)] + [r[-1, 1], r[-1, 3]], r, S
def ref(o):
    res = {}
    for nm, n, d in (('a', o['n'], o['dt']), ('b', o['n'], o['dt'] / 2), ('c', o['n'], o['dt'] / 4), ('g', 2 * o['n'], o['dt'])): res[nm], r, S = times(dict(o, n=n), d); keep = (r, S) if nm == 'c' else locals().get('keep')
    f = lambda *v: None if None in v else v; val, err = [], []
    for a, b, c, g in zip(res['a'], res['b'], res['c'], res['g']):
        if f(a, b, c, g) is None: val.append(None); err.append(None); continue
        v = 2 * c - b; u = 2 * b - a; dg = (g - a) / 3; val.append(v + 4 * dg); err.append(abs(v - u) + abs(dg))
    R = dict(opt=o, val=val, err=err, raw=res, hist=keep[0][:: max(1, len(keep[0]) // 400)].tolist())
    if o['side']: U, W = roll(keep[1]); q = o['side'] * keep[1][6]; R['roll'] = [U * q, W * q, (U + W) * q]
    return R
if __name__ == '__main__':
    o = dict(D)
    for q in sys.argv[2:]: k, v = q.split('='); o[k] = type(o[k])(float(v))
    r = ref(o); json.dump(r, open(sys.argv[1], 'w')); print(sys.argv[1], 'val', ['%.5g' % (v or np.nan) for v in r['val']], 'err', ['%.1e' % (v or 0) for v in r['err']], r.get('roll'))

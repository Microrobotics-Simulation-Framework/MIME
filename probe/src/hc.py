"""Closing of a soft cylinder on a flat wall through a thin fluid film, with a closing-gap law p = p0 / (exp(g/s) - 1).
Solid: elastic half-plane (log kernel, plane strain), face described by MESH nodes at spacing H (straight edges between).
Fluid: thin film (Reynolds, no slip on both faces) on a finer grid of spacing h; its volume rows see a face velocity w.
rule 'two':  w = mesh's nodal motion + sub-mesh motion z between the nodes; z is resisted only by the solid's response
             over ONE step (stiffness x dt, weight qw) and is forgotten after the step (the places of the nodes are all that is kept).
rule 'one':  w = the mesh's own (linear, nodal) motion and nothing else: one surface for the geometry and for the volume rows.
python hc.py OUT.json key=value ..."""
import numpy as np, scipy.linalg as sl, json, sys, time
DEF = dict(R=6., G=1., nu=.3, bR=.2, sig=.1, p0r=10., mu=1., Hs=1., hs=.5, Lb=4.8, g0s=10., lev=0, dt0=.02, grow=1.15, tend=3.5, rule='two', qw=1., off=0., law=1, push=1., nwt=40)
def F2(t): a = np.abs(t); return np.where(a > 0, .5 * t * t * np.log(np.maximum(a, 1e-300)) - .75 * t * t, 0.)
def compliance(x, H, Es, Lr):
    """u_i = sum_j C_ij q_j: normal displacement at node i (into the gap) for a pressure of nodal values q (hats of width H)"""
    a = x[:, None] - x[None, :]; return -(2 / (np.pi * Es)) * ((F2(a + H) - 2 * F2(a) + F2(a - H)) / H - H * np.log(Lr))
def press(z): return np.where(z < 700, 1 / np.expm1(np.minimum(z, 700.)), 0.)
def slope(z): z = np.minimum(z, 700.); return .25 / np.sinh(.5 * z) ** 2
def run(o, log=False):
    Es = 2 * o['G'] / (1 - o['nu']); R = o['R']; b = o['bR'] * R; P = np.pi * b * b * Es / (4 * R); pm = 2 * P / (np.pi * b); dep = b * b / (2 * R); s = o['sig'] * dep; p0 = o['p0r'] * pm; mu = o['mu']; ts = 4 * mu * b ** 3 / (P * (2.4 * s) ** 2)
    h = o['hs'] * s; r = int(round(o['Hs'] / o['hs'])); H = r * h; NE = int(round(o['Lb'] * b / H / 2)) * 2; N = NE + 1; n = NE * r + 1; Lx = NE * H / 2; xm = -Lx + H * np.arange(N) + o['off'] * H; xf = -Lx + h * np.arange(n) + o['off'] * H
    C = compliance(xm, H, Es, 100 * Lx); par = xm ** 2 / (2 * R)
    T = np.zeros((n, N)); j = np.arange(n); e = np.minimum(j // r, NE - 1); t = (j - e * r) / r; T[j, e] = 1 - t; T[j, e + 1] += t
    inn = np.arange(1, n - 1); bub = inn[inn % r != 0]                       # fine nodes strictly between mesh nodes
    two = o['rule'] == 'two' and len(bub) > 0
    if two: Kh = h * np.linalg.inv(compliance(xf, h, Es, 100 * Lx)); Ab = Kh[np.ix_(bub, bub)]; Abi = np.linalg.inv(Ab); pos = np.full(n, -1); pos[bub] = np.arange(len(bub)); loc = pos[inn]; m = loc >= 0; Bq = np.zeros((n - 2, n - 2)); Bq[np.ix_(m, m)] = h * h * Abi   # leak "conductance" x (dt qw)
    tg, wg = np.polynomial.legendre.leggauss(6); tg = .5 * (tg + 1); wg = .5 * wg; Ng = np.zeros((NE * 6, N)); k = np.arange(NE * 6); ee = k // 6; Ng[k, ee] = 1 - tg[k % 6]; Ng[k, ee + 1] = tg[k % 6]; Wg = H * wg[k % 6]
    D = np.zeros((n - 1, n)); i = np.arange(n - 1); D[i, i] = -1; D[i, i + 1] = 1; A = np.abs(D) / 2; Ti = T[inn]; ins = np.abs(xf[inn]) < b
    g = o['g0s'] * s + par; dt = o['dt0'] / 2 ** o['lev'] * ts; grow = o['grow'] ** (1 / 2 ** o['lev']); tt = 0.; out = []; leakS = sweptS = 0.; led = 0.; vol_two = None; t0 = time.time(); ok = True
    def film(g_, go, dt):
        gf = T @ g_; gb = A @ gf; ke = gb ** 3 / (12 * mu * h); K = (D.T * ke) @ D; Ki = K[np.ix_(inn, inn)]; S = Ki + (Bq / (dt * o['qw']) if two else 0.); rhs = h * (Ti @ (go - g_)) / dt; return gf, gb, K, S, rhs
    while tt < o['tend'] * ts and ok:
        go = g.copy(); dl = 0.; pl = None
        for it in range(int(o['nwt'])):
            gf, gb, K, S, rhs = film(g, go, dt); cf = sl.cho_factor(S); p = sl.cho_solve(cf, rhs); pf = np.zeros(n); pf[inn] = p
            dKp = (D.T * (3 * gb ** 2 * (D @ pf) / (12 * mu * h)))[inn] @ (A @ T)                 # d(K p)/dg at fixed p
            dp = sl.cho_solve(cf, -h * Ti / dt - dKp); Ffl = h * (Ti.T @ p); dFfl = h * (Ti.T @ dp)
            gq = Ng @ g; q = p0 * press(gq / s) * o['law']; Fl = Ng.T @ (Wg * q); dFl = -(Ng.T * (Wg * p0 / s * slope(gq / s) * o['law'])) @ Ng
            Rg = g - dl - par - C @ (Ffl + Fl) / H; Rd = (Ffl + Fl).sum() - P * o['push']
            if it == 0: dl = float(np.mean(g - par - C @ (Ffl + Fl) / H)); Rg = g - dl - par - C @ (Ffl + Fl) / H
            J = np.zeros((N + 1, N + 1)); J[:N, :N] = np.eye(N) - C @ (dFfl + dFl) / H; J[:N, N] = -1; J[N, :N] = (dFfl + dFl).sum(0); d = np.linalg.solve(J, -np.r_[Rg, Rd]); dg = d[:N]; st = 1.
            neg = dg < 0
            if neg.any(): st = min(1., .8 * float((-g[neg] / dg[neg]).min()))
            g = g + st * dg; dl = dl + st * d[N]; sz = float(np.abs(dg).max() / s)
            if st == 1 and sz < 1e-11: break
        else: ok = sz < 1e-6
        gf, gb, K, S, rhs = film(g, go, dt); p = sl.cho_solve(sl.cho_factor(S), rhs); pf = np.zeros(n); pf[inn] = p; tt += dt
        swept = h * (Ti @ (go - g)); leak = (Bq @ p) / o['qw'] if two else 0 * p        # volumes over the step, per fine node: by the nodes' motion; through the face between nodes
        Qout = -dt * float((K @ pf)[[0, n - 1]].sum()); gap_vol = h * float((Ti @ g).sum())
        led = max(led, abs(float(swept.sum()) - float(np.sum(leak)) - Qout) / gap_vol)          # volume rows as solved (with the leak term)
        geo = abs(float(swept.sum()) - Qout) / gap_vol                                            # the geometry's own ledger: film lost by the nodes' motion - what left through the ends
        gq = Ng @ g; Fl = float(Wg @ (p0 * press(gq / s))) * o['law']; gc = float(np.interp(0., xm, g)) / s; c = 3.5 > gc > 2.8
        if c: leakS += float(np.sum(leak[ins])); sweptS += float(swept[ins].sum())
        out.append(dict(t=tt / ts, share=Fl / P, fluid=h * float(p.sum()) / P, gc=gc, gmin=float(g.min()) / s, its=it + 1, geo=geo, leak=float(np.sum(leak[ins])) / max(float(swept[ins].sum()), 1e-300), pmax=float(p.max()) / pm))
        if log: print({k_: float('%.4g' % v) for k_, v in out[-1].items()}, flush=True)
        dt *= grow
    Tm = np.array([q['t'] for q in out]); Y = np.array([q['share'] for q in out]); t90 = {str(a): float(np.interp(a, Y, Tm)) if Y.max() > a else None for a in (.5, .9, .99)}
    return dict(t90=t90, leak_frac=leakS / sweptS if sweptS else None, ledger_rows=led, ledger_geo=max(q['geo'] for q in out), end=out[-1], steps=len(out), ok=ok, N=N, n=n, H_s=H / s, h_s=h / s, tstar=ts, secs=time.time() - t0, hist=out, opt=o)
def args(a, D):
    o = dict(D)
    for q in a: k, v = q.split('='); o[k] = type(D[k])(v) if not isinstance(D[k], str) else v
    return o
if __name__ == '__main__':
    o = args(sys.argv[2:], DEF); r = run(o, log=False); json.dump(r, open(sys.argv[1], 'a'), default=float); open(sys.argv[1], 'a').write('\n'); print({k: v for k, v in r.items() if k not in ('hist', 'opt')}, flush=True)

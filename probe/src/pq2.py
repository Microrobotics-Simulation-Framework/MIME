"""Pass rate of the solid step, measured. python pq.py OUT CASE key=value ... [/ key=value ...]
For every step: qM (bound from the left-out symmetric part against the mass, at the old shape), q0 (rate of the plain pass at the start), q1 (at the answer),
plain passes, mixed passes, first correction; the count from the rate, 1 + ln(tol / first) / ln(q), beside them.
loop=avf: another rule, mean of the true force along the straight path in the node places; its step is the least of one function, passes descend."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from el import Solid, disc, strip, rot, GT, GW
from dyn import Body, Stop, Rm
def frozen(s):
    "the step's own data, copied from Body.step; returns corr(X) -> (correction of a plain pass, R, A)"
    S, dt = s.S, s.dt; e = S.e; two = s.rule != 'E'; y0 = s.y.copy(); I0 = s.I(); half = .5 if two else 1.; w0 = s.L / I0; tw = lambda v, a: (v.reshape(-1, 2) @ Rm(-a).T).ravel(); b0, Q0 = tw(s.b, 2 * half * dt * w0), tw(s.Q, 2 * half * dt * w0)
    k = 1 / (.5 + s.gv) if two else 1.; bs = b0 - s.gv * Q0; w = S.share(dt) if s.rule == 'F' else 0.; parts = ((1, 1 - w), (0, w)) if two else ((0, 1.),); filt = (s.g, S.factor(y0), s.P) if s.g else None
    g = np.stack([np.tile([1., 0], S.N), np.tile([0, 1.], S.N), rot(S.r(y0)).ravel()], 1); g = S.M @ g; g = g / np.sqrt((g ** 2).sum(0)); L = s.L
    def corr(X):
        y1 = y0 + dt * X; f, K = S.force(y0, y1, parts, filt=filt); rm = (S.r(y0) + S.r(y1)) / 2; ce = L ** 2 / I0 / s.I(y1) * (S.M @ rm.ravel()); R = k * e * e * (S.M @ (bs - X)) - dt * f + dt * e * ce; A = (k * e * e * S.M + dt * dt * K).tocsr()
        d = 1 / np.sqrt(A.diagonal()); D = sp.diags(d); C = d[:, None] * g; C = np.linalg.qr(C)[0]; Cs = sp.csr_matrix(C); lu = spl.splu(sp.bmat([[D @ A @ D, Cs], [Cs.T, None]]).tocsc()); T = np.linalg.lstsq(C, d[:, None] * g, rcond=None)[0]; vio = -np.linalg.solve(T.T, g.T @ X); z = lu.solve(np.r_[d * R, vio]); return d * z[:-3], R, A
    return corr, dict(y0=y0, parts=parts, filt=filt, k=k, two=two, g=g)
def rate(corr, X, n, seed=0, m=24):
    "largest |eigenvalue| of the derivative of X -> X + corr(X), by differences and Arnoldi"
    sc = max(np.abs(X).max(), 1e-3)
    def mv(v):
        v = np.asarray(v).ravel(); nv = np.abs(v).max()
        if nv == 0: return v
        h = 1e-6 * sc / nv
        try: return v + (corr(X + h * v)[0] - corr(X - h * v)[0]) / (2 * h)
        except Exception: return v * np.nan
    try: w = spl.eigs(spl.LinearOperator((n, n), matvec=mv, dtype=float), k=1, which='LM', tol=1e-3, ncv=m, maxiter=4, v0=np.random.default_rng(seed).normal(size=n), return_eigenvectors=False)
    except spl.ArpackNoConvergence as ex: w = ex.eigenvalues
    except Exception: return float('nan')
    return float(np.abs(w).max()) if len(w) else float('nan')
def cheap(s, fz):
    "bounds from the left-out symmetric part at the old shape: against the kept matrix (needs its factor) and against the mass alone (no factor of the step)"
    S, dt = s.S, s.dt; y0 = fz['y0']; _, K0 = S.force(y0, y0, fz['parts'], filt=fz['filt']); _, K1 = S.force(y0, y0, fz['parts'], filt=fz['filt'], geo=True); E = (K1 - K0) * (.5 if fz['two'] else 1.); kM = fz['k'] * S.e ** 2 * S.M
    if abs(E).max() == 0: return 0., 0.
    A = (kM + dt * dt * K0).tocsc(); out = []
    for B in (kM.tocsc(), A):
        try: out.append(dt * dt * abs(spl.eigsh(E.tocsc(), 1, B, which='LM', tol=1e-3, return_eigenvectors=False)[0]))
        except Exception: out.append(float('nan'))
    return out
def count(tol, first, q): return float('inf') if not (q < 1) else 1. if first <= tol or q <= 0 else 1 + np.log(tol / first) / np.log(q)
class Avf(Body):
    "mean of the true force along the straight path of the nodes (8 points); no spin. Passes: kept matrix, then halving until the function falls"
    def step(s):
        S, dt = s.S, s.dt; e = S.e; y0 = s.y; b0 = s.b; e0 = sum(s.parts()); W0 = S.energy(y0); assert s.L == 0; M = S.M; end = ((0, 1.),)
        g = np.stack([np.tile([1., 0], S.N), np.tile([0, 1.], S.N), rot(S.r(y0)).ravel()], 1); g = M @ g; g = g / np.sqrt((g ** 2).sum(0)); s.top = max(getattr(s, 'top', 0.), e0); scale = max(s.top, 1e-300)
        def Phi(X):
            v = 0.
            for t, w in zip(*s.rule_s):
                E = S.energy(y0 + t * dt * X)
                if not np.isfinite(E): return np.inf
                v += w * (E - W0) / t
            d = X - b0; return e * e * float(d @ (M @ d)) + v
        def corr(X):
            f = 0.; K = 0.
            for t, w in zip(*s.rule_s): a, b = S.force(y0 + t * dt * X, y0 + t * dt * X, end); f = f + w * a; K = K + w * t * b
            R = 2 * e * e * (M @ (b0 - X)) - dt * f; A = (2 * e * e * M + dt * dt * K).tocsr(); d = 1 / np.sqrt(A.diagonal()); D = sp.diags(d); C = np.linalg.qr(d[:, None] * g)[0]; Cs = sp.csr_matrix(C); lu = spl.splu(sp.bmat([[D @ A @ D, Cs], [Cs.T, None]]).tocsc()); T = np.linalg.lstsq(C, d[:, None] * g, rcond=None)[0]; z = lu.solve(np.r_[d * R, -np.linalg.solve(T.T, g.T @ X)]); return d * z[:-3], R, A
        s.corr = corr; X = 0 * y0; P = Phi(X); hist = []; s.halv = 0; s.up = 0; s.mix = 0; ok = False; H = []
        for it in range(s.itmax):
            dX, R, A = corr(X); e2 = float(dX @ (A @ dX)); lam2 = float(R @ dX)
            if not np.isfinite(e2): raise Stop('passes: not finite')
            hist.append(np.sqrt(abs(e2) / scale)); floor = 1e-13 * (abs(P) + scale); small = abs(lam2) < floor; good = lambda Pn, al: Pn <= P - 1e-4 * al * lam2 or (np.isfinite(Pn) and small and Pn <= P + floor); Xn = None
            if s.acc:          # mixing, taken only if the function falls as much as a plain pass must
                d = 1 / np.sqrt(A.diagonal()); H.append((X + dX, dX)); H = H[-s.acc - 1:]
                if len(H) > 1:
                    F = np.array([H[-1][1] - h[1] for h in H[:-1]]).T; Z = np.array([H[-1][0] - h[0] for h in H[:-1]]).T; Xm = X + dX - Z @ np.linalg.lstsq(F / d[:, None], dX / d, rcond=1e-10)[0]; Pm = Phi(Xm)
                    if good(Pm, 1.): Xn, Pn = Xm, Pm; s.mix += 1
                    else: H = []
            if Xn is None:
                al = 1.
                while True:
                    Pn = Phi(X + al * dX)
                    if good(Pn, al): break
                    al /= 2; s.halv += 1
                    if al < 1e-9: raise Stop('passes: no decrease along the pass')
                Xn = X + al * dX; H = H if al == 1 else []
            s.up += Pn > P + floor; X = Xn; P = Pn
            if hist[-1] < s.tol: ok = True; break
        s.it = len(hist); s.hist = hist; s.X = X
        if not ok: raise Stop('passes: not settled in %d, last %.1e' % (len(hist), hist[-1]))
        s.y = y0 + dt * X; s.b = s.project(2 * X - b0); s.t += dt; return sum(s.parts()) - e0
D = dict(kind='T7', R=1., H=.25, G=1., lam=1.5, soft=1., el=.1, dt=.1, T=4., v=1.5, rule='R', rho=.3, loop='built', qcap=0., smax=400, nospin=0, ns=8, acc=5, L=4., t=.2, nx=20, amp=.3, every=1, pmax=300)
def start(case, p):
    if case == 'bend': X, T = strip(p['L'], p['t'], int(p['nx']), 1, p['kind'])
    else: X, T = disc(p['R'], p['H'], p['kind'])
    S = Solid(X, T, p['kind'], 1., p['G'], p['lam'], p['soft'], p['el']); x = S.X
    if case == 'ring': u = p['v'] * np.stack([-x[:, 0], x[:, 1]], 1)
    if case == 'crush': u = p['v'] * np.stack([-x[:, 0] * (1 + .3 * x[:, 1]), .3 * x[:, 1] - .2 * x[:, 0] ** 2], 1)
    if case == 'fold': u = p['v'] * np.stack([-x[:, 0] * abs(x[:, 0]), .5 * x[:, 1] * x[:, 0]], 1)          # both halves thrown at the middle
    if case == 'bend': u = p['v'] * np.stack([-.5 * x[:, 0] / p['L'], p['amp'] * np.cos(2 * np.pi * x[:, 0] / p['L'])], 1)          # a strip squeezed along itself and bent
    return S, u
def run(case, p):
    S, u = start(case, p); n = int(round(p['T'] / p['dt'])); avf = p['loop'] == 'avf'; mk = lambda acc, itmax: (Avf(S, p['dt'], 'M', itmax=itmax, acc=int(p['acc'])) if avf else Body(S, p['dt'], p['rule'], p['rho'], itmax=itmax, acc=acc)); B = mk(5, int(p['pmax'])); z, w = np.polynomial.legendre.leggauss(int(p['ns'])); B.rule_s = ((z + 1) / 2, w / 2); B.setvel(u); B.L = 0. if p['nospin'] else B.L; E0 = sum(B.parts()); log = []; stop = 'end'; keep = ('y', 'b', 'Q', 'L', 'th', 't', 'P', 'top'); nn = 2 * S.N
    i = -1
    while B.t < p['T'] - 1e-9 and i < int(p['smax']) - 1:
        i += 1
        if p['qcap']:          # the step is halved until the cheap number at the old shape is under the cap; doubled back (never over the first step) when 8 times under
            while True:
                qk = cheap(B, frozen(B)[1])[1]
                if qk > p['qcap'] and B.dt > p['dt'] / 4096: B.dt /= 2
                elif qk < p['qcap'] / 8 and B.dt < p['dt']: B.dt *= 2; break
                else: break
        st = {k: (getattr(B, k).copy() if isinstance(getattr(B, k), np.ndarray) else getattr(B, k)) for k in keep if hasattr(B, k)}; row = dict(i=i, J0=S.jmin(B.y), dt=B.dt, t=B.t); do = i % int(p['every']) == 0
        if not avf:
            corr, fz = frozen(B)
            if do: row['qM'], row['qK'] = cheap(B, fz); row['q0'] = rate(corr, 0 * B.y, nn)
            P = mk(0, int(p['pmax'])); P.dt = B.dt; [setattr(P, k, (v.copy() if isinstance(v, np.ndarray) else v)) for k, v in st.items()]
            try: P.step(); row['plain'] = P.it; row['first'] = P.hist[0]; row['seen'] = float((P.hist[-1] / P.hist[-4]) ** (1 / 3)) if P.it > 5 else None; yp = P.y.copy()
            except Exception as ex: row['plain'] = None; row['plainstop'] = repr(ex)[:60]; row['first'] = P.hist[0] if getattr(P, 'hist', None) else None; yp = None
        try: dE = B.step()
        except Exception as ex:
            stop = repr(ex)[:70]
            if not avf and not do: row['qM'], row['qK'] = cheap(B, fz); row['q0'] = rate(corr, 0 * B.y, nn)
            if not avf and yp is not None: row['q1'] = rate(corr, (yp - st['y']) / B.dt, nn)
            log.append(row); break
        Xs = (B.y - st['y']) / B.dt
        if avf: row.update(first=B.hist[0], halv=B.halv, up=int(B.up), q0=rate(B.corr, 0 * Xs, nn) if do else None, q1=rate(B.corr, Xs, nn) if do else None); corr = None
        elif do: row['q1'] = rate(corr, Xs, nn); row['two'] = None if yp is None else float(abs(yp - B.y).max() / max(abs(B.y - st['y']).max(), 1e-300))
        row.update(passes=B.it, dE=dE / E0, J1=S.jmin(B.y), Jall=S.jall(B.y), E=sum(B.parts()[:3]) / E0); log.append(row)
        if row['Jall'] <= 0: stop = 'inside out between points'; break
    return dict(case=case, p=p, n=n, steps=sum('passes' in r for r in log), stop=stop, E0=E0, N=S.N, log=log, y=B.y.tolist(), tol=B.tol)
def show(o):
    p = o['p']; l = o['log']; tol = o['tol']; s = o['case'] + ' ' + ' '.join('%s=%s' % (k, '%g' % v if not isinstance(v, str) else v) for k, v in p.items() if v != D[k] or k in ('rule', 'loop')) + ' | %d/%d %s' % (o['steps'], o['n'], o['stop']); f = lambda v: ' nan' if v is None or v != v else '%.3f' % v
    for r in l:
        qs = [r.get(k) for k in ('q0', 'q1')]; q = max([z for z in qs if z is not None and z == z] or [float('nan')]); c = count(tol, r['first'], q) if r.get('first') else float('nan')
        s += '\n  step %3d dt %.5f J %.3f qM %s qK %s q0 %s q1 %s seen %s | count from q %6.1f | plain %s mixed %s | dE %s%s' % (r['i'], r['dt'], r['J0'], f(r.get('qM')), f(r.get('qK')), f(r.get('q0')), f(r.get('q1')), f(r.get('seen')), c, r.get('plain', '-'), r.get('passes', 'STOP'), '%+.1e' % r['dE'] if 'dE' in r else '-', (' halvings %d rises %d' % (r['halv'], r['up'])) if 'halv' in r else (' two answers %.1e' % r['two'] if r.get('two') and r['two'] > 1e-6 else ''))
    return s
if __name__ == '__main__':
    out, case, *a = sys.argv[1:]; gs = ' '.join(a).split('/'); res = []
    def rd(p, s):
        for z in s.split(): k, v = z.split('='); p[k] = v if isinstance(D[k], str) else float(v)
        return p
    base = rd(dict(D), gs[0])
    for g in gs[1:] or ['']: o = run(case, rd(dict(base), g)); res.append(o); print(show(o), flush=True)
    json.dump(res, open(out + '.json', 'w'))

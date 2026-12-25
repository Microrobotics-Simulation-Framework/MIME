"""Steps of a free plane body in empty space: turning frame, shape X + e y. python dyn.py CASE key=value ... [/ key=value ...]
rule: M mean slopes; E end slopes; F mean slopes with the share dt / (dt + T) of the end slope; R mean slopes with the filtered share, number rho; Rs the same on the stress only. P (rho) stores."""
import sys, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from el import Solid, strip, disc, rot
from lin import coef
class Stop(RuntimeError): pass
def Rm(t): c, q = np.cos(t), np.sin(t); return np.array([[c, -q], [q, c]])
class Body:
    def __init__(s, S, dt, rule='R', rho=.3, tol=1e-11, itmax=60, acc=5):
        s.S, s.dt, s.rule, s.tol, s.itmax, s.acc = S, dt, rule, tol, itmax, acc; n = 2 * S.N; s.y, s.b, s.Q = np.zeros(n), np.zeros(n), np.zeros(n); s.L = 0.; s.th = 0.; s.t = 0.; s.P = S.zero(); s.g = s.gv = 0.; s.rr = 1.; s.it = 0
        if rule in ('R', 'Rs'): s.g, s.rr = coef(rho); s.gv = s.g if rule == 'R' else 0.
    def I(s, y=None): r = s.S.r(s.y if y is None else y).ravel(); return float(r @ (s.S.M @ r))
    def world(s): return s.S.r(s.y) @ Rm(s.th).T
    def vel(s): r = s.S.r(s.y); return (s.L / s.I() * rot(r) + s.S.e * s.b.reshape(-1, 2)) @ Rm(s.th).T
    def project(s, b): S = s.S; q = b.reshape(-1, 2); q = q - S.w @ q / S.mass; a = rot(S.r(s.y)).ravel(); return q.ravel() - a * float(a @ (S.M @ q.ravel())) / s.I()
    def setvel(s, u): S = s.S; u = u - S.w @ u / S.mass; s.L = float(rot(S.r(s.y)).ravel() @ (S.M @ u.ravel())); s.b = s.project(u.ravel()) / S.e if S.e else 0 * s.b
    def parts(s): S = s.S; return .5 * s.L ** 2 / s.I(), .5 * S.e ** 2 * float(s.b @ (S.M @ s.b)), S.energy(s.y), (s.g * S.store(s.P) * 2 + s.gv * S.e ** 2 * float(s.Q @ (S.M @ s.Q))) / 2 / s.rr
    def step(s):
        S, dt = s.S, s.dt; e = S.e; two = s.rule != 'E'; y0 = s.y; I0 = s.I(); e0 = sum(s.parts()); half = .5 if two else 1.; w0 = s.L / I0; tw = lambda v, a: (v.reshape(-1, 2) @ Rm(-a).T).ravel(); b0, Q0 = tw(s.b, 2 * half * dt * w0 * (1. if two else 1.)), tw(s.Q, 2 * half * dt * w0)
        k = 1 / (.5 + s.gv) if two else 1.; bs = b0 - s.gv * Q0; w = S.share(dt) if s.rule == 'F' else 0.; parts = ((1, 1 - w), (0, w)) if two else ((0, 1.),); filt = (s.g, S.factor(y0), s.P) if s.g else None
        g = np.stack([np.tile([1., 0], S.N), np.tile([0, 1.], S.N), rot(S.r(y0)).ravel()], 1); g = S.M @ g; g = g / np.sqrt((g ** 2).sum(0)); X = 0 * y0; H = []; hist = []; ok = False; jo = S.jmin(y0); s.top = max(getattr(s, 'top', 0.), e0); scale = max(s.top, 1e-300)
        for it in range(s.itmax + 1):
            y1 = y0 + dt * X; f, K = S.force(y0, y1, parts, filt=filt); rm = (S.r(y0) + S.r(y1)) / 2; ce = s.L ** 2 / I0 / s.I(y1) * (S.M @ rm.ravel()); R = k * e * e * (S.M @ (bs - X)) - dt * f + dt * e * ce; A = (k * e * e * S.M + dt * dt * K).tocsr()
            if ok or it == s.itmax: break
            d = 1 / np.sqrt(A.diagonal()); D = sp.diags(d); C = d[:, None] * g; C = np.linalg.qr(C)[0]; Cs = sp.csr_matrix(C); lu = spl.splu(sp.bmat([[D @ A @ D, Cs], [Cs.T, None]]).tocsc()); T = np.linalg.lstsq(C, d[:, None] * g, rcond=None)[0]; vio = -np.linalg.solve(T.T, g.T @ X); rhs = np.r_[d * R, vio]; z = lu.solve(rhs); dX = d * z[:-3]; e2 = float(dX @ (A @ dX))
            if not np.isfinite(e2): raise Stop('passes: not finite')
            hist.append(np.sqrt(abs(e2) / scale)); Xn = X + dX
            if s.acc:
                H.append((Xn.copy(), dX)); H = H[-s.acc - 1:]
                if len(H) > 1: F = np.array([H[-1][1] - h[1] for h in H[:-1]]).T; Z = np.array([H[-1][0] - h[0] for h in H[:-1]]).T; Xn = Xn - Z @ np.linalg.lstsq(F / d[:, None], dX / d, rcond=1e-10)[0]
            al = 1.
            while S.jmin(y0 + dt * (X + al * (Xn - X))) < .05 * jo:
                al /= 2
                if al < 1e-6: raise Stop('passes: an element at zero volume')
            H = H if al == 1 else []; X = X + al * (Xn - X); jo = S.jmin(y0 + dt * X); ok = hist[-1] < s.tol or (it > 6 and hist[-1] < 100 * s.tol and hist[-1] > .3 * hist[-2])
        s.it = len(hist); s.hist = hist
        if not ok: raise Stop('passes: not settled in %d, last %.1e' % (len(hist), hist[-1]))
        if filt: c = S.change(y0, y1, filt[1]); s.P = tuple(s.rr * a + (1 - s.rr) * b for a, b in zip(c, s.P))
        b1 = b0 + k * (X - bs) if two else X          # change of the rate
        Q1 = s.rr * (b1 - b0) + (1 - s.rr) * Q0 if s.gv else Q0; s.y = y1; I1 = s.I(); s.th += dt * s.L * (.5 * (1 / I0 + 1 / I1) if two else 1 / I0); a = dt * s.L / I1 if two else 0.; s.b = s.project(tw(b1, a)); s.Q = s.project(tw(Q1, a)) if s.gv else s.Q; s.t += dt; return sum(s.parts()) - e0
def wave(S, k=0):
    "k-th lowest bending or other wave of the free body at rest: (frequency in body time, shape)"
    f, K = S.force(np.zeros(2 * S.N), np.zeros(2 * S.N), ((0, 1.),)); w, v = spl.eigsh(K.tocsc(), 4 + k, S.M.tocsc(), sigma=-1e-7 * K.diagonal().mean() / S.M.diagonal().mean()); i = np.argsort(w); return np.sqrt(w[i[3 + k]]) / S.e, v[:, i[3 + k]].reshape(-1, 2)
D = dict(kind='T7', L=4., t=.2, ny=1, asp=1., R=1., H=.25, soft=1., G=1., lam=1.5, dt=0., N=46., per=6., rule='R', rho=.3, amp=.02, spin=0., v=1., T=0., n=0, itmax=60, acc=5, nq=0, el=.1, mode=0, vary=0, sc=0, jit=0., ax=0.)
def run(case, p):
    if case in ('swing', 'turn'): X, T = strip(p['L'], p['t'], max(2, int(round(p['L'] / p['t'] * p['ny'] / p['asp']))), int(p['ny']), p['kind'], p['jit'])
    else: X, T = disc(p['R'], p['H'], p['kind'])
    sp_ = p['spin']; S = Solid(X, T, p['kind'], 1., p['G'], p['lam'], p['soft'], p['el'], int(p['nq'])); x = S.X; o = dict(p=p, case=case); dt = p['dt']; n = int(p['n']); u = 0 * x; q = None
    if case in ('swing', 'turn'):
        om, q = wave(S, int(p['mode'])); per = 2 * np.pi / om; sp_ = p['spin'] * (om if case == 'turn' else 1.); dt = dt or per / p['N']; q = q / q.ravel()[np.argmax(abs(q[:3]).ravel())]; q = q / abs(q).max(); u = p['amp'] * p['L'] * om * q; u[:, 0] += p['ax'] * x[:, 0] / S.e; o['period'] = per
    if case == 'ring': u = p['v'] * np.stack([-x[:, 0], x[:, 1]], 1)
    if case == 'crush': u = p['v'] * np.stack([-x[:, 0] * (1 + .3 * x[:, 1]), .3 * x[:, 1] - .2 * x[:, 0] ** 2], 1)
    if case == 'turn': dt = p['dt'] or 2 * np.pi / sp_ / p['N']
    u = u + sp_ * rot(x); n = n or int(round((p['per'] * o['period'] if case == 'swing' else p['per'] * 2 * np.pi / sp_ if case == 'turn' else p['T']) / dt)); B = Body(S, dt, p['rule'], p['rho'], itmax=int(p['itmax']), acc=int(p['acc'])); B.setvel(u); a0 = B.parts(); E0 = sum(a0); L0 = B.L; log = []; stop = 'end'; ju = 1.; rng = np.random.default_rng(int(p['vary'])); axm = lambda: S.e * float((S.w * x[:, 0]) @ B.y[0::2]) / float(S.w @ x[:, 0] ** 2); inj = 0.
    for i in range(n):
        if p['vary']:
            eb = sum(B.parts()); d0 = B.dt if i else 0.; B.dt = dt * 2 ** rng.uniform(-1, 1); z = B.dt / d0 if i else 1.; z = [1., min(z, 1.), z][int(p['sc'])]; B.P = tuple(z * a for a in B.P); B.Q = z * B.Q; inj = sum(B.parts()) - eb
        try: dE = B.step() + inj
        except (Stop, RuntimeError, np.linalg.LinAlgError, AssertionError) as e: stop = repr(e)[:70]; break
        ja = S.jall(B.y); inside = ja <= 0; c = 0. if q is None else S.e * float(q.ravel() @ (S.M @ B.y)); log.append([*B.parts(), dE, B.it, S.jmin(B.y), ja, c, B.th, B.L / L0 - 1 if L0 else 0., B.t, axm()])
        if inside: stop = 'inside out between points, least area %.2f' % ja; break
    o.update(dt=dt, n=n, steps=len(log), stop=stop, E0=E0, a0=a0, N=S.N, log=log, x=B.world().tolist(), w=S.w.tolist(), th=B.th, y=float(S.e * abs(B.y).max())); return o
def peaks(c, dt):
    c = np.abs(c); k = np.flatnonzero((c[1:-1] > c[:-2]) & (c[1:-1] >= c[2:])) + 1; return np.array([(i * dt, c[i] - (c[i + 1] - c[i - 1]) ** 2 / 8 / (c[i + 1] - 2 * c[i] + c[i - 1])) for i in k])
def show(o):
    l = np.array(o['log']); p = o['p']; s = o['case'] + ' ' + ' '.join('%s=%s' % (k, '%g' % v if not isinstance(v, str) else v) for k, v in p.items() if v != D[k] or k in ('kind', 'rule')) + ' | %d/%d %s' % (o['steps'], o['n'], o['stop'])
    if not len(l): return s
    E0 = o['E0']; mech = l[:, :3].sum(1) / E0; s += ' | rise %+.0e it %d %.1f J %.2f all %.2f' % (l[:, 4].max() / E0, l[:, 5].max(), l[:, 5].mean(), l[:, 6].min(), l[:, 7].min())
    if o['case'] in ('swing', 'turn'):
        q = peaks(l[:, 8], o['dt']) if not p['vary'] else peaks(np.interp(np.arange(len(l)) * o['dt'], l[:, 11], l[:, 8]), o['dt']); m = len(q)
        if m > 2: P = 2 * np.mean(np.diff(q[:, 0])); h = (q[-1, 0] - q[0, 0]) / P; s += ' | period from the element %.5f' % o['period']; s += ' | steps a period %.1f period off %.2f %% swing lost a period %.4f %% by energy %.4f %%' % (P / o['dt'], 100 * (P / o['period'] - 1), 100 * (1 - (q[-1, 1] / q[0, 1]) ** (1 / h)), 50 * (1 - ((l[-1, 1:4].sum()) / sum(o['a0'][1:4])) ** (P / o['dt'] / len(l))))
        if p['ax']: s += ' | length change at 10, 20, 40 steps, last: ' + ' '.join('%.1e' % abs(l[max(0, k - 4):k, 12]).max() for k in (4, 10, 20, 40, len(l)))
        if o['case'] == 'turn': s += ' | L %.0e vibration left %.3f turn %.6f' % (abs(l[:, 10]).max(), l[-1, 1:3].sum() / sum(o['a0'][1:3]), o['th'] / 2 / np.pi)
    else: v = sum(o['a0'][1:3]); s += ' | (rate, stress energy)/start after ' + ' '.join('%d: %.1e %.1e;' % (k, l[k - 1, 1] / v, l[k - 1, 2] / v) for k in (1, 3, 10, 20, 50, len(l)) if k <= len(l))
    return s
if __name__ == '__main__':
    case, *a = sys.argv[1:]; out = a.pop(0) if a[0].startswith('out_') else ''; gs = ' '.join(a).split('/'); res = []
    def rd(p, s):
        for z in s.split(): k, v = z.split('='); p[k] = v if isinstance(D[k], str) else float(v)
        return p
    base = rd(dict(D), gs[0])
    for g in gs[1:] or ['']: o = run(case, rd(dict(base), g)); res.append(o); o['line'] = show(o); print(o['line'], flush=True); g6 = max(1, len(o['log']) // 300); o['log'] = [[float('%.7g' % z) for z in r] for r in o['log'][::g6]]
    if out: json.dump(res, open(out + '.json', 'w'))

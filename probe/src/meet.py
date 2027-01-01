"""meet.py key=value: free discs that meet; the places at the step's end are unknowns of the step: c1 = c0 + dt q1.
One step: carry the old flow on grids that go c0 -> c1 (stage 1, energy only lost); then (M1 + dt K) x1 = M1 b + dt f with the friction K read at c1 (rule end), or meant over places
c0 + u (c1 - c0) (rules rad, way: u, weights in WAY). Newton on the end places: the bodies are told q1 = (c1 - c0) / dt, the forces left on them must be the push.
rule=old: places moved with the old speeds. rules swg.. (this copy): friction at the end place, plus dt (Rm - R1) on the bodies' own speeds, R the closed film law (film.py), Rm its mean over the step, every pair's gap running evenly; sw: along the straight way; planted: swgend (direction at the end), swgtwice (R1 not taken off). swm: swg + the form's own rest resistance less the law's at ONE middle place (swmbad: planted, wrong sign).
rule=start: planted fault, friction read at the start places. two=1: flows by the last two, places by c0 + dt q1"""
import sys, time, json, os, numpy as np, scipy.sparse as sp, multi as m, film
CONV = 'old'; TOL = 1e-7; EPS = m.EPS; GL = lambda n: ((m.GX[n][0] + 1) / 2, m.GX[n][1] / 2)
WAY = dict(end=([1.], [1.]), rad=([1 / 3, 1.], [.75, .25]), start=([0.], [1.]), radz=([1 / 3, 1.], [.75, .25]), trz=([0., 1.], [.5, .5]), tr=([0., 1.], [.5, .5]))   # ..z: each body's constant may drift along the way (one more unknown a body, friction least over it)
WAY.update(trg=WAY['tr'], radg=WAY['rad'])        # ..g: at the other place each body's constant keeps its distance from the constant of least friction (a fixed linear map of the amounts, nought as dt goes to 0)
def kept(K, K1, Z):
    """T' K T, T = 1 - B (G - G1), G = (B' K B)^-1 B' K: K another place's friction, K1 the end's, B the constants Z"""
    d = np.linalg.solve(K[np.ix_(Z, Z)], K[Z]) - np.linalg.solve(K1[np.ix_(Z, Z)], K1[Z]); C = K[:, Z] @ d; return K - C - C.T + d.T @ (K[np.ix_(Z, Z)] @ d)
for _r in ('swg', 'sw', 'swgend', 'swgtwice', 'swm', 'swmbad'): WAY[_r] = WAY['end']
def swing(S, rule, c0, c1):
    L = film.Law([b.R for b in S.B], S.L); return S.nu * (film.swing(L, c0, c1) if rule == 'sw' else film.swg(L, c0, c1, 'end' if rule == 'swgend' else None) + (L(c1) if rule == 'swgtwice' else 0))
def rest(S, M, K):
    """the form's own rest resistance by the bodies' speeds: K with all other amounts at their least"""
    T = S.told; f = np.setdiff1d(S.on(M), T); f = f[K[f, f] > 0]; Y = np.zeros((S.N, len(T))); Y[T, np.arange(len(T))] = 1; q = m.LU(sp.csr_matrix(K[np.ix_(f, f)]), True)
    for i, t in enumerate(T): Y[f, i] = q(-K[f, t])
    q.free(); return Y.T @ (K @ Y)
def halfway(S, c0, c1, u=.5):
    """the bodies' places half-way: those whose gaps are nearest, each on its own scale, to the mean of start and end gap (the straight way alone dips by chord^2 / 8 (R1 + R2), through a thin film)"""
    c = np.asarray(c0) + u * (c1 - np.asarray(c0)); go = lambda P: np.array([np.hypot(*(P[j, :2] - P[i, :2])) - S.B[i].R - S.B[j].R for i in range(S.nbod) for j in range(i)] + [w.n @ P[i, :2] - w.e - S.B[i].R for i in range(S.nbod) for w in S.W]); g = gaps(S, c0) + u * (gaps(S, c1) - gaps(S, c0)); ix = [(b, k) for b in range(S.nbod) for k in (0, 1)]
    for _ in range(4):
        J = np.zeros((len(g), len(ix))); r = (go(c) - g) / g
        for n, (b, k) in enumerate(ix): e = np.zeros_like(c); e[b, k] = 1e-6; J[:, n] = (go(c + e) - go(c - e)) / 2e-6 / g
        d = np.linalg.lstsq(J, -r, rcond=None)[0]
        for v, (b, k) in zip(d, ix): c[b, k] += v
    return c
def middle(S, c0, c1, M1, K1):
    """what the law leaves out: (own - law) at the half-way places, less the same at the end"""
    L = film.Law([b.R for b in S.B], S.L); cm = halfway(S, c0, c1); Mm, Km = S.assemble(cm); return rest(S, Mm, Km) - S.nu * L(cm) - rest(S, M1, K1) + S.nu * L(c1)
def way(rule, r):                               # r: least gap at the end / at the start (told places): points crowd to the end when it closes
    if rule in WAY: return WAY[rule]
    u, w = GL(int(rule[3:] or 6)); b = np.array([0, .5, .75, .875, .9375, 1.]) if len(rule) > 3 else np.array([0, 1.])
    return np.concatenate([b[i] + (b[i + 1] - b[i]) * u for i in range(len(b) - 1)]), np.concatenate([(b[i + 1] - b[i]) * w for i in range(len(b) - 1)])
def gaps(s, C):                                 # discs and walls
    g = [np.hypot(*(C[j, :2] - C[i, :2])) - s.B[i].R - s.B[j].R for i in range(s.nbod) for j in range(i)]
    return np.array(g + [w.n @ C[i, :2] - w.e - s.B[i].R for i in range(s.nbod) for w in s.W])
def slope(s, C, x, wM, b, wK):
    """d/dpose of [wM M (x - b) + wK K x] at fixed coefficients, all pose directions: N x 3n"""
    G = np.zeros((s.N, 3 * s.nbod))
    for j in range(3 * s.nbod):
        c = np.array(C, complex); c.reshape(-1)[j] += 1j * EPS; X, w = s.points(c)
        for idx, F, w_, ptr, _, _ in s.rows(c, X, w):
            on = idx >= 0; o = np.zeros((len(idx), idx.shape[1]), complex)
            for Q, v, k in ((F[:2], x - b, wM * s.rho), (np.stack([F[2] - F[4], 2 * F[3]]), x, wK * s.nu)):
                if k: q = np.where(on, v[idx], 0)[None]; o += np.einsum('dpm,dp->pm', Q, (Q * q).sum(2) * (k * w_))
            np.add.at(G[:, j], np.where(on, idx, 0).ravel(), np.where(on, o.imag / EPS, 0).ravel())
    return G
class Step:
    """one step from the state (c, x, xo, q, M0, act); try_(c1) -> force left on the bodies and all that goes with it"""
    def __init__(s, S, st, dt, push, rule, two=False): s.S, s.st, s.dt, s.push, s.rule, s.two, s.n = S, st, dt, np.ravel(push), rule, two and st.get('xb') is not None, 0
    conv = 'old'
    def con(s, u, w, c1, cu=None):
        """the flow that carries, in stage 1. old: the last two flows drawn on, the bodies' own speeds replaced by way / step. rest: the same, but the change of the bodies' speeds brings its whole REST flow along (one solve with the friction at the end). none: planted, nothing carries"""
        st, S = s.st, s.S; T = S.told; x = st['x'] + u * (st['x'] - st['xo'])
        if s.conv == 'none': return 0 * x
        if s.conv in ('two', 'path'):                      # each body's constant keeps its DISTANCE from that of least friction, read at the flow's own place (K_0) and set at this grid's place (K_q): exact for a pair that travels or turns
            Z = S.o[:-1] + 3; G = lambda K, y: np.linalg.solve(K[np.ix_(Z, Z)], np.asarray(K[Z] @ y).ravel()); K0 = st['K'] if st.get('K') is not None else S.assemble(st['c'])[1]; Kq = S.assemble(st['c'] + u * (c1 - st['c']) if cu is None else cu)[1]
            x[T] = w.ravel(); x[Z] += G(K0, st['x']) - G(Kq, x); return x
        if s.conv in ('rest', 'tie'):
            K = s.K1_; Z = S.o[:-1] + 3; y = np.zeros(S.N); y[T] = w.ravel() - x[T]
            if s.conv == 'tie': y[Z] = -np.linalg.solve(K[np.ix_(Z, Z)], K[np.ix_(Z, T)] @ y[T]); return x + y      # only the bodies' constants follow
            f = np.setdiff1d(s.new_, T); f = f[K[f, f] > 0]; y = np.zeros(S.N); y[T] = w.ravel() - x[T]; return x + m.lin(K, 0 * y, f, y)[0]
        x[T] = w.ravel(); return x
    def carry(s, c1, M1, new):
        S, st, dt = s.S, s.st, s.dt; w = (c1 - st['c']) / dt; T = S.told; M0, act = st['M0'], st['act']; both = np.union1d(act, new); A = [[M0 / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):
            cu = st['c'] + u * (c1 - st['c'])
            if s.conv == 'path': cu = halfway(S, st['c'], c1, u); w = (halfway(S, st['c'], c1, u + 1e-4) - halfway(S, st['c'], c1, u - 1e-4)) / 2e-4 / dt      # stage 1's grids go the pairs' own way too
            px, pw = S.points(cu); con = s.con(u, w, c1, cu); Mq, N = S.carry(S.rows(cu + 1j * EPS * w, px, pw), w, con); K = sp.csr_matrix(dt / 4 * (N - N.T)); Mq = sp.csr_matrix(Mq); p = (1 - u, u)
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * K + (j - i) * Mq / 4
        fa = both[M0.diagonal()[both] > 0]; z = np.zeros(2 * S.N); L = [st['x'], st['xb']] if s.two else [st['x']]; o = m.lins(sp.bmat(A, format='csr'), [np.r_[M0 @ v, np.zeros(S.N)] for v in L], np.r_[fa, both + S.N], [z] * len(L), False)
        return [(y[:S.N], y[S.N:]) for y, _ in o]
    def __call__(s, c1, jac=True, q1=None):
        """q1: speeds (old rule: free, None)"""
        S, st, dt = s.S, s.st, s.dt; s.n += 1; T = S.told; h = dt * (2 / 3 if s.two else 1); M1, K1 = S.assemble(c1); new = S.on(M1); s.K1_, s.new_ = K1, new; u, w = way(s.rule, 0) if s.rule != 'old' else WAY['end']; KS = [(a, v, K1 if a == 1 else st['K'] if a == 0 and st.get('K') is not None else S.assemble(st['c'] + a * (c1 - st['c']))[1]) for a, v in zip(u, w)]; KS = [(a, v, kept(k_, K1, S.o[:-1] + 3) if a != 1 and s.rule[-1] == 'g' else k_) for a, v, k_ in KS]; Kd = sum(v * k_ for _, v, k_ in KS)
        e = 0 if s.rule[:3] != 'swm' else middle(S, st['c'], c1, M1, K1) * (-1 if s.rule == 'swmbad' else 1); M1, K = sp.csr_matrix(M1), sp.csr_matrix(Kd); B = s.carry(c1, M1, new); b = B[0][1]; K = K + sp.csr_matrix(((swing(S, s.rule, st['c'], c1) + e).ravel(), (np.repeat(T, len(T)), np.tile(T, len(T)))), shape=K.shape) if s.rule[:2] == 'sw' else K; r = M1 @ ((4 * b - B[1][1]) / 3 if s.two else b); A = M1 + h * K; f = np.setdiff1d(new, T); f = f[A.diagonal()[f] > 0]; g = np.zeros(S.N); g[T] = h * s.push
        if s.rule == 'old': x1, _ = m.lin(A, r + g, new, np.zeros(S.N)); return dict(c=c1, x=x1, B=B, M=M1, K=K, KS=KS, new=new, r=0 * g[T], u=u, w=w)
        if getattr(s, 'loose', False):           # R10ATM's solver: the bodies' speeds are free in stage 2; miss = way - step x speed
            x1, _ = m.lin(A, r + g, new, np.zeros(S.N)); return dict(c=c1, x=x1, B=B, M=M1, K=K, KS=KS, new=new, r=(c1 - st['c']).ravel() - dt * x1[T], u=u, w=w, D=dt * (x1 @ (K @ x1)))
        q = ((c1 - st['c']) / dt).ravel(); nz = S.nbod if s.rule[-1] == 'z' else 0; Z = S.o[:-1] + 3; n_ = S.N + nz
        if nz: C = sum(v * (1 - a) * k_[:, Z] for a, v, k_ in KS); Q = sum(v * (1 - a)**2 * k_[np.ix_(Z, Z)] for a, v, k_ in KS); A = sp.bmat([[A, h * sp.csr_matrix(C)], [h * sp.csr_matrix(C.T), h * sp.csr_matrix(Q)]], format='csr'); r, g, f = np.r_[r, np.zeros(nz)], np.r_[g, np.zeros(nz)], np.r_[f, S.N + np.arange(nz)]
        y = np.zeros((n_, 1 + len(T))); y[T, 0] = q; y[T, 1 + np.arange(len(T))] = 1; lu = m.LU(A[f][:, f], True); y[f, 0] = lu((r - A @ y[:, 0])[f])
        o = dict(c=c1, x=y[:S.N, 0], z=y[S.N:, 0], B=B, M=M1, K=K, KS=KS, new=new, r=(A @ y[:, 0] - r)[T] - g[T], u=u, w=w); o['D'] = dt * (y[:, 0] @ (A @ y[:, 0]) - y[:S.N, 0] @ (M1 @ y[:S.N, 0])) / h
        if jac:
            for i in range(len(T)): y[f, 1 + i] = lu(-(A @ y[:, 1 + i])[f])
            Y = y[:, 1:]; bb = (4 * b - B[1][1]) / 3 if s.two else b; o['S'] = Y.T @ (A @ Y); Y = Y[:S.N]; G = slope(S, c1, o['x'], 1., bb, h * w[list(u).index(1)] if 1 in u else 0.)
            for a, v in zip(u, w):
                if a not in (0, 1): G = G + a * slope(S, st['c'] + a * (c1 - st['c']), o['x'], 0., bb, h * v)
            o['J'] = o['S'] / dt + Y.T @ G
        lu.free(); return o
def solve(s, tol=1e-7, most=25, mode='newton', say=None, c1=None):
    """the end places. Newton with the exact slope of stage 2; what it leaves out (stage 1) is learnt from the misses (Broyden). Once a trial changes every gap by under 1 % the slope is kept. A trial that would overlap, or
    close a gap by over nine tenths at once, is cut back: the solver's way, not the answer. Settled: next move under tol of the step's way, and under 10 tol of the least gap. mode plain: place from speed from place"""
    S, st, dt = s.S, s.st, s.dt; c0 = st['c']; g0 = gaps(S, c0); T = S.told
    def back(a, d, least):
        k = 1.
        while (gaps(S, a + k * d) < least).any(): k *= .7
        return k
    d = dt * st['q']; c = c0 + back(c0, d, .3 * g0) * d if c1 is None else c1; J0 = None; E = np.zeros((len(T), len(T))); old = None; fresh = True; low = 1e99; slopes = 0; way_ = max(dt * abs(st['q']).max(), 1e-3 * dt)
    for it in range(most):
        if mode == 'plain':                      # what the places would be if the forces were met at these places: speeds from S q = S q1 - r
            o = s(c, True); q = ((c - c0) / dt).ravel() - np.linalg.solve(o['S'], o['r']); d = (c0 + dt * q.reshape(-1, 3)) - c
        else:
            o = s(c, fresh and mode != 'full')
            slopes += fresh
            if fresh:
                J0 = o.get('J')
                if mode == 'full':               # the whole slope, stage 1 too, by differences (a program with exact derivatives would have it at the price of a few solves)
                    e = min(1e-6, 1e-4 * gaps(S, c).min()); n_ = c.size; Jf = np.zeros((n_, n_))
                    for j in range(n_): d = np.zeros(n_); d[j] = e; Jf[:, j] = (s(c + d.reshape(-1, 3), False)['r'] - o['r']) / e
                    if say and J0 is not None: say('      slope of stage 2 alone off by %.1e, eigenvalues %s' % (np.linalg.norm(Jf - J0) / np.linalg.norm(Jf), ' '.join('%.2e' % v.real for v in np.sort_complex(np.linalg.eigvals(Jf)))))
                    J0 = Jf; E = 0 * E
            if old is not None: dc = (c - old[0]).ravel(); E = E + np.outer(o['r'] - old[1] - (J0 + E) @ dc, dc) / (dc @ dc) if not (wild or (mode == 'full' and fresh)) else E
            d = -np.linalg.solve(J0 + E, o['r']).reshape(-1, 3)
        g = gaps(S, c); over = (gaps(S, c + d) <= 0).any(); k = back(c, d, .1 * g) if mode != 'plain' else 1.; dg = (abs(gaps(S, c + k * d) - g) / g).max(); err = abs(d).max(); o['its'] = it + 1; o['ok'] = True; o['slopes'] = slopes; old = (c, o['r']); wild = dg > .1 or k < 1; fresh = dg > .01
        if say: say('   it %d gap %.4e step %.1e of gap %.1e cut %.2g left %.1e' % (it + 1, g.min(), err, dg, k, abs(o['r']).max()))
        low = min(low, abs(o['r']).max()); o['low'] = low
        if err < tol * way_ and dg < (10 * tol if tol < 1e-6 else 1e-2): return o
        if mode == 'plain' and over: o['ok'] = False; o['why'] = 'trial overlaps'; return o
        c = c + k * d
    o['ok'] = False; return o
def loose(s, tol=1e-7, most=40, say=None):
    """Broyden on the misses, slope 1 at the start of a step; cut back as in solve"""
    S, st, dt = s.S, s.st, s.dt; s.loose = True; c0 = st['c']; g0 = gaps(S, c0); way_ = max(dt * abs(st['q']).max(), 1e-3 * dt)
    def back(a, d, least):
        k = 1.
        while (gaps(S, a + k * d) < least).any(): k *= .7
        return k
    d = dt * st['q']; c = c0 + back(c0, d, .3 * g0) * d; H = np.eye(c.size); old = None
    for it in range(most):
        o = s(c, False); g = gaps(S, c)
        if old is not None:                      # good Broyden on the inverse slope
            dc, dr = (c - old[0]).ravel(), o['r'] - old[1]; Hr = H @ dr; H = H + np.outer(dc - Hr, dc @ H) / (dc @ Hr)
        d = -(H @ o['r']).reshape(-1, 3); k = back(c, d, .1 * g); dg = (abs(gaps(S, c + k * d) - g) / g).max(); err = abs(d).max(); old = (c, o['r']); o.update(its=it + 1, ok=True, slopes=0, low=abs(o['r']).max())
        if say: say('   it %d gap %.4e step %.1e of gap %.1e cut %.2g left %.1e' % (it + 1, g.min(), err, dg, k, abs(o['r']).max()))
        if err < tol * way_ and dg < 10 * tol: return o
        c = c + k * d
    o['ok'] = False; return o
def march(S, dt, T, c0, V0, rule='end', two=False, mode='newton', push=lambda t: 0., say=None, itsay=None, x0=None, keep=False, halve=0):
    c = np.array(c0, float); q = np.array(V0, float); x = np.zeros(S.N); x[S.told] = q.ravel(); M0 = S.assemble(c, False)[0]; act = S.on(M0); x = m.lin(M0, 0 * x, np.setdiff1d(act, S.told), x)[0]; dot = lambda M, a: a @ (M @ a) / 2; out = []
    if x0 is not None: x = x0
    st = dict(c=c, x=x, xo=x, q=q, M0=sp.csr_matrix(M0), act=act, xb=None); E0 = dot(st['M0'], x); out.append(dict(t=0., c=c, q=q, E=E0, its=0, gap=gaps(S, c).min())); own0 = None
    todo = [(n * dt, dt, 0) for n in range(round(T / dt), 0, -1)]
    while todo:
        tn, dt, dep = todo.pop(); n = 0; f = np.zeros(3 * S.nbod) + np.ravel(push(tn - dt, tn) if hasattr(push, 'mean') else push(tn)); s = Step(S, st, dt, f, rule, two); s.conv = CONV; t0 = time.time()
        if rule == 'old':
            c1 = st['c'] + dt * st['q']
            if gaps(S, c1).min() < 1e-9: out.append(dict(its=1, t=tn, c=c1, q=st['q'], gap=gaps(S, c1).min(), over=True)); break
            o = s(c1); o['its'], o['ok'] = 1, True
        else: o = loose(s, TOL, say=itsay) if mode == 'loose' else solve(s, say=itsay, mode=mode)
        if not o['ok'] and dep < halve:          # loud: two half steps
            print('   HALVED at t %.5f: no answer for step %.5g, gap %.2e, least left %.1e' % (tn, dt, gaps(S, st['c']).min(), o.get('low', 0)), flush=True); todo += [(tn, dt / 2, dep + 1), (tn - dt / 2, dt / 2, dep + 1)]; continue
        x1, M1 = o['x'], o['M']; q1 = x1[S.told].reshape(-1, 3); b = o['B'][0][1]; a = o['B'][0][0]; E0, E1 = dot(st['M0'], st['x']), dot(M1, x1); D = o.get('D', dt * (x1 @ (o['K'] @ x1))); W = dt * f @ x1[S.told]
        r = dict(t=tn, c=o['c'], q=q1, E=E1, D=D, W=W, false=E1 - E0 + D - W, its=o['its'], ok=o['ok'], slopes=o.get('slopes', 0), n=len(o['new']), sec=time.time() - t0, gap=gaps(S, o['c']).min())
        if s.two:
            aa, bb = o['B'][1]; M0, xx, xb = st['M0'], st['x'], st['xb']; G0 = (dot(M0, xx) + dot(M0, 2 * xx - xb)) / 2; G1 = (dot(M1, x1) + dot(M1, 2 * x1 - b)) / 2; r.update(own=G1 - G0 + D - W, book=G1 - G0 + D - W + (dot(M0, a - xx) + dot(M0, 2 * (a - xx) - (aa - xb))) / 2 + dot(M1, x1 - 2 * b + bb) / 2)
        else: r['book'] = E1 - E0 + D - W + dot(st['M0'], a - st['x']) + dot(M1, x1 - b); r.update(Ex=E0, Ea=dot(st['M0'], a), Eb=dot(M1, b), mom0=(st['M0'] @ st['x'])[S.told].tolist(), momb=(M1 @ b)[S.told].tolist())
        out.append(r)
        if say: say(r)
        st = dict(c=o['c'], x=x1, xo=st['x'], q=q1, M0=M1, act=o['new'], xb=b, K=next((k_ for a, _, k_ in o['KS'] if a == 1), None))
        if not np.isfinite(E1) or not o['ok']: break
    return (out, st, o) if keep else out
def weak(S, eps):
    """the new design's weak law, crude form: eps x each amount's own mass on the diagonal of every mass matrix (not on the bodies' own amounts): amounts that hardly a cell holds stop being free"""
    if not eps: return
    d = np.array(S.alone, float) * eps; d[np.r_[S.told, S.o[:-1] + 3]] = 0; A, C = S.assemble, S.carry; i = np.arange(S.N)
    def assemble(c, *a): M, *K = A(c, *a); M[i, i] += S.rho * d * (np.diag(M) > 0); return (M, *K)
    def carry(R, V, x): M, N = C(R, V, x); M[i, i] += S.rho * d * (np.diag(M) > 0); return M, N
    S.assemble, S.carry = assemble, carry
def scene(name, H=.5, rho=100., V=1., gap=.3, rb=None):
    rb = rho if rb is None else rb               # density of the bodies; the fluid's unless told
    R = dict(eq=(.8, .8), un=(.8, .5), obl=(.8, .5), wall=(.8,), slide=(.8, .8), tri=(.5, .5, .5))[name]; b = [m.Disc(r, 3 * H, 2 * H, H, h0=.015, lev=H / .25) for r in R]; S = m.Many((8, 6), H, b, rho=rho, rb=rb)
    if name == 'wall': return S, np.array([[4.1, .8 + gap, 0]]), np.array([[0, -V, 0.]])
    if name == 'slide': return S, np.array([[2.6, .81, 0], [2.6 + 1.6 + gap, .81, 0]]), np.array([[1.5 * V, 0, 0], [-.5 * V, 0, 0.]])      # meet while both rub along the floor, and travel on
    if name == 'tri': a = np.pi * (np.array([0, 2 / 3, 4 / 3]) + .1); r = (1 + gap) / 3**.5; e = np.c_[np.cos(a), np.sin(a), 0 * a]; return S, np.array([4, 3, 0]) + r * e + 0., V * (np.array([.5, 0, 0]) - e)      # three meet in one place while all travel
    if name == 'eq': return S, np.array([[4 - .8 - gap / 2, 3, 0], [4 + .8 + gap / 2, 3, 0]]), np.array([[V, 0, 0], [-V, 0, 0.]])
    return S, np.array([[2.9, 3, 0], [2.9 + 1.3 + gap, 3 + dict(un=.1, obl=.6)[name], 0]]), np.array([[V, 0, 0], [-V, 0, 0.]])
def sheet(name, H=.5, rho=100., p=1.):
    """two free discs pushed at each other until t = .25; push told by its exact mean over a step"""
    off = name == 'meetoff'; b = [m.Disc(r, 3 * H, 2 * H, H, h0=.015, lev=H / .25) for r in ((.8, .5) if off else (.8, .8))]; S = m.Many((8, 6), H, b, rho=rho, rb=rho)
    for q, r in zip(b, (1., 2.) if off else (1., 1.)): q.area *= r                 # the small one twice as dense
    c = np.array([[3.144663510874394, 2.7044797933386606, 0], [4.665303470056455, 3.5412319158568994, 0]] if off else [[3.144663510874394, 2.7044797933386606, 0], [5.055336489125605, 3.2955202066613394, 0]]); a = np.array([26.74942169551697, 8.274565786517508, 0]) * rho; P = np.array([a, [-15.285383826009696 * rho, -4.728323306581433 * rho, 0]] if off else [a, -a])
    I = lambda t: (lambda z: .25 * (3 * z * z - 2 * z**3))(min(max(t / .25, 0.), 1.))
    def push(t0, t1): return P * (I(t1) - I(t0)) / (t1 - t0)
    push.mean = True; return S, c, 0 * c, push
if __name__ == '__main__':
    o = dict(v.split('=') for v in sys.argv[1:]); g = lambda k, d: type(d)(o.get(k, d)); push = lambda t: 0.; S, c, V, *z = sheet(o['scene'], g('H', .5), g('rho', 100.)) if o.get('scene', 'un')[:4] == 'meet' else scene(o.get('scene', 'un'), g('H', .5), g('rho', 100.), g('V', 1.), g('gap', .3), float(o['rb']) if 'rb' in o else None); push = z[0] if z else push; weak(S, g('eps', 0.)); dt = g('dt', .05); CONV = o.get('conv', 'old'); TOL = g('tol', 1e-7); p = lambda *a: print(*a, flush=True); P = p if 'v' in o else None
    line = lambda r: p('t %.4f gap %.4e its %d q %s E %.6g D %.3g false %.1e own %.1e book %.0e n %d %.1fs' % (r['t'], r['gap'], r['its'], np.round(r['q'][:, :2].ravel(), 4), r['E'], r['D'], r['false'], r.get('own', 0), r['book'], r['n'], r['sec']))
    O = march(S, dt, g('T', .6), c, V, o.get('rule', 'end'), bool(g('two', 0)), o.get('mode', 'full'), push, halve=int(o.get('halve', 0)), say=line if 'v' in o else None, itsay=P if g('v', 0) > 1 else None); os.makedirs('out', exist_ok=True); json.dump([{k: (np.asarray(v).tolist()) for k, v in r.items() if k in 't c q E D W gap false its slopes ok book Ex Ea Eb mom0 momb n'.split()} for r in O], open('out/%s.json' % '-'.join(a.replace('=', '') for a in sys.argv[1:]), 'w')); E = max(r.get('E', 0) for r in O); G = [r['gap'] for r in O]; R = [r for r in O[1:] if 'E' in r]; cm = O[-1]['c'][:, :2].mean(0) - c[:, :2].mean(0)
    p(' '.join(sys.argv[1:]), '|', 'OVERLAP at t %.3f' % O[-1]['t'] if O[-1].get('over') else 'apart' if O[-1]['ok'] else 'NOT SETTLED', 'steps', len(O) - 1, 'least %.4e end %.4e' % (min(G), G[-1]), 'its most %d mean %.1f slopes most %d mean %.1f' % (max(r['its'] for r in O), np.mean([r['its'] for r in O[1:]]), max(r.get('slopes', 0) for r in O), np.mean([r.get('slopes', 0) for r in O[1:]])), 'E0 %.5g E1 %.5g' % (E, R[-1]['E'] if R else 0), 'false %.1e own %.1e book %.0e (of E0)' % (max(r['false'] for r in R) / E, max([r['own'] for r in R if 'own' in r] or [0]) / E, max(abs(r['book']) for r in R) / E) if R else '', 'middle %.1e %.1e' % tuple(cm), 'q', O[-1]['q'].round(5).tolist(), 'gaps', ' '.join('%.3e' % z for z in G))

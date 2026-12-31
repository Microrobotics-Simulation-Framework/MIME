"""The judge's audit of a solved flow round a ball over a wall. The form's program is only asked for speeds and strain at points I choose.
python aud.py B '{"delta":.1,...}' motion   (A: first form, B: second form; motion z, x or ty)
Own sums on rays from the ball's centre; own exact flow (bisph.py)."""
import numpy as np, sys, json, time, importlib.util, scipy.linalg as sl
from bisph import Sol
def load(path, patch=None, name='mod'):
    t = open(path).read()
    for a, b in patch or []: assert t.count(a) == 1, a; t = t.replace(a, b)
    m = type(sys)(name); m.__file__ = path; exec(compile(t, path, 'exec'), m.__dict__); return m
class A:
    """first form: three motions at once (towards = -z, along x, turning about y)"""
    def __init__(s, kw, mot):
        s.m = m = load('sphA.py'); P = dict(m.DEF); P.update(kw); s.f = m.Model(P).assemble(); s.r = m.solve(s.f, log=lambda *a: 0); s.k = 'zx'.find(mot) if mot != 'ty' else 2; s.sg = -1. if mot == 'z' else 1.
        s.gap, s.H = P['eps'], P['L']; s.c = s.f.c; s.E = s.r['resist_energy'][s.k][s.k]; s.info = dict(unknowns=s.r['unknowns'], points=s.r['points'], steps=s.r['cg_steps']); s.info['cond'] = s.cond()
    def cond(s):
        """my own condition number of their matrix, unit diagonal: factor and iterate both ends"""
        import scipy.sparse as sp, scipy.sparse.linalg as sla; from pypardiso import PyPardisoSolver
        K = s.f.K; d = K.diagonal(); i = np.nonzero(np.abs(s.f.Cfull).sum(1) > 0)[0]; D = sp.diags(1/np.sqrt(d[i])); C = (D@K[i][:, i]@D).tocsr(); C = (C + C.T)/2; p = PyPardisoSolver(mtype=2); U = sp.triu(C, format='csr'); p.factorize(U)
        op = sla.LinearOperator(C.shape, matvec=lambda b: p.solve(U, b), dtype=float); r = float(sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]*sla.eigsh(C, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]); p.free_memory(everything=True); return r
    def ev(s, x):                                     # outside the room's box the flow is nought (clamped)
        i = (np.abs(x[:, :2]) < s.H).all(1) & (x[:, 2] < s.H); u, st = np.zeros((len(x), 3)), np.zeros((len(x), 6))
        if i.any(): u[i], st[i] = s.ev1(x[i])
        return u, st
    def ev1(s, x):
        m, f = s.m, s.f; out, mot = f.blocks(x); C = f.Cfull[:, s.k]
        st = np.einsum('cmjk,ncjk->nm', m.TS, mot[s.k][1]); u = np.einsum('cij,ncj->ni', m.TU, mot[s.k][0])
        for dof, q, a, g, hh in out:
            cf = np.where(dof >= 0, C[np.maximum(dof, 0)], 0.); st[q] += np.einsum('c,cmjk,nfjk,nf->nm', a, m.TS, hh, cf, optimize=True); u[q] += np.einsum('c,cij,nfj,nf->ni', a, m.TU, g, cf, optimize=True)
        return u*s.sg, st*s.sg                                                         # strain rows: squares sum to eps:eps
class B:
    def __init__(s, kw, mot):
        s.m = m = load('sphB.py', [("K = B.T@B; s.K[np.ix_(u, u)] += K", "K = None\n        if s.tap is not None: s.tap.append((u, B)); return\n        s.K[np.ix_(u, u)] += B.T@B")])
        s.f = f = m.Form(mot='z' if mot == 'z' else 'x', **kw); f.tap = None; f.build(); s.gap, s.H, s.c = f.delta, min(f.H, f.Hz), f.c
        K = f.K; N = f.N; nl = len(f.L); d = np.diag(K)[:N]; ok = np.nonzero(d > f.drop*np.median(d[d > 0]))[0]; q = 1/np.sqrt(d[ok]); k = f.L.index({'z': ('U', 2), 'x': ('U', 0), 'ty': ('O', 1)}[mot]); s.k = k
        AA = K[np.ix_(ok, ok)]*q*q[:, None]; b = K[ok, N + k]*q; AA[range(len(ok)), range(len(ok))] += float(np.atleast_1d(f.tau)[0])
        from scipy.sparse.linalg import eigsh, LinearOperator as LO
        top = eigsh(LO(AA.shape, matvec=lambda v: AA@v, dtype=float), k=1, which='LA', tol=1e-3, return_eigenvectors=False)[0]; L = sl.cholesky(AA.T, lower=True, check_finite=False); L = (L, True)
        inv = eigsh(LO(AA.shape, matvec=lambda v: sl.cho_solve(L, v, check_finite=False), dtype=float), k=1, which='LA', tol=1e-3, return_eigenvectors=False)[0]; y = -sl.cho_solve(L, b, check_finite=False); s.x = np.zeros(f.M); s.x[ok] = y*q; s.x[N + k] = 1; s.E = s.x@K@s.x; s.info = dict(unknowns=len(ok), points=f.npt, cond=float(top*inv)); del AA; f.K = None; f.a = 1.; s.bx = (f.H, f.Hz)
    def ev(s, x):
        f = s.f; f.tap = []; ins = (np.abs(x[:, :2]) < s.bx[0]).all(1) & (x[:, 2] < s.bx[1]) & (x[:, 2] >= 0); u = np.zeros((len(x), 3)); st = np.zeros((len(x), 6)); i = np.nonzero(ins)[0]
        for k in range(0, len(i), 400):
            j = i[k:k + 400]; f.tap = []; f.batch(x[j], np.ones(len(j))); (c, M), = f.tap; v = (M@s.x[c]).reshape(len(j), 9); u[j] = v[:, 6:]; st[j] = v[:, :6]/2**.5     # their rows' squares sum to 2 eps:eps
        return u, st
ORD = {'A': None, 'B': [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]}
def six(G, order):
    return np.stack([(G[:, i, j] + G[:, j, i])/2*(1 if i == j else 2**.5) for i, j in order], 1)
def rays(gap, c, k, Rout=400., rng=None):
    """points and weights: rays from the ball's centre to the wall or to Rout"""
    q = np.sqrt(2*gap); th = [0]; w = .5*q
    while th[-1] + w < np.pi - .15: th.append(th[-1] + w); w = min(w*1.35, .3)
    th = np.array(th + [np.pi]); br = np.r_[0, .04, .1, .2, .35, .6, 1, 1.6, 2.6, 4.5, 8, 16, 40, 100, Rout]; g, wg = np.polynomial.legendre.leggauss(k); g = (g + 1)/2; wg = wg/2; nf = 12*k; ph = (np.arange(nf) + rng.random())/nf*2*np.pi; h = 1 + gap; X, W = [], []
    for a, b in zip(th[:-1], th[1:]):
        for t, wt in zip(a + (b - a)*g, wg*(b - a)):
            end = h/np.cos(t) - 1 if np.cos(t) > h/Rout else Rout; e = np.r_[br[br < end - 1e-12], end]
            if end < .5: e = end*np.linspace(0, 1, 4)
            for lo, hi in zip(e[:-1], e[1:]):
                r = 1 + lo + (hi - lo)*g; w = wt*wg*(hi - lo)*r*r*np.sin(t)*2*np.pi/nf; X.append(np.stack([np.sin(t)*np.outer(r, np.cos(ph)), np.sin(t)*np.outer(r, np.sin(ph)), -np.cos(t)*r[:, None]*np.ones(nf)], -1).reshape(-1, 3)); W.append(np.repeat(w, nf))
    X = np.concatenate(X); X = X + [0, 0, h]; return X, np.concatenate(W)
def own(x, S, mot):
    """my test flow: 1 on the ball, nought on the wall, no volume: curl(chi(xi/al) A0)"""
    c, al = S.c, S.al; rr = np.hypot(x[:, 0], x[:, 1]); z = x[:, 2]; q2, Q2 = rr**2 + (z - c)**2, rr**2 + (z + c)**2; t = .5*np.log(Q2/q2)/al
    gt = np.stack([x[:, 0]*(1/Q2 - 1/q2), x[:, 1]*(1/Q2 - 1/q2), (z + c)/Q2 - (z - c)/q2], 1)/al; ch, dc = t*t*(3 - 2*t), 6*t*(1 - t); y = x - [0, 0, np.cosh(al)]
    if mot == 'ty': e = np.array([0, 1., 0]); A0 = -.5*e*((y*y).sum(1) - 1)[:, None]; u0 = np.cross(e, y)
    else: e = np.eye(3)['xyz'.find(mot)]; A0 = .5*np.cross(e, y*[1, 1, 1] + ([0, 0, np.cosh(al)] if mot == 'x' else 0)); u0 = np.tile(e, (len(x), 1))
    return ch[:, None]*u0 + np.cross(dc[:, None]*gt, A0)
def fdstrain(fn, x, h):
    G = np.stack([(fn(x + h[:, None]*e) - fn(x - h[:, None]*e))/2/h[:, None] for e in np.eye(3)], 2); return G
def audit(which, kw, mot, ks=(3, 4), plant=None):
    t0 = time.time(); M = {'A': A, 'B': B}[which](kw, mot); gap = M.gap; rng = np.random.default_rng(77); r = dict(form=which, kw=kw, mot=mot, **M.info); S = Sol(gap, 0 if mot == 'z' else 1).solve(mot); C = 8*np.pi if mot == 'ty' else 6*np.pi
    F = -S.force()[1 if mot == 'ty' else 0]; r['exact'] = F/C; r['their_energy'] = M.E/C; r['their_err%'] = 100*(M.E/F - 1); sh = np.array([M.c[0], M.c[1], 0])
    ev = M.ev
    if plant == 'volume': ev = lambda x: (lambda u, s: (u + .005*(x - M.c)*np.exp(-((x - M.c)**2).sum(1))[:, None], s))(*M.ev(x))
    if plant == 'jump': ev = lambda x: (lambda u, s: (u + 1e-4*(x[:, :1] > .3), s))(*M.ev(x))
    order = ORD[which]
    if order is None:                                              # find the order of the strain rows from the program's own table on a known flow
        T = M.m.TS; order = 'A'
    toG = (lambda G: six(G, ORD['B'])) if which == 'B' else None
    # the strain they sum against differences of the speeds they give
    n = rng.normal(size=(300, 3)); n /= np.linalg.norm(n, axis=1)[:, None]; x = M.c + n*(1 + 1.2*rng.random((300, 1))**2 + 1e-3); x = x[x[:, 2] > 2e-3]; h = np.full(len(x), 1e-5)
    u, st = ev(x); G = fdstrain(lambda y: ev(y)[0], x, h); e2 = ((G + G.swapaxes(1, 2))**2).sum((1, 2))/4; r['strain_vs_speed'] = float(np.abs(np.sqrt((st**2).sum(1)) - np.sqrt(e2)).max()/np.sqrt(e2).max()); r['volume_pt'] = float(np.abs(np.trace(G, axis1=1, axis2=2)).max()/np.sqrt(e2).max())
    if which == 'A':                                               # rows by least squares: strain rows = R . sym(G)
        g6 = six(G, ORD['B']); Rm = np.linalg.lstsq(g6, st, rcond=None)[0]; r['row_map_fit'] = float(np.abs(g6@Rm - st).max()/np.abs(st).max()); toG = lambda G: six(G, ORD['B'])@Rm
    # skin and wall
    y = M.c + n*(1 + 1e-9); V = np.tile([0, 0, 1.], (len(y), 1)) if mot == 'z' else np.tile([1., 0, 0], (len(y), 1)) if mot == 'x' else np.cross([0, 1., 0], y - M.c); r['slip_ball'] = float(np.abs(ev(y)[0] - V).max())
    w = np.c_[rng.uniform(-3, 3, (300, 2)), np.full(300, 1e-9)]; r['slip_wall'] = float(np.abs(ev(w)[0]).max())
    # flux through closed balls placed at random in the fluid, crossing joins and fades
    g, wg = np.polynomial.legendre.leggauss(40); f = (np.arange(80) + .5)*np.pi/40; N = np.stack([np.outer(np.sqrt(1 - g*g), np.cos(f)), np.outer(np.sqrt(1 - g*g), np.sin(f)), np.outer(g, np.ones(80))], -1).reshape(-1, 3); wn = np.repeat(wg, 80)*np.pi/40; fl = []
    for _ in range(8):
        while True:
            R = rng.uniform(.1, .5); o = M.c + rng.normal(size=3)*1.2; d = np.linalg.norm(o - M.c)
            if d > 1.02 + R and o[2] > R + .02: break
        u = ev(o + R*N)[0]; fl.append(abs(wn@(u*N).sum(1))/(wn@np.abs((u*N).sum(1))))
    r['flux_max'] = float(max(fl))
    # jumps: lines through the fades, spacing 1e-3, then the worst step is looked at a thousand times closer
    jm = 0; at = None
    for _ in range(10):
        a, b = [M.c + v/np.linalg.norm(v)*rng.uniform(1.02, 1.9) for v in rng.normal(size=(2, 3))]; s = np.linspace(0, 1, 1501)[:, None]; L = a + (b - a)*s; L = L[(np.linalg.norm(L - M.c, axis=1) > 1.0005) & (L[:, 2] > .001)]
        if len(L) < 50: continue
        u = ev(L)[0]; d = np.linalg.norm(np.diff(u, axis=0), axis=1); d2 = np.linalg.norm(np.diff(u, 2, axis=0), axis=1); 
        for i in np.argsort(d2)[-3:]:
            p, q = L[i], L[i + 2]
            if np.linalg.norm(p - q) > .01: continue
            z = p + (q - p)*np.linspace(0, 1, 1001)[:, None]; v = ev(z)[0]; e = np.linalg.norm(np.diff(v, axis=0), axis=1); m_ = e.argmax(); z = z[m_] + (z[m_ + 1] - z[m_])*np.linspace(0, 1, 201)[:, None]; k = np.linalg.norm(np.diff(ev(z)[0], axis=0), axis=1).max()     # spacing now some 1e-8: only a true jump stays
            if k > jm: jm = k; at = z[0]
    r['jump_max'] = float(jm); r['jump_at'] = None if at is None else [float(v) for v in np.round(at - M.c, 3)]
    for k in ks:
        X, W = rays(gap, M.c, k, rng=rng); Gx = S.field(X)[1]; sx = toG(Gx); st = np.concatenate([ev(X[i:i + 3000] + sh)[1] for i in range(0, len(X), 3000)]); far = np.linalg.norm(X - [0, 0, 1 + gap], axis=1) > 2; hh = 1e-5*np.minimum(1, np.minimum(np.linalg.norm(X - [0, 0, 1 + gap], axis=1) - 1, X[:, 2]) + gap); sw = toG(fdstrain(lambda y: own(y, S, mot), X, hh)); ip = lambda a, b: float(2*W@(a*b).sum(1))
        r[f'k{k}'] = dict(points=len(X), exact_by_me=100*(ip(sx, sx)/F - 1), energy_by_me=100*(ip(st, st)/F - 1), far_part=100*float(2*W[far]@(st[far]**2).sum(1))/F, far_exact=100*float(2*W[far]@(sx[far]**2).sum(1))/F, against_exact_flow=100*(ip(st, sx)/F - 1), error_energy=100*ip(st - sx, st - sx)/F, second_route=100*(ip(st, sw)/F - 1), second_route_on_exact=100*(ip(sx, sw)/F - 1))
    r['sec'] = time.time() - t0; print(json.dumps(r, default=lambda v: float(v)), flush=True); return r
if __name__ == '__main__':
    audit(sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], ks=tuple(int(v) for v in sys.argv[4].split(',')) if len(sys.argv) > 4 else (3, 4), plant=sys.argv[5] if len(sys.argv) > 5 else None)

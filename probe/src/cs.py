"""Cases of bodies in fluid for two forms: el=3 (sf.py, law.py: three-node triangles, F2) and el=7 (sf3.py, law7.py). python cs.py OUT key=value ... , key=value ...
case: a name of a case file (file=), or joint (stiff ends, soft middle, bending pull; ratio 1: one soft strip), tail (stiff head, soft tail, swinging), swim (two stiff ends driven by a couple). a, b half sizes, w half length of the middle; L = length of box side; wide: width of the start flow.
H: triangle side (el=3: node spacing H; el=7: triangle side H, nodes H / 2). asp > 0: regular strip mesh, cells asp x (2 b / ny) long and ny across. Recorded angle J: right end's mean turn less the left end's, weighted by mass. gx: pull along a joint's length towards its middle."""
import sys, json, gzip, time, numpy as np, scipy.sparse as sp, geo, sf, sf3, law, law7, shapes as sh
from law import rot
D = dict(case='joint', el=7, h=.5, H=.5, dt=.02, T=0., soft=-1., rhob=-1., mu=-1., rhof=1., rg=2, rule=3, ring=.15, vac=0, tol=1e-11, itmax=60, acc=5, nk=8, ratio=1., ex=0, budget=2700., a=2., b=.2, w=.5, G=100., g=.25, Om=0., tau=1.2, per=1.6, sw=.05, L=12., wide=2.5, damp=1, vs=1., asp=0., ny=2, bulk=1.5, gx=0., th=.4, across=1, ell=1, file='cases.json')
class Box(RuntimeError): pass
def mangle(M, X0, X):
    "mean turn, weighted by the mass matrix M"
    w = np.asarray(M.sum(1)).ravel(); x, y = X0 - w @ X0 / w.sum(), X - w @ X / w.sum(); q = M @ y; return float(np.arctan2((x[:, 0] * q[:, 1] - x[:, 1] * q[:, 0]).sum(), (x * q).sum()))
def outer(p, c, ax):
    if p['case'] != 'tail': return sh.field([(c, 0., 0., p['Om'], p['a'] + .4, p['wide'])])
    n = np.array([-ax[1], ax[0]]); a, b, w = p['a'], p['b'], p['w']; k = p['wide'] / 2.5
    def psi(x): r = x - c; u, v = r @ ax, r @ n; s = np.maximum(u + w, 0); q = np.clip((np.hypot(np.maximum(abs(u) - a, 0), np.maximum(abs(v) - b, 0)) - .3 * k) / 2.2 / k, 0, 1); return -p['sw'] * s ** 3 / 3 / a ** 2 * (1 - q ** 3 * (10 - 15 * q + 6 * q * q))
    def st(x, e=1e-5): a_, b_ = np.array([e, 0]), np.array([0, e]); return np.stack([(psi(x + b_) - psi(x - b_)) / 2 / e, -(psi(x + a_) - psi(x - a_)) / 2 / e], 1)
    return st
def regular(a, b, w, ny, asp):
    "strip cut into squares-like cells, diagonals alternating -> X, T, outline"
    d = asp * 2 * b / ny; n = [max(1, int(round(l / d))) for l in (a - w, 2 * w, a - w)]; x = np.r_[np.linspace(-a, -w, n[0] + 1)[:-1], np.linspace(-w, w, n[1] + 1)[:-1], np.linspace(w, a, n[2] + 1)]; y = np.linspace(-b, b, ny + 1); nx, m = len(x) - 1, ny + 1; X = np.stack([np.repeat(x, m), np.tile(y, nx + 1)], 1); T = []
    for i in range(nx):
        for j in range(ny): p, q, r, s = i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1; T += [[p, q, r], [p, r, s]] if (i + j) % 2 else [[p, q, s], [q, r, s]]
    return X, np.array(T), np.r_[np.arange(nx) * m, nx * m + np.arange(ny), np.arange(nx, 0, -1) * m + ny, np.arange(ny, 0, -1)]
def outline_move(kind, kw, n, core=None):
    "puts the middles of edges on a disc's or ellipse's outline (first n nodes) and on the core's circle"
    if kind not in ('disc', 'ell'): return None
    a, b = kw['a'], kw.get('b', kw['a']) if kind == 'ell' else kw['a']
    def f(m, u):
        m = m.copy(); d = (u[:, 1] - u[:, 0]); k = (u[:, 1] < n) & ((d == 1) | (d == n - 1)); z = m[k]; m[k] = z / np.sqrt((z[:, :1] / a) ** 2 + (z[:, 1:] / b) ** 2)
        if core: nc = core[1]; k = (u[:, 0] >= n) & (u[:, 1] < n + nc) & ((d == 1) | (d == nc - 1)); z = m[k]; m[k] = z * (core[0] / np.hypot(*z.T))[:, None]
        return m
    return f
def solid(p, X, T, bd, rho, G, lam, soft, fac, mat, rig, curve=None):
    if p['el'] == 3: S = law.Solid(X, T, bd, rho, G, lam, soft, fac, mat, rig, vol='log'); S.partmass = lambda e: (lambda t, m: sp.csr_matrix((m.ravel(), (np.repeat(t, 3, 1).ravel(), np.tile(t, 3).ravel())), (S.N, S.N)))(S.T[e], (S.A * S.rho)[e][:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3))); return S
    X, T, bd = law7.seven(X, T, bd, curve); return law7.Solid(X, T, bd, rho, G, lam, soft, fac, mat, rig, vol='log')
def build(p):
    sf3.geo.ACROSS = bool(p['across']); sf3.geo.ELLIPSE = bool(p['ell']); sf.geo = sf3.geo if p['across'] == 2 else geo          # F2 itself keeps the old ring; across=2 gives it the new one, for comparison
    push = None; J = lambda r: 0.; mod = sf if p['el'] == 3 else sf3
    if p['case'] in ('joint', 'swim', 'tail'):
        a, b, w, th = p['a'], p['b'], p['w'], p['th']; c = p['L'] / 2 + np.array([.03, -.03]); box = [p['L']] * 2; mu = .1 if p['mu'] < 0 else p['mu']; rhob = 2. if p['rhob'] < 0 else p['rhob']; soft = 1. if p['soft'] < 0 else p['soft']; T = p['T'] or 1.6
        if p['asp'] > 0: X, Tr, bd = regular(a, b, w, int(p['ny']), p['asp'])
        else: P = sh.outline('strip', p['H'], a=a, b=b, w=w); X, Tr, bd = sh.body_mesh(P, p['H'], sh.cuts(P, p['H'], w, b))
        q = X[Tr].mean(1)[:, 0]; mat = np.where(q < -w, 1, np.where(q > w, 0 if p['case'] == 'tail' else 2, 0)); X = sh.turn(X, th); S = solid(p, X, Tr, bd, rhob, p['G'], p['bulk'] * p['G'], soft, np.where(mat > 0, p['ratio'], 1.), mat, tuple(sorted(set(mat[mat > 0].tolist()))) if p['ex'] else ()); X0 = S.X; ax = np.array([np.cos(th), np.sin(th)]); ML, MR = S.partmass(q < -w), S.partmass(q > w); ok = lambda M: np.flatnonzero(np.asarray(M.sum(1)).ravel() > 0)
        def J(r): z = r.B[0].x(); return mangle(MR, X0, z) - mangle(ML, X0, z)
        st = outer(p, c, ax)
        if p['case'] == 'joint': z = X0 @ ax; F = S.M1 @ (p['g'] * (abs(z) - a / 2)[:, None] * np.array([-ax[1], ax[0]]) - p['gx'] * z[:, None] * ax); push = lambda r, i, rm, Q, t: F
        elif p['case'] == 'swim':
            ws = [np.asarray(m.sum(1)).ravel() for m in (ML, MR)]
            def couple(M, w, rm): a = rot(rm - w @ rm / w.sum()); f = M @ a; return f / float((a * f).sum())
            push = lambda r, i, rm, Q, t: p['tau'] * np.sin(2 * np.pi * t / p['per']) * (couple(MR, ws[1], rm) - couple(ML, ws[0], rm)) @ Q.T
        B = [mod.Body(S, c)]
    else:
        q = json.load(open(p['file']))[p['case']]; [b.update(v=[p['vs'] * z for z in b['v']], acc=[p['vs'] * z for z in b['acc']]) for b in q['bodies']]; box = q['box']; mu = q['mu'] if p['mu'] < 0 else p['mu']; T = p['T'] or q['T']; B = []; F = []
        for b in q['bodies']:
            P = sh.turn(sh.outline(b['kind'], p['H'], **b['kw']), 0.); n = len(P); co = b.get('core'); mat = None; rig = (); cr = None
            if co: Q = sh.outline('disc', p['H'], a=co); m = len(Q); cr = (co, m); X, Tr, bd = sh.body_mesh(P, p['H'], (Q, np.stack([n + np.arange(m), n + (np.arange(m) + 1) % m], 1))); mat = (np.hypot(*X[Tr].mean(1).T) < co).astype(int); rig = (1,)
            else: X, Tr, bd = sh.body_mesh(P, p['H'])
            fac = None if mat is None else np.where(mat > 0, p['ratio'], 1.); rho = b['rho'] if p['rhob'] < 0 else p['rhob']; so = b['soft'] if p['soft'] < 0 else p['soft']; cu = outline_move(b['kind'], b['kw'], n, cr)
            if b['th']:
                R = np.array([[np.cos(b['th']), np.sin(b['th'])], [-np.sin(b['th']), np.cos(b['th'])]]); X = X @ R; cu0 = cu; cu = None if cu0 is None else (lambda m, u, R=R, f=cu0: f(m @ R.T, u) @ R)
            S = solid(p, X, Tr, bd, rho, b['G'], b['lam'], so, fac, mat, rig if p['ex'] or mat is None else (), cu); B.append(mod.Body(S, np.array(b['c']))); F.append(np.outer(S.w, b['acc']))
        st = sh.field([(b['c'], *b['v'], b['Rc'], b['wide']) for b in q['bodies']]); push = (lambda r, i, rm, Q, t: F[i]) if any(np.abs(f).max() > 0 for f in F) else None
    kw = dict(two=1, rg=int(p['rg']), ring=p['ring'], vac=int(p['vac']), push=push, tol=p['tol'], itmax=int(p['itmax']), acc=int(p['acc'])); kw.update(dict(damp=int(p['damp'])) if p['el'] == 3 else dict(rule=int(p['rule']), nk=int(p['nk']))); return mod.Run(B, box, p['h'], p['dt'], p['rhof'], mu, st, **kw), T, J
KEEP = ('dE', 'cells', 'dT', 'St', 'E', 'it', 'res', 'true', 'q', 'qb', 'qs', 'say', 'jmin', 'jall', 'fit', 'vis', 'turn', 'led', 'Ee', 'kin', 'area', 'tr', 'ca', 'cover', 'W', 'L')
def main(p):
    t0 = time.time(); stop = 'end'; r = None; out = []; J = []; n = 0
    try:
        r, T, ang = build(p); n = int(round(T / p['dt'])); J.append(ang(r))
        for i in range(n):
            l = r.step(); out.append([[*b.c, *b.V, b.L / b.I(), b.th, *l['U'][3 * k:3 * k + 3]] for k, b in enumerate(r.B)]); J.append(ang(r))
            if time.time() - t0 > p['budget']: stop = 'budget'; break
    except (sf.Stop, sf3.Stop, AssertionError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as e: stop = repr(e)[:160]
    L = r.log if r else []; k = [k for k in KEEP if L and k in L[0]]; g = lambda v: float('%.12g' % v) if isinstance(v, float) else v if not isinstance(v, (list, tuple)) else [g(x) for x in v]
    return dict(p=p, stop=stop, steps=len(L), want=n, E0=r.E0 if r else 0., r=g(out), J=g(J), log={q: g([l[q] for l in L]) for q in k}, area0=[b.S.area(0 * b.y) for b in r.B] if r else [], mass=[float(b.S.mass) for b in r.B] if r else [], nodes=[b.S.N for b in r.B] if r else [], face=[len(b.S.bnd) for b in r.B] if r else [], y=[float(abs(b.S.s * b.y).max()) for b in r.B] if r else [], seconds=time.time() - t0)
def show(o):
    p = o['p']; s = ' '.join(f'{k}={v:g}' if not isinstance(v, str) else f'{k}={v}' for k, v in p.items() if v != D[k] or k in ('case', 'el'))
    if not o['steps']: return s + ' ' + o['stop']
    g = {k: np.array(v) for k, v in o['log'].items()}; E0 = max(o['E0'], abs(np.cumsum(g['W'])).max(), 1e-300); m = lambda k: abs(g[k]).max() / E0 if k in g else 0.
    s += f" | {o['steps']}/{o['want']} {o['stop']} {o['seconds']:.0f}s nodes {o['nodes']} face {o['face']} | rise {g['dE'].max() / E0:+.1e} up {(g['dE'] > 1e-10 * E0).sum()}"
    if p['el'] == 7: c = [z for z in g['say'] if z]; s += f" sum {g['dT'].max() / E0:+.1e} up {(g['dT'] > 1e-10 * E0).sum()} store {g['St'].min() / E0:.0e} to {g['St'].max() / E0:.1e} led {m('led'):.0e} | true {g['true'].max():.0e} q {g['q'].max():.3f} qb {g['qb'].max():.3f} squeeze {g['qs'].max():.3f} said {len(c)}{' ' + c[0] if c else ''} jall {g['jall'].min():.2f}"
    return s + f" | it {g['it'].max()} mean {g['it'].mean():.1f} jmin {g['jmin'].min():.2f} area {np.abs(g['area'][-1] / np.array(o['area0']) - 1).max():.0e} y {max(o['y']):.0e} J max {abs(np.array(o['J'])).max():.6f} last {o['J'][-1]:+.6f} | " + ' ; '.join(' '.join('%.5f' % z for z in b[:6]) for b in o['r'][-1])
if __name__ == '__main__':
    res = []
    for a in ' '.join(sys.argv[2:]).split(','):
        p = dict(D)
        for q in a.split(): k, v = q.split('='); assert k in D, k; p[k] = v if k in ('case', 'file') else float(v)
        o = main(p); res.append(o); print(show(o), flush=True)
        if sys.argv[1] != '-':
            with gzip.open(sys.argv[1] + '.gz', 'wt') as f: json.dump(res, f)

"""harness.  python run.py OUT.jsonl SET I N : jobs I, I + N, ... of a set in sets.py, one JSON line a job.
A job: kind + par (the body), pose (lattice shift x, y in cells, angle), kw (options of the answer), pad (extra ring of cells in the ANSWER's lattice), do: 'a' answer, 'b' bounds, 's' cut test, 'r' refined answers (list of scales)."""
import sys, json, time, traceback, resource, numpy as np, model as M, space as SP, cases25 as C, bnd
from film import WAY, SET
from scipy.integrate import quad as squad
from numpy.polynomial.legendre import leggauss
RULE = dict(rho=6.4, K_max=14, lu=0); FLOOR = dict(scale=.5)          # the lower side's own lattice: every leaf half the answer's, the depth limit one level deeper

def wave_arcs(a, t, A, p):
    r = ((p / 4)**2 + A * A) / (2 * A); phi = np.arctan2(p / 4, r - A); N = int(round(4 * a / p)) - 1; yi = -t + A; h = np.pi / 2; S = [('a', (-a, -t + r), r, -h, -h + phi)]
    for k in range(N): x = -a + p / 4 + k * p / 2; S.append(('a', (x + p / 4, yi - (r - A)), r, h + phi, h - phi) if k % 2 == 0 else ('a', (x + p / 4, yi + (r - A)), r, -h - phi, -h + phi))
    return S + [('a', (a, -t + r), r, -h - phi, -h)]
def slab(A, m, g, a=4., t=1.):
    """a flat body 2 a long, 2 t thick, round ends; lower face with m waves of amplitude A (least gap g)"""
    S = ([('l', (-a, -t), (a, -t))] if A == 0 else wave_arcs(a, t, A, 2 * a / m)) + [('a', (a, 0), t, -np.pi / 2, np.pi / 2), ('l', (a, t), (-a, t)), ('a', (-a, 0), t, np.pi / 2, 1.5 * np.pi)]
    return C.Curve(S, (0, t + g), 0.0)
def bodies(kind, p):
    """list of curves and of centres"""
    if kind == 'cyl': return [C.disc((0, p['R'] + p['gap']), p['R'])]
    if kind == 'flat': return [slab(0, 1, p['gap'])]
    if kind == 'wave': return [slab(p['A'], p['m'], p['gap'])]
    if kind == 'rect':                                                                            # a turned rectangle, lowest corner at the gap
        a, b, th = p['a'], p['b'], p['th']; low = min(np.sin(th) * x + np.cos(th) * y for x in (-a, a) for y in (-b, b)); return [C.rectangle(a, b, (0, p['gap'] - low), th)]
    if kind == 'ell':
        a, b, th = p['a'], p['b'], p['th']; return [C.ellipse((0, p['gap'] + np.hypot(a * np.sin(th), b * np.cos(th))), a, b, th)]
    if kind == 'two':                                                                             # two discs, a gap between them along a direction, the first over the wall
        c = np.array([p.get('x', 0.), p['gap'] + p['R']]); d = p['R'] + p['R2'] + p['gap2']; return [C.disc(tuple(c), p['R']), C.disc((c[0] + d * np.cos(p['th']), c[1] + d * np.sin(p['th'])), p['R2'])]
    raise ValueError(kind)
def case(j):
    B = [C.rigid(b) for b in bodies(j['kind'], j['par'])]; mo = {}
    for b in range(len(B)): mo.update({f'x{b}': {b: ((1, 0), 0)}, f'y{b}': {b: ((0, 1), 0)}, f'w{b}': {b: ((0, 0), 1)}})
    return dict(letter='N', eq='stokes', motions=mo, axes=((1, 0), (0, 1)), report='F, T', box=C.box(-18, 18, 0, 24), bodies=B)
def answer(j, pad, kw):
    SP.WAY = WAY['W']; SP.ARM, SP.ZERO = SET['W']; M.Scene.cells = lambda s, body=None, box=None, ext=None: bnd.ORIG(s, body, box, (s.lo - pad, s.hi + pad)); t = time.time()
    c = case(j); R, z = M.static(c, tuple(j['pose']), **{**RULE, **kw}); nb = len(c['bodies']); K = np.array([sum(([*q[f'F{b or ""}'], q[f'T{b or ""}']] for b in range(nb)), []) for q in R]).T; q = R[0]
    return -K, dict(leaves=int(z['tree'].leaf.sum()), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), wall=round(time.time() - t, 1), **{k: q[k] for k in ('levels', 'unknowns', 'rows', 'points', 'iters', 'stop_reached', 'least_pivot', 'capped', 'capped_levels')}), R, z

def gapfun(j):
    """film height over x, |x| < a of the slab"""
    p = j['par']
    if j['kind'] == 'flat': return lambda x: p['gap'] + 0 * x
    B = slab(p['A'], p['m'], p['gap']); per = 8. / p['m']; A = p['A']; r = ((per / 4)**2 + A * A) / (2 * A)
    def g(x):
        s = (x + 4) % per; s = np.minimum(s, per - s); lo = r - np.sqrt(r * r - s * s); u = per / 2 - s; hi = 2 * A - (r - np.sqrt(r * r - u * u)); return p['gap'] + np.where(s < per / 4, lo, hi)
    return g
def reynolds(j):
    g = gapfun(j); X, W = leggauss(12); m = j['par'].get('m', 1) * 8; e = np.linspace(-4, 4, m + 1); x = (.5 * (e[1:] + e[:-1])[:, None] + .5 * (e[1] - e[0]) * X).ravel(); w = np.tile(.5 * (e[1] - e[0]) * W, m); return float(np.sum(w * 12 * x * x / g(x)**3)), ends(j['par']['gap'])
def ends(g, a=4., t=1.):
    hh = lambda x: g + t - np.sqrt(max(t * t - (x - a)**2, 0.)); b = np.sqrt(2 * t * g); return 2 * squad(lambda x: 12 * x * x / hh(x)**3, a, a + t * (1 - 1e-9), epsabs=0, epsrel=1e-11, limit=400, points=[p for p in (a + .1 * b, a + b, a + 10 * b) if p < a + t])[0]
def cuts(j, R, z, sub=16):
    """no new solve: the answer's own flux through the film at the leaf faces, made linear in each leaf, against the answer's force"""
    g = gapfun(j); s, tr = z['scene'], z['tree']; u = R[1]['_u']; n = 40001; x = np.linspace(-4 + 1e-9, 4 - 1e-9, n); L = lambda x: tr.locate(s.f.X(np.stack([x, .5 * g(x)], 1))); l = L(x); k = np.flatnonzero(l[1:] != l[:-1]); a, b, la = x[k], x[k + 1], l[k]
    for _ in range(45): m = .5 * (a + b); q = L(m) == la; a, b = np.where(q, m, a), np.where(q, b, m)
    X, W = leggauss(12); ny = 6; e = np.unique(np.r_[-4., .5 * (a + b), 4.])
    def flux(x): H = g(x); y = ((np.arange(ny)[:, None] + .5 * (X + 1)) / ny).ravel(); w = np.tile(W / 2 / ny, ny); P = np.stack([np.repeat(x, len(y)), (H[:, None] * y).ravel()], 1); return (u(P)[:, 0].reshape(len(x), -1) @ w) * H
    q = flux(e); d = np.diff(e); XX = (.5 * (e[1:] + e[:-1])[:, None] + .5 * d[:, None] * np.concatenate([(2 * i + 1 - sub + X) / sub for i in range(sub)])); WW = .5 * d[:, None] * np.tile(W / sub, sub); t = (XX - e[:-1, None]) / d[:, None]; ql = q[:-1, None] * (1 - t) + q[1:, None] * t
    U = float(np.sum(WW * 12 * ql**2 / g(XX)**3)); xs = (e[:-1, None] + d[:, None] * np.array([.25, .5, .75])).ravel(); qi = flux(xs); lin = np.stack([q[:-1] * (1 - f) + q[1:] * f for f in (.25, .5, .75)], 1).ravel()
    rf, re = reynolds(j); return dict(U_film=U, R_film=rf, R_ends=re, leaves_film=len(d), off_line=float(abs(qi - lin).max() / 4), off_exact_face=float(abs(q + e).max() / 4), off_exact_in=float(abs(qi + xs).max() / 4))

def bounds(j, opt=None, optL=None, chk=True):
    SP.WAY = WAY['W']; SP.ARM, SP.ZERO = SET['W']; M.Scene.cells = bnd.ORIG; t = time.time(); s = M.Scene(case(j), tuple(j['pose']), {**M.OPT, **RULE, **j.get('kw', {})}); g = s.geom(); T = bnd.tree_of(s, opt); U, iu, su = bnd.upper(s, g, tree=T, chk=chk); t1 = time.time(); L1, i1, _ = bnd.lower(s, g, tree=T); t2 = time.time(); L, il, _ = bnd.lower(s, g, tree=bnd.tree_of(s, optL or {**FLOOR, 'K_max': int(s.opt['K_max']) + 1})); t3 = time.time()
    RU = [np.diag(bnd.world(s, q)).tolist() for q in iu.pop('RUs')]; iu.pop('c'); return bnd.world(s, U), bnd.world(s, L), dict(U=iu, L=il, L1=i1, L1vals=bnd.world(s, L1).tolist(), Uvals=RU, tU=round(t1 - t, 1), tL1=round(t2 - t1, 1), tL=round(t3 - t2, 1))

def run(j):
    r = dict(j); t = time.time()
    try:
        do = j.get('do', 'ab')
        if 'a' in do or 's' in do:
            K, q, R, z = answer(j, j.get('pad', 0), j.get('kw', {})); r.update(K=K.tolist(), F=np.diag(K).tolist(), ans=q)
            if 's' in do: r['cut'] = cuts(j, R, z)
            del R, z
        if 'b' in do:
            U, L, i = bounds(j, optL=j.get('optL'), opt=j.get('optU')); r.update(RU=U.tolist(), RL=L.tolist(), U=np.diag(U).tolist(), L=np.diag(L).tolist(), bnd=i, order=float(np.linalg.eigvalsh(U - L)[0]))
            if 'K' in r: K = np.array(r['K']); K = .5 * (K + K.T); D = 1 / np.sqrt(np.diag(U)); r['eigU'] = np.linalg.eigvalsh(D[:, None] * (U - K) * D).tolist(); r['eigL'] = np.linalg.eigvalsh(D[:, None] * (K - L) * D).tolist()
        if j.get('two'): K2, i, *_ = answer(j, j.get('pad', 0), {**j.get('kw', {}), 'scale': .5}); r['two0.5'] = np.diag(K2).tolist()                # one level finer, the same lattice list (same fault)
        if j.get('fast'): SP.Geom.fields = bnd.Fast.fields                   # the references' weight by the faster sums (the answer above is by the unchanged code)
        for q in j.get('ref', []): K, i, *_ = answer(j, 1, {**j.get('refkw', {}), 'scale': q}); r[f'ref{q:g}'] = np.diag(K).tolist(); r[f'refi{q:g}'] = i
        for K_ in j.get('deep', []): K2, i, *_ = answer(j, 1, dict(scale=.7, K_max=K_)); r[f'deep{K_}'] = np.diag(K2).tolist(); r[f'deepi{K_}'] = i
    except Exception as e: r.update(error=repr(e)[:300], tb=traceback.format_exc(limit=-4)[-900:])
    r['wall'] = round(time.time() - t, 1); r['peak'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); return r
def show(r):
    print(r.get('tag'), r['kind'], r['par'], r['pose'], r.get('kw'), 'wall', r['wall'], 'peak', r['peak'], r.get('error', ''))
    if 'F' in r and 'U' in r: F, U, L = map(np.array, (r['F'], r['U'], r['L'])); print('  F', F, '\n  100(U-F)/F', 100 * (U / F - 1), '\n  100(F-L)/F', 100 * (1 - L / F))
    for k in r:
        if k.startswith('ref') and k[3:4].isdigit(): print('  ', k, '100(F/ref-1)', 100 * (np.array(r['F']) / np.array(r[k]) - 1) if 'F' in r else r[k])
    if 'cut' in r: print('  cut', r['cut'], r['F'][1])
    if r.get('error'): print(r['tb'])
    sys.stdout.flush()
if __name__ == '__main__':
    import sets; np.set_printoptions(precision=5, linewidth=220); out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in sets.SETS[name]()[i::n]: r = run(j); open(out, 'a').write(json.dumps(r) + '\n'); show(r)

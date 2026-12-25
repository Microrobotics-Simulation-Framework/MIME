"""static film solves with a chosen list of lattice cells.
python st.py OUT.jsonl SET I N : jobs I, I + N, ... of a set below, one JSON line a job"""
import sys, json, time, traceback, numpy as np
import film as F, exact, model as M, space as SP, cases25 as C, geo as G
from jobs import LEAF
RULE = dict(rho=6.4, K_max=14, lu=0)
CELLS = F.CELLS
S0 = {}
def solids(s):
    """test 'the whole box lies in one solid' for boxes (x0, y0, H): convex bodies (disc, or flat body = hull of two discs) and the outside of the rectangle's four sides"""
    f = s.f; kind, g = S0['kind'], S0['gap']
    cs = [f.X(np.array(z)) for z in S0['centres']]; R = S0['R']; bx = S0['box']
    def dry(c, H):
        P = np.stack([(c + np.array(q)) * H for q in ((0, 0), (0, 1), (1, 0), (1, 1))], 1)
        if len(cs) == 1: d = np.hypot(*(P - cs[0]).transpose(2, 0, 1))
        else:
            a, b = cs; u = b - a; t = np.clip(((P - a) @ u) / (u @ u), 0, 1); d = np.hypot(*(P - a - t[..., None] * u).transpose(2, 0, 1))
        o = (d <= R).all(1); body = o.copy(); w = f.x(P.reshape(-1, 2)).reshape(P.shape)
        for k, lo, hi in ((0, bx[0], bx[1]), (1, bx[2], bx[3])): o |= (w[:, :, k] <= lo).all(1) | (w[:, :, k] >= hi).all(1)
        return o, body
    return dry
def hook(mode, dry, laid=None):
    """nodes of level k with missing neighbours: a missing cell of this level counts as laid when it is off the lattice ('end'), wholly in a solid ('dry'), or laid by the rule but not stored ('ask')"""
    def h(cells, k, x, y, cnt, full):
        cd = np.sort(SP.code(cells[k])); c0 = np.sort(SP.code(cells[0])); has = lambda u, v: u[np.minimum(np.searchsorted(u, v), len(u) - 1)] == v
        q = np.flatnonzero(~full); n = cnt[q].copy(); sx = np.where(x[q] % 2 == 0, 2, 1); sy = np.where(y[q] % 2 == 0, 2, 1)
        for a in (0, 1):
            for b in (0, 1):
                on = (a < sx) & (b < sy); c = np.stack([(x[q] >> 1) - a, (y[q] >> 1) - b], 1); miss = on & ~has(cd, SP.code(c))
                n += miss & (~has(c0, SP.code(c >> k)) if mode == 'end' else has(laid[k], SP.code(c)) if mode == 'ask' else dry(c, S0['h'] / 2. ** k)[0])
        o = full.copy(); o[q] = n == sx * sy; HK['freed'] += int(o[q].sum()); return o
    return h
HK = dict(freed=0)
def run(j):
    n = j.get('pad', 0); arm = j.get('cells', ''); kind, g = j['kind'], j['gap']; t0 = time.time(); r = dict(j); HK['freed'] = 0
    S0.update(kind=kind, gap=g, h=j['kw'].get('h', 1.), R=1. if kind == 'flat' else 6., centres=[(0, 6 + g)] if kind == 'cyl' else [(11.9, 6 + g)] if kind == 'end' else [(-4, 1 + g), (4, 1 + g)], box=(-18, 18, 0, 24))
    cnt = {}
    def cells(s, body=None, box=None, ext=None):
        dry = solids(s); CC = CELLS(s, body, box, (s.lo - n, s.hi + n)); H = s.opt['h']
        for m in ('dry', 'end', 'ask'):
            if m in arm: SP.HOOK = hook(m, dry, [np.sort(SP.code(c)) for c in CC])
        d = [dry(c, H / 2. ** k) for k, c in enumerate(CC)]
        cnt['laid'] = int(sum(map(len, CC))); cnt['dry_body'] = int(sum(z[1].sum() for z in d)); cnt['dry_wall'] = int(sum((z[0] & ~z[1]).sum() for z in d))
        if 'wet' in arm: CC = [c[~z[0]] for c, z in zip(CC, d)]
        if 'hol' in arm: CC = [c[~z[1]] for c, z in zip(CC, d)]
        CC = [c for c in CC if len(c)]; return CC
    F.M.Scene.cells = cells; SP.HOOK = None; SP.WAY = F.WAY[j['arm']]; SP.ARM, SP.ZERO = F.SET[j['arm']]
    try:
        c = F.case(kind, g) if kind != 'end' else dict(F.case('cyl', g), box=C.box(-18, 18, 0, 24, left='t', right='t'), bodies=[C.rigid(C.disc((11.9, 6. + g), 6.))]); j['pose'][1] += j.get('shift', 0.); R, z = M.static(c, tuple(j['pose']), **j['kw']); K = np.array([[*q['F'], q['T']] for q in R]).T; q = R[1]; F0 = exact.flat(g) if kind == 'flat' else exact.cyl(g); tr = z['tree']
        v = z['Br'].tocsr()[0::3] @ z['sols'][''][0]
        r.update(F=-K[1, 1], F0=F0, err=-K[1, 1] / F0 - 1, slide=-K[0, 0], rotate=-K[2, 2], K=K.ravel().tolist(), leaves=int(tr.leaf.sum()), all_cells=int(len(tr.lev)), wet_leaves=int(len(z['ops'].gl)), freed=HK['freed'], vol=float(abs(v[:, 1]).max() / 12), energy=max(abs(a.get('dissipation', 1) / a.get('power', 1) - 1) for a in R), **cnt, **{k: q[k] for k in ('levels', 'unknowns', 'rows', 'points', 'iters', 'stop_reached', 'least_pivot', 'capped', 'peak_GB')})
        if j.get('eig'): r.update(eig(z))
    except Exception as e: r.update(error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-400:])
    r['wall'] = round(time.time() - t0, 1); return r
def eig(z):
    """least eigenvalues of the viscous matrix scaled to unit diagonal, and where the least one lives"""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    A, S, tr, o = z['A'].tocsr(), z['S'], z['tree'], z['ops']; i = S.i; D = sp.diags(S.sc); K = (D @ A[i][:, i] @ D).tocsc(); w, V = sl.eigsh(K, k=4, sigma=-1e-9, which='LM')
    al = np.zeros(2 * tr.n); return dict(eig=np.sort(w).tolist(), diag_least=float((1 / S.sc ** 2).min()), dead=int(2 * tr.n - (i < 2 * tr.n).sum()))
SEED = 9182736
def J(tag, kind, g, p, **kw): e = kw.pop('kw', {}); return dict(tag=tag, kind=kind, gap=float(g), pose=[float(z) for z in p], arm=kw.pop('arm', 'W'), kw={**RULE, **e}, **kw)
def leaf(kind, g): return 2. ** -np.ceil(-np.log2(min(1., max(g / 2, np.sqrt(6 * g) / 8 if kind == 'cyl' else .125))))
PAIR = (dict(pad=0), dict(pad=1))
def random():
    r = np.random.default_rng(SEED); o = []
    for i in range(200):
        a, b, c, d = r.random(4); k = 'flat' if i % 5 == 4 else 'cyl'; g = 10 ** (-1 - 3 * d) if k == 'cyl' else 10 ** (-1.7 - 1.3 * d); o += [J('rand', k, g, (a, b, c * 2 * np.pi), n=i, **q) for q in PAIR]
    return o
def aligned(quarter, off, x):
    """a pose with the lattice turned by quarter x 90 degrees and a whole-cell line at height `off` (world) near the lower wall"""
    a = quarter * np.pi / 2; f = np.array([[0., 1.], [1., 0.], [0., -1.], [-1., 0.]][quarter]); t = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]][quarter]); return (*(off * f + x * t), a)
def near():
    r = np.random.default_rng(SEED + 1); o = []
    for i in range(60):
        off = (1 if i % 2 else -1) * 10. ** -(1 + (i // 2) % 8) * (1 if i < 32 else r.uniform(1, 9) / 3); g = 10 ** -(1 + 3 * r.random()); o += [J('near', 'cyl' if i % 5 else 'flat', g if i % 5 else 10 ** (-2 - r.random()), aligned(i % 4, off, r.random()), n=i, off=off, quarter=i % 4, **q) for q in PAIR]
    return o
def near2():
    r = np.random.default_rng(SEED + 5); o = []
    for i in range(60):
        a, b, x = r.random(3); off = (1 if i % 2 else -1) * 10. ** -(1 + (i // 2) % 8) * (1 if i < 32 else 1 + 2 * r.random()); k = 'cyl' if i % 5 else 'flat'; g = 10 ** (-1 - 3 * a) if i % 5 else 10 ** (-2 - b)
        o += [J('near2', k, g, aligned(i % 4, off, x), n=i, off=off, quarter=i % 4, **q) for q in (*PAIR, dict(pad=0, cells='end'), dict(pad=1, cells='wet ask'))]
    return o
def tilt():
    r = np.random.default_rng(SEED + 2); o = []
    for i in range(24):
        th = (1 if i % 2 else -1) * 10. ** -(2 + i // 2 % 6); off = -10. ** -(1.5 + 2 * r.random()); g = [.01, .001][i // 12]; p = aligned(0, off, r.random()); o += [J('tilt', 'cyl', g, (p[0], p[1], th), n=i, off=off, tilt=th, **q) for q in PAIR]
    return o
OFFS = (0., 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, .003, .01, .03, .1)
def step(): return [J('step', 'cyl', g, (.21, s * e * .999, 0.), off=s * e * .999, **q) for g in (.1, .01, 1e-3, 1e-4) for e in OFFS for s in ((1, -1) if e else (1,)) for q in PAIR]
def rings(): return [dict(j, tag='ring2', pad=p) for j in near()[1::2][::4] + random()[1::2][::20] for p in (2, 3)] + [dict(j, tag='ringwhy', pad=0, cells='end') for j in near()[::2][:40]]
def body(): 
    o = [dict(j, tag='body', cells=c) for j in random()[1::2][::8] + near()[1::2][::4] for c in ('hol', 'wet', 'wet dry', 'wet ask', 'dry')]
    return o + [J('bodyline', 'flat', g, (.21, g + s * e, 0.), off=s * e, pad=1, cells=c) for g in (.01, 1e-3) for e in (1e-8, 1e-6, 1e-4, 1e-2) for s in (1, -1) for c in ('', 'hol')]
def eigs(): return [J('eig', 'cyl', g, (.21, y, a), off=y, pad=p, kw=dict(lu=1), eig=1, cells=c) for g in (.1, .01) for y, a in ((-1e-8, 0.), (-1e-3, 0.), (-.01, 0.), (0., 0.), (1e-3, 0.), (.37, .5)) for p, c in ((0, ''), (1, ''), (2, ''))]
def store(): return [dict(j, tag='store', pad=1, cells=c) for j in step()[1::2] if j['gap'] in (.01, 1e-3) for c in ('wet dry', 'wet ask')] + [J('bstep', 'cyl', g, (.21, .37, 0.), pad=1, cells=c, **{'shift': s * e}) for g in (.01,) for e in OFFS[:9:2] for s in ((1, -1) if e else (1,)) for c in ('', 'wet dry', 'wet ask')]
def end(): return [J('end', 'end', g, (s * e, .37, 0.), off=s * e, pad=p) for g in (.1, .01) for e in (1e-6, 1e-3, .01, .03, .1, .4) for s in (1, -1) for p in (0, 1)] + [J('end', 'end', g, (.4, .37, 0.), off=.4, pad=1, kw=dict(rho=12.8, gamma=4., kappa=16.)) for g in (.1, .01)]
def near2p(): return [dict(j, tag='near2p', arm='P') for j in near2() if not j.get('cells')]
def hstep(): return [J('hstep', 'cyl', g, (.21 / h, o / h, 0.), off=o, pad=1, kw=dict(h=h, scale=h)) for h in (1., .5, .25) for g in (.1, .01, 1e-3) for o in (-1e-10, 0., 1e-10) if h > .3 or g > .002]
def kinds(): return [J('kinds', 'cyl', g, (.21, -e * LEAF[g], 0.), off=-e * LEAF[g], leafs=-e, pad=p, cells=c) for g in LEAF for e in (1e-9, 1e-6, 1e-3) for p, c in ((0, ''), (1, ''), (1, 'wet ask'))]
SETS = dict(kinds=kinds, near2p=near2p, hstep=hstep, near2=near2, end=end, store=store, random=random, near=near, tilt=tilt, step=step, rings=rings, body=body, eigs=eigs)
if __name__ == '__main__':
    if len(sys.argv) < 3: print({k: len(v()) for k, v in SETS.items()}); sys.exit()
    out, name, i, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    for j in SETS[name]()[i::n]:
        r = run(j); open(out, 'a').write(json.dumps(r) + '\n'); print(*[('%.6g' % r[k] if isinstance(r.get(k), float) else r.get(k)) for k in ('tag', 'kind', 'gap', 'off', 'pad', 'cells', 'err', 'slide', 'iters', 'least_pivot', 'leaves', 'wet_leaves', 'unknowns', 'dry_wall', 'dry_body', 'freed', 'vol', 'eig', 'peak_GB', 'wall', 'error')], flush=True)

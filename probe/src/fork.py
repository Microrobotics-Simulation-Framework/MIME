"""March to a step, then go on in several ways from the same state.   python fork.py CASE key=value    ways: name:setting,setting ; ..."""
import sys, os, json, time, copy, numpy as np, scene3 as sc, cases, unseen
from march3 import March, Place, ST, SP
kv = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
o = cases.get(sys.argv[1]); o = dict(o, G=ev('G', o['G']), c=tuple(np.array(o['c']) + np.array(ev('up', (0, 0, 0))))); dt, at, more, look = ev('dt', .05), ev('at', 8), ev('more', 2), ev('look', 1); b = sc.box('block', 1, o['c'], o['h'], cases.Q(o).tolist()); a, A = np.array(o['a']), np.array(o['A']); tag = kv.get('tag', 'fork'); os.makedirs('out', exist_ok=True); rows = []
OPT = {k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, lam=1e-9).items()}; M = March(dict(name='block', room=list(cases.ROOM), bodies=[b]), [o['G']], o['rho'], [o['rb']], **OPT); load = lambda X, of, t: o['f0'] * cases.g(o, t) * (a + X @ A.T); M.hold = 1; m = M.m; m.deep = ev('deep', 0); n = OPT['n']
q_ = copy.copy(m); Rr = [r for r in q_.rest(n + 1)]; side = q_.side; keepR = {j: i for i, j in enumerate([j for j, r in enumerate(Rr) if not r[1]])}; Rw = [r for r in Rr if not r[1]]; side = {keepR[j]: v for j, v in side.items() if j in keepR}
OPEN = np.array([4.426, 4.899, .023])
def corner(top): return lambda P, X, x: (P[..., 0] > 0) & (P[..., 0] < .15) & (X[..., 0] > 0) & (P[..., 1] > .45) & (P[..., 2] > top) & (X[..., 2] < 0)
def careful(m):
    r = copy.copy(m); r.side = side; r.deep = 8; r.blind = None; r.order = 1; return r.cloud(Rw, n + 1)
def map_(m, spot=None):
    """slopes of the body's map: stretch (least, most singular value), second slopes; inside the body, in the coat by true rest distance, at a place"""
    b = m.bd[0]; q = np.random.default_rng(3).uniform(-1, 1, (60000, 3)) * (b.h + b.w); d = np.sqrt((np.maximum(np.abs(q) - b.h, 0)**2).sum(1)); o = {}
    def one(X): _, J, S = b.at(np.ascontiguousarray(X)); v = np.linalg.svd(J, compute_uv=False); return [float(v.min()), float(v.max()), float(np.linalg.det(J).min()), float(np.sqrt((S**2).sum((1, 2, 3))).max()), float(np.sqrt((S**2).sum((1, 2, 3)).mean())), float(np.sqrt(((J - np.linalg.svd(J)[0] @ np.linalg.svd(J)[2])**2).sum((1, 2)).mean()))]
    for k, j in (('inside', d <= 0), ('coat to .5', (d > 0) & (d < .5)), ('coat .5 to 1', (d >= .5) & (d < 1))): o[k] = np.round(one(q[j]), 4).tolist()
    if spot is not None: X = b.inv(np.array([spot])); o['spot'] = np.round(one(X), 4).tolist() if X[0, 0] < 90 else None
    return o
def tell(s, r, way, mu):
    m, pts, data = s.keep; ref = careful(m); x = np.concatenate([p[0].reshape(-1, 3) for p in ref]); w = np.concatenate([p[1].ravel() for p in ref]); j = w > 0; x, w = x[j], w[j]; u, g = m.flow(x, True); q = (u**2).sum(1); k = q.argmax(); r['K_careful'] = .5 * s.rho * float(w @ q) / r['K_water'] - 1; r['R_careful'] = .5 * .25 * dt * float(w @ ((g + g.transpose(0, 2, 1))**2).sum((1, 2))) / r['rub_last'] - 1; r['fastest'] = [float(q[k]**.5), x[k].tolist(), (np.abs(m.bd[0].inv(x[k:k + 1]))[0] - m.bd[0].h).tolist()]; K, R, _ = s.third(.25 * dt); r['K3'], r['R3'] = K / r['K_water'] - 1, R / r['rub_last'] - 1; r['way'] = way
    r['slope'] = float(np.sqrt((g**2).sum((1, 2))).max()); r['map'] = map_(m, x[k]); r['fam'] = [(m.F[f][1], float(np.abs(m.c[a_:b_]).max())) for f, (a_, b_) in enumerate(m.fam)]; r['map_open'] = map_(m, OPEN)
    print(way, ' '.join('%s %.4g' % (k, r[k]) for k in ('t', 'K_water', 'K_careful', 'R_careful', 'K3', 'R3', 'E', 'work', 'bal', 'dmin', 'vol', 'sec')), 'v', np.round(r['b0']['v'], 6), 'N', r['N'], r['npt'], 'cg', r['cgit'], 'it', r['it'], 'fastest %.3g at' % r['fastest'][0], np.round(r['fastest'][1], 3), 'past', np.round(r['fastest'][2], 3), flush=True)
    if mu:
        body = [i for i, p in enumerate(pts) if p[2]]; L = [p if p[2] else (p[0][:1], p[1][:1] * 0, 0) for p in pts] + ref
        def dr(b, e):
            if L[b][2]: return data(b, e)
            w = L[b][1][e]; return w[:, None, None]**.5 * np.r_[ST, m.al**.5 * SP], np.zeros((len(w), 12))
        z = unseen.compare(m, pts, data, L, dr, noise=True)[0]; z.update(unseen.where(m, z.pop('vec'), ref, m.al)); r['mu'] = z; print('    ', {k: z[k] for k in ('centre', 'past', 'spread', 'below')}, flush=True)
    print('     map [least, most stretch, least volume ratio, second slopes most, rms, strain rms]', r['map'], 'at the known spot', r['map_open'].get('spot'), 'speed slope most %.3g' % r['slope'], 'numbers', [(p, '%.3g' % v) for p, v in r['fam']], flush=True)
    rows.append(r); json.dump(dict(case=o, args=sys.argv[1:], rows=rows), open('out/%s.json' % tag, 'w'))
def go(s, k, way, mu):
    for i in range(k):
        try: r = s.step(dt, load)
        except Exception as e: print(way, 'STOPPED', repr(e)[:200], flush=True); return
        tell(s, r, way, mu)
go(M, max(0, at - look), 'march', False); go(M, min(look, at), 'march', True)
for w in kv.get('ways', '').split(';'):
    if not w: continue
    name, st = w.split(':'); s = copy.copy(M); s.sum = dict(M.sum); s.m = copy.copy(M.m)
    for q in st.split(','):
        if q == 'still': s.old = None
        elif q == 'order': s.m.order = -1
        elif q.startswith('deep'): s.m.deep = int(q[4:])
        elif q.startswith('lift'): s.lift = float(q[4:])
        elif q.startswith('plane'): s.m.blind = (lambda z: lambda P, X, x: x[..., 2] < z)(float(q[5:]))
        elif q.startswith('price'): c_ = copy.copy(s.m.bd[0]); c_.price(float(q[5:])); s.m.bd = [c_]
        elif q.startswith('blind'): s.m.blind = corner(float(q[5:]))
    go(s, more, name, ev('mu', True))

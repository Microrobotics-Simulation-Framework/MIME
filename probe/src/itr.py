"""itr.py OUT key=value: solver steps for the windowed list. Patches: 2 x 2 x 2 rich cells with the splines among them; second level: rich cells glued two by two in each direction and splines twice as wide, solved whole; the rich film functions first and last."""
import sys, os, json, math, itertools, time
a = dict(scene='straight-mid-b', t='.05', org='0,0,0', h='1', kind='B:1', k2='0', n='6', nl='4,4', most='300', m='1', wide='', room='', body='', c='', solvers='P,G,Gf')
a.update(q.split('=', 1) for q in sys.argv[2:]); os.environ['NL'] = a['nl']
import numpy as np, scipy.sparse as sp, win3 as w3, scenes, sol
num = lambda t: tuple(float(x) for x in t.split(',')); h = float(a['h']); w3.OPT['matrix'] = 1; w3.OPT['m'] = mm = int(a['m']); wd_ = bool(a['wide']); NF, NS = w3.NF, w3.NS; out = dict(args=a, rows=[])
def say(o): out['rows'].append(o); json.dump(out, open(sys.argv[1], 'w')); print({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
S = scenes.scene(a['scene']); r, b = S['room'], S['body']; room = ('box', r['hi']) if r['kind'] == 'box' else ('ball', r['cen'], r['rad']); body = ('box', b['half']) if b['kind'] == 'box' else ('ball', b['rad']); c, R = scenes.pose(S, float(a['t']))
if a['room']: q = a['room'].split(':'); room = ('box', num(q[1])) if q[0] == 'box' else ('ball', num(q[1]), float(q[2])); c = np.array(num(a['c']))
kd, win = a['kind'].split(':'); sc = w3.Scene(room, body, kd, float(win) * h); s = w3.System(sc, h, num(a['org']), c, R, float(a['k2']), None, int(a['n'])); M = s.solve(); nc = len(s.cells); live = np.flatnonzero(s.live); nR = nc * NF; num_ = np.full(len(s.live), -1); num_[live] = np.arange(len(live)); scale = s.sca[live]
say(dict(solver='direct', S=np.diag(M).tolist()[:6], **s.info())); U = s.A; A = (U + sp.triu(U, 1).T).tocsr(); A.sort_indices(); s.A = U = None; f, xd = s.f[:, :6], s.x[:, :6]
sg = s.spl.n + 2; k0 = s.spl.k0 - 1                                                # spline number i (from k0) has its centre at i + 3/4
if nc: lo, hi = np.minimum(np.min(s.cells, 0), k0 // mm - 1), np.maximum(np.max(s.cells, 0), (k0 + sg) // mm + 1)
sets = []
for P in itertools.product(*[range(l, g) for l, g in zip(lo, hi)]):
    q = [s.ix[t] * NF + np.arange(NF) for t in (tuple(np.add(P, o)) for o in itertools.product((0, 1), repeat=3)) if t in s.ix]
    if kd == 'C' and q: x = R @ (h * (np.array(P) + 1.)) + c; Pb = np.round((x - s.org) / h - 1).astype(int)
    else: Pb = np.array(P)
    i = mm * Pb - (mm == 1 or wd_) + np.array(list(itertools.product(range(5 if wd_ else 3), repeat=3))) - k0; i = i[((i >= 0) & (i < sg)).all(1)]
    if len(i) and s.ns: q.append((nR + 3 * np.ravel_multi_index(i.T, sg)[:, None] + np.arange(3)).ravel())
    if q: q = num_[np.concatenate(q)]; q = np.sort(q[q >= 0]); len(q) and sets.append(q)
t0 = time.time(); Pa = sol.Patches(A, sets); tp = time.time() - t0
# second level
key = {}; I, J, V = [], [], []; E = np.array(w3.MON)
for i, cc in enumerate(s.cells):
    g = key.setdefault(tuple(v // 2 for v in cc), len(key)); dl = np.array(cc) % 2 - .5; T = np.array([[np.prod([math.comb(e[k], u[k]) * dl[k] ** (e[k] - u[k]) if u[k] <= e[k] else 0. for k in range(3)]) for e in E] for u in E]); W = np.where(w3.SF[:, None] == w3.SF[None], T[np.ix_(w3.SE, w3.SE)], 0.); Z = np.zeros((NF, NF))
    for k in range(3): Z[k * NS:(k + 1) * NS, k * NS:(k + 1) * NS] = W
    Z[3 * NS:, 3 * NS:] = T; u, v = np.nonzero(Z); m = num_[i * NF + u] >= 0; u, v = u[m], v[m]; j = num_[i * NF + u]; I.append(j); J.append(g * NF + v); V.append(Z[u, v] / scale[j])
nk = len(key) * NF
if s.ns:
    G = np.array(list(np.ndindex(*sg))); w = np.array([1, 3, 3, 1]) / 4; k0c = 0; Pc = np.array(list(np.ndindex(*((sg + k0) // 2 + 2 - (k0 // 2 - 1)))));  base = k0 // 2 - 1
    for o in itertools.product(range(4), repeat=3):
        fi = 2 * (Pc + base) - 1 + np.array(o) - k0; ok = ((fi >= 0) & (fi < sg)).all(1); q = np.ravel_multi_index(fi[ok].T, sg); col = np.flatnonzero(ok)
        for k in range(3): j = num_[nR + 3 * q + k]; m = j >= 0; I.append(j[m]); J.append(nk + 3 * col[m] + k); V.append(np.prod(w[list(o)]) / scale[j[m]])
    nk += 3 * len(Pc)
Z = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (len(live), nk)); e = np.asarray(Z.multiply(Z).sum(0)).ravel(); Z = Z[:, e > 0] @ sp.diags(1 / np.sqrt(e[e > 0])); d = np.asarray((Z.multiply(A @ Z)).sum(0)).ravel(); Z = Z[:, d > 1e-20 * d.max()].tocsr()
F0 = s.e0[:6, :6]; film = live[(live < nR)]; fi = np.flatnonzero((live < nR) & (live % NF >= 3 * NS) & (np.arange(len(live)) >= 0)); C = None
class Film:
    def __init__(o, inner): B = A[fi][:, fi]; o.D = sol.Direct((B + 1e-12 * sp.eye(len(fi))).tocsr()); o.M = inner
    def ex(o, r): z = np.zeros_like(r); z[fi] = o.D(r[fi]); return z
    def __call__(o, r): z = o.ex(r); z = z + o.M(r - A @ z); return z + o.ex(r - A @ z)
for name in a['solvers'].split(','):
    if name[0] == 'G' and C is None: C = sol.Coarse(A, Z)
    t0 = time.time(); W = sol.Level(A, Pa, C if name[0] == 'G' else None); W = Film(W) if 'f' in name else W; o = dict(solver=name, patches=len(sets), widest=int(max(map(len, sets))), stored=Pa.stored + (C.D.nnz if name[0] == 'G' else 0), coarse=C.n if name[0] == 'G' else 0, setup=tp); o.update(sol.cg(A, f, W, F0, xd, int(a['most']))); o['sec'] = time.time() - t0; o['peak'] = w3.peak(); say(o)

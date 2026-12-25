"""harness: plane steady flow round one moving body in a round container of radius 4, lattice cell 1, with a chosen placement of the levels.
python pl.py OUT.jsonl SET I N : jobs I, I + N, ... of a set.  Cases: film (a disc 0.01 from the wall), str (a disc among three thin discs),
fin (a thin plate with round ends), cor (a square)."""
import sys, json, time, traceback, resource, numpy as np, model as M, space as SP, cases25 as C, geo as G, field as FL, rules as RU
SP.WAY = (4, 3, 1); SP.ARM, SP.ZERO = 'B0', 1
RC = 4.
POSE = [(.21, .37, .3), (.702832, .617203, .846583), (.058086, .341849, 1.074967)]
def X0(seed): return FL.field(seed, 3)[0][0]          # the disc stands over the first thin disc: their gap is exactly 0.01
FIN = ((.3, -.2), .4, 1., .03)          # centre, angle, half length, half thickness
COR = ((.2, .1), .3, .8)                # centre, angle, half side
NUM = ('rho', 'gamma', 'kappa', 'beta', 'K_max', 'acap')


def ring(R): k = np.pi / 2; return dict(kind='wall', rect=(-R, R, -R, R), curves=[C.Curve([('a', (0, 0), R, (4 - i) * k, (3 - i) * k) for i in range(4)], (0., 0.), side=['wall'] * 4)], sides={}, velocity=(0., 0.))


class Scene(M.Scene):
    """body kind 'fixed': thin discs held still, one no-slip owner with the container.  case['pl']: the placement's numbers, or its cells"""
    def __init__(s, *a): super().__init__(*a); s.soft = []

    def geom(s, body=None, box=None):
        cur, own = [], []; k = {b: i for i, b in enumerate(s.rigid)}; fx = -9
        for b, B in enumerate(body or s.body):
            if B['kind'] == 'fixed': fx = b
            for q in B['curves']: cur.append((q, b)); own.append(np.full(len(q), k.get(b, s.nr)))
        for q, v in box or s.box: cur.append((q, -2)); own.append(np.full(len(q), s.nr))
        g = SP.Geom(cur, own, s.nr + 1); g.bodyof = np.array(s.rigid + [fx]); s.g_ = g; return g

    def surf(s, blind=False):
        """every closed curve as its own piece; the container is piece 0"""
        P, own = [], []; n = 1
        for B in s.body:
            if blind and B['kind'] == 'fixed': continue
            for q in B['curves']: P.append(q); own += [n] * len(q); n += 1
        for q, v in s.box: P.append(q); own += [0] * len(q)
        return np.concatenate(P), np.array(own)

    def want(s, blind=False):
        pl = s.case['pl']; z = [(*s.f.X(np.array(q[:2])), q[2], q[3]) for q in pl.get('zones', ())]
        return RU.wanted(*s.surf(blind), s.opt['h'], zones=z, **{k: pl[k] for k in NUM if k in pl})

    def cells(s, body=None, box=None, ext=None):
        o = s.opt; pl = s.case['pl']; s.stop = dict(cells=0, levels=0., at=[])
        if 'cells' in pl: return [np.array(c, dtype=np.int64).reshape(-1, 2) for c in pl['cells']]
        lo, hi = ext or (s.lo, s.hi); i0 = np.floor(lo / o['h']).astype(int) - 1; i1 = np.ceil(hi / o['h']).astype(int) + 1
        w = s.want(pl.get('blind', False)); c = w.cells(i0, *i1 - i0); s.stop = w.stop
        return RU.balance(c) if pl.get('bal', 1) else c


M.Scene = Scene


def case(name, seed=1, x=None, **pl):
    mot = dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, r={0: ((0, 0), 1)})
    if name == 'film': B = [C.rigid(C.disc((2.99 if x is None else x, 0.), 1.))]
    elif name == 'str': B = [C.rigid(C.disc((X0(seed) + (x or 0.), 0.), 1.)), dict(kind='fixed', curves=[C.disc((a, b), r) for a, b, r in FL.field(seed, 3)])]
    elif name == 'fin': B = [C.rigid(C.stadium(FIN[2], FIN[3], FIN[0], FIN[1]))]
    elif name == 'cor': B = [C.rigid(C.rectangle(COR[2], COR[2], COR[0], COR[1]))]
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=ring(RC), bodies=B, mode='each', pl=pl)


def discs(name, seed=1, x=None):
    return [(2.99 if x is None else x, 0., 1.)] if name == 'film' else [(X0(seed) + (x or 0.), 0., 1.)] + FL.field(seed, 3)


def indicator(z, R):
    """jump of the velocity gradient across the faces of each wet leaf, two points a face, the three motions weighted by their own drag"""
    s, tr, o, g = z['scene'], z['tree'], z['ops'], z['geom']; a = z['sols'][''][0]; gl = o.gl; H = tr.h / 2. ** tr.lev[gl]; x0 = tr.ij[gl] * H[:, None]
    Xi, Xo, I = [], [], []
    for ax in (0, 1):
        for side in (0, 1):
            for t in (.5 - .5 / 3 ** .5, .5 + .5 / 3 ** .5):
                p = x0.copy(); p[:, 1 - ax] += t * H; p[:, ax] += side * H; e = np.zeros_like(p); e[:, ax] = (1 - 2 * side) * 1e-6 * H
                Xi.append(p + e); Xo.append(p - e); I.append(np.arange(len(gl)))
    Xi, Xo, I = np.concatenate(Xi), np.concatenate(Xo), np.concatenate(I)
    m = (g.mat(Xi) == -1) & (g.mat(Xo) == -1) & (tr.locate(Xo) >= 0); Xi, Xo, I = Xi[m], Xo[m], I[m]; Hm = H[I]
    def grad(X):
        op = s.ops(tr, g, X); r = np.empty((len(X), 2, 2, a.shape[1]))
        for j in range(a.shape[1]): r[op.order, :, :, j] = op.grad(a[:, j])
        return r
    J = grad(Xi) - grad(Xo); Kd = np.array([abs(R[j]['power']) for j in range(a.shape[1])])
    e = ((J ** 2).sum((1, 2)) / Kd).sum(1) * Hm * Hm / 2; eta = np.zeros(len(gl)); np.add.at(eta, I, e); return eta


def run(j, keep=False):
    t = time.time(); r = {k: v for k, v in j.items() if k != 'pl'}; pl = dict(j['pl']); r['pl'] = {k: v for k, v in pl.items() if k != 'cells'}
    try:
        R, z = M.static(case(j['case'], j.get('seed', 1), j.get('x'), **pl), tuple(POSE[j.get('pose', 0)]), lu=0, K_max=14, h=j.get('h', 1.)); s, tr, o = z['scene'], z['tree'], z['ops']; q = R[0]; a = z['sols'][''][0]; v = z['Br'].tocsr() @ a
        K = np.array([[*p['F'], p['T']] for p in R]).T
        r.update(K=K.tolist(), sym=float(abs(K - K.T).max() / abs(K).max()), energy=max(abs(p['dissipation'] / p['power'] - 1) for p in R), vol=float(abs(v[0::3]).max()), leaves=int(tr.leaf.sum()), wet=len(o.gl),
                 **{k: q[k] for k in ('levels', 'cells', 'unknowns', 'rows', 'iters', 'stop_reached', 'least_pivot', 'capped', 'capped_levels', 'seconds')})
        w = s.want() if 'cells' not in pl else RU.wanted(*s.surf(), s.opt['h'], rho=pl.get('mrho', 1.6), gamma=.5, kappa=2., beta=1.)        # the whole scene, whatever the placement saw
        ms, lf = RU.mark(tr, w, s.opt['h']); n2, mx, _ = RU.owners_in_leaf(lf, w.own); r['miss'] = [int(ms[w.own == b].max()) for b in range(int(w.own.max()) + 1)]; r['two'] = [n2, mx]
        Hs = tr.h / 2. ** tr.lev[lf]; r['hsurf'] = [[float(Hs[w.own == b].min()), float(Hs[w.own == b].max())] for b in range(int(w.own.max()) + 1)]
        if keep: r['_z'], r['_R'] = z, R
    except Exception as e: r.update(error=repr(e)[:300], tb=traceback.format_exc(limit=-4)[-700:])
    r['peak'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); r['wall'] = round(time.time() - t, 1); return r


def driven(j, out):
    """solve, mark the leaves that carry the share theta of the indicator, split them, balance, again"""
    pl = dict(j['pl']); th = j['theta']; cells = None
    for it in range(j.get('its', 16)):
        r = run(dict(j, pl=pl if cells is None else dict(cells=cells, mrho=j.get('mrho', 1.6)), it=it), keep=True)
        if 'error' in r: emit(out, r); break
        z, R = r.pop('_z'), r.pop('_R'); tr, o = z['tree'], z['ops']; eta = indicator(z, R); r['eta'] = float(eta.sum() ** .5); emit(out, r)
        if r['wet'] > j.get('wmax', 12000): break
        od = np.argsort(-eta); n = int(np.searchsorted(np.cumsum(eta[od]), th * eta.sum())) + 1; L = o.gl[od[:n]]
        C0 = [tr.ij[tr.lev == k] for k in range(tr.K + 1)]; cells = [c.tolist() for c in RU.balance(RU.split(C0, np.c_[tr.lev[L], tr.ij[L]]))]
        del z, R


def refrun(j):
    import ref
    D = discs(j['case'], j.get('seed', 1), j.get('x')); n = len(D) - 1; V = [[m] + [(0, 0, 0)] * n for m in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]; o = []
    for k in j.get('truncs', ((14, 10), (20, 14))):
        t = time.time(); F, e, sh = ref.solve(D, RC, V, *k); o.append(dict(case=j['case'], seed=j.get('seed', 1), x=j.get('x'), ref=1, trunc=k, K=F[:, 0].T.tolist(), miss=float(e), wall=round(time.time() - t, 1)))
    return o


def emit(out, r):
    open(out, 'a').write(json.dumps(r) + '\n'); print({k: r.get(k) for k in ('case', 'tag', 'seed', 'pose', 'x', 'it', 'pl', 'K', 'wet', 'unknowns', 'levels', 'iters', 'stop_reached', 'miss', 'two', 'eta', 'peak', 'wall', 'error', 'tb', 'ref', 'trunc')}, flush=True)


if __name__ == '__main__':
    import jobs
    for j in jobs.SETS[sys.argv[2]]()[int(sys.argv[3])::int(sys.argv[4])]:
        if j.get('ref'): [emit(sys.argv[1], r) for r in refrun(j)]
        elif 'theta' in j: driven(j, sys.argv[1])
        else: emit(sys.argv[1], run(j))

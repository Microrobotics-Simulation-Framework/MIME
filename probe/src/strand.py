"""harness: a disc of radius 1 among fixed thin discs in a round container; steady plane flow; the code beside it (unchanged).
python strand.py OUT.jsonl SET I N : jobs I, I + N, ... of a set of jobs.py"""
import sys, json, time, traceback, resource, numpy as np, model as M, space as SP, cases25 as C, geo as G, place as Pl, field as FL
SP.WAY = (4, 3, 1); SP.ARM, SP.ZERO = 'B0', 1
def ring(R): k = np.pi / 2; return dict(kind='wall', rect=(-R, R, -R, R), curves=[C.Curve([('a', (0, 0), R, (4 - i) * k, (3 - i) * k) for i in range(4)], (0., 0.), side=['wall'] * 4)], sides={}, velocity=(0., 0.))
class Scene(M.Scene):
    """body kind 'fixed': all fixed thin discs, one no-slip owner with the container.  mode 'one': the placement sees them and the container as ONE piece; 'each': as a piece each; 'blind': not at all"""
    def __init__(s, *a): super().__init__(*a); s.soft = []; s.want = None
    def geom(s, body=None, box=None):
        cur, own = [], []; k = {b: i for i, b in enumerate(s.rigid)}; fx = -9
        for b, B in enumerate(body or s.body):
            if B['kind'] == 'fixed': fx = b
            for q in B['curves']: cur.append((q, b)); own.append(np.full(len(q), k.get(b, s.nr)))
        for q, v in box or s.box: cur.append((q, -2)); own.append(np.full(len(q), s.nr))
        g = SP.Geom(cur, own, s.nr + 1); g.bodyof = np.array(s.rigid + [fx]); s.g_ = g; return g
    def cells(s, body=None, box=None, ext=None):
        o = s.opt; P, own = [], []; n = 1
        for b, B in enumerate(body or s.body):
            if B['kind'] == 'fixed' and s.case['mode'] == 'blind': continue
            for q in B['curves']: P.append(q); own += [0 if B['kind'] == 'fixed' and s.case['mode'] == 'one' else n] * len(q); n += 1
        for q, v in box or s.box: P.append(q); own += [0] * len(q)
        q = o['scale']; w = s.want = Pl.Wanted(np.concatenate(P), np.array(own), o['h'], int(o['K_max']), rho=o['rho'] / q, gamma=o['gamma'] / q, kappa=o['kappa'] / q, beta=o['beta'] * q); lo, hi = ext or (s.lo, s.hi); i0 = np.floor(lo / o['h']).astype(int) - 1; i1 = np.ceil(hi / o['h']).astype(int) + 1
        c = w.cells(i0, *i1 - i0); s.stop = w.stop; return c
M.Scene = Scene
def case(S, x, mode='each', free=0, y=0., sq=0):
    d = [C.disc((a, b), r) for a, b, r in S]; mot = dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, r={0: ((0, 0), 1)}); B = [C.rigid(C.disc((x, y), 1.))]
    if free: B += [C.rigid(q) for q in d]
    elif d: B += [dict(kind='fixed', curves=d)]
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=C.box(-4, 4, -4, 4) if sq else ring(FL.RC), bodies=B, mode=mode)
def leafat(tr, f, S):
    """finest leaf edge at each thin disc's surface, and leaves holding two or more thin discs"""
    H = tr.h / 2. ** tr.lev; t = np.linspace(0, 2 * np.pi, 257); o = []; own = {}
    for i, (a, b, r) in enumerate(S): c = np.unique(tr.locate(f.X(np.stack([a + r * np.cos(t), b + r * np.sin(t)], 1)))); o.append([float(H[c].min()), float(H[c].max()), len(c)]); [own.setdefault(int(q), set()).add(i) for q in c]
    m = [len(v) for v in own.values()]; return o, [int(sum(k >= 2 for k in m)), max(m, default=0)]
def run(j):
    t = time.time(); r = dict(j); S = FL.field(j['seed'], j['n']); r.update(area=0.)
    try:
        R, z = M.static(case(S, j['x'], j['mode'], j.get('free', 0), sq=j.get('sq', 0)), tuple(j['pose']), lu=0, **j['kw']); s, tr, o = z['scene'], z['tree'], z['ops']; F = z['S'].H; q = R[0]; a = z['sols'][''][0]; v = z['Br'].tocsr() @ a
        K = np.array([[*p['F'], p['T']] for p in R]).T; r.update(K=K.tolist(), sym=float(abs(K - K.T).max() / abs(K).max()), energy=max(abs(p['dissipation'] / p['power'] - 1) for p in R), area=q['area'] / (np.pi * (FL.RC ** 2 - 1 - sum(d[2] ** 2 for d in S))) - 1,
                 vol=float(abs(v[0::3]).max()), rowx=float(abs(v).max()), leaves=int(tr.leaf.sum()), wet=len(o.gl), points=q['points'], arcs=len(s.g_.N), nU=o.nU, **{k: q[k] for k in ('levels', 'cells', 'unknowns', 'rows', 'iters', 'stop_reached', 'least_pivot', 'capped', 'capped_levels', 'boxed', 'bits', 'odd', 'badbox', 'row_least', 'xmax', 'seconds')}, tiny=q['tinies'][0])
        r['at'], r['multi'] = leafat(tr, s.f, S)
        if j.get('free'): r['Fk'] = [[[*p[f'F{k}'], p[f'T{k}']] for k in range(1, j['n'] + 1)] for p in R]
    except Exception as e: r.update(error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-500:])
    r['fronts'] = FRONT[-1] if FRONT else 0; r['peak'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); r['wall'] = round(time.time() - t, 1); return r
FRONT = []; import solve
class Fr(solve.Front):
    def __init__(s, *a, **k): super().__init__(*a, **k); FRONT.append(int(sum(f[2].size for f in s.F)))
solve.Front = Fr
if __name__ == '__main__':
    import jobs
    for j in jobs.SETS[sys.argv[2]]()[int(sys.argv[3])::int(sys.argv[4])]:
        r = run(j); open(sys.argv[1], 'a').write(json.dumps(r) + '\n'); print({k: r.get(k) for k in ('tag', 'n', 'x', 'mode', 'kw', 'K', 'vol', 'iters', 'least_pivot', 'levels', 'unknowns', 'leaves', 'points', 'fronts', 'peak', 'wall', 'multi', 'area', 'error', 'tb')}, flush=True)

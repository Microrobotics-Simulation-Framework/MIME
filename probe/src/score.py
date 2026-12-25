"""python score.py OUT.jsonl SEED I[,I..] SETS [cross] [hide=B] : each fresh scene by the sets of the placement rule. Judge: a mesh fitted to the outlines (order 5, two sizes that differ in side, order and corner size).
cross: a second judge of another make (quadratic with a bubble, pressure per triangle, another mesher). hide=B: the rule is not told of the last B curves, the mark is"""
import sys, json, time, traceback, resource, numpy as np, scipy.linalg as sla
import run2, rule2, rule4, look, fem, cases25 as C
from gen import scene, segs
from shape import area
fem_pieces = fem.pieces
def quarters(S):
    """arcs of at most a quarter turn: the mesher's own cut of longer ones drops a label"""
    o = []
    for s in S: n = int(np.ceil(abs(s.a1 - s.a0) / 1.57)) if s.arc else 1; o += [s.cut(k / n, (k + 1) / n) for k in range(n)] if n > 1 else [s]
    return o
fem.pieces = lambda q, own: quarters(segs(q[1], own)) if q[0] == 'segs' else fem_pieces(q, own)
HIDE = [0]; W4 = rule4.Wanted
def Wanted(curves, h, K, num, fine=2., margin=1.):
    if HIDE[0] and margin: curves = [c for c in curves if c[1] not in HIDE[1:]]              # margin 0 is the full list the first mark reads
    return W4(curves, h, K, num, fine, margin)
rule4.Wanted = Wanted
def case(B):
    bodies = []
    for b in B:
        q = [C.Curve([(s[0], *[tuple(map(float, z)) if np.ndim(z) else float(z) for z in s[1:]]) for s in c]) for c in b]; r = C.rigid(q if len(q) > 1 else q[0]); a, m = area(segs(b)); r['c'] = m / a; bodies.append(r)
    mot = {n + str(k): {k: v} for k in range(len(B)) for n, v in (('x', ((1, 0), 0)), ('y', ((0, 1), 0)), ('r', ((0, 0), 1)))}
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=C.box(-4., 4., -4., 4.), bodies=bodies)
def ends(K, R): S = .5 * (R + R.T); e = sla.eigh(.5 * (K + K.T) - S, S, eigvals_only=True); return float(abs(e).max())
class Cells:
    """mean over the fluid of each lattice cell, by the integration points of one tree"""
    def __init__(s, X, W): c = np.floor(X).astype(int); s.u, i = np.unique(c, axis=0, return_inverse=True); s.i = i.ravel(); s.W = W; s.w = np.bincount(s.i, W)
    def mean(s, V): return np.stack([[np.bincount(s.i, s.W * V[:, d, j]) / s.w for d in (0, 1)] for j in range(V.shape[2])], -1).transpose(1, 0, 2)
def judge(K, R, M, Mr, w):
    """force: largest relative error over all pushes (spins held); means: largest error of a cell's mean velocity over unit wall speed (pushes); own: the same over the mean itself where that is over .05"""
    n = len(R); t = np.array([k for k in range(n) if k % 3 < 2]); d = np.hypot(*np.moveaxis(M - Mr, 1, 0)); v = np.hypot(*np.moveaxis(Mr, 1, 0)); big = w > .01; e = d / np.maximum(v, 1.); q = d[big][:, t] / v[big][:, t]
    return dict(f=ends(K[np.ix_(t, t)], R[np.ix_(t, t)]), all=ends(K, R), v=float(e[big][:, t].max()), vspin=float(e[big][:, 2::3].max()), rel=float(np.where(v[big][:, t] > .05, q, 0).max()), sliver=float(e[~big][:, t].max()) if (~big).any() else 0.)
def one(seed, i, sets, cross, hide):
    B, pose, info = scene(seed, i); cs = case(B); nb = len(B); rec = dict(seed=seed, i=i, pose=pose, info=info, nb=nb, runs=[]); Z = []; HIDE[:] = [len(hide)] + [nb - 1 - h for h in hide]
    for st in sets:
        t = time.time()
        try:
            r, z = run2.solve(cs, pose, st, 1.); y = z['scene']; L = look.Look(y.outline(), 1., y.num); r.pop('K') if 0 else None; r['look'] = [*L.mark(rule2.leaves(y.C)), L.n, L.rough, L.cusps]; r['sec'] = round(time.time() - t, 1); Z.append((r, z))
        except Exception as e: rec['runs'].append(dict(set=st, error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-500:]))
    if not Z: return rec
    q = max(range(len(Z)), key=lambda k: Z[k][0]['leaves']); o = Z[q][1]['ops']; s = Z[q][1]['scene']; X, W, mat = o.X, o.W, o.mat; x = s.f.x(X); H = Cells(X, W); full = 64 - sum(area(segs(b))[0] for b in B); rec['area'] = float(W.sum() - full); T = []
    sc = dict(room=('box', (0., 0.), 8., 8.), bodies=[dict(shapes=[('segs', b)], c=tuple(c['c'])) for b, c in zip(B, cs['bodies'])])
    turn = lambda V: np.einsum('ncj,cd->ndj', V, s.f.Q)
    for h, p, eps in ((.6, 4, .03), (.45, 5, .012)):
        t = time.time(); F = fem.Flow(sc, p=p, h=h, eps=eps); R = F.resist(); V = turn(F.at(F.G, x, np.eye(3 * nb)).transpose(1, 2, 0)); T.append((R, H.mean(V))); rec.setdefault('ref', []).append(dict(n=F.n, leak=F.worst, div=max(F.moments(g)['div'] for g in F.G), asym=float(F.asym), miss=F.miss, tries=F.g.tries, notes=F.g.notes, sec=round(time.time() - t, 1))); del F, V
    rec['own'] = judge(T[0][0], T[1][0], T[0][1], T[1][1], H.w); R, M = T[1]; rec['R'] = R.tolist()
    if cross:
        import fe
        try: t = time.time(); F = fe.Ref(cs, .35, 5e-5); rec['cross'] = dict(judge(F.R, R, H.mean(turn(F.val(x))), M, H.w), n=F.n, area=float(F.area - full), sec=round(time.time() - t, 1)); del F
        except Exception as e: rec['cross'] = dict(error=repr(e)[:200])
    for r, z in Z:
        try: r.update(judge(np.array(r['K']), R, H.mean(run2.val(z, X, mat, z['sols'][''][0])), M, H.w))
        except Exception as e: r['error'] = repr(e)[:200]
        rec['runs'].append(r)
    return rec
def places(seed, i, sets, n):
    """one scene at n places and angles of the lattice"""
    B, _, info = scene(seed, i); cs = case(B); nb = len(B); r = np.random.default_rng([seed, i, 99]); sc = dict(room=('box', (0., 0.), 8., 8.), bodies=[dict(shapes=[('segs', b)], c=tuple(c['c'])) for b, c in zip(B, cs['bodies'])]); F = fem.Flow(sc, p=5, h=.45, eps=.012); R = F.resist(); rec = dict(seed=seed, i=i, info=info, runs=[])
    for k in range(n):
        pose = (float(r.random()), float(r.random()), float(r.uniform(0, np.pi / 2)))
        for st in sets:
            try: q, z = run2.solve(cs, pose, st, 1.); y = z['scene']; L = look.Look(y.outline(), 1., y.num); o = z['ops']; H = Cells(o.X, o.W); V = F.at(F.G, y.f.x(o.X), np.eye(3 * nb)).transpose(1, 2, 0); rec['runs'].append(dict(set=st, k=k, pose=pose, look=L.mark(rule2.leaves(y.C))[0], leaves=q['leaves'], **judge(np.array(q['K']), R, H.mean(run2.val(z, o.X, o.mat, z['sols'][''][0])), H.mean(np.einsum('ncj,cd->ndj', V, y.f.Q)), H.w)))
            except Exception as e: rec['runs'].append(dict(set=st, k=k, error=repr(e)[:200]))
    return rec
def main():
    out, seed = sys.argv[1], int(sys.argv[2]); hide = [int(a[5:]) for a in sys.argv if a[:5] == 'hide=']; hide = list(range(hide[0])) if hide else []
    for i in map(int, sys.argv[3].split(',')):
        n = [int(a[6:]) for a in sys.argv if a[:6] == 'place=']
        if n:
            rec = places(seed, i, sys.argv[4].split('/'), n[0]); open(out, 'a').write(json.dumps(rec) + '\n')
            for st in sys.argv[4].split('/'): q = [r for r in rec['runs'] if r['set'] == st and 'f' in r]; print(i, rec['info']['kind'], st, len(q), 'worst', max(r['f'] for r in q), max(r['v'] for r in q), 'over', sum(max(r['f'], r['v']) > .05 for r in q), 'unmarked', sum(max(r['f'], r['v']) > .05 and not r['look'] for r in q), 'marked', sum(r['look'] > 0 for r in q), flush=True)
            continue
        try: rec = one(seed, i, sys.argv[4].split('/'), 'cross' in sys.argv, hide)
        except Exception as e: rec = dict(seed=seed, i=i, error=repr(e)[:300], tb=traceback.format_exc(limit=-4)[-900:], runs=[])
        open(out, 'a').write(json.dumps(rec) + '\n'); f = lambda d: {k: (float('%.2g' % v) if isinstance(v, float) else v) for k, v in d.items() if k in ('f', 'v', 'all', 'rel', 'set', 'leaves', 'look', 'mark', 'ok', 'error', 'sec', 'n', 'leak', 'miss', 'div', 'notes', 'area')}
        print(i, rec.get('info', {}).get('kind'), rec.get('error', ''), rec.get('tb', ''), 'area %.1e' % rec.get('area', np.nan), [f(r) for r in rec.get('ref', [])], 'own', f(rec.get('own', {})), 'cross', f(rec.get('cross', {})), flush=True)
        for r in rec['runs']: print('   ', f(r), flush=True)
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
if __name__ == '__main__': main()

"""python score3.py OUT.jsonl SEED I[,I..] SETS [MOST] : fresh scenes in space by the sets of the placement rule, judged by a mesh fitted to the shapes at two sizes.   python score3.py count SEED N : cells asked, nothing solved"""
import sys, json, time, traceback, resource, numpy as np, scipy.linalg as sla
import run4, parts, rule3, gen3
def wire(B, o):
    """the scene for run4.build"""
    P, sh, mid = [], [], []
    for s in B:
        c = np.asarray(s[1], float); mid.append((c + s[2]) / 2 if s[0] == 'capsule' else c + s[3] @ np.r_[np.mean(s[4], 0), 0] if s[0] == 'prism' else c); sh.append(gen3.shape(s))
        P.append(parts.Body([parts.Ellipsoid(c, s[2]) if s[0] == 'ball' else parts.Box(c, s[2], s[3]) if s[0] == 'box' else parts.Prism(c, s[4], s[2], s[3]) if s[0] == 'prism' else parts.Capsule(c, np.array(s[2], float), s[3])], mid[-1], 1.))
    return P, (sh + [rule3.Ball(o, gen3.RC, -1)], dict(body=list(range(len(B))) + [99], join=[])), parts.Ellipsoid(np.array(o, float), gen3.RC), 8., mid
def ends(K, R, t): S = .5 * (R + R.T); S = S[np.ix_(t, t)]; e = sla.eigh(.5 * (K + K.T)[np.ix_(t, t)] - S, S, eigvals_only=True); return float(abs(e).max())
KEEP = {}
def points(name, st, most):
    """integration points of the tree of a set, by lattice cell"""
    from union import URig, UDisc
    b, cav, half, s, S, c, m = run4.cells(name, st, most); rig = URig(b, cav, S, 1., half); dc = UDisc(rig); X = np.concatenate([lf.q[0] for lf in dc.leaves]); W = np.concatenate([lf.q[1] for lf in dc.leaves]); return X, W
def marks(name, st):
    import look3
    b, (sh, kw), cav, half = run4.build(name); n, old = run4.num(st); r = rule3.Rule(sh, n, own=not old, edge=not old, tip=st[0] not in 'ox', sp=.25, **kw); S, c = rule3.tree(r, np.full(3, -half), 1., int(2 * half)); L = look3.look(rule3.Rule(sh, n, sp=.25, **kw)); return [int(c), rule3.mark(L, S, np.full(3, -half), 1., int(2 * half))]
def judge(K, R, M, Mr, w):
    n = len(R); t = np.array([k for k in range(n) if k % 6 < 3]); d = np.linalg.norm(M - Mr, axis=1); v = np.linalg.norm(Mr, axis=1); b = w > .01; e = (d / np.maximum(v, 1.))[b]; q = np.where(v > .05, d / np.maximum(v, 1e-300), 0)[b]; return dict(f=ends(K, R, t), all=ends(K, R, np.arange(n)), v=float(e[:, t].max()), rel=float(q[:, t].max()))
def one(seed, i, sets, most):
    B, o, info = gen3.scene(seed, i); P, sh, cav, half, mid = wire(B, o); run4.build = lambda name: (P, sh, cav, half); rec = dict(seed=seed, i=i, info=info, nb=len(B), runs=[]); Z = []
    for st in sets:
        try: rec.setdefault('look', {})[st] = marks('s', st)
        except Exception as e: rec.setdefault('look', {})[st] = repr(e)[:200]
        try: r, M = run4.solve('s', st, most); r['mark'] = r.pop('mark5'); Z.append((r, M)) if M is not None else rec['runs'].append(r)
        except Exception as e: rec['runs'].append(dict(set=st, error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-600:]))
    from fem3 import Flow3
    X, W = points('s', sets[0], most); c = np.floor(X).astype(int); u, ix = np.unique(c, axis=0, return_inverse=True); ix = ix.ravel(); w = np.bincount(ix, W); T = []; near = []
    Q = [gen3.pts(b, .06) for b in B]
    for k, p in enumerate(Q):
        d = np.minimum(gen3.RC - np.linalg.norm(p - o, axis=1), np.min([np.full(len(p), 9.)] + [gen3.shape(b).d(p) for j, b in enumerate(B) if j != k], 0)); near += [(x, z) for x, z in zip(p, d) if z < .5]
    for h, p, he, g, most_ in ((1.4, 3, .1, 1.2, 7000), (1.1, 3, .05, .7, 17000)):
        t = time.time(); F = Flow3(B, mid, o, gen3.RC, p=p, h=h, he=he, near=[(x, max(g * z, .03)) for x, z in near], most=most_, round_=g); V = F.at(X); m = np.stack([[np.bincount(ix, W * V[:, d, j]) / w for d in range(3)] for j in range(V.shape[2])], -1).transpose(1, 0, 2); T.append((F.R, m)); rec.setdefault('ref', []).append(dict(n=F.n, ne=F.ne, scale=F.scale, res=F.res[-1], div=F.div, miss=F.miss, of=len(X), vol=F.vol - float(W.sum()), sec=round(time.time() - t, 1), peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)); print(rec['ref'][-1], flush=True); del F, V
    rec['own'] = judge(T[0][0], T[1][0], T[0][1], T[1][1], w); R, M0 = T[1]; rec['R'] = R.tolist()
    for r, M in Z:
        m = np.stack([M[(1, *map(int, k))][1] / M[(1, *map(int, k))][0] if (1, *map(int, k)) in M else np.full((3, len(R)), np.nan) for k in u]); m = np.where(np.isnan(m), 0, m); r.update(judge(np.array(r['R']), R, m, M0, w)); rec['runs'].append(r)
    return rec
def main():
    if sys.argv[1] == 'count':
        for i in range(int(sys.argv[3])):
            t = time.time(); B, o, info = gen3.scene(int(sys.argv[2]), i); P, sh, cav, half, mid = wire(B, o); run4.build = lambda name: (P, sh, cav, half); n = []
            for st in ('xP5', 'P5', 'P5c'): q = run4.cells('s', st, 60000); n.append((q[5], q[6]))
            print(i, info['kind'], {k: (np.round(v, 3).tolist() if not isinstance(v, str) else v) for k, v in info.items() if k != 'kind'}, n, round(time.time() - t, 1), flush=True)
        return
    out, seed = sys.argv[1], int(sys.argv[2]); most = float(sys.argv[5]) if len(sys.argv) > 5 else 16000
    for i in map(int, sys.argv[3].split(',')):
        try: rec = one(seed, i, sys.argv[4].split('/'), most)
        except Exception as e: rec = dict(seed=seed, i=i, error=repr(e)[:300], tb=traceback.format_exc(limit=-4)[-900:], runs=[])
        open(out, 'a').write(json.dumps(rec) + '\n'); f = lambda d: {k: (float('%.2g' % v) if isinstance(v, float) else v) for k, v in d.items() if k in ('f', 'v', 'all', 'rel', 'set', 'leaves', 'counted', 'mark', 'error', 'steps', 'peak', 'seconds')}
        print(i, rec.get('info'), rec.get('error', ''), rec.get('tb', ''), rec.get('look'), 'own', f(rec.get('own', {})), flush=True)
        for r in rec['runs']: print('   ', f(r), flush=True)
    print('peak', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
if __name__ == '__main__': main()

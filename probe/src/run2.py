"""python run2.py OUT.jsonl SEED I[,I..] SETS [--h 1] : one scene, several sets of placement numbers; the last set is the reference: forces (all motions) and mean velocities
over the fluid of every lattice cell and every quarter cell"""
import sys, json, time, traceback, resource, numpy as np, scipy.linalg as sla
import model as M, space as SP, rule2, rule4, scenes2
SP.WAY = (4, 3, 1); SP.ARM, SP.ZERO = 'B0', 1
def num(s):
    """A:rho,gamma,kappa,eps,beta  or a name; o: before = the older rule (no own walls, corners by the body alone)"""
    s = s.split('@')[0].lstrip('n'); old = s[0] == 'o'; s = s[1:] if old else s
    v = [float(z) for z in SETS[s].split(',')] if s in SETS else [float(z) for z in s.split(',')]
    return dict(zip(('rho', 'gamma', 'kappa', 'eps', 'beta'), v)), old
SETS = dict(F5='1.2,1,5,.25,1', G5='1.2,1,5,.5,1', a='.8,1,4,1,1', b='1.6,2,8,2,1', c='3.2,4,16,4,1', d='6.4,8,32,8,1', P5c='1.2,1,5,1.5,1', P5='1.2,1,5,2,.7', P2='2,2,8,3,.7', P1='3.2,2,12,4,.5', R='6.4,4,24,8,.25')
class Scene(M.Scene):
    def cells(s, body=None, box=None, ext=None):
        o = s.opt; n, old = num(o['set']); cv = s.outline(); K = int(o['set'].split('@')[1]) if '@' in o['set'] else int(o['K_max'])
        i0 = np.floor(s.lo / o['h'] - 1e-9).astype(int) - 1; i1 = np.ceil(s.hi / o['h'] + 1e-9).astype(int) + 1; new = o['set'][0] == 'n'; Ru = rule4 if new else rule2
        rule2.FORM.update(own=not old, edge=not old); s.w = w = Ru.Wanted(cv, o['h'], K, n); s.C = w.cells(i0, i1); s.capped = w.capped
        rule2.FORM.update(own=1, edge=1); s.full = Ru.Wanted(cv, o['h'], 24, n, fine=5., margin=0.); s.num = n; s.stop = dict(cells=w.capped, levels=0., at=[]); return s.C
    def outline(s): return [(q, b) for b, B in enumerate(s.body) for q in B['curves']] + [(q, len(s.body)) for q, v in s.box]
M.Scene = Scene
def solve(case, pose, st, h):
    t = time.time(); R, z = M.static(case, pose, h=h, set=st, K_max=22, lu=0, ng=6); s, tr = z['scene'], z['tree']; nb = len(s.rigid); n = len(case['motions'])
    K = -np.array([[v for b in range(nb) for v in (*p['F' + (str(b) if b else '')], p['T' + (str(b) if b else '')])] for p in R]).T; q = R[0]
    m = rule2.mark(s.full, s.C)   # rule4 keeps the same function; lv = rule2.leaves(s.C); o = z['ops']; inner = len(np.unique(o.gl))
    r = dict(set=st, K=K.tolist(), sym=float(abs(K - K.T).max() / abs(K).max()), leaves=inner, all_leaves=int(tr.leaf.sum()), levels=int(tr.K), mark=list(m), iters=max(p['iters'] for p in R), ok=all(p['stop_reached'] for p in R), unknowns=q['unknowns'], capped=s.capped, wall=round(time.time() - t, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
    return r, z
def main():
    out, seed, ids, sets = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), sys.argv[4].split('/'); h = float(sys.argv[sys.argv.index('--h') + 1]) if '--h' in sys.argv else 1.
    for i in ids:
        fam = None
        if ':' in i: fam, i = i.split(':')
        case, pose, info = scenes2.scene(seed, int(i), fam); rec = dict(seed=seed, i=int(i), pose=pose, info=info, h=h, runs=[]); Z = []
        for st in sets:
            try: r, z = solve(case, pose, st, h); rec['runs'].append(r); Z.append((r, z))
            except Exception as e: rec['runs'].append(dict(set=st, error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-500:])); print(rec['runs'][-1], flush=True)
        if len(Z) > 1 and Z[-1][0]['set'] == sets[-1]:
            try: compare(rec, Z)
            except Exception as e: rec['cmp_error'] = repr(e); traceback.print_exc()
        open(out, 'a').write(json.dumps(rec) + '\n'); print(i, info, flush=True)
        for r in rec['runs']: print('  ', {k: r.get(k) for k in ('set', 'leaves', 'levels', 'mark', 'iters', 'ok', 'eF', 'eall', 'dF', 'v0', 'v1', 'wall', 'peak', 'error')}, flush=True)
def gen(K, R):
    S = .5 * (R + R.T); e = sla.eigh(.5 * (K + K.T), S, eigvals_only=True) - 1; return [float(e[0]), float(e[-1])]
def compare(rec, Z):
    R, z = Z[-1]; s, tr, g, o = z['scene'], z['tree'], z['geom'], z['ops']; Kr = np.array(R['K']); n = len(Kr); t = np.array([k for k in range(n) if k % 3 != 2]); X, W, mat = o.X, o.W, o.mat; h = s.opt['h']; a = z['sols'][''][0]; V = val(z, X, mat, a)
    cells = []
    for q in (1, 2):
        c = np.floor(X * q / h).astype(int); u, inv = np.unique(c, axis=0, return_inverse=True); w = np.bincount(inv.ravel(), W); cells.append((u, inv.ravel(), w, h / q))
    mean = lambda V, inv, w: np.stack([np.stack([np.bincount(inv, W * V[:, d, j]) / w for d in (0, 1)], 1) for j in range(n)], 2)
    Vr = [mean(V, c[1], c[2]) for c in cells]
    for r, y in Z[:-1]:
        K = np.array(r['K']); r['eF'] = gen(K[np.ix_(t, t)], Kr[np.ix_(t, t)]); r['eall'] = gen(K, Kr); r['dF'] = float(abs(np.diag(K) / np.diag(Kr) - 1)[t].max()); r['dT'] = float(abs(np.diag(K) / np.diag(Kr) - 1)[2::3].max()); U = val(y, X, mat, y['sols'][''][0])
        for k, c in enumerate(cells):
            e = np.hypot(*np.moveaxis(mean(U, c[1], c[2]) - Vr[k], 1, 0)) / np.maximum(np.hypot(*np.moveaxis(Vr[k], 1, 0)), 1.); f = e[:, t]; big = c[2] > 1e-2 * c[3]**2; f = np.where(big[:, None], f, 0); m = np.unravel_index(f.argmax(), f.shape)
            r['v%d' % k] = float(f.max()); r['v%dat' % k] = [*s.f.x((c[0][m[0]] + .5) * c[3]).tolist(), int(t[m[1]]), float(c[2][m[0]] / c[3]**2), float(np.hypot(*Vr[k][m[0], :, t[m[1]]]))]; r['v%dtiny' % k] = float(np.where(big[:, None], 0, e[:, t]).max()); r['v%dall' % k] = float(np.where(big[:, None], e, 0).max()); r['v%dmany' % k] = [int((f.max(1) > z).sum()) for z in (.01, .02, .05)] + [int(big.sum())]
def val(z, X, mat, a):
    s, tr, g = z['scene'], z['tree'], z['geom']; o = s.ops(tr, g, X, np.ones(len(X)), mat=mat); out = np.empty((len(X), 2, a.shape[1])); n = o.n
    for j in range(a.shape[1]): out[o.order, :, j] = o.val(a[:, j])
    return out
if __name__ == '__main__': main()

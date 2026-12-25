"""srun.py OUT ROOM[,ROOM..] [--arms old,t8] [--limit 60] [--mem]: the scored loops on rooms of srooms.py, against two or three direct solves. arms: old (unchanged), t8 (the changed one as frozen), mv (unchanged, lattice moved off the walls: another space, so compared by its physical numbers only).
Loads (columns): two smooth body forces in space, a flux between two far leaves, random stresses, a row lift; with a ball its two motions replace one stress and are listed first. A second block, harsh: a random force on every function by its own strength, random row data."""
import argparse, json, os, resource, subprocess, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument('out'), ap.add_argument('rooms'), ap.add_argument('--arms', default='old,t8'), ap.add_argument('--limit', type=int, default=60), ap.add_argument('--mem', action='store_true'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); names = a.rooms.split(',')
if len(names) > 1:
    for n in names: subprocess.run([sys.executable, '-W', 'ignore', 'srun.py', a.out, n, '--arms', a.arms, '--limit', str(a.limit)] + ['--mem'] * a.mem)
    sys.exit()
nm = names[0]; os.environ['CUT'] = '1e-12'; os.environ['BODY_R'] = {'pole': '0.9', 'pin': '0.8'}.get(nm.split(':')[0], '1.1' if 'ball' in nm else '3.0'); import srooms
sys.argv = ['core.py', a.out, 'th:x']
import numpy as np
import lean, thin, space
from disc import bern
from facemap import FaceMap, nr
ball = nm.split(':')[0] in ('ballfloor', 'pole', 'pin', 'randball')
rss = lambda k: next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k)); base = rss('VmRSS')


def force(X, k, c):
    """smooth body forces about the room's middle"""
    x, y, z = (X - c).T; return np.stack([np.sin(1.1 * y + .3) + .4 * z, .5 * np.cos(.9 * z + x), .7 * np.sin(1.3 * x - .4 * y)], 1) if k == 0 else np.stack([z * np.cos(y), -x * np.sin(.8 * z + .2), np.cos(1.7 * x) * y], 1)


def data(Y, P, rig, L):
    """L: (cols, volumes) by leaf, read before the loop's own packing drops them"""
    g = np.random.default_rng(77); n, nl = Y.n, Y.nl; f, y, m = np.zeros((n, 9)), np.zeros((len(Y.pi), 9)), np.zeros((3 * nl, 9)); c = .5 * (np.maximum(rig.lo, -9) + rig.hi)
    c[2] = rig.hi[2] - 1.; phys = L['phys']; f[:, 0], f[:, 1] = phys.T
    big = np.flatnonzero(L['vol'] > .3 * L['vol'].max()); ends = L['x'][big] @ np.array([1., .3, .1])
    for p, w in P.fo.way(int(big[ends.argmin()]), int(big[ends.argmax()])): y[p, 2] += w
    for i in range(nl):
        D, cs = Y.roots[i].full(), Y.slots[i]; s = g.standard_normal((81, 2)); f[cs, 3:5] += np.sqrt(L['vol'][i]) * (D.T @ s[:len(D)])
    if ball: q, _ = P.fo.route(Y.net); f[:, 3:5], y[:, 3:5], m[:, 3:5] = Y.load[:, [0, 2]], q[:, [0, 2]], Y.gm[:, [0, 2]]
    v = g.standard_normal((n, 1)) / np.sqrt(Y.kd)[:, None]; y[:, [5]], m[:, [5]] = Y.F @ v, Y.Bm @ v
    f[:, 6:8] = g.standard_normal((n, 2)) * np.sqrt(Y.kd)[:, None]; v = g.standard_normal((n, 2)) / np.sqrt(Y.kd)[:, None]; y[:, 7:9], m[:, 7:9] = Y.F @ v, Y.Bm @ v; return f, y, m


def before(Y, rig):
    """physical loads, leaf by leaf; the integration points are the leaves' own"""
    import scipy.sparse
    c = .5 * (rig.lo + rig.hi); c[2] = rig.hi[2] - 1.; out = dict(vol=np.array([l.vol for l in Y.leaves]), x=np.array([l.x0 + .5 * l.h for l in Y.leaves]), q=[l.q for l in Y.leaves], box=[(l.a, l.l) for l in Y.leaves], thin=int(sum(l.vol / l.h**3 < 1e-2 for l in Y.leaves)), c=c); return out


def physical(Y, rig, L):
    f = np.zeros((Y.n, 2)); s = rig.org if hasattr(rig, 'org') else 0
    for i, ((X, W), (x0, l)) in enumerate(zip(L['q'], L['box'])):
        q, T = Y.sp.local(i); t = (X - x0) / l; F = space.tens([bern(t[:, d], 2)[0] for d in range(3)]) @ T; w = W * rig.fields(X)[0]
        for k in (0, 1):
            b = force(X, k, L['c'])
            for d in range(3): f[3 * q + d, k] += (w * b[:, d]) @ F
    Y.sp.X.clear(); L['q'] = None; return f


def run(arm, rec, keep):
    t0 = time.process_time(); rig = srooms.make(nm, arm == 'mv'); Y = lean.LDisc(rig); L = before(Y, rig)
    if a.mem: L['q'] = None
    # the space is needed for the physical loads before assembly lets it go: one more space of the same leaves
    if not a.mem:
        Y0 = lean.LDisc(rig); Y0.sp = Y0.space(rig.L, [(l.k, l.I) for l in Y0.leaves], np.arange(len(Y0.leaves))); Y0.n = 3 * Y0.sp.n; L['phys'] = physical(Y0, rig, L); del Y0
        t0 = time.process_time()
    Y.assemble()
    if a.mem: L['phys'] = np.random.default_rng(1).standard_normal((Y.n, 2)) * np.sqrt(Y.kd)[:, None]
    P = lean.face_map(Y, FaceMap); f, y, m = data(Y, P, rig, L)
    if arm != 'mv': keep.setdefault('load', (f, y, m, L['phys']))
    D0 = Y.D0.copy(); n, nl = Y.n, Y.nl; t1 = time.process_time(); S = lean.LSlots(Y) if arm in ('old', 'mv') else thin.TSlots(Y, float(arm[1:])); t2 = time.process_time(); o = dict(leaves=nl, n=n, thin=L['thin'], asm=t1 - t0, setup=t2 - t1, handed=S.handed)
    if arm == 'mv': o['far'] = rig.far
    b = lambda S: int(sum(R.a.nbytes for R in S.roots if R is not None) + sum(W.a.nbytes for v in S.lv for _, _, W in v.patches) + sum(q[2].nbytes for v in S.lv for q in v.M) + sum(v.P2.data.nbytes + v.P2.indices.nbytes for v in S.lv) + S.last.a.nbytes); o['stored'] = b(S)
    for tag, c in (('main', slice(0, 6)), ('harsh', slice(6, 9)))[:1 if a.mem else 2]:
        d = (y[:, c], m[:, c]); fc = f[:, c]; U = P.start(d); fn = np.maximum(nr(fc), nr(S.KE(U)[0])); fn = np.where(fn > 0, fn, 1); del U; U, H, hit = lean.loop(S, Y, P, fc, d, a.limit, fn); h = H[-1]
        o[tag] = dict(stop=hit, steps=len(H) - 1, energy=[z['energy'] for z in H], whole=[z['whole'] for z in H], rows=[z['rows'] for z in H], neg=any(z['neg'] for z in H))
        if tag == 'main':
            _, E = S.KE(U); w = L['phys']; o['phys'] = [float(w[:, k] @ U[:, k]) for k in (0, 1)]
            if ball: E = D0[np.ix_([0, 2], [0, 2])] - f[:, 3:5].T @ U[:, 3:5] - U[:, 3:5].T @ f[:, 3:5] + E[3:5, 3:5]; o['drag'] = [E[0, 0], E[1, 1]]
        keep.setdefault('x', {})[arm, tag] = U
    o['loop'] = time.process_time() - t2; rec['arms'][arm] = o
    print('%-26s %-3s leaves %d (%d thin) n %d | main stop %s energy %.0e rows %.0e | harsh stop %s | stored %.2e set-up %.1f' % (nm, arm, nl, o['thin'], n, o['main']['stop'], o['main']['energy'][-1], o['main']['rows'][-1], o.get('harsh', {}).get('stop'), o['stored'], o['setup']), flush=True)


rec, keep = dict(room=nm, arms={}, base=base), {}
for arm in a.arms.split(','):
    if arm == 'mv' and nm.split(':')[0] in ('cap', 'tilt'): continue   # curved floors here are written for one lattice
    try: run(arm, rec, keep)
    except Exception as x: rec['arms'][arm] = dict(fail=type(x).__name__ + ' ' + str(x)[:200]); traceback.print_exc()
if a.mem: rec['peak'] = rss('VmHWM'); print('%-26s %-3s peak over imports %.4e whole %.4e' % (nm, a.arms, rec['peak'] - base, rec['peak']))
elif 'load' in keep:
    try:
        import core, own, sdirect, types
        from core import WDisc
        from levels import leaf_level
        rig = srooms.make(nm); Y = WDisc(rig, 'wet'); Y.assemble(); P = core.FaceMap(Y); f, y, m, phys = keep['load']; A, lev = Y.sparse_root(), leaf_level(Y); T = {}; rec['direct'] = {}
        def go(k, fn):
            t = time.time()
            try: u, inf = fn(); T[k] = u; rec['direct'][k] = dict(inf, t=time.time() - t)
            except Exception as x: rec['direct'][k] = dict(fail=type(x).__name__ + ' ' + str(x)[:200]); traceback.print_exc()
        go('mine', lambda: sdirect.solve(Y, A, f, y, m))
        def dd(): U, i = core.truth(Y, P, A, lev, f, y, m); return U, dict(last=float(max(i['last'])))
        go('dd', dd)
        def sec():
            inc = Y.Inc.tocsc(); inc.sort_indices(); e = inc.indices.reshape(-1, 2); g = inc.data.reshape(-1, 2); e = np.where(g[:, :1] > 0, e, e[:, ::-1]); sy = types.SimpleNamespace(n=Y.n, m=Y.F.shape[0], nl=Y.nl, F=Y.F.tocsr(), ends=e, Bm=Y.Bm.tocsr(), di=1 / Y.kd, leaf=np.repeat(np.arange(Y.nl), np.diff(lev.off)))
            V, u, E, i = own.solve(sy, A.copy(), f, y, m, np.zeros((9, 9))); return u, dict(last=i['last'])
        LD = np.longdouble; W = {k: sdirect.mul(A, u.astype(LD)) for k, u in T.items()}; z = lambda x: np.sqrt((x**2).sum(0)).astype(float); dist = lambda p, q: (z(W[p] - W[q]) / z(W[q])).tolist()
        if len(T) < 2 or max(dist('mine', 'dd')) > 1e-9:
            go('own', sec)
            if 'own' in T: W['own'] = sdirect.mul(A, T['own'])
        ks = list(W); rec['agree'] = {p + '-' + q: dist(p, q) for i, p in enumerate(ks) for q in ks[i + 1:]}; pr = min(rec['agree'], key=lambda k: max(rec['agree'][k])) if rec['agree'] else None; ref = pr.split('-')[0] if pr else ks[0]; rec['ref'], rec['ref_err'] = ref, max(rec['agree'][pr]) if pr else None
        u = T[ref].astype(LD); rec['phys'] = [float(phys[:, k] @ u[:, k]) for k in (0, 1)]
        if ball: rec['drag'] = [float(Y.D0[q, q] - 2 * f[:, k].astype(LD) @ u[:, k] + (W[ref][:, k]**2).sum()) for k, q in ((3, 0), (4, 2))]
        for (arm, tag), x in keep['x'].items():
            if arm != 'mv': c = slice(0, 6) if tag == 'main' else slice(6, 9); rec['arms'][arm][tag]['err'] = (z(sdirect.mul(A, x.astype(LD)) - W[ref][:, c]) / z(W[ref][:, c])).tolist()
        i = int(np.argmin([l.vol / l.h**3 for l in Y.leaves])); w = np.zeros((Y.n, 1)); c = Y.cols[i]; w[c, 0] = np.random.default_rng(3).standard_normal(len(c)) / np.sqrt(Y.kd[c]); w = sdirect.mul(A, w.astype(LD)); rec['plant'] = float((z(W[ref][:, :1] + 3e-6 * w / z(w) * z(W[ref][:, :1]) - W[ref][:, :1]) / z(W[ref][:, :1]))[0])
        print('%-26s direct: %s | two agree to %.0e | %s' % (nm, {k: '%.0e' % v['last'] if 'last' in v else 'fail' for k, v in rec['direct'].items()}, rec['ref_err'] or -1, ' '.join('%s/%s %.1e' % (p, t[0], max(rec['arms'][p][t]['err'])) for p, t in keep['x'] if p != 'mv')), 'phys', rec['phys'], rec.get('drag', ''), {p: o.get('phys') for p, o in rec['arms'].items()}, flush=True)
    except Exception as x: rec['direct_fail'] = type(x).__name__ + ' ' + str(x)[:200]; traceback.print_exc()
rec['seconds'], rec['peak_all'] = time.process_time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
json.dump(rec, open('%s/%s.json' % (a.out, (('mem_%s_' % a.arms) * a.mem + nm).replace(':', '_').replace('.', '_')), 'w'))

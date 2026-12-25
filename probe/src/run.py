"""run.py OUT ROOM[,ROOM..] [--arms old,t4,...] [--limit 60] [--truth]: steps to the loop's own stop (block of six loads: four forces, two with flux and moment data), distance to a direct solve and between arms.
arms: old = LSlots unchanged; n = old with the cut at rounding; p = that and the projection; tX = projection and choice at tau X"""
import argparse, json, os, sys, time, traceback
ap = argparse.ArgumentParser(); ap.add_argument('out'), ap.add_argument('rooms'), ap.add_argument('--arms', default='old,t4'), ap.add_argument('--limit', type=int, default=60), ap.add_argument('--truth', action='store_true'); ap.add_argument('--harsh', action='store_true'), ap.add_argument('--mem', action='store_true'); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); names = a.rooms.split(','); os.environ['CUT'] = '1e-12'
if len(names) > 1:
    import subprocess
    for n in names: subprocess.run([sys.executable, '-W', 'ignore', 'run.py', a.out, n, '--arms', a.arms, '--limit', str(a.limit)] + ['--truth'] * a.truth + ['--harsh'] * a.harsh + ['--mem'] * a.mem)
    sys.exit()
q = names[0].split(':'); os.environ['BODY_R'] = str(int(q[1]) / 10 if q[0] == 'ball' else 3.0); import rooms; sys.argv = ['core.py', a.out, 'th:x']
import numpy as np
import lean, thin
from facemap import FaceMap, nr
def data(Y, roots=None, cols=None):
    """six loads: four random stresses, each leaf's by the root of its volume; two sources and sinks of unit flux between large leaves. --harsh: a random force on every function by its own stiffness (thin cells pushed as hard as whole ones) and random flux and moment data"""
    g = np.random.default_rng(5); y, m = np.zeros((len(Y.pi), 6)), np.zeros((3 * Y.nl, 6))
    if a.harsh: f = g.standard_normal((Y.n, 6)) * np.sqrt(Y.kd)[:, None]; u = g.standard_normal((Y.n, 2)) / np.sqrt(Y.kd)[:, None]; y[:, 4:], m[:, 4:] = Y.F @ u, Y.Bm @ u; f[:, 4:] = 0; return f, (y, m)
    f = np.zeros((Y.n, 6)); vol = np.array([l.vol for l in Y.leaves]); big = np.nonzero(vol > .2 * vol.max())[0]
    for i in range(Y.nl):
        if hasattr(Y, 'slots') and Y.slots is not None: D, c = Y.roots[i].full(), Y.slots[i]
        else: D, c = Y.D[i], Y.cols[i]
        s = g.standard_normal((81, 4)); f[c, :4] += np.sqrt(vol[i]) * (D.T @ s[:len(D)])
    for k in (4, 5):
        i, j = (big[0], big[-1]) if k == 4 else (big[len(big) // 3], big[2 * len(big) // 3])
        for p, w in P.fo.way(int(i), int(j)): y[p, k] += w
    return f, (y, m)
LOAD = {}
st = lambda k: next(int(t.split()[1]) * 1024 for t in open('/proc/self/status') if t.startswith(k))
base = st('VmRSS')                                                  # interpreter and imports
rec, X = dict(room=names[0], arms={}), {}
for arm in a.arms.split(','):
    try:
        c = time.process_time(); Y = lean.LDisc(rooms.make(names[0])); Y.leafid_ = [(q.k, q.I) for q in Y.leaves]; Y.assemble(); P = lean.face_map(Y, FaceMap); f, d = LOAD.setdefault('x', None) or data(Y); LOAD['x'] = (f, d); nl = Y.nl; lim = a.limit
        S = lean.LSlots(Y) if arm == 'old' else thin.TSlots(Y, None if arm in 'pn' else float(arm[1:]), arm != 'n'); c1 = time.process_time(); U = P.start(d); fn = np.maximum(nr(f), nr(S.KE(U)[0])); del U
        U, H, hit = lean.loop(S, Y, P, f, d, lim, fn); X[arm] = U; h = H[-1]; b = sum(R.a.nbytes for R in S.roots if R is not None) + sum(W.a.nbytes for v in S.lv for _, _, W in v.patches) + sum(m[2].nbytes for v in S.lv for m in v.M) + sum(v.P2.data.nbytes + v.P2.indices.nbytes for v in S.lv)
        o = dict(stop=hit, energy=[z['energy'] for z in H], whole=[z['whole'] for z in H], diag=[z['diag'] for z in H], rows=h['rows'], neg=h['neg'], handed=S.handed, changed=S.changed, bytes=int(b), setup=c1 - c, loop=time.process_time() - c1, picks=getattr(S, 'picks', [])); rec['arms'][arm] = o; rec.update(leaves=nl, n=Y.n)
        if len(X) > 1: k = next(iter(X)); o['to_first'] = float((S.size(U - X[k]) / S.size(U)).max())
        print('%-28s %-4s leaves %4d stop %-4s energy %.1e whole %.1e rows %.0e handed %d bytes %.3e set-up %.0f loop %.0f new %s to first %.1e' % (names[0], arm, nl, hit, h['energy'], h['whole'], h['rows'], S.handed, b, o['setup'], o['loop'], ' '.join('%d/%d' % (p['new'], p['nc']) for p in o['picks']), o.get('to_first', 0)), flush=True)
    except Exception as x: rec['arms'][arm] = dict(fail=type(x).__name__ + ' ' + str(x)[:200]); traceback.print_exc()
if a.truth:
    try:
        import core, own
        from core import WDisc
        from levels import leaf_level
        Y = WDisc(rooms.make(names[0]), 'wet'); Y.assemble(); P = core.FaceMap(Y); f, d = LOAD['x']; A, lev = Y.sparse_root(), leaf_level(Y); U, inf = core.truth(Y, P, A, lev, f, *d); rec['truth'] = dict(last=inf['last'], force=inf['force'])
        for k, x in X.items(): e = nr(A @ (x - U)) / nr(A @ U); rec['arms'][k]['err'] = e.tolist(); print('%-28s %-4s error against the direct solve %.1e (its own last change %.0e)' % (names[0], k, e.max(), max(inf['last'])), flush=True)
    except Exception as x: rec['truth'] = dict(fail=type(x).__name__ + ' ' + str(x)[:200]); traceback.print_exc()
if a.mem: rec.update(base=base, peak=st('VmHWM')); print('%-28s %-4s peak over the imports %.4e, whole %.4e' % (names[0], a.arms, rec['peak'] - base, rec['peak']))
json.dump(rec, open('%s/%s.json' % (a.out, (('mem_%s_' % a.arms if a.mem else '') + names[0]).replace(':', '_').replace('.', '_')), 'w'))

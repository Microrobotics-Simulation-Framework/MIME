"""python run1.py out.jsonl "rest name h set [K=V ..] / path name h set dt steps [K=V ..] / .." : builder's cases"""
import sys, json, time, numpy as np, traceback
import pot, form, iface
from iface import examples, points
try: from own import own
except ImportError: own = lambda: {}
BASE = dict(pot.OPT)


def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [js(v) for v in o]
    if isinstance(o, np.ndarray): return js(o.tolist())
    if isinstance(o, np.generic): return o.item()
    return o


if __name__ == '__main__':
    import cProfile, pstats, os
    E = {**examples(), **own()}; fo = open(sys.argv[1], 'a')
    for c in ' '.join(sys.argv[2:]).split('/'):
        a = c.split(); kw = dict(z.split('=') for z in a if '=' in z); a = [z for z in a if '=' not in z]; pot.OPT.update(BASE); pot.OPT['set'] = a[3]; off = (float(kw.pop('ox', 0)), float(kw.pop('oy', 0))); cnt = int(kw.pop('count', 1)); ev = int(kw.pop('every', 10 ** 9)); ex = int(kw.pop('exact', 0))
        for k, v in kw.items(): pot.OPT[k] = v if isinstance(BASE[k], str) else type(BASE[k])(float(v))
        sc = E[a[1]]; t = time.time(); r = dict(case=c.strip())
        try:
            if a[0] == 'rest':
                P, sq = points(sc, n=6); o = form.rest(sc, float(a[2]), off, pts=P, count=bool(cnt)); r.update(js(o)); r['bad'] = iface.test_rest(sc, o, P) if cnt else []; R = np.array(o['R']); print(c, 'diag', np.array2string(np.diag(R), precision=7), 'asym %.1e' % (abs(R - R.T).max() / abs(R).max()), *[(k, o.get(k)) for k in ('points', 'unknowns', 'iters', 'levels', 'big', 'matrix', 'solver', 'fill')], r['bad'])
            else:
                dt, n = float(a[4]), int(a[5]); P = points(sc, n=4)[0] if ev < 10 ** 8 else None; o = form.path(sc, float(a[2]), off, dt, n, P, ev, exact=bool(ex)); r.update(js(o)); r['bad'] = [z for z in iface.test_path(sc, o, n, P)] if P is not None else []
                q = (o['K'] - o['Kw'] + o['Kd'] + dt * (o['D'] - o['P'])) / np.maximum(o['K'], 1e-300); print(c, 'iters', o['iters'], o['steps_cg'][:20].tolist(), 'energy', np.abs(q).max(), 'points', o['points'], r['bad'])
                for i in range(min(n, 12)): print('  %.4f' % o['t'][i], np.array2string(o['F'][i].ravel(), precision=6, max_line_width=200), '%.6g %.6g' % (o['K'][i], o['D'][i]))
        except Exception: r['error'] = traceback.format_exc()[-900:]; print(c, r['error'])
        r['time'] = round(time.time() - t, 1); print('   s', r['time'], flush=True); fo.write(json.dumps(r) + '\n'); fo.flush()
    if os.environ.get('PROF'): pass

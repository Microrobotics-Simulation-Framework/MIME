"""sc.py OUT CASE [--limit N] [--plant]: the by-face solver (wet) and the small-memory one in one process on one scene: steps, own stop, true error against two direct solves, and the distance between the two answers (energy norm, drag matrix).
Yardstick: wet with its loads off in the last bit. --plant: the root of the leaf with most energy off by 1e-6, only in the small-memory one."""
import argparse, json, os, sys, time, traceback
import numpy as np
import cases, mine, own
ap = argparse.ArgumentParser()
ap.add_argument('out'), ap.add_argument('case'), ap.add_argument('--limit', type=int, default=60), ap.add_argument('--plant', action='store_true')
a = ap.parse_args(); mine.wrap(); TH = a.case.startswith('th:'); os.makedirs(a.out, exist_ok=True)
sys.argv = ['core.py', a.out, a.case]; os.environ['CUT'] = '1e-12'; os.environ['BODY_R'] = str(cases.radius(a.case))
import core, lean
from core import WDisc, Slots, FaceMap, nr
from levels import leaf_level
rec, t0 = dict(case=a.case, limit=a.limit), time.time()


def save():
    rec['wall'] = time.time() - t0
    json.dump(rec, open('%s/sc_%s.json' % (a.out, a.case.replace(':', '_')), 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


try:
    c = time.process_time; t = [c()]
    Y = WDisc(cases.make(a.case), 'wet'); Y.assemble(); P = FaceMap(Y); t.append(c())
    f, d, names, _ = core.loads(Y, P); A, lev = Y.sparse_root(), leaf_level(Y)
    U, inf = core.truth(Y, P, A, lev, f, *d); inf['own'] = own.check(Y, A, lev, f, d, U); inf['own'].pop('E', None); inf['own'].pop('hist', None)
    fn = nr(f) if not TH else np.maximum(nr(f), nr(A.T @ (A @ U))); D0 = None if TH else Y.D0
    en = lambda x: nr(A @ x)
    def drag(x): v = A @ x; e = f.T @ x; return D0 - e - e.T + v.T @ v
    del lev; t.append(c())
    S = Slots(Y, 'long'); t.append(c())
    Yn = lean.LDisc(cases.make(a.case)); Yn.assemble(); Pn = lean.face_map(Yn, FaceMap); Sn = lean.LSlots(Yn); t.append(c())
    vol = [l.vol / l.h**3 for l in Y.leaves]
    rec.update(n=Y.n, leaves=Y.nl, L=Y.lat.L, smallest=min(vol), names=names, ref=inf['last'], own=inf['own'], setup_old=t[1] - t[0] + t[3] - t[2], setup_new=t[4] - t[3], again=(S.changed, Sn.changed), handed=(S.handed, Sn.handed), radius=cases.radius(a.case), ecc=float(getattr(Y.rig or 0, 'ecc', 0)))
    size = en(U); E = None if TH else drag(U); r = np.random.default_rng(7); e = lambda x: x * (1 + 2.2e-16 * r.choice([-1., 1.], x.shape))
    for v in S.lv: v.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in v.M]
    rec['loops'] = []
    for j, q in enumerate(names if TH else ['six']):
        k = [j] if TH else list(range(6)); fk, dk = f[:, k], (d[0][:, k], d[1][:, k]); tr = dict(DU=np.concatenate([S.roots[i].full() @ U[S.cols[i]][:, k] for i in range(S.nl)]), size=size[k], E=E); o = dict(load=q); X = {}
        def one(name, x, H, hit):
            h = H[-1]; X[name] = x; o[name] = dict(stop=hit, ran=len(H) - 1, err=float((en(x - U[:, k]) / size[k]).max()), errs=[float(max(z['err'])) for z in H], rows=float(h['rows']), energy=float(h['energy']), whole=float(h['whole']), neg=bool(h['neg']))
            if not TH: o[name]['drag'] = float(np.linalg.norm(drag(x) - E) / np.linalg.norm(E))
        x, H, hit, _ = core.loop(S, Y, P, fk, dk, a.limit, tr, fn[k], 0); one('wet', x, H, hit)
        x, H, hit = lean.loop(Sn, Yn, Pn, fk, dk, a.limit, fn[k], 0, (U[:, k], size[k])); one('new', x, H, hit)
        x, H, hit, _ = core.loop(S, Y, P, e(fk), (e(dk[0]), e(dk[1])), a.limit, tr, fn[k], 0); one('bit', x, H, hit)
        if a.plant:
            i = int(np.argmax([np.linalg.norm(S.roots[i].full() @ U[S.cols[i]][:, k]) for i in range(S.nl)])); R = Sn.roots[i]; keep = R.a.copy(); R.a *= 1 + 1e-6; x, H, hit = lean.loop(Sn, Yn, Pn, fk, dk, a.limit, fn[k], 0, (U[:, k], size[k])); one('plant', x, H, hit); R.a[...] = keep
        for m in ('new', 'bit', 'plant'):
            if m in X:
                o[m]['to_wet'] = float((en(X[m] - X['wet']) / size[k]).max())
                if not TH: o[m]['drag_to_wet'] = float(np.linalg.norm(drag(X[m]) - drag(X['wet'])) / np.linalg.norm(E))
        rec['loops'].append(o); save()
        print('%-10s %-4s L%d leaves %d | steps wet %s new %s bit %s | err %.1e %.1e | to wet: new %.1e bit %.1e plant %s | drag %s | truths %.0e %s' % (a.case, q, rec['L'], Y.nl, o['wet']['stop'], o['new']['stop'], o['bit']['stop'], o['wet']['err'], o['new']['err'], o['new']['to_wet'], o['bit']['to_wet'], o.get('plant', {}).get('to_wet'), o['new'].get('drag_to_wet'), max(inf['last']), inf['own'].get('field_each', inf['own'].get('fail'))), flush=True)
    print('set-up', rec['setup_old'], rec['setup_new'], 'again', rec['again'], 'handed', rec['handed'], 'wall %.0f' % (time.time() - t0), flush=True)
except Exception as x:
    rec['fail'] = type(x).__name__ + ' ' + str(x)[:300]; traceback.print_exc()
save()

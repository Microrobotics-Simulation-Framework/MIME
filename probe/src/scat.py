"""scat.py OUT CASE [--limit N]: steps and errors at the stop of both arms with the loads as they are and seven times off in the last bit. As twin.py: the unchanged `wet` arm and the lean one in one process: stored numbers, one cycle, steps, true errors, drag, rows, set-up processor time.
Truth: a direct solve of the stored system of the unchanged arm. Also the unchanged arm with its loads off in the last bit. --ctl: planted faults."""
import argparse, gc, json, os, sys, time, traceback
import numpy as np
import cases, own
ap = argparse.ArgumentParser()
ap.add_argument('out'), ap.add_argument('case'), ap.add_argument('--limit', type=int, default=60), ap.add_argument('--ctl', action='store_true')
a = ap.parse_args()
own.wrap()
TH = a.case.startswith('th:')
os.makedirs(a.out, exist_ok=True)
sys.argv = ['core.py', a.out, a.case]
os.environ.setdefault('CUT', '1e-12')
if not TH:
    os.environ['BODY_R'] = str(cases.radius(a.case))
import core, lean
from core import WDisc, Slots, FaceMap, nr
from levels import leaf_level
scene = (lambda n: own.box(n)) if TH and a.case[3] in 'QCWP' else core.scene
rec, t0 = dict(case=a.case, limit=a.limit), time.time()


def save():
    rec['wall'] = time.time() - t0
    json.dump(rec, open('%s/scat_%s%s.json' % (a.out, a.case.replace(':', '_'), '_ctl' if a.ctl else ''), 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


def old_():
    t = [time.process_time()]
    Y = WDisc(scene(a.case), 'wet')
    Y.assemble()
    t.append(time.process_time())
    P = FaceMap(Y)
    t.append(time.process_time())
    f, d, names, left = core.loads(Y, P)
    A, lev = Y.sparse_root(), leaf_level(Y)
    t.append(time.process_time())
    U, inf = core.truth(Y, P, A, lev, f, *d)
    del lev
    t.append(time.process_time())
    S = Slots(Y, 'long')
    t.append(time.process_time())
    return Y, P, S, f, d, names, A, U, inf, (t[1] - t[0], t[2] - t[1], t[5] - t[4])


def new_(**k):
    t = [time.process_time()]
    Y = lean.LDisc(scene(a.case))
    Y.assemble()
    t.append(time.process_time())
    P = lean.face_map(Y, FaceMap)
    t.append(time.process_time())
    y = None if TH else P.fo.route(Y.net)[0]
    S = lean.LSlots(Y, **k)
    t.append(time.process_time())
    return Y, P, S, y, (t[1] - t[0], t[2] - t[1], t[3] - t[2])


try:
    Y, P, S, f, d, names, A, U, inf, to = old_()
    rec.update(n=Y.n, leaves=Y.nl, names=names, ref=inf['last'], ref_force=inf['force'])
    DU = A @ U
    fnT = nr(f) if not TH else np.maximum(nr(f), nr(A.T @ DU))
    drag = Y.D0 - f.T @ U - U.T @ f + DU.T @ DU if not TH else None
    del DU, A
    Yn, Pn, Sn, yn, tn = new_()
    ud = np.concatenate([S.roots[i].full() @ U[S.cols[i]] for i in range(S.nl)])
    size, r, rec['loops'] = nr(ud), np.random.default_rng(11), []
    for j, q in enumerate(names if TH else ['six']):
        k = [j] if TH else list(range(6))
        fk, dk, tr = f[:, k], (d[0][:, k], d[1][:, k]), dict(DU=ud[:, k], size=size[k], E=drag)
        e = lambda x: x * (1 + 2.2e-16 * r.choice([-1., 1.], x.shape))
        o = dict(load=q, old=[], new=[])
        for t in range(8):
            g, h = (fk, dk) if t == 0 else (e(fk), (e(dk[0]), e(dk[1])))
            _, H, hit, _ = core.loop(S, Y, P, g, h, a.limit, tr, fnT[k], 0)
            _, G, hin = lean.loop(Sn, Yn, Pn, g, h, a.limit, fnT[k], 0, (U[:, k], size[k]))
            o['old'].append((hit, max(H[-1]['err']))), o['new'].append((hin, max(G[-1]['err'])))
        rec['loops'].append(o)
        print(a.case, q, 'old', ' '.join('%s:%.0e' % x for x in o['old']), '| new', ' '.join('%s:%.0e' % x for x in o['new']), flush=True)
        save()
except Exception as x:
    rec['fail'] = type(x).__name__ + ' ' + str(x)[:300]
    traceback.print_exc()
save()

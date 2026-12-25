"""twin.py OUT CASE [--limit N] [--ctl]: the unchanged `wet` arm and the lean one in one process: stored numbers, one cycle, steps, true errors, drag, rows, set-up processor time.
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
    json.dump(rec, open('%s/twin_%s%s.json' % (a.out, a.case.replace(':', '_'), '_ctl' if a.ctl else ''), 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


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
    rec.update(setup_old=to, setup_new=tn, setup_times=sum(tn) / sum(to), again=(S.changed, Sn.changed), handed=(S.handed, Sn.handed))
    rel = lambda x, y: float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
    # stored numbers: roots by the product they stand for, patches, transfers
    ids, st = {}, dict(leaf_root=0., merged_root=0., patch=0., transfer=0., same_patch=0, patches=0)
    for i, (R, Q) in enumerate(zip(S.roots, Sn.roots)):
        if R is None or Q is None:
            continue
        assert (S.cols[i] == Sn.cols[i]).all(), 'other function order'
        x = Q.full() if R.a.shape == Q.a.shape else np.full((R.m, R.n), np.nan)
        k = 'leaf_root' if i < S.nl else 'merged_root'
        st[k] = max(st[k], rel(x, R.full()))
    for v, w in zip(S.lv, Sn.lv):
        assert len(v.patches) == len(w.patches) and (v.F == w.F).all() and (v.T == w.T).all()
        for p, q in zip(v.patches, w.patches):
            assert (p[0] == q[0]).all()
            g = np.random.default_rng(1).standard_normal((len(p[0]), 1))
            y0, y1 = p[2].apply(g), q[2].apply(g)
            st['patch'], st['same_patch'], st['patches'] = max(st['patch'], rel(y1, y0)), st['same_patch'] + int(np.array_equal(q[2].a, p[2].a)), st['patches'] + 1
        for p, q in zip([m for m in v.M if m[4] is not None], w.M):
            st['transfer'] = max(st['transfer'], rel(q[2], p[3]))
        st['transfer'] = max(st['transfer'], float(abs(v.P2 - w.P2).max()) if v.P2.nnz else 0.)
    st.update(load=rel(Yn.load, Y.load), moments=rel(Yn.gm, Y.gm), m00=rel(Yn.m00, Y.m00), last=rel(abs(Sn.last.a), abs(S.last.a)))
    rec['stored'] = st
    if not TH:
        assert rel(yn, d[0]) < 1e-12
    r = np.random.default_rng(3)
    b = r.standard_normal((Y.n, 3)) * np.sqrt(Y.kd)[:, None]
    z0, z1 = S.cycle(b), Sn.cycle(b)
    z2 = S.cycle(b * (1 + 2.2e-16 * r.choice([-1., 1.], b.shape)))
    en = lambda x: float(nr(S.Dx(x)).max())
    rec['cycle'], rec['cycle_bit'] = en(z1 - z0) / en(z0), en(z2 - z0) / en(z0)
    save()
    v = [m for m in S.lv]
    for q in v:
        q.M = [(m[0], None, m[2], m[3], None if m[4] is None else True) for m in q.M]
    ud = np.concatenate([S.roots[i].full() @ U[S.cols[i]] for i in range(S.nl)])
    size = nr(ud)
    rec['loops'] = []
    for j, q in enumerate(names if TH else ['six']):
        k = [j] if TH else list(range(6))
        fk, dk, tr = f[:, k], (d[0][:, k], d[1][:, k]), dict(DU=ud[:, k], size=size[k], E=drag)
        sm = lambda h: dict(err=max(h['err']), rows=h['rows'], energy=h['energy'], whole=h['whole'], neg=h['neg'], drag=h.get('drag'), diag=h['diag'])
        o = dict(load=q)
        _, H, hit, _ = core.loop(S, Y, P, fk, dk, a.limit, tr, fnT[k])
        _, G, hin = lean.loop(Sn, Yn, Pn, fk, dk, a.limit, fnT[k], 2, (U[:, k], size[k]), None if TH else Y.D0)
        e = lambda x: x * (1 + 2.2e-16 * r.choice([-1., 1.], x.shape))
        _, B, hib, _ = core.loop(S, Y, P, e(fk), (e(dk[0]), e(dk[1])), a.limit, tr, fnT[k])
        if not TH:
            for h in G:
                h['drag'] = float(np.linalg.norm(h['E'] - drag) / np.linalg.norm(drag))
        o.update(old=hit, new=hin, bit=hib, at_old=sm(H[hit if hit is not None else -1]), at_new=sm(G[hin if hin is not None else -1]), at_bit=sm(B[hib if hib is not None else -1]), h_old=[sm(h) for h in H], h_new=[sm(h) for h in G])
        if not TH and hit is not None and hin is not None:
            pass
        rec['loops'].append(o)
        print('%-14s %-4s steps old %s new %s bit %s | err %.1e %.1e | rows %.0e %.0e | drag %s %s | ref %.0e' % (a.case, q, hit, hin, hib, o['at_old']['err'], o['at_new']['err'], o['at_old']['rows'], o['at_new']['rows'], o['at_old']['drag'], o['at_new']['drag'], max(inf['last'])), flush=True)
        save()
    print(rec['setup_times'], rec['again'], rec['handed'], rec['stored'], rec['cycle'], rec['cycle_bit'], flush=True)
    if a.ctl:
        rec['ctl'] = []
        q = lambda j: [j] if TH else list(range(6))
        clean = [o['h_new'] for o in rec['loops']]
        def run(name, S_, Y_, P_):
            for j, o in enumerate(rec['loops']):
                k = q(j)
                _, G, h = lean.loop(S_, Y_, P_, f[:, k], (d[0][:, k], d[1][:, k]), a.limit, fnT[k], 0, (U[:, k], size[k]), None)
                mv = max(abs(max(x['err']) / y['err'] - 1) for x, y in zip(G[:4], o['h_new'][:4]))
                z = rec['ctl'].append(dict(what=name, load=o['load'], steps=h, clean=o['new'], err=max(G[h if h is not None else -1]['err']), rows=G[h if h is not None else -1]['rows'], moved=mv, changed=S_.changed, handed=S_.handed))
                print(rec['ctl'][-1], flush=True)
            save()
        used = sorted(Sn.live)
        for i in r.choice(used, 4):
            R = Sn.roots[int(i)]; x = R.a.copy(); R.a *= 1 + 1e-6
            z = Sn.cycle(b); m = en(z - z1) / en(z1)
            rec['ctl'].append(dict(what='root cycle', leaf=bool(i < Sn.nl), moved=m, clean=rec['cycle'])); print(rec['ctl'][-1], flush=True)
            run('root leaf' if i < Sn.nl else 'root merged', Sn, Yn, Pn); R.a[...] = x
        del Sn, S; gc.collect()
        for k in ('stale', 'lose'):
            Yk, Pk, Sk, _, _ = new_(**{k: True}); run(k, Sk, Yk, Pk)
except Exception as x:
    rec['fail'] = type(x).__name__ + ' ' + str(x)[:300]
    traceback.print_exc()
save()

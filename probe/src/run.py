"""run.py OUTDIR SCENE... : each scene through the solver under test, its true error at every step from a refined direct solution.
SCENE = seed:index[:kind] or a name in scenes.json, changes after it as ;key=value (python literals; L, h, m, alpha, mu, mid, off = cavity and bodies moved against the lattice).
arms: up = one store, put-back, field's rows met again, cut 1e-14; plain = the same on the unchanged store; old = unchanged store, put-back only, cut 1e-10."""
import ast, copy, json, os, resource, sys, time, traceback
import numpy as np
import scene, levels, block
from disc import Disc
from levels import Solver
from loop import Sys
from slots import Slots, Plain
from gmap import Graph, ByRows, Settled
import graph as whole_rows
nr = lambda x: np.linalg.norm(x, axis=0)


def shifted(c, v):
    v = np.array(v, float)
    c['cavity']['c'] = (np.array(c['cavity']['c']) + v).tolist()
    c['mid'] = (np.array(c['mid']) + v).tolist()
    for b in c['bodies']:
        b['centre'] = (np.array(b['centre']) + v).tolist()
        for p in b['parts']:
            for k in ('c', 'p', 'q'):
                if k in p:
                    p[k] = (np.array(p[k]) + v).tolist()


def get(spec):
    a = spec.split(';')
    q = a[0].split(':')
    c = scene.draw(int(q[0]), int(q[1]), q[2] if len(q) > 2 else None) if len(q) > 1 else copy.deepcopy(json.load(open('scenes.json'))[q[0]])
    for x in a[1:]:
        k, v = x.split('=')
        v = ast.literal_eval(v)
        if k == 'off':
            shifted(c, v)
        elif k == 'lay':                                            # all moved so that the first box's face toward the gap lies v finest cells under a lattice plane
            p, h = c['bodies'][0]['parts'][0], c['h'] / 2**c['L']
            d = int(np.argmax(np.abs(np.array(c['mid']) - p['c'])))
            y = p['c'][d] + p['half'][d]
            w = np.random.default_rng(int(q[1])).uniform(0, 1, 3)
            w[d] = np.ceil(y / h) * h - v * h - y
            shifted(c, w)
        else:
            c[k] = v
    return c


def look(dc, r):
    """how the wet pieces lie in their cells: thin layers along a lattice plane, cells inside a channel, corners"""
    o = dict(layers=0, layer_least=None, inside=0, inside_least=None, cut=0, many=0)
    for lf in dc.leaves:
        e = lf.l / lf.h
        o['cut'] += bool(lf.touch)
        own = {int(r.owner[t]) if t < len(r.parts) else -1 for t in lf.touch}
        o['many'] = max(o['many'], len(lf.touch))
        s = np.sort(e)
        lo, hi = (lf.a - lf.x0) / lf.h > 1e-14, (lf.x0 + lf.h - lf.a - lf.l) / lf.h > 1e-14
        for d in range(3):
            oth = [e[i] for i in range(3) if i != d]
            if e[d] < 0.02 and min(oth) > 0.3 and (lo[d] ^ hi[d]):
                o['layers'] += 1
                o['layer_least'] = min(o['layer_least'] or 9, float(e[d]))
            if e[d] < 0.3 and lo[d] and hi[d] and any(not lo[i] and not hi[i] for i in range(3) if i != d):
                o['inside'] += 1
                o['inside_least'] = min(o['inside_least'] or 9, float(e[d]))
    return o


def one(spec, out, arms, limit=int(os.environ.get('LIMIT', '60'))):
    t0 = time.time()
    c = get(spec)
    rec = dict(spec=spec, scene=c)
    name = '%s/%s.json' % (out, spec.replace(':', '_').replace(';', '__').replace('/', '')[:120])

    def write():
        rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(name, 'w'), default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o.item())
    say = ''
    try:
        rig = scene.Scene(c)
        dc = Disc(rig)
        rec['look'] = look(dc, rig)
        sh = [l.vol / l.h**3 for l in dc.leaves]
        rec.update(leaves=len(sh), by_level=np.bincount([l.k for l in dc.leaves], minlength=c['L'] + 1).tolist(), least_share=min(sh))
        dc.assemble()
        rec.update(n=dc.n, closure=float(dc.closure), geo={k: int(v) for k, v in rig.stat.items()}, t_asm=time.time() - t0)
        bad = [i for i in range(rig.nt) if not np.linalg.norm(dc.F[:, i]) > 1e-12 * np.linalg.norm(dc.F)]
        rec['loads_out'] = bad
        write()
        db = Disc.__new__(Disc)
        for k, v in vars(dc).items():
            setattr(db, k, [x.copy() if isinstance(x, np.ndarray) else x for x in v] if isinstance(v, list) and k in ('cols', 'D', 'B') else v)
        levels.KCUT = 1e-14
        sv = Solver(dc, lambda *x: None)
        P = Plain(sv)
        gs = whole_rows.Graph(dc, P.B)
        rec['graph'] = dict(sets=gs.nsets, sizes=np.bincount(gs.set).tolist(), pivot=float(gs.piv.min()))
        Sr = Settled(ByRows(gs), P.Bx, P.BTx)
        Uref, info, Dref = block.reference(dc, P, sv.lv[0], dc.pj, dc.D0, gs.O)
        rec['reference'] = info
        truth = dict(Dx=P.Dx, DU=P.Dx(Uref))
        truth['size'] = nr(truth['DU'])
        rec['ref_rows'] = float((nr(gs.pj(P.Bx(Uref) - P.G)) / np.maximum(nr(P.G), 1e-300)).max())
        rec['net'] = float(abs(gs.O.T @ P.G).max() / abs(P.G).max())        # does the data ask a sealed set for net flow?
        rec['arms'] = {}
        nD, keepU = np.linalg.norm(Dref), {}
        write()

        def arm(nm, X, st, lean, mend):
            st.used = st.most = 0
            U, H, hit, why = block.loop(X, st.T, st.read, st.M.pj, st.T, lean, limit, None, lift=st.T, truth=truth, mend=mend)
            for h in H:
                h['drag'] = float(np.linalg.norm(h.pop('E') - Dref) / nD)
            keepU[nm] = U
            k = hit if hit is not None else len(H) - 1
            w8 = next((q for q, h in enumerate(H) if h['whole'] < 1e-8), None)
            f = lambda h: [float('%.3g' % x) for x in (h['whole'], h['rows'], h.get('energy', 9), h['err'].max(), h['drag'])]
            rec['arms'][nm] = dict(stop=hit, why=why, whole8=w8, at=f(H[k]), at8=f(H[w8]) if w8 is not None else None, load=int(H[k]['err'].argmax()), errs=H[k]['err'], best=float(min(h['err'].max() for h in H)), H=[f(h) for h in H], most=st.most)
            write()
            return ' %s %s w8 %s true %.1e drag %.1e;' % (nm, hit if hit is not None else why, w8, H[k]['err'].max(), H[k]['drag'])
        if 'plain' in arms:
            say += arm('plain', P, Sr, False, True)
        if 'up' in arms:
            g = Graph(db)
            S = Slots(db, 'long')
            g.attach(S)
            say += arm('up', S, Settled(g, S.Bx, S.BTx), True, True)
            del S, g, db
        if 'plain' in arms and 'up' in arms:
            rec['between'] = float((nr(P.Dx(keepU['up'] - keepU['plain'])) / truth['size']).max())
        if 'old' in arms:
            del sv
            levels.KCUT = 1e-10
            so = Solver(dc, lambda *x: None)
            Po = Plain(so)
            say += arm('old', Po, Settled(ByRows(gs), Po.Bx, Po.BTx), False, False)
    except Exception as x:
        rec['broke'] = '%s: %s' % (type(x).__name__, x)
        rec['trace'] = traceback.format_exc()[-1500:]
        say += ' BROKE ' + rec['broke'][:200]
    write()
    print(spec, c['kind'], 'L', c['L'], 'a %.0e' % c['alpha'], 'mu', c['mu'] and '%.0e' % c['mu']['ratio'], 'n', rec.get('n'), 'clo %.0e' % rec.get('closure', 9), 'sets', rec.get('graph', {}).get('sets'), 'look', rec.get('look'), 'ref', {k: v for k, v in rec.get('reference', {}).items()}, say, '%.0f s %.1f GiB' % (rec['seconds'], rec['peak']), flush=True)


if __name__ == '__main__':
    out, arms = sys.argv[1], os.environ.get('ARMS', 'up,plain,old').split(',')
    os.makedirs(out, exist_ok=True)
    T0 = time.time()
    for spec in sys.argv[2:]:
        if time.time() - T0 > 60 * float(os.environ.get('MINUTES', '42')):
            print('left out, no time', spec, flush=True)
            continue
        q = spec.split(';')[0].split(':')
        few = [x for x in arms if x != 'plain'] if 'ARMS' not in os.environ and len(q) > 1 and int(q[1]) % 3 else arms      # the two stores side by side at every third drawn scene
        one(spec, out, few)

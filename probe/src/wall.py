"""wall.py OUT ARM...: a body through the vessel's wall. ARM = solve,SCENE,NEW  both forms in all motions geometry allows, wall flux as before (0) or from the wet wall itself (1); net,SCENE  stored net of each room against the check's own number, both ways;
plant,SCENE  one wall term of the stored data made wrong by a share: from which size on is it seen. SCENE: T1 T2 (slabs) or shaft4 shaft9 shaft14 (round shaft, turning point on its axis)"""
import json, os, sys, time, traceback, types, warnings
import numpy as np
import sealed0, sets, scene, disc, gwdisc, guard, codes3, rooms
warnings.simplefilter('ignore')
make0 = sealed0.make


def make(q, h=1.0, L=0):
    if not q.startswith('shaft'):
        return make0(q, h, L)
    c = sets.build(4001, int(q[5:]), False)
    p = c['bodies'][0]['parts'][0]
    a = np.array(p['q']) - p['p']
    a /= np.linalg.norm(a)
    c['bodies'][0]['centre'], c['L'] = (np.array(p['p']) + 1.7 * a).tolist(), L
    c['h'] = h
    return c


sealed0.make = make


def old(on):
    """on: no body counts as leaving the vessel, which is the code as it was"""
    disc.OLD = gwdisc.OLD = on


def net(q, plant=None):
    c = make(q)
    keep, guard.ask = guard.ask, lambda rig: None
    o = dict(scene=q)
    try:
        r = scene.Scene(c)
        R = rooms.Rooms(*guard.shapes(r))
        G = R.net.reshape(R.nr, -1)
        for w in (True, False):
            old(w)
            for nm, K in (('cell', disc.Disc), ('face', lambda r: gwdisc.WDisc(r, 'wet'))):
                Y = K(scene.Scene(c))
                Y.assemble()
                k, N, E = guard.stored(Y, Y.edges)
                d = np.array([[abs(x + s * y).max() for y in G] for x in N for s in (1, -1)]).reshape(len(N), 2, len(G))
                s = d.min(2).max(0).argmin()
                o['%s %s' % (nm, 'old' if w else 'new')] = dict(rooms=len(N), off=float(d[:, s].min(1).max()), closure=float(getattr(Y, 'closure', 0)))
                if plant and not w:
                    j = [i for i in range(len(Y.net)) if abs(Y.net[i]).max() > 0][len(Y.net) // 3]
                    t = int(abs(Y.net[j]).argmax())
                    Z = np.linalg.svd(G)[2][np.linalg.matrix_rank(G, 1e-6):].T        # motions geometry allows
                    seen = {}
                    base = abs(N @ Z).max()
                    for e in 10.**np.arange(-14, 0):
                        A = N.copy()
                        A[k[j], t] += e * Y.net[j, t]
                        seen['%.0e' % e] = [float(abs(A @ Z).max()), bool((abs(A @ Z) > E @ abs(Z)).any()), bool(abs(A @ Z).max() > 10 * base)]
                    o['plant ' + nm] = dict(base=float(base), bound=float((E @ abs(Z)).max()), marked=bool((abs(N @ Z) > E @ abs(Z)).any()), size=float(abs(Y.net[j, t])), seen=seen)
        o['geometry'] = G.tolist()
    finally:
        guard.ask = keep
    return o


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for a in sys.argv[2:]:
        k, q, *z = a.split(',')
        t = time.time()
        try:
            if k == 'solve':
                old(z[0] == '0')
                o = codes3.solve(q + '~1.0~' + (z[1] if len(z) > 1 else '0'))
                o['new'] = z[0] == '1'
            else:
                o = net(q, k == 'plant')
                print({x: y for x, y in o.items() if x != 'geometry'}, flush=True)
        except Exception as x:
            traceback.print_exc()
            o = dict(scene=q, fail='%s: %s' % (type(x).__name__, x))
        o['seconds'] = time.time() - t
        json.dump(o, open('%s/%s.json' % (sys.argv[1], a.replace(',', '_')), 'w'), default=str)
        print(a, '%.0f s' % o['seconds'], flush=True)

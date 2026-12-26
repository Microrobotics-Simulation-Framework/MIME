"""plant.py OUT SEED FAM I G: errors planted into the check's own work, one at a time: does the check itself say so, does a verdict change, and do three identities it does not use see it?
volumes: the volume of a room is the same along the three axes. whole: a room without vessel wall takes in nothing when all bodies move as one. sum: over all rooms a body that touches nothing asks for nothing"""
import json, os, sys, warnings
import numpy as np
import build, rooms
from one import make
warnings.simplefilter('ignore')


def read(R, vol):
    """verdicts and identities of a finished check"""
    g = R.g
    N, E, bad, _ = R.judge()
    M = np.zeros((6 * g.nb, 6))
    for j, b in enumerate(g.bodies):
        d = b.centre - g.bodies[0].centre
        M[6 * j:6 * j + 6] = np.block([[np.eye(3), np.array([np.cross(e, d) for e in np.eye(3)]).T], [np.zeros((3, 3)), np.eye(3)]])
    n, e, b, _ = R.judge(M)
    inner = [r for r in range(R.nr) if -1 not in R.near[r]]
    return dict(bad=bad.any(0).tolist(), whole=bool(b[inner].any()), whole_size=float(abs(n[inner]).max()) if inner else 0, vol=float((np.ptp(vol, axis=0) / vol.max(0)).max()))


if __name__ == '__main__':
    out, seed, fam, i, g = sys.argv[1:]
    os.makedirs(out, exist_ok=True)
    c = build.draw(int(seed), int(i), fam, float(g))
    keep = {}
    sums, label, one = rooms.Axis.sums, rooms.Axis.label, rooms.Axis.piece
    vols = []

    def s2(s, *a, **k):
        r = sums(s, *a, **k)
        vols.append((s.k, s.vol[:s.nr].copy()))
        return r
    rooms.Axis.sums = s2
    o = dict(scene=c['name'], g=float(g), plants={})

    def run(nm):
        vols.clear()
        try:
            R = rooms.Rooms(*make(c))
            v = np.zeros((3, R.nr))
            for (k, x), to in zip(vols, R.maps):
                v[k, to] = x
            q = read(R, v)
            q['nr'] = R.nr
        except ArithmeticError as x:
            q = dict(loud=str(x)[:120])
        o['plants'][nm] = q
        b = o['plants']['none'].get('bad')
        q['verdict_changed'] = 'bad' in q and q['bad'] != b
        print(nm, {k: v for k, v in q.items() if k != 'bad'}, flush=True)
        json.dump(o, open('%s/plant_%s.json' % (out, c['name']), 'w'))
        return R if 'bad' in q else None
    R = run('none')
    # which room is the small one, and its largest piece
    small = min(range(R.nr), key=lambda r: R.vol[r])
    for axis in (0, 1):
        for what in ('join', 'move', 'drop'):
            def l2(s):
                r = label(s)
                if s.k == axis and s.nr > 1:
                    n = np.bincount(s.room[s.room < s.nr])
                    a = int(n.argmin())
                    j = np.flatnonzero(s.room == a)
                    if what == 'join':                              # a wrong contact between two pieces: the rooms become one
                        s.f.join(int(j[0]), int(np.flatnonzero(s.room == (a + 1) % s.nr)[0]))
                        rooms.Axis.label = label
                        r = label(s)
                        rooms.Axis.label = l2
                    elif what == 'move':                            # one piece carries the wrong room's name
                        s.room[j[len(j) // 2]] = (a + 1) % s.nr
                    else:                                           # one piece is lost to no room
                        s.f.new(1)
                        s.room = np.append(s.room, s.all)
                        s.room[j[len(j) // 2]] = s.all
                        s.all += 1
                return r
            rooms.Axis.label = l2
            run('%s axis %d' % (what, axis))
            rooms.Axis.label = label
    # one number of the finished sums wrong by a share
    for e in (1e-2, 1e-6):
        def s3(s, *a, **k):
            N, A, E = s2(s, *a, **k)
            if s.k == 0:
                t = np.unravel_index(abs(N).argmax(), N.shape)
                N[t] *= 1 + e
            return N, A, E
        rooms.Axis.sums = s3
        run('number %.0e' % e)

        def s4(s, *a, **k):
            N, A, E = s2(s, *a, **k)
            if s.k == 0:
                N[np.unravel_index(abs(N).argmax(), N.shape)] = 0
            return N, A, E
    rooms.Axis.sums = s4
    run('number lost')

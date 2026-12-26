"""one.py OUT SEED FAM I G N: a scene, its rooms and net flows by own means (at the overlap .1 when G is too small for the grid), then the check under test"""
import json, os, sys, time, traceback, warnings
import numpy as np
import build, truth
warnings.simplefilter('ignore')


def make(q):
    from parts import Body, Ellipsoid, Box, Capsule
    P = lambda p: Capsule(p[1], p[2], p[3]) if p[0] == 'cap' else (Box if p[0] == 'box' else Ellipsoid)(p[1], p[2], p[3])
    return [Body([P(p) for p in b], c, l) for b, c, l in zip(q['bodies'], q['centre'], q['length'])], P(q['vessel'])


def right(seed, fam, i, g, n):
    c = build.draw(seed, i, fam, g)
    base = fam.rstrip('+')
    clean = base != fam
    fam = base
    o = dict(name=c['name'], fam=fam + '+' * clean, g=g, clean=clean)
    t = time.process_time()
    twin = build.draw(seed, i, fam, -.3 if fam == 'big' else -.15, .15)
    T, T2 = truth.rooms(twin, n), truth.rooms(twin, n, seed=1)
    o['own_seconds'] = time.process_time() - t
    o['sealed'] = [z['sealed'] for z in T]
    if fam not in ('shaft', 'rod'):
        o['sealed_ok'] = all(o['sealed'])
    N = np.array([z['net'] for z in T])
    S = np.array([z['size'] for z in T])
    if all(z['sealed'] for z in T2):
        N2 = np.array([z['net'] for z in T2])
        N, N2 = .5 * (N + N2), abs(N - N2)
    else:
        N2 = abs(N)
    if c['way'] is not None:                                        # a way out through the opening, segment by segment, by exact clipping
        o['way_free'] = truth.wet_path(c, c['way'])
        o['way_shut'] = truth.wet_path(twin, c['way'])              # control: the same way in the closed scene must be barred
    if fam not in ('shaft', 'rod'):                                 # control: a wide opening must be seen by the flood
        w = truth.rooms(build.draw(seed, i, fam, .25, .15), n // 2)
        o['wide_open'] = not all(z['sealed'] for z in w)
    o['near'] = [sorted(z['near']) for z in T]
    if fam in ('shaft', 'rod'):
        for z in T:
            z['sealed'] = True
    if g > 0:                                                       # the opening joins the rooms it lies between
        if base == 'slit':
            N, S, N2 = N.sum(0)[None], S.sum(0)[None], N2.sum(0)[None]
        elif not c['through'] or base == 'big':
            N, S, N2 = N[:0], S[:0], N2[:0]
    (A1, S1), (A2, _) = truth.total(c), truth.total(c, seed=1)      # all wet walls of the scene as given
    o['all'], o['all_err'], o['all_size'] = (.5 * (A1 + A2)).ravel().tolist(), abs(A1 - A2).ravel().tolist(), S1.ravel().tolist()
    o['nr'] = {'big': 2, 'slit': 3, 'shaft': 1, 'rod': 1}.get(fam, 2) - (g > 0 and fam not in ('shaft', 'rod'))
    o['net_err'] = N2.reshape(len(N), 6 * T[0]['net'].shape[0]).tolist()
    o['net'], o['size'] = N.reshape(len(N), 6 * T[0]['net'].shape[0]).tolist(), S.reshape(len(N), 6 * T[0]['net'].shape[0]).tolist()
    return c, o


if __name__ == '__main__':
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    import rooms
    for a in sys.argv[2:]:
        seed, fam, i, g, n = a.split(',')
        c, o = right(int(seed), fam, int(i), float(g), int(n))
        t = time.process_time()
        try:
            R = rooms.Rooms(*make(c))
            N, E, bad, mark = R.judge()
            o.update(t_nr=R.nr, t_net=N.tolist(), t_err=E.tolist(), t_bad=bad.any(0).tolist(), t_mark=mark.any(0).tolist(), t_near=[sorted(x) for x in R.near], t_free=int(R.free().shape[1]), t_vol=R.vol.tolist())
            try:
                R.refuse()
                o['text'] = ''
            except rooms.ImpossibleMotion as x:
                o['text'] = str(x)
            nb = len(c['bodies'])                                   # all bodies as one: a move and a turn about one point, exact and in single precision
            M = np.zeros((6 * nb, 6))
            r = np.random.default_rng(int(i))
            for j in range(nb):
                M[6 * j:6 * j + 3, :3], M[6 * j + 3:6 * j + 6, 3:] = np.eye(3), np.eye(3)
                d = c['centre'][j] - c['centre'][0]
                M[6 * j:6 * j + 3, 3:] = np.array([np.cross(e, d) for e in np.eye(3)]).T
            M = M @ np.linalg.qr(r.standard_normal((6, 6)))[0]
            for nm, X in (('together', M), ('together32', M.astype(np.float32).astype(float))):
                n_, e_, b_, k_ = R.judge(X)
                o[nm] = [b_.any(0).tolist(), float(abs(n_).max()), float(e_.max())]
        except Exception as x:
            traceback.print_exc()
            o['fail'] = '%s: %s' % (type(x).__name__, x)
        o['seconds'] = time.process_time() - t
        json.dump(o, open('%s/%s_%s_%s_%s.json' % (out, seed, fam, i, g), 'w'))
        lim = lambda n_, s_, e_: abs(np.array(n_)) > 1e-3 * np.array(s_) + 5 * np.array(e_)
        al = lim(o['all'], o['all_size'], o['all_err'])
        inn = lim(o['net'], o['size'], o['net_err']).any(0) if len(o['net']) and len(o['net'][0]) == len(al) else np.zeros(len(al), bool)
        o['own_in'], o['own_all'] = inn.tolist(), al.tolist()
        json.dump(o, open('%s/%s_%s_%s_%s.json' % (out, seed, fam, i, g), 'w'))
        b = np.array(o.get('t_bad', np.zeros(len(al), bool)))
        big = np.abs(o['t_net']).max(0) if 't_net' in o else np.zeros(len(al))
        print(o['name'], 'g %.1e' % float(g), 'sealed', o['sealed'], 'way', o.get('way_free'), o.get('way_shut'), 'wide', o.get('wide_open'), 'rooms', o['nr'], o.get('t_nr'), 'asked', len(al), 'impossible', int((inn | al).sum()), 'refused', int(b.sum()), 'LET THROUGH', np.flatnonzero((inn | al) & ~b).tolist(), 'only tool', [(int(k), '%.0e' % big[k]) for k in np.flatnonzero(b & ~(inn | al))], 'near', o['near'], o.get('t_near'), 'together', o.get('together'), 'marks', sum(o.get('t_mark', [])), o.get('fail', ''), 'own %.0f s tool %.0f s' % (o['own_seconds'], o['seconds']), flush=True)

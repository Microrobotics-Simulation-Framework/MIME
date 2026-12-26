"""Scenes, points and sums a quarter cell: the same for every code."""
import numpy as np
import gen, iface
from iface import *
SEED = 402619573; SEED2 = 77120394; SEED3 = 915520263        # second: names ending in x; third: in y
NUM = dict(films=22, slots=24, edges=14, thin=18, closing=10, births=8, rotor=10, posts=8, many=20)
SHORT = {g[:2]: g for g in gen.GROUP}
lg = gen.lg


def tight(k, seed=SEED):
    """narrow gaps: comb close over a floor, block in a pocket, slit between two posts, two plates face to face"""
    for tr in range(300):
        r = np.random.default_rng([seed, 99, k, tr]); j = k % 4; w = gen.room(); g = lg(r, 1e-3, 1e-2); pr = []
        try:
            if j == 0: S = [gen.bring(w, [], comb((4.5, 3.), int(r.integers(2, 5)), r.uniform(.05, .3), lg(r, 3e-3, 5e-2), r.uniform(.5, 1.2), .3), (0, -1), g)]
            elif j == 1:
                a = r.uniform(.3, .9); t = r.uniform(.1, .3); L = r.uniform(.8, 1.4); c = cup((4.5, 3.), a + 2 * t, L, t, 0., 0); d = r.uniform(.1, .6) * (L - t); S = [c, box((4.5 + r.uniform(-.3, .3) * g, 3. + L / 2 - d + .7), a - 2 * g, 1.4, 0., 1)]
            elif j == 2:
                x = r.uniform(4., 5.); y = r.uniform(1.8, 3.8); t = lg(r, .05, .5); pr = [[x + t / 2, y + g / 2]]; w = ledges(9., 6., [(x, x + t, y, 'low'), (x, x + t, 6. - y - g, 'up')], [LEFT(6.), RIGHT(9., 6.)]); S = [gen.bring(w, [], gen.blunt(r, 0, (1.7, y), (.5, .9)), (1, 0), r.uniform(.2, .8))]
            else: L = r.uniform(.8, 2.2); a = r.uniform(.05, .5); b = r.uniform(.05, .5); S = [box((4.5, 3.), L, a, 0., 0), box((4.5 + r.uniform(-.5, .5) * L, 3. + a / 2 + b / 2 + g), L * r.uniform(.5, 1.2), b, 0., 1)]
            sc = scene('tir%02d' % k, 'tight', w, S, probe=pr)
        except (ValueError, IndexError): continue
        if r.random() < .5: sc = turned(sc, float(r.uniform(-.7, .7)))
        bad, G = check(sc, (0.,), 5e-4)
        if not bad: return dict(sc, least=float(min(G)), tries=tr, off=r.uniform(0, 1, 2).tolist())
    raise RuntimeError('no scene')


SEED4 = 825675440                                                 # names ending in w: set from the card's commit


def get(name):
    """a last letter i or s moves the lattice: i = as many mouths of films as can be in the flat middle half of a cell, both ways; s = the mouth of the thinnest film on two cell lines"""
    if name[-1] in 'is':
        sc = get(name[:-1]); return dict(sc, name=name, off=shift(sc, name[-1]))
    seed = dict(x=SEED2, y=SEED3, w=SEED4).get(name[-1], SEED); k = int(name[3:5]); return dict(tight(k, seed) if name[:2] == 'ti' else gen.one(seed, SHORT[name[:2]], k, name[2] == 'm'), name=name)


def mouths(sc, most=.05):
    """corners with a gap under `most` beside them: place and gap"""
    import zpot, zpot_space as pot
    b = bare(sc); S = placed(b, pose(b, 0.)); C = np.vstack([pot.Geo(b, q, S, 1.).corn for q, _ in zpot.alive_bits(b)]); C = C[C[:, 2] < most]; return C[np.argsort(C[:, 2], kind='stable')]


def shift(sc, kind):
    C = mouths(sc)
    if kind == 's': return (C[0, :2] % 1).tolist()
    g = (np.arange(40) + .5) / 40; O = np.stack(np.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2); d = np.abs((C[None, :, :2] - O[:, None]) % 1 - .5).max(-1); n = (d < .24).sum(1); m = np.where(n == n.max(), -np.where(d < .24, d, 0).max(1), -9.); return O[int(np.argmax(m))].tolist()


NUM2 = dict(films=20, slots=24, edges=8, thin=10, closing=10, births=8, rotor=8, posts=8, many=12)
def names2(): return ['%sr%02dx' % (g[:2], k) for g, n in NUM2.items() for k in range(n)] + ['tir%02dx' % k for k in range(24)]


def names3(): return ['tir%02dy' % k for k in range(28)] + ['slr%02dy' % k for k in range(6)] + ['fir%02dy' % k for k in range(6)]


def names(): return ['%sr%02d' % (g[:2], k) for g, n in NUM.items() for k in range(n)] + ['tir%02d' % k for k in range(16)]


def bare(sc): return dict({k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}, name='', group='', travel=0., probe=[])


def film(sc, S):
    """points in the middle of every gap under 0.3, at its narrowest place and beside it"""
    o = []; R = sides(sc['wall']['rooms'])
    for i, s in enumerate(S):
        A = [np.concatenate([a + (b - a) * np.linspace(0, 1, 41)[:, None] for a, b in zip(p, np.roll(p, -1, 0))]) for p in map(np.asarray, _outline(s, 720 if s['disc'] else 0))]
        for T in [R] + [sides(_outline(q, 720)) for q in S[:i]]:
            for a in A:
                d = segd(a, *T).min(1); m = d.min()
                if m > .3: continue
                near = np.flatnonzero(d < 1.3 * m)
                for k in dict.fromkeys([int(np.argmin(d)), int(near[len(near) // 3]), int(near[2 * len(near) // 3])]):
                    j = int(np.argmin(segd(a[k:k + 1], *T)[0])); u, v = T[0][j], T[1][j]; z = np.clip((a[k] - u) @ (v - u) / max((v - u) @ (v - u), 1e-300), 0, 1); o.append(.5 * (a[k] + u + z * (v - u)))
    o = np.array(o + [list(p) for p in sc['probe']], float).reshape(-1, 2); return o[influid(sc, S, o)] if len(o) else o


from iface import _outline


def grid(sc, S=None):
    """16 x 16 midpoints a unit cell of the lattice (corner at off), in the room, and in fluid if S is given; index of the quarter cell of each"""
    H = np.array(sc['wall']['hull']); off = np.array(sc['off']); a = np.floor(H.min(0) - off).astype(int); b = np.ceil(H.max(0) - off).astype(int); x = [np.arange(a[d] * 16, b[d] * 16) for d in (0, 1)]
    q = np.stack(np.meshgrid(*x, indexing='ij'), -1).reshape(-1, 2); X = off + (q + .5) / 16; m = influid(sc, S if S is not None else [], X); return X[m], q[m] // 4


def places(sc): S = placed(sc, pose(sc, 0.)); X, q = grid(sc, S); F = film(sc, S); return np.concatenate([X, F]), q


class Sum:
    """sums over the grid points of a quarter cell"""
    def __init__(s, q): s.key, s.ix = np.unique(q, axis=0, return_inverse=True); s.ix = s.ix.ravel(); s.n = np.bincount(s.ix)
    def __call__(s, v):
        """(columns, points, ..) -> (columns, quarter cells, ..)"""
        o = np.zeros((len(s.key),) + (v.shape[0],) + v.shape[2:]); np.add.at(o, s.ix, np.moveaxis(v, 0, 1)); return np.moveaxis(o, 0, 1)
    def sq(s, d): return s((d ** 2).sum(-1))


def reaches(S, nb):
    o = []
    for b in range(nb):
        q = next(z for z in S if z['body'] == b); c = np.array(q['ref']); o.append(np.hypot(*(np.array(q['disc'][:2]) - c)) + q['disc'][2] if q['disc'] else max(np.hypot(*(np.array(p) - c).T).max() for p in q['conv']))
    return np.array(o)


def when(sc):
    """middle time step of a path, number of steps, every how many the flow is read"""
    dt, N = gen.steps(sc)[1]; return dt, N, max(1, N // 6)


def path_sums(sc, u, t, X, q, sq=False):
    """u (times, points, 2) summed over points in fluid at each time"""
    o = []
    for v, z in zip(u, t):
        m = influid(sc, placed(sc, pose(sc, z)), X); s = Sum(q[m]); w = np.nan_to_num(v[m]); o.append((s.key, s.n, s(w[None])[0], s.sq(w[None])[0]))
    return o


def pack(o): return {'%s%d' % (a, i): v for i, r in enumerate(o) for a, v in zip(('key', 'n', 'sum', 'sq'), r)}


def store(f, **k): import os; os.makedirs('out', exist_ok=True); np.savez_compressed('out/' + f, **{a: np.asarray(b, np.float32) if np.asarray(b).dtype == float and np.asarray(b).size > 400 else b for a, b in k.items()})

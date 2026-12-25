"""rooms.py: rooms with thin layers of cells. Names:
flat: floor e under a plane. film: floor e under a plane and the flat lower face of a box e over one, m cells between ('m'). box: the flat top of a box e under a plane, the layer ends at the box's edges (n cells wide), floor in general position.
cap: the top of a large ball (radius 'R') e under a plane, instead of the floor. rand: floor and all sides at random offsets (seed e). ball: small ball at a random place (seed e), floor general.
L levels: a region of half the width round the centre (or 'c' shifted by one cell), lower part of the room."""
import numpy as np, fd, bx, lf
from core import gauss

class Room:
    def __init__(s, kind, n, e, par=0, nz=2, L=0, m=1, R=1e4, side=.2, reg=None, mass=0., ng=4, lens=1.):
        s.r, s.L, s.h0, s.tie, s.chain, s.mass = 100., L, 1., 'as is', False, mass
        lay = e > 0; C0 = [n / 2 + .13, n / 2 - .21, 1e4]; body = None; lo = np.array([side, side, -e]); hi = np.array([n - side, n - side, nz - .3]); a0 = 1.
        if kind == 'rand': g = np.random.default_rng(int(e)); lo, hi = g.random(3) * .98 + .01, np.array([n, n, nz]) - g.random(3) * .98 - .01; lay = False
        if kind == 'ball': g = np.random.default_rng(int(e)); a0 = 1.2; C0 = (np.array([n, n, nz]) / 2 + g.random(3) * .5).tolist(); lo = np.array([.31, .23, .12]); hi = np.array([n, n, nz]) - .17; lay = False
        if kind == 'film': body = [n * .5 - .3 * n, n * .5 - .3 * n + .07, m + e, n * .5 + .3 * n, n * .5 + .3 * n - .04, m + 1.4]; hi[2] = m + 2.7; nz = m + 3
        if kind == 'box': body = [1.3, 1.4, -1.6, n + .7, n + .6, -e]; lo[2] = -2.7; hi[:2] += 2; n = n + 2; lay = True
        if kind == 'cap': a0 = R; C0 = [n / 2 + .13, n / 2 - .21, -e - R]; lo[2] = -30.
        z0 = -3 if kind == 'box' else -(1 if lay else 0); z0 -= par if kind == 'box' or lay else 1 - par       # p0: the cells next to the plane on both sides share a parent
        if kind == 'cap': z0 = -3 - par
        if kind in ('rand', 'ball'): z0 = 0
        s.org = np.array([0., 0., float(z0)]); s.o, s.n = [np.zeros(3, np.int64)], [np.array([n, n, nz - z0], np.int64)]
        for k in range(1, L + 1):
            q0, w = s.o[-1], s.n[-1]; c = np.array([n / 2, n / 2]) if reg is None else np.array(reg); hp = 1 / 2.**(k - 1); hw = n / 2.**k / 2
            p0 = np.array([np.floor((c[0] - hw) / hp), np.floor((c[1] - hw) / hp), q0[2]]).astype(int); p1 = np.array([np.ceil((c[0] + hw) / hp), np.ceil((c[1] + hw) / hp), np.ceil((1. / 2**(k - 1) - z0) / hp)]).astype(int)
            p0 = np.maximum(p0, q0); p1 = np.minimum(p1, q0 + w); s.o.append(2 * p0); s.n.append(2 * (p1 - p0))
        s.C = np.array([C0, [0., 0., 0.]]); s.R = np.concatenate([[a0, 0.], lo, hi] + ([body] if body else [])).astype(float)
        if body: s.C[0] = (np.array(body[:3]) + np.array(body[3:])) / 2
        s.lk = np.full(L + 1, 1.); s.sh = [tuple(int(x) for x in 2 * q + 3) for q in s.n]; s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in s.sh])
        gx, gw = gauss(ng); fx, fw = gauss(4); d = np.array([0., 0., 1.]); s.leaf, s.nleaf, pv, on, ge, s.e0 = [], [], [], [], [], 0.
        for K in range(L + 1):
            I = np.argwhere(np.ones(tuple(s.n[K]), bool)) + s.o[K]
            if K < L: p = 2 * I; I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            nc = len(I); o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
            fd.asm(I.astype(np.int64), 0, 1. / 2**K, s.org, s.C, s.R, d, s.lk[:1], gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
            v = o[6] > 0; s.leaf += [(K, tuple(x)) for x in I[v]]; s.nleaf.append(int(v.sum())); pv.append(o[7][v]); on.append(o[4][v].ravel()); ge.append(o[3][v].ravel()); s.e0 += float(o[5][v].sum())
        s.piv = np.concatenate(pv); s.nrow = 4 * len(s.leaf); s.one = np.concatenate(on); s.one /= np.linalg.norm(s.one); s.ge = s.proj(np.concatenate(ge))
        s.plane = -1 if lay else 0
    def proj(s, p): return p - s.one * (s.one @ p)

def system(S):
    d = np.array([0., 0., 1.]); return bx.BLeaf(S, d, lf.Leaf(S, d), 'box', 'parts', 'block')

def parse(c):
    """kind:n:e[:p1][:nz3][:L1][:m2][:R30][:r1.5,2][:M1e3]; M: density over the time step"""
    q = c.split(':'); kw = dict(kind=q[0], n=int(q[1]), e=float(q[2]))
    for o in q[3:]:
        if o[:2] == 'nz': kw['nz'] = int(o[2:])
        elif o[0] == 'p': kw['par'] = int(o[1:])
        elif o[0] == 'L': kw['L'] = int(o[1:])
        elif o[0] == 'M': kw['mass'] = float(o[1:])
        elif o[0] == 'm': kw['m'] = int(o[1:])
        elif o[0] == 'R': kw['R'] = float(o[1:])
        elif o[0] == 'r': kw['reg'] = [float(x) for x in o[1:].split(',')]
    return kw

class Rig(Room):
    """the scenes of rigs.py: a ball over a flat floor (or in a tube), graded; name as there, e.g. flat:.1:1e-4:A, with :M1e3 for the inertia"""
    def __init__(s, name, ng=4):
        import rigs
        q = [o for o in name.split(':') if o[0] != 'M']; s.mass = sum(float(o[1:]) for o in name.split(':') if o[0] == 'M')
        g = rigs.scene(**rigs.parse(':'.join(q))); s.r, s.L, s.h0, s.org = 100., g['L'], g['h'], np.array(g['org'], float); s.o, s.n = [np.array(o, np.int64) for o, _ in g['boxes']], [np.array(n, np.int64) for _, n in g['boxes']]
        t = g['tube']; s.C = np.array([g['c'], [0., t[0], t[1]] if t else [0., 0., 0.]]); s.R = np.concatenate([[g['a'], t[2] if t else 0.], g['lo'], g['hi']]).astype(float)
        s.lk = np.full(s.L + 1, s.h0); s.sh = [tuple(int(x) for x in 2 * n + 3) for n in s.n]; s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in s.sh]); gx, gw = gauss(ng); fx, fw = gauss(4); d = np.array([0., 0., 1.])
        s.leaf, s.nleaf, s.e0, ge, ce, pv = [], [], 0., [], [], []; s.tie, s.chain = g['tie'], g['chain']
        for K in range(s.L + 1):
            h = s.h0 / 2**K; I = np.argwhere(np.ones(tuple(s.n[K]), bool)) + s.o[K]; lo = s.org + h * I; far = np.maximum(abs(lo - s.C[0]), abs(lo + h - s.C[0])); I = I[np.linalg.norm(far, axis=1) > g['a']]
            if K < s.L: p = 2 * I; I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            cnt = 0
            for J in np.array_split(I, max(1, len(I) // 300)):
                nc = len(J)
                if nc == 0: continue
                o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
                fd.asm(J.astype(np.int64), 0, h, s.org, s.C, s.R, d, s.lk[:1], gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o); v = o[6] > 0; cnt += int(v.sum()); s.leaf += [(K, tuple(x)) for x in J[v]]; ge.append(o[3][v].ravel()); ce.append(o[4][v].ravel()); pv.append(o[7][v]); s.e0 += float(o[5][v].sum())
            s.nleaf.append(cnt)
        s.piv = np.concatenate(pv); s.nrow = 4 * len(s.leaf); s.one = np.concatenate(ce); s.one /= np.linalg.norm(s.one); s.ge = s.proj(np.concatenate(ge))

def make(case): return Rig(case[2:]) if case[:2] == 'R/' else Room(**parse(case))

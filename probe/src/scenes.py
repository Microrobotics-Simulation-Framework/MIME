"""scenes.py: rooms with bodies for the first 3-D code: a ball, a capsule along x or a box near the floor; a slab with one or two square channels. And every case by name (with dcases.py): R<i> fresh placements (kind by i mod 3: two spheres, capsule, box), H... channels, L<i> walls a little off a lattice plane, N<i> births."""
import os, re, numpy as np
import fd
from core import gauss
LO, HI = np.array([-2.6, -2.4, -2.7]), np.array([2.7, 2.6, 2.3])

class Room:
    """light.Light's interface. boxes: (first cell, cells) a level, both in the level's own cells from org; R as core.cell_quad reads it"""
    def __init__(s, org, h, boxes, C, R, C1=None, r=100., ng=4):
        s.r, s.L, s.h0, s.org = r, len(boxes) - 1, float(h), np.array(org, float); s.o, s.n = [np.array(o, np.int64) for o, _ in boxes], [np.array(n, np.int64) for _, n in boxes]; s.C = np.array([C, C1 or [0., 0, 0]], float); s.R = np.asarray(R, float); s.lk = np.full(s.L + 1, s.h0); s.sh = [tuple(int(x) for x in 2 * n + 3) for n in s.n]; s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in s.sh])
        s.tie, s.chain = 'as is', False; gx, gw = gauss(ng); fx, fw = gauss(4); d = np.array([0., 0., 1.]); s.leaf, s.nleaf, s.e0, ge, ce, pv = [], [], 0., [], [], []
        for K in range(s.L + 1):
            hK = s.h0 / 2**K; I = np.argwhere(np.ones(tuple(s.n[K]), bool)) + s.o[K]; lo = s.org + hK * I; I = I[((lo < s.R[5:8]) & (lo + hK > s.R[2:5])).all(1)]
            if K < s.L: p = 2 * I; I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            cnt = 0
            for J in np.array_split(I, max(1, len(I) // 300)):
                nc = len(J)
                if nc == 0: continue
                o = [np.empty((nc, 81, 81)), np.empty((nc, 4, 81)), np.empty((nc, 81)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]; fd.asm(J.astype(np.int64), 0, hK, s.org, s.C, s.R, d.copy(), s.lk[:1], gx, gw, fx, fw, np.ones((nc, 1, 27)), 0, *o)
                v = o[6] > 0; cnt += int(v.sum()); s.leaf += [(K, tuple(x)) for x in J[v]]; ge.append(o[3][v].ravel()); ce.append(o[4][v].ravel()); pv.append(o[7][v]); s.e0 += o[5][v].sum()
            s.nleaf.append(cnt)
        s.piv = np.concatenate(pv); s.nrow = 4 * len(s.leaf); s.one = np.concatenate(ce); s.one /= np.linalg.norm(s.one); s.ge = s.proj(np.concatenate(ge)); s.e0 = float(s.e0)
    def proj(s, p): return p - s.one * (s.one @ p)

def nested(org, h, n0, mid, L, m=3.):
    """boxes round mid, half width m h / 2^k on level k, kept a cell inside the one before unless at the lattice's end"""
    B = [(np.zeros(3, int), np.array(n0, int))]; end = np.array(n0, int)
    for k in range(1, L + 1):
        hp = h / 2**(k - 1); hw = m * h / 2**k; q0, w = B[-1]; q1 = q0 + w; p0 = np.floor((mid - hw - org) / hp).astype(int); p1 = np.ceil((mid + hw - org) / hp).astype(int)
        p0 = np.where(q0 == 0, np.maximum(p0, 0), np.maximum(p0, q0 + 1)); p1 = np.where(q1 == end * 2**(k - 1), np.minimum(p1, q1), np.minimum(p1, q1 - 1)); B.append((2 * p0, 2 * (p1 - p0)))
    return B

def room(kind, gap, shift, at, L, dl=None, h=1.):
    """body `gap` above the floor z = 0 of a room about 6 wide; lattice lines moved by `shift`; dl: the floor lies dl above a lattice plane (a whole layer of slivers)"""
    hi = np.array([6.3, 6.1, 5.9]); c = np.array([2.9 + .4 * at[0], 2.8 + .4 * at[1], 0.]); org = -np.array(shift, float)
    if dl is not None: org[2] = -(1. - dl) * h
    if kind == 'ball': a = 1.5; c[2] = gap + a; R = [a, 0., 0, 0, 0, *hi]
    elif kind == 'capsule': a = .9; c[2] = gap + a; R = [a, 0., 0, 0, 0, *hi, .8, 0.]
    elif kind == 'box': w = np.array([1.35, 1.1, .8]); a = 1.35; c[2] = gap + w[2]; R = [a, 0., 0, 0, 0, *hi, *(c - w), *(c + w)]
    n0 = np.ceil((hi - org) / h - 1e-12).astype(int); return dict(org=org, h=h, boxes=nested(org, h, n0, np.array([c[0], c[1], gap / 2]), L), C=c, R=np.array(R, float))

def channel(w, kind='u', place='m', w2=None, T=.7):
    """a slab |x| < T across a room, with one square channel of width w (m: inside a face, e: over a face's edge, v: over a lattice vertex, f: just inside a face's corner), and a second of width w2"""
    a = dict(m=.1, e=.1, v=-.4 * w, f=.02 * w)[place]; b = -.4 * w if place == 'e' else a
    S = [((-T, -9, -9), (T, a, 9))] if w2 is None else [((-T, -9, -9), (T, -1.9, 9)), ((-T, -1.9 + w2, -9), (T, a, 9)), ((-T, -1.9, -9), (T, -1.9 + w2, .2)), ((-T, -1.9, .2 + w2), (T, -1.9 + w2, 9))]; S += [((-T, a + w, -9), (T, 9, 9)), ((-T, a, -9), (T, a + w, b)), ((-T, a, b + w), (T, a + w, 9))]
    B = [((0, 0, 0), (6, 6, 6))] + dict(u=[], h=[((6, 2, 2), (6, 8, 8))], r=[((2, 2, 2), (8, 8, 8))], t=[((2, 2, 2), (8, 8, 8)), ((8, 8, 8), (8, 8, 8))])[kind]
    return dict(org=np.full(3, -3.), h=1., boxes=B, C=np.zeros(3), R=np.concatenate([[1., 0.], LO, HI, np.array(S, float).ravel()]))

SEED = int(os.environ.get('SEED', '0')); GAPS = (.3, .1, .03, .01, .003); W = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
def fresh(k):
    """a case of the fresh families: dict(scene=...) or dict(sphere=(off, d, ecc, L)), with mass"""
    fam, i = k[0], int(k[1:]); g = np.random.default_rng((SEED, dict(R=11, L=12, N=13, H=14)[fam], i))
    if fam == 'R':
        gap = GAPS[i // 3 % 5]; L = 3 + i // 15 % 4; m = (0., 100.)[i // 60 % 2]; kind = ('sphere', 'capsule', 'box')[i % 3]
        if kind == 'sphere':
            while True:
                o = g.random(3) - .5; d = g.standard_normal(3); d /= np.linalg.norm(d)
                if abs(o).max() < .999: return dict(sphere=(o, d, 4 - gap, L), mass=m, kind=kind, gap=gap, L=L)
        return dict(scene=room(kind, gap, .02 + .96 * g.random(3), g.random(2), L), mass=m, kind=kind, gap=gap, L=L)
    if fam == 'L':                                                              # layers: wall 0.3 to 1e-9 of a cell off the plane
        dl = 10.**-(1 + i % 9) if i < 9 else 10.**-(2 + i % 6); kind = ('ball', 'capsule', 'box')[i % 3]; return dict(scene=room(kind, .1, .02 + .96 * g.random(3), g.random(2), 2 if i < 9 else 3, dl), mass=0., kind='layer ' + kind, gap=.1, L=2 if i < 9 else 3, depth=dl)
    if fam == 'N':                                                              # births: the body's lowest point, edge or side just passes a lattice plane, line or vertex
        dl = 10.**-(2 + (i * 11 // 20)); kind = ('ball', 'capsule', 'box')[i % 3]; q = room(kind, .1, .02 + .96 * g.random(3), g.random(2), 3); c, R, o = q['C'], q['R'], q['org']
        # a leaf's sliver between a room's side walls and a lattice vertex, edge or plane: the walls x = hi, y = hi pass a line by dl
        n = 1 + i % 3; hi = R[5:8].copy(); p = np.round(hi - o)
        for a in range(n): hi[a] = o[a] + p[a] + dl * (1. if a == 0 else 1.7)
        R[5:8] = hi; n0 = np.ceil((hi - o) - 1e-14).astype(int); q['boxes'] = nested(o, 1., n0, np.array([c[0], c[1], .05]), 3); q['R'] = R; return dict(scene=q, mass=0., kind='birth %s, %d walls' % (kind, n), gap=.1, L=3, depth=dl)
    w = W[i % 6] * 10.**(g.random() * .5 - .25); kd = ('u', 'h')[i // 6 % 2]; pl = ('m', 'e', 'v', 'f')[int(g.integers(4))] if kd == 'u' else ('m', 'f')[int(g.integers(2))]; w2 = None if i < 24 else W[int(g.integers(6))]
    return dict(scene=channel(w, kd, 'm' if w2 else pl, w2), mass=0., kind='channel %s %s' % (kd, 'two' if w2 else pl), gap=w, L=0 if kd == 'u' else 1, channel=True, width=w)

def case(k):
    if re.fullmatch(r'[RLNH]\d+', k): return dict(fresh(k), name=k)
    if k.startswith('th:'):
        q = k.split(':'); return dict(scene=channel(float(q[1]), q[2], q[3], float(q[4]) if len(q) > 4 else None), mass=0., kind='channel', gap=float(q[1]), L=dict(u=0, h=1, r=1, t=2)[q[2]], channel=True, width=float(q[1]), name=k)
    import dcases
    if k[0] == 'W' and k[1:].isdigit():
        import rigs
        c = dcases.case(k); g = rigs.scene(**rigs.parse(c['scene'])); t = g['tube']; return dict(scene=dict(org=g['org'], h=g['h'], boxes=g['boxes'], C=g['c'], R=np.concatenate([[g['a'], t[2] if t else 0.], g['lo'], g['hi']]), C1=[0., t[0], t[1]] if t else None), mass=0., kind='wall', gap=.1, L=g['L'], depth=c['depth'], name=k)
    c = dcases.case(k); return dict(c, dcase=True, name=k)

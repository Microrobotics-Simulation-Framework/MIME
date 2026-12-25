"""gscene.py: random sets of boxes in a box: por = a pack of blocks with thin slots; net = a slab with several channels, some in one cell;
bent = two slabs whose channels are shifted, a slot between; wide = one channel, its slab a drawn number of cells thick."""
import numpy as np
import boxrig


def rig(kind, i, reg):
    r = np.random.default_rng((71931, ('por', 'net', 'bent', 'wide', 'slot', 'two').index(kind), i if isinstance(i, int) else 0))
    lu = lambda a, b: float(10**r.uniform(a, b))
    B = []
    if kind == 'por':                                               # blocks on an uneven grid, slots of every width between them; some blocks missing
        cut = []
        for d in range(3):
            c, x = [], r.uniform(-2.3, -1.2)
            while x < 2.0:
                e = min(x + r.uniform(0.5, 1.9), 2.2)
                c.append((x, e))
                x = e + (lu(-8, -1) if r.random() < 0.5 else r.uniform(0.1, 0.8))
            cut.append(c)
        for X in cut[0]:
            for Y in cut[1]:
                for Z in cut[2]:
                    if r.random() < 0.6:
                        B.append(((X[0], Y[0], Z[0]), (X[1], Y[1], Z[1])))
    T = r.uniform(0.3, 0.9)
    if kind == 'net':
        x0, y, k = r.uniform(-0.3, 0.3), -9.0, 0
        n = int(r.integers(2, 5))
        ys = np.sort(r.uniform(-1.8, 1.9, n)) if r.random() < 0.5 else np.sort(r.uniform(0.05, 0.95, n))
        for q in ys:
            w = min(lu(-9, -0.3), 0.15)
            z, h = r.uniform(-1.5, 1.0), min(lu(-3, 0), 0.9)
            if q <= y:
                q = y + 0.02
            B += [((x0 - T, y, -9), (x0 + T, q, 9)), ((x0 - T, q, -9), (x0 + T, q + w, z)), ((x0 - T, q, z + h), (x0 + T, q + w, 9))]
            y = q + w
        B.append(((x0 - T, y, -9), (x0 + T, 9, 9)))
    if kind in ('bent', 'wide'):
        w = lu(-8, -0.3)
        g = lu(-4, -0.2)
        t = 0.45
        P = [(-g / 2 - 2 * t, -g / 2), (g / 2, g / 2 + 2 * t)] if kind == 'bent' else [(-lu(-0.5, 0.35), lu(-0.5, 0.35))]
        for j, (a, b) in enumerate(P):
            y, z = r.uniform(-0.9, 0.9, 2)
            v = w if j == 0 else lu(-8, -0.3)
            B += [((a, -9, -9), (b, y, 9)), ((a, y + v, -9), (b, 9, 9)), ((a, y, -9), (b, y + v, z)), ((a, y, z + v), (b, y + v, 9))]
    if kind == 'two':                                               # two blocks with a gap, sizes in tenths, at any place; t > 0: the first block's face at the gap t finest cells under a plane
        n, t = i.split(',')
        r = np.random.default_rng((71931, 9, int(n)))
        h1, h2 = np.maximum(np.round(r.uniform(0.2, 1.1, (2, 3)), 1), 0.1)
        d, gap = int(r.integers(3)), 0.1 * int(r.integers(1, 8))
        c = r.uniform(-1.0, 1.0, 3)
        c[d] = -1.2 + r.uniform(0, 0.4)
        c2 = c + np.round(r.uniform(-0.8, 0.8, 3), 1)
        f = c[d] + h1[d]
        if float(t):
            q = 0.5**boxrig.region(reg)[0]
            m = np.ceil(f / q) * q - float(t) * q - f
            c[d] += m
            f += m
        c2[d] = f + gap + h2[d]
        B = [(tuple(c - h1), tuple(c + h1)), (tuple(c2 - h2), tuple(c2 + h2))]
    if kind == 'slot':                                              # two thick walls face to face; w the slot in coarse cells, c its middle, both given in the name
        w, c = (float(x) for x in i.split(','))
        B = [((-2.0, -9, -9), (c - w / 2, 9, 9)), ((c + w / 2, -9, -9), (2.1, 9, 9))]
        if reg.endswith('n'):                                       # the walls end inside the box: the slot opens into free fluid
            B = [((a[0], -1.6, -1.3), (b[0], 1.7, 1.4)) for a, b in B]
        reg = reg[0]
    L, R = boxrig.region(reg)
    return boxrig.BoxRig(B, L, R)


def look(dc):
    """cells wholly inside a channel or slot (dry on both sides one way, wet through another way), and layers of a cell along a lattice plane"""
    ins, lay = [], []
    for lf in dc.leaves:
        e, lo, hi = lf.l / lf.h, (lf.a - lf.x0) / lf.h > 1e-14, (lf.x0 + lf.h - lf.a - lf.l) / lf.h > 1e-14
        for d in range(3):
            if e[d] < 0.3 and lo[d] and hi[d] and any(not lo[k] and not hi[k] for k in range(3) if k != d):
                ins.append(float(e[d]))
            if e[d] < 0.02 and lo[d] != hi[d]:
                lay.append(float(e[d]))
    return dict(inside=len(ins), narrowest=min(ins, default=None), layers=len(lay), thinnest=min(lay, default=None))

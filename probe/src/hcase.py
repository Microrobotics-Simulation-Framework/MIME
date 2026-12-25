"""hcase.py: held-out cases drawn from one seed. Two spheres (radii 3 and 7) in the box [-8, 8]^3 of unit cells, graded near the gap.
p0..p59: random lattice shift and direction; gap .1 .03 .01 by levels 3..6, five of each pair.
w0..w11: direction along an axis, one wall's pole (at the gap) on a lattice plane to an offset of 0, 1e-3, 1e-6 or 1e-9 of the finest cell.
b0..b11: a piece just born: a lattice corner (b0..b5) or edge (b6..b11) lies in the fluid by 1e-3, 1e-6 or 1e-9 of its cell, the rest of that cell being solid.
s0..s7: slivers: s0..s4 the outer wall's pole past a lattice plane by 1e-2 .. 1e-10; s5 s6 an edge at 1e-8, 1e-10; s7 a corner at 1e-10. m0..m39: more corner births at 1e-6 and 1e-9."""
import re, numpy as np
SEED = 92686224479
GAP = (.1, .03, .01)
def rng(k): return np.random.default_rng([SEED, k])
def pose(g): d = g.standard_normal(3); return g.random(3), d / np.linalg.norm(d)
def boxes(off, d, ecc, L):
    """the graded regions: at level k a cube of half-width 3 / 2^k about the gap's middle, snapped outwards to the level above"""
    mid = off + (ecc + 3 + (4 - ecc) / 2) * d; o, n = [np.zeros(3, int)], [16]
    for k in range(1, L + 1):
        q = 2.**-(k - 1); lo = np.floor((mid - 3 / 2**k + 8) / q).astype(int); hi = np.ceil((mid + 3 / 2**k + 8) / q).astype(int); m = min(int((hi - lo).max()), n[-1]); lo = np.clip(lo, o[-1], o[-1] + n[-1] - m); o.append(2 * lo); n.append(2 * m)
    return o, n
def inside(o, n, L, k, x):
    """is the lattice point x (units of 2^-k from the box's corner) well inside region k and outside region k + 1"""
    a = ((x > o[k]) & (x < o[k] + n[k])).all(); b = k < L and ((2 * x >= o[k + 1] - 1) & (2 * x <= o[k + 1] + n[k + 1] + 1)).all(); return a and not b
def born(g, kind, wall, t, gap):
    while True:
        off, d = pose(g); L = int(g.integers(3, 6)); ecc = 4 - gap; k = int(g.integers(0, L + 1)); h = 2.**-k; o, n = boxes(off, d, ecc, L); c, r = (off + ecc * d, 3.) if wall == 0 else (off, 7.); s = 1 if wall == 0 else -1; best = None
        for _ in range(4000):
            v = g.standard_normal(3); v /= np.linalg.norm(v)
            if k: v = (d if wall else d) + 2.**-k * 1.2 * v; v /= np.linalg.norm(v)
            x = np.rint((c + r * v + 8) / h); a = int(g.integers(3))
            if not inside(o, n, L, k, x): continue
            X = -8 + h * x; w = X - c
            if kind == 'edge':
                f = (c[a] + 8) / h
                if not .25 < f % 1 < .75 or abs(w[a]) > h: continue
                w[a] = 0
            q = np.linalg.norm(w)
            if abs(q - r) < .25 * h and (abs(w / q) > .15).sum() == (3 if kind == 'corner' else 2): best = (off + (q - r - s * t * h) * w / q, X, w / q, k); break
        if best is None: continue
        of = best[0]; o2, n2 = boxes(of, d, ecc, L)
        if n2 == n and all((p == q).all() for p, q in zip(o, o2)) and (of > -.99).all() and (of < .99).all(): return dict(off=of, d=d, ecc=ecc, L=L, note=[kind, ('body', 'cavity')[wall], k, t])
def case(c):
    m = re.fullmatch(r'([pwbsm])(\d+)', c); f, i = m[1], int(m[2]); g = rng(dict(p=0, w=1000, b=2000, s=3000, m=4000)[f] + i)
    if f == 'p': off, d = pose(g); return dict(off=off, d=d, ecc=4 - GAP[i % 3], L=3 + (i // 3) % 4, note=['pose'])
    if f == 'w':
        off, _ = pose(g); a = int(g.integers(3)); s = int(g.choice((-1, 1))); d = np.zeros(3); d[a] = s; gap, L = GAP[i % 3], 3 + (i // 3) % 4; t = float(g.choice((0, 1e-3, -1e-3, 1e-6, -1e-6, 1e-9, -1e-9))); h = 2.**-L; wall = i % 2; coarse = (i // 2) % 2; pole = s * (7. if wall else 7 - gap); u = 1. if coarse else h; pl = np.rint((off[a] + pole) / u) * u
        off[a] = pl - pole + t * h; return dict(off=off, d=d, ecc=4 - gap, L=L, note=['plane', ('body', 'cavity')[wall], ('fine', 'coarse')[coarse], t])
    if f == 'b': return born(g, 'corner' if i < 6 else 'edge', i % 2, (1e-3, 1e-6, 1e-9)[(i // 2) % 3], GAP[i % 3])
    if f == 'm': return born(g, 'corner', i % 2, (1e-6, 1e-9)[(i // 2) % 2], GAP[i % 3])
    if i >= 5: return born(g, 'corner' if i == 7 else 'edge', i % 2, (1e-8, 1e-10, 1e-10)[i - 5], .03)
    off, d = pose(g); a = int(g.integers(3)); s = int(g.choice((-1, 1))); t = (1e-2, 1e-4, 1e-6, 1e-8, 1e-10)[i]; off[a] = s * t; return dict(off=off, d=d, ecc=3.97, L=3 + i % 3, note=['cap', 'cavity', t])
if __name__ == '__main__':
    for f, n in (('p', 60), ('w', 12), ('b', 12), ('s', 8), ('m', 40)):
        for i in range(n):
            q = case(f + str(i)); assert (abs(q['off']) < 1).all()
            print(f + str(i), 'L', q['L'], 'gap %.2f' % (4 - q['ecc']), q['off'].round(4), q['d'].round(3), q['note'])

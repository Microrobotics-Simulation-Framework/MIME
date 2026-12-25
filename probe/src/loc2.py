"""A way out for tiny pieces, polygons only: each cell's piece from its own boundary in the cell's own coordinates.
The body (a box) is turned into lattice-frame corners in doubles (as the code under test does); each cell clips the
polygon in coordinates measured from its own corner.  Compared: area by x-lines against by y-lines (closure), the exact
area of the same stored corners (rationals), and the exact area of the exact pose.  Use: loc2.py NPOSE SEED"""
import sys
from fractions import Fraction as Fr
import numpy as np
import a2
import at2


def clip(p, axis, X, ge, zero):
    out = []; n = len(p)
    d = [q[axis] - X for q in p]
    ins = [(u >= zero) if ge else (u <= zero) for u in d]
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]
        if ins[k]:
            out.append(a)
        if ins[k] != ins[(k + 1) % n]:
            t = d[k] / (d[k] - d[(k + 1) % n])
            q = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]; q[axis] = X
            out.append(tuple(q))
    return out


def clip_line(p, a, b, zero):
    """Keep the part of p to the right of the directed line a -> b (the fluid side of a counter-clockwise body edge)."""
    out = []; n = len(p)
    d = [(b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0]) for q in p]
    ins = [u <= zero for u in d]
    for k in range(n):
        u, v = p[k], p[(k + 1) % n]
        if ins[k]:
            out.append(u)
        if ins[k] != ins[(k + 1) % n]:
            t = d[k] / (d[k] - d[(k + 1) % n])
            out.append((u[0] + t * (v[0] - u[0]), u[1] + t * (v[1] - u[1])))
    return out


def areas(p):
    n = len(p); ax = 0; ay = 0
    for k in range(n):
        a, b = p[k], p[(k + 1) % n]
        ax += (a[0] + b[0]) * (b[1] - a[1]) / 2; ay -= (a[1] + b[1]) * (b[0] - a[0]) / 2
    return ax, ay


def areas_own(p):
    """The same two sums with the origin moved to the piece's own first corner."""
    o = p[0]
    return areas([(x - o[0], y - o[1]) for (x, y) in p])


def piece(P, i, j, one, zero):
    q = [(x - i, y - j) for (x, y) in P]
    for axis in (0, 1):
        q = clip(q, axis, zero, True, zero)
        if q:
            q = clip(q, axis, one, False, zero)
        if not q:
            return None
    return q


def fluid_piece(P, i, j, one, zero):
    """The fluid of the cell when exactly one body edge crosses it (a convex piece); None otherwise."""
    loc = [(x - i, y - j) for (x, y) in P]
    sq = [(zero, zero), (one, zero), (one, one), (zero, one)]
    hit = []
    for k in range(len(loc)):
        r = clip_line(sq, loc[k], loc[(k + 1) % len(loc)], zero)
        if r and len(r) >= 3 and abs(float(areas(r)[0])) < 1 - 1e-13:
            hit.append(r)
    return hit[0] if len(hit) == 1 else None


def main():
    n = int(sys.argv[1]); rng = np.random.default_rng(int(sys.argv[2]))
    chains, m = at2.bodies('box')
    corners = [(float(a[0] - a[1]), float(b[0] - b[1])) for a, b in chains[0]]       # panel starts
    bins = {}
    ps = at2.poses('box', 'T', n, rng, chains) + at2.poses('box', 'L', 0, rng, chains) + at2.poses('box', 'R', 20 * n, rng, chains)
    for (c, phi, tag) in ps:
        ca, sa = np.cos(phi), np.sin(phi)
        P = [(c[0] + ca * X - sa * Y, c[1] + sa * X + ca * Y) for (X, Y) in corners]
        PF = [(Fr(float(x)), Fr(float(y))) for (x, y) in P]
        r = a2.Ref(chains, c, ca, sa)
        for i in range(5, 15):
            for j in range(5, 15):
                if not r.wall[i, j]:
                    continue
                for kind in ('body', 'fluid'):
                    if kind == 'body':
                        q = piece(P, i, j, 1.0, 0.0); qF = piece(PF, i, j, Fr(1), Fr(0)); ex = r.Ax[i, j]
                    else:
                        q = fluid_piece(P, i, j, 1.0, 0.0); qF = fluid_piece(PF, i, j, Fr(1), Fr(0)); ex = 1 - r.Ax[i, j]
                    if q is None or qF is None or len(q) < 3 or len(qF) < 3:
                        continue
                    ax, ay = areas(q); st = areas(qF)[0]
                    if st <= 0 or ex <= 0:
                        continue
                    if kind == 'fluid' and abs(float(st - ex)) > 1e-9:      # not the one-edge case after all
                        continue
                    e = max(-20, int(np.floor(np.log10(float(st)) / 2) * 2))
                    ox, oy = areas_own(q)
                    b = bins.setdefault(e, [0.0, 0.0, 0.0, 0, 0.0, 0.0])
                    b[4] = max(b[4], abs(ox - oy) / float(st))
                    b[5] = max(b[5], abs(float(Fr(ox) - st)) / float(st), abs(float(Fr(oy) - st)) / float(st))
                    b[0] = max(b[0], abs(ax - ay) / float(st))
                    b[1] = max(b[1], abs(float(Fr(ax) - st)) / float(st), abs(float(Fr(ay) - st)) / float(st))
                    b[2] = max(b[2], abs(float(Fr(ax) - ex)) / float(ex))
                    b[3] += 1
    print('LOC2 box, pieces by decade: closure / piece ; error against the exact area of the stored corners / piece ; against the exact pose / piece ; n ; then with the origin at a corner of the piece itself: closure / piece ; error against the stored corners / piece')
    for e in sorted(bins):
        print('LOC2 1e%d: %.1e %.1e %.1e %d ; %.1e %.1e' % (e, *bins[e]))


if __name__ == '__main__':
    main()

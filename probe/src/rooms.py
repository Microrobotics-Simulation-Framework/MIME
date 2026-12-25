"""rooms.py: which rooms the fluid falls into, and what net flow each rigid motion asks of each room. Geometry only: no lattice, no cell size.
Every convex part gives, for a line along an axis, the interval it covers (Part.line). The places where the picture of a section changes (events of geom.py) split the vessel into
pieces over which the wet intervals keep their order; pieces that share a boundary are joined where their wet intervals overlap. That is done along the three axes in turn; the three must agree.
Net flow: a rigid velocity V has a component V_k that does not change along the axis k. A dry run of one body between two wet intervals of the SAME room therefore gives exactly nothing, whatever the rule.
What is left is compared with the error it can have: rounding of places, and the change of every piece when it is halved. No other number enters."""
import numpy as np
import rgeom as geom
from rgeom import Rig, RULE, SMOOTH, merge, CH, pair_hits, curve_hits
from rparts import Body, Ellipsoid
from corners import corners

EPS = np.finfo(float).eps


class ImpossibleMotion(ValueError):
    """a prescribed motion asks a sealed room to gain or lose fluid"""


def all_hits(p, q, k, xy, T, tau):
    """pair_hits of geom.py with two changes. Ends nearer than tau (rounding of places) are the same end, so faces that coincide give no events. And the pairs of places it steps over:
    where two ends come nearest between two samples without a change of sign there, the nearest point is searched; if the sign has changed at it, there is a place on each side.
    (End above less end below is concave for convex parts, so nothing of that kind is missed.)"""
    A, B = T[:, :-1], T[:, 1:]
    r, j = np.nonzero(B - A > 1e-12)
    none = [np.zeros(0)] * 4
    if not len(r):
        return none
    U = A[r, j][:, None] + (B - A)[r, j][:, None] * CH

    def f(u, rr):
        x, y = xy(u, rr)
        (l1, h1), (l2, h2) = p.line(k, x, y), q.line(k, x, y)
        F = np.stack([l1 - l2, h1 - h2, h1 - l2, l1 - h2])
        return np.where(abs(F) < tau, 0, F), l1, h1

    def root(ty, lo, hi, rr, sg):
        """the change of sign between lo (sign sg) and hi"""
        n = np.arange(len(ty))
        for _ in range(52):
            mid = .5 * (lo + hi)
            same = sg * f(mid, rr)[0][ty, n] > 0
            lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
        mid = .5 * (lo + hi)
        _, l1, h1 = f(mid, rr)
        return rr, mid, np.where((ty == 1) | (ty == 2), h1, l1), ty
    out = [none]
    with np.errstate(invalid='ignore'):
        F = f(U.ravel(), np.repeat(r[:, None], len(CH), 1).ravel())[0].reshape(4, *U.shape)
        ty, i, s = np.nonzero(F[:, :, :-1] * F[:, :, 1:] < 0)
        if len(ty):
            out.append(root(ty, U[i, s], U[i, s + 1], r[i], np.sign(F[ty, i, s])))
        G = np.pad(abs(F), ((0, 0), (0, 0), (1, 1)), constant_values=np.inf)
        S = np.pad(np.sign(F), ((0, 0), (0, 0), (1, 1)), mode='edge')
        ty, i, s = np.nonzero((G[:, :, 1:-1] <= G[:, :, :-2]) & (G[:, :, 1:-1] <= G[:, :, 2:]) & (S[:, :, 1:-1] == S[:, :, :-2]) & (S[:, :, 1:-1] == S[:, :, 2:]) & np.isfinite(F) & (F != 0))
        if len(ty):
            sg, rr = np.sign(F[ty, i, s]), r[i]
            a0, b0 = U[i, np.maximum(s - 1, 0)], U[i, np.minimum(s + 1, len(CH) - 1)]
            a, b, hit, at = a0.copy(), b0.copy(), np.zeros(len(ty), bool), a0.copy()
            m = np.arange(len(ty))                                  # those still open
            for it in range(64):
                x, y = a[m] + (b[m] - a[m]) / 3, b[m] - (b[m] - a[m]) / 3
                g = lambda z: sg[m] * f(z, rr[m])[0][ty[m], np.arange(len(m))]
                u, v = g(x), g(y)
                w = np.minimum(u, v)
                new = w < 0
                at[m[new]], hit[m[new]] = np.where(u < v, x, y)[new], True
                keep = ~new & (w != 0)
                if it in (0, 1, 2, 4, 8, 16, 32):                    # a convex function cannot come below its least of the two inner points by more than twice its rise to the ends
                    keep &= ~(w > 3 * (np.fmax(g(a[m]), g(b[m])) - w))
                a[m], b[m] = np.where(u > v, x, a[m]), np.where(u > v, b[m], y)
                m = m[keep]
                if not len(m):
                    break
            if hit.any():
                for e in (a0, b0):
                    out.append(root(ty[hit], e[hit], at[hit], rr[hit], sg[hit]))
    return [np.concatenate([o[i] for o in out]) for i in range(4)]


class Geo(Rig):
    def __init__(s, bodies, cavity):
        s.bodies, s.cavity = bodies, cavity
        s.parts = [p for b in bodies for p in b.parts]
        s.owner = np.array([i for i, b in enumerate(bodies) for _ in b.parts] + [-1])
        s.surf, s.nb = s.parts + [cavity], len(bodies)
        w = cavity.hi - cavity.lo
        s.side = float(w.max()) * 1.02
        s.x0 = 0.5 * (cavity.lo + cavity.hi) - 0.5 * s.side * np.array([1, 1.0007, .9991])    # not symmetric about the vessel, so that no cut passes through its centre by habit
        s.idx = list(range(len(s.surf)))
        s.all = [(i, j) for i in s.idx for j in range(i) if (s.surf[i].lo < s.surf[j].hi).all() and (s.surf[j].lo < s.surf[i].hi).all()]
        s.pairs, s.seam_hits = s.all, {}
        s.parts_ = s.parts
        for i, j in s.pairs:
            s.seam_hits[i, j] = np.array(curve_hits(s.surf[i], s.surf[j]) + curve_hits(s.surf[j], s.surf[i])).reshape(-1, 3)
        s.tau = 1e-12 * s.side                                      # places closer than this are one place (the rule of geom.py)
        s.dl = 100 * s.tau
        s.corner = corners(s.surf, s.side)                          # where three faces meet, and extremes of the curves of two

    def hits(s, f, *a, **k):
        """the events of geom.py with the vessel counted among the parts that can meet"""
        old, s.parts, geom.pair_hits = s.parts, s.surf, lambda *z: all_hits(*z, s.tau)
        try:
            return f(*a, **k)
        finally:
            s.parts, geom.pair_hits = old, pair_hits

    def segs(s, k, aa, bb):
        """wet intervals of lines along k: a list a line of (lo, hi, body below, body above, part below, part above)"""
        T, ids, wet, own = s.split(s.x0[k], s.x0[k] + s.side, k, aa, bb, s.idx)
        w = wet & (np.diff(T, axis=1) > s.tau)
        with np.errstate(invalid='ignore'):
            L, H = (np.nan_to_num(x, nan=np.inf) for x in s.spans(k, aa, bb, s.idx))
        L[:, -1], H[:, -1] = H[:, -1], L[:, -1].copy()              # the vessel is wet inside
        out = [[] for _ in aa]
        rr, jj = np.nonzero(w)
        if not len(rr):
            return out
        z0, z1 = T[rr, jj], T[rr, jj + 1]
        lo = np.argmax(abs(H[rr] - z0[:, None]) < s.tau, 1).tolist()     # of parts whose faces coincide the first is named, so rounding does not change the name
        hi = np.argmax(abs(L[rr] - z1[:, None]) < s.tau, 1).tolist()
        for r, l, h, p, q in zip(rr.tolist(), z0.tolist(), z1.tolist(), lo, hi):
            out[r].append((l, h, int(s.owner[p]), int(s.owner[q]), p, q))
        return out


sig = lambda L: tuple(q[2:] for q in L)


class Slice:
    """one section b = const: cells along a over which the wet intervals keep their kind"""

    def __init__(s, g, k, b, br, P, L):
        s.cells = []                                                # a0, a1, kinds, intervals at the left end, at the right end
        for i, (l, r) in enumerate(zip(br[:-1], br[1:])):
            s.add(g, k, b, l, r, P[3 * i:3 * i + 3], L[3 * i:3 * i + 3])
        s.b, s.sig = b, tuple(c[2] for c in s.cells)

    def add(s, g, k, b, l, r, P, L):
        q = [sig(x) for x in L]
        if q[0] == q[1] == q[2]:
            if s.cells and s.cells[-1][2] == q[0] and all(min(x[1], y[1]) > max(x[0], y[0]) or x[4:] == y[4:] for x, y in zip(s.cells[-1][4], L[0])):
                s.cells[-1] = (s.cells[-1][0], r, q[0], s.cells[-1][3], L[2])
            else:
                s.cells.append((l, r, q[0], L[0], L[2]))
            return
        i = 0 if q[0] != q[1] else 1                                # an event the lists missed: found by halving
        u, v, s0 = P[i], P[i + 1], q[i]
        while v - u > g.tau:
            z = np.linspace(u, v, 34)[1:-1]
            i = next((i for i, x in enumerate(g.segs(k, z, np.full(32, b))) if sig(x) != s0), 32)
            u, v = z[i - 1] if i else u, z[i] if i < 32 else v
        m = .5 * (u + v)
        for l_, r_ in ((l, m), (m, r)):
            if r_ - l_ > 4 * g.tau:
                d = min(g.dl, .25 * (r_ - l_))
                p = [l_ + d, .5 * (l_ + r_), r_ - d]
                s.add(g, k, b, l_, r_, p, g.segs(k, np.array(p), np.full(3, b)))


def slices(g, k, bb):
    T, _ = g.hits(g.events_a, g.x0, g.side, k, (k + 1) % 3, (k + 2) % 3, np.asarray(bb), g.idx)
    B, P, n = [], [], [0]
    for row in T:
        br = merge(np.sort(row), g.tau)
        d = np.minimum(g.dl, .25 * np.diff(br))
        B.append(br)
        P.append(np.stack([br[:-1] + d, .5 * (br[:-1] + br[1:]), br[1:] - d], 1).ravel())
        n.append(n[-1] + len(P[-1]))
    L = g.segs(k, np.concatenate(P), np.repeat(np.asarray(bb), np.diff(n)))
    return [Slice(g, k, b, B[i], P[i], L[n[i]:n[i + 1]]) for i, b in enumerate(bb)]


class Find:
    def __init__(s):
        s.up = []

    def new(s, n):
        s.up += range(len(s.up), len(s.up) + n)
        return len(s.up) - n

    def root(s, i):
        while s.up[i] != i:
            s.up[i] = s.up[s.up[i]]
            i = s.up[i]
        return i

    def join(s, i, j):
        s.up[s.root(i)] = s.root(j)


class Axis:
    """the pieces along one axis and the rooms they form"""

    def __init__(s, g, k):
        s.g, s.k, s.f = g, k, Find()
        a, b = (k + 1) % 3, (k + 2) % 3
        ev, _ = g.hits(g.events_b, g.x0, g.side, k, a, b, g.idx)
        br = merge(sorted([g.x0[b]] + list(ev) + g.corner[:, b].tolist() + [g.x0[b] + g.side]), g.tau)
        s.strips, last = [], None                                   # b0, b1, a slice, first node of each cell
        todo = [(l, r) for l, r in zip(br[:-1], br[1:])][::-1]
        while todo:
            l, r = todo.pop()
            w = r - l
            if w < 4 * g.tau:
                continue
            d = min(g.dl, .1 * w)
            S = slices(g, k, [l + d, l + .15 * w, .5 * (l + r), r - .15 * w, r - d])
            if len({q.sig for q in S}) > 1 and w > 40 * g.tau:
                i = next(i for i in range(4) if S[i].sig != S[i + 1].sig)
                u, v, s0 = S[i].b, S[i + 1].b, S[i].sig
                while v - u > g.tau:
                    z = np.linspace(u, v, 34)[1:-1]
                    i = next((i for i, q in enumerate(slices(g, k, z)) if q.sig != s0), 32)
                    u, v = z[i - 1] if i else u, z[i] if i < 32 else v
                m = .5 * (u + v)
                if m - l > 4 * g.tau and r - m > 4 * g.tau:
                    todo += [(m, r), (l, m)]
                    continue
            q = S[2]
            at = [s.f.new(len(c[2])) for c in q.cells]
            for i in range(len(at) - 1):
                s.touch(q.cells[i][4], q.cells[i + 1][3], at[i], at[i + 1])
            lo, hi = (x if x.sig == q.sig else q for x in (S[0], S[4]))          # a strip too thin for one picture is taken as its middle
            if last is not None:
                s.across(last[0], lo, last[1], at)
            s.strips.append((l, r, q, at))
            last = (hi, at)
        s.g = g

    def touch(s, L, R, i, j):
        for p, x in enumerate(L):
            for q, y in enumerate(R):
                if min(x[1], y[1]) - max(x[0], y[0]) > s.g.tau or x[4:] == y[4:]:      # the same two parts: one wedge, cut by an event elsewhere
                    s.f.join(i + p, j + q)

    def across(s, A, B, at, to):
        """two sections on the two sides of an event"""
        g, k = s.g, s.k
        for i, c in enumerate(A.cells):
            for j, d in enumerate(B.cells):
                l, r = max(c[0], d[0]), min(c[1], d[1])
                if r - l <= 4 * g.tau or not c[2] or not d[2]:
                    continue
                x = l + (r - l) * (.5 - .5 * np.cos(np.linspace(.02, np.pi - .02, 33)))

                def both(x):
                    P, Q = g.segs(k, x, np.full(len(x), A.b)), g.segs(k, x, np.full(len(x), B.b))
                    F = np.full((len(x), len(c[2]), len(d[2])), -np.inf)
                    for n, (p, q) in enumerate(zip(P, Q)):
                        if len(p) == len(c[2]) and len(q) == len(d[2]):
                            for u, y in enumerate(p):
                                for v, z in enumerate(q):
                                    F[n, u, v] = np.inf if y[4:] == z[4:] else min(y[1], z[1]) - max(y[0], z[0])
                    return F
                F = both(x)
                for u in range(len(c[2])):
                    for v in range(len(d[2])):
                        f = F[:, u, v]
                        n = int(np.argmax(f))
                        p, q, best = x[max(n - 1, 0)], x[min(n + 1, 32)], f[n]
                        if s.f.root(at[i] + u) == s.f.root(to[j] + v):
                            continue
                        rise = 0 if best > g.tau else best - min(f[max(n - 1, 0)], f[min(n + 1, 32)])
                        while best <= g.tau and q - p > 10 * g.tau and np.isfinite(best) and best + 3 * rise > 0:      # nearly meeting: the largest overlap, by thirds
                            m = np.array([p + (q - p) / 3, q - (q - p) / 3])
                            e = both(m)[:, u, v]
                            rise = max(best, e.max()) - e.min()
                            p, q = (p, m[1]) if e[0] > e[1] else (m[0], q)
                            best = max(best, e.max())
                        if best > g.tau:
                            s.f.join(at[i] + u, to[j] + v)

    def label(s):
        r = [s.f.root(i) for i in range(len(s.f.up))]
        lo, hi = {}, {}
        for l, h, q, at in s.strips:
            for c, t in zip(q.cells, at):
                for m in range(len(c[2])):
                    x = r[t + m]
                    e = np.array([c[0], l, min(c[3][m][0], c[4][m][0])]), np.array([c[1], h, max(c[3][m][1], c[4][m][1])])
                    lo[x], hi[x] = (np.minimum(lo[x], e[0]), np.maximum(hi[x], e[1])) if x in lo else e
        # the place where a line touches a face is known to the root of rounding only: a piece thinner than that is no room
        real = [x for x in sorted(lo) if (hi[x] - lo[x])[:2].min() > np.sqrt(EPS) * s.g.side]
        u = {x: n for n, x in enumerate(real + [x for x in sorted(set(r)) if x not in set(real)])}
        s.room = np.array([u[x] for x in r], int)
        s.nr, s.all = len(real), len(u)
        return s

    def where(s, P):
        """room of a wet point"""
        a, b = (s.k + 1) % 3, (s.k + 2) % 3
        for l, r, q, at in s.strips:
            if l < P[b] < r:
                z = slices(s.g, s.k, [P[b]])[0]
                if z.sig != q.sig:
                    return -1
                L = s.g.segs(s.k, P[a:a + 1], P[b:b + 1])[0]
                for c, t in zip(z.cells, at):
                    if c[0] < P[a] < c[1] and len(L) == len(c[2]):
                        for n, x in enumerate(L):
                            if x[0] < P[s.k] < x[1]:
                                return int(s.room[t + n])
        return -1

    def pieces(s, todo, n, look=None):
        """the sums of strips, or parts of them, (l, r, slice, nodes), by n sections each: net flow, scale, error of places. Across a section V_k is linear in a, so three points are exact there."""
        t, S = SMOOTH[n][0], []
        for i in range(0, len(todo), 25):                           # so many at once that the work space stays small
            S += slices(s.g, s.k, np.concatenate([l + (r - l) * t for l, r, _, _ in todo[i:i + 25]]))
        return [s.piece(*x, n, S[n * i:n * i + n], look) for i, x in enumerate(todo)]

    def piece(s, l, r, q, at, n, S, look):
        g, k, a, b = s.g, s.k, (s.k + 1) % 3, (s.k + 2) % 3
        w = SMOOTH[n][1]
        ta, ua = RULE[3]
        N, A, E = (np.zeros((s.all, g.nb, 6)) for _ in range(3))
        for Z, wz in zip(S, (r - l) * w):
            if Z.sig != q.sig:                                      # the picture changes within rounding of here: the whole section counts as error
                E[sorted(set(s.room[at[0]:at[-1] + len(q.cells[-1][2])].tolist()))] += wz * g.side * (1 + g.side / min(x.length for x in g.bodies))
                continue
            for c, o in zip(Z.cells, at):
                if not c[2]:
                    continue
                aa, wa = c[0] + (c[1] - c[0]) * ta, (c[1] - c[0]) * ua * wz
                rm = s.room[o:o + len(c[2])]
                P = np.empty((3, 3))
                P[:, a], P[:, b], P[:, k] = aa, Z.b, 0
                if look:
                    look(c, rm, P, wa, g.segs(k, aa, np.full(3, Z.b)), min(c[1] - c[0], r - l))
                for m in range(len(rm) + 1):                        # dry runs: below the first interval, between two, above the last
                    dn = (rm[m - 1], c[2][m - 1][1]) if m else None
                    up = (rm[m], c[2][m][0]) if m < len(rm) else None
                    if dn == up:
                        continue                                    # one body, one room on both sides: exactly nothing
                    for side, sg in ((dn, 1.), (up, -1.)):
                        if side is None or side[1] < 0:
                            continue
                        x, j = side
                        v = g.V(P, j)[:, k]
                        N[x, j] += sg * wa @ v
                        A[x, j] += wa @ abs(v)
                        E[x, j] += 2 * g.tau * (wz + (c[1] - c[0]) * wz / (r - l)) * abs(v).max(0)
        return N, A, E

    def sums(s, n=8, deep=10):
        """net flow (rooms, bodies, 6), its scale, its error: every strip against its two halves, halved again where they differ, the differences added without regard to sign"""
        g, k, a, b = s.g, s.k, (s.k + 1) % 3, (s.k + 2) % 3
        s.vol, s.lo, s.hi = np.zeros(s.all), np.full((s.all, 3), np.inf), np.full((s.all, 3), -np.inf)
        s.near, best, s.pt = [set() for _ in range(s.all)], np.zeros(s.all), [[] for _ in range(s.all)]

        def look(c, rm, P, wa, L, thin):
            for i, x in enumerate(L):
                if len(x) != len(rm):
                    continue
                for m, z in zip(rm, x):
                    p = P[i].copy()
                    for v in z[:2]:
                        p[k] = v
                        s.lo[m], s.hi[m] = np.minimum(s.lo[m], p), np.maximum(s.hi[m], p)
                    s.vol[m] += wa[i] * (z[1] - z[0])
                    if min(z[1] - z[0], thin) > best[m]:
                        p[k] = .5 * (z[0] + z[1])
                        best[m] = min(z[1] - z[0], thin)
                        s.pt[m].append(p)
                    s.near[m] |= set(z[2:4])
        N, A, E = (np.zeros((s.all, g.nb, 6)) for _ in range(3))
        part = [x for x in s.strips if any(c[2] for c in x[2].cells)]
        todo = [(x, I, 0) for x, I in zip(part, s.pieces(part, n, look)) if I[1].any() or I[2].any()]      # else no dry run here parts two rooms
        while todo:
            H = []
            for (l, r, q, at), _, _ in todo:
                H += [(l, .5 * (l + r), q, at), (.5 * (l + r), r, q, at)]
            J, new = s.pieces(H, n), []
            for i, (_, I, d) in enumerate(todo):
                P, Q = J[2 * i], J[2 * i + 1]
                e = abs(P[0] + Q[0] - I[0])
                if d < deep and (e > P[2] + Q[2] + 1e6 * EPS * I[1]).any():       # only a stop for the work: what is left is counted
                    new += [(H[2 * i], P, d + 1), (H[2 * i + 1], Q, d + 1)]
                else:
                    N, A, E = N + P[0] + Q[0], A + I[1], E + e + P[2] + Q[2]
            todo = new
        n = s.nr
        return N[:n], A[:n], E[:n] + A[n:].sum(0)                  # what touches a piece that is no room counts as error


class Rooms:
    """bodies: list of Body, cavity: a convex part. nr rooms; net[room, body, motion]: how much fluid the room must take in when the body moves at unit speed; err: what that number can be off."""

    def __init__(s, bodies, cavity):
        g = s.g = Geo(bodies, cavity)
        ax = [Axis(g, k).label() for k in range(3)]
        s.counts = [x.nr for x in ax]
        s.nr = ax[0].nr
        s.agree = len(set(s.counts)) == 1
        if not s.agree:
            raise ArithmeticError('rooms.py: the three axes find %s rooms: bodies touch within rounding, or a gap is under %.0e; move them apart or together by more' % (s.counts, g.dl))
        s.net, s.err, s.size = (np.zeros((s.nr, g.nb, 6)) for _ in range(3))
        s.maps = []
        for k, x in enumerate(ax):
            N, A, E = x.sums()
            to = np.arange(s.nr) if k == 0 else np.array([next((r for r in (ax[0].where(p) for p in q[:-9:-1]) if 0 <= r < s.nr), -1) for q in x.pt[:s.nr]])
            if len(set(to.tolist())) < s.nr or (to < 0).any():
                raise ArithmeticError('rooms.py: the rooms of two axes cannot be matched')
            s.maps.append(to)
            s.net[to] += N
            s.size[to] += A
            s.err[to] += E + N.size * EPS * A
            if k == 0:
                s.vol, s.lo, s.hi, s.near, s.pt = x.vol[:s.nr], x.lo[:s.nr], x.hi[:s.nr], x.near[:s.nr], [q[-1] for q in x.pt[:s.nr]]
        s.ax = ax

    def judge(s, M=None):
        """M: (6 bodies, m) velocities, a column a motion (all unit motions if None). returns net, error, verdict (rooms, m): 0 no net flow, 1 a net flow, and mark: not exactly nothing but within its error"""
        n = 6 * s.g.nb
        M = np.eye(n) if M is None else np.asarray(M, float).reshape(n, -1)
        N, E = s.net.reshape(s.nr, n) @ M, s.err.reshape(s.nr, n) @ abs(M) + n * EPS * (s.size.reshape(s.nr, n) @ abs(M))
        return N, E, abs(N) > E, (N != 0) & (abs(N) <= E)

    def free(s):
        """columns: all motions that ask no room for a net flow"""
        n = 6 * s.g.nb
        N, E = s.net.reshape(s.nr, n), s.err.reshape(s.nr, n)
        U, d, Vt = np.linalg.svd(N)
        r = int((d > np.linalg.norm(E)).sum())
        return Vt[r:].T

    def tell(s, r):
        who = ', '.join('the vessel' if j < 0 else 'body %d' % (j + 1) for j in sorted(s.near[r]))
        return 'room %d of %d (about %s, %s wide, volume %.3g, between %s)' % (r + 1, s.nr, np.array2string(s.pt[r], precision=3), ' x '.join('%.3g' % x for x in s.hi[r] - s.lo[r]), s.vol[r], who)

    def refuse(s, M=None, names=None):
        """raises ImpossibleMotion with every room and motion concerned"""
        N, E, bad, _ = s.judge(M)
        if not bad.any():
            return
        if names is None:
            names = ['body %d %s %s' % (i // 6 + 1, 'moving along' if i % 6 < 3 else 'turning about', 'xyz'[i % 3]) for i in range(6 * s.g.nb)] if M is None else ['motion %d' % (i + 1) for i in range(N.shape[1])]
        out = ['The fluid cannot follow these motions: it does not change volume, and a sealed room would have to.']
        for r in range(s.nr):
            for i in np.flatnonzero(bad[r]):
                out.append('  %s: %s must %s %.3g of volume a unit of speed (uncertain by %.0e)' % (names[i], s.tell(r), 'take in' if N[r, i] > 0 else 'give up', abs(N[r, i]), E[r, i]))
        out.append('Open the room, or ask only for motions without a net flow (Rooms.free() lists them).')
        raise ImpossibleMotion('\n'.join(out))

"""choice of leaves for a quadtree from closed distances, and the same test as a check on a finished tree.
A shape is a list of parts: ('a', cx, cy, r, a0, a1, sign) arc (sign +1: solid inside the circle, -1: fluid inside),
('l', ax, ay, bx, by) straight part, ('v', x, y, size) sharp vertex with its declared size.
Two tests split a leaf of edge H:
  A  for one part:  H > ask / rho + beta * (lower bound of the distance from the leaf to the part)
     ask = radius for an arc, the declared size for a vertex, the shape's 'face' size for a straight part (none: no demand)
  B  for two parts of different shapes with joint curvature Kj: the leaf holds a point where
     d1 + d2 < thr(H),  mode 'P': min(gamma H, (kappa H)^2 Kj / 2);  'L': (kappa H)^2 Kj / 2;  'C': gamma H;
     'T': both asked, max of the two;  flat on flat (Kj <= 0) asks nothing except in mode 'C' and 'T'
Then neighbours differ by one level at most."""
import numpy as np
INF = np.inf

def dpart(p, X):
    x, y = X[:, 0], X[:, 1]
    if p[0] == 'a':
        _, cx, cy, r, a0, a1, sg = p
        dx, dy = x - cx, y - cy
        q = np.hypot(dx, dy)
        d = np.abs(q - r)
        if a1 - a0 < 2 * np.pi - 1e-12:
            am = 0.5 * (a0 + a1)
            t = (np.arctan2(dy, dx) - am + np.pi) % (2 * np.pi) - np.pi
            out = np.abs(t) > 0.5 * (a1 - a0)
            e0 = np.hypot(x - cx - r * np.cos(a0), y - cy - r * np.sin(a0))
            e1 = np.hypot(x - cx - r * np.cos(a1), y - cy - r * np.sin(a1))
            d = np.where(out, np.minimum(e0, e1), d)
        return d
    if p[0] == 'l':
        _, ax, ay, bx, by = p
        ux, uy = bx - ax, by - ay
        t = np.clip(((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy), 0, 1)
        return np.hypot(x - ax - t * ux, y - ay - t * uy)
    return np.hypot(x - p[1], y - p[2])

def curv(p):
    return p[6] / p[3] if p[0] == 'a' else (INF if p[0] == 'v' else 0.0)

class Rule:
    def __init__(r, shapes, rho, gamma, kappa, beta=1.0, mode='P', toworld=None, depth=14):
        r.sh, r.rho, r.gam, r.kap, r.beta, r.mode, r.depth = shapes, rho, gamma, kappa, beta, mode, depth
        r.tw = toworld or (lambda X: X)
        r.single = []
        for s in shapes:
            for p in s['parts']:
                ask = p[3] if p[0] in 'av' else s.get('face', INF)
                if ask < INF: r.single.append((p, ask))
        r.pairs = []
        for i, s in enumerate(shapes):
            for t in shapes[i + 1:]:
                for p in s['parts']:
                    for q in t['parts']:
                        K = curv(p) + curv(q)
                        r.pairs.append((p, q, K))
        r.work = 0

    def thr(r, H, K):
        a = r.gam * H
        b = (r.kap * H) ** 2 * K / 2 if K > 0 else 0.0
        return dict(P=min(a, b), L=b if K < INF else a, C=a, T=max(a, b) if K < INF else a)[r.mode]

    def want(r, c, H):
        """c: lower corners (n, 2) in lattice lengths; True where the leaf must be split"""
        n = len(c)
        out = np.zeros(n, bool)
        if not n: return out
        ctr = r.tw(c + 0.5 * H)
        for p, ask in r.single:
            lb = np.maximum(dpart(p, ctr) - H / np.sqrt(2), 0.0)
            out |= H > ask / r.rho + r.beta * lb
        for p, q, K in r.pairs:
            th = r.thr(H, K)
            if th <= 0: continue
            todo = np.flatnonzero(~out)
            if not len(todo): break
            out[todo] = r.below(p, q, c[todo], H, th)
        return out

    def below(r, p, q, c, H, th):
        """does the square hold a point with d_p + d_q < th; branch and bound, undecided counts as yes"""
        n = len(c)
        yes = np.zeros(n, bool)
        own = np.arange(n)
        x = c.copy()
        s = H
        for it in range(r.depth):
            X = r.tw(x + 0.5 * s)
            v = dpart(p, X) + dpart(q, X)
            r.work += len(X)
            hit = v < th
            yes[own[hit]] = True
            keep = (v - np.sqrt(2) * s < th) & ~yes[own]
            if not keep.any(): return yes
            x, own = x[keep], own[keep]
            s = s / 2
            x = np.concatenate([x + np.array(o) * s for o in ((0, 0), (0, 1), (1, 0), (1, 1))])
            own = np.tile(own, 4)
            if len(x) > 2000000: break
        yes[own] = True
        return yes

    def cells(r, i0, i1, h, Kmax):
        I, J = [q.ravel() for q in np.meshgrid(np.arange(i0[0], i1[0]), np.arange(i0[1], i1[1]), indexing='ij')]
        L = [np.stack([I, J], 1)]
        split = []
        for k in range(Kmax):
            H = h / 2 ** k
            m = r.want(L[-1] * H, H)
            split.append({(int(a), int(b)) for a, b in L[-1][m]})
            if not m.any(): break
            L.append(np.concatenate([2 * L[-1][m] + np.array(o) for o in ((0, 0), (0, 1), (1, 0), (1, 1))]))
        r.capped = 0
        if len(L) == Kmax + 1:
            r.capped = int(r.want(L[-1] * (h / 2 ** Kmax), h / 2 ** Kmax).sum())
        split += [set()]
        for k in range(len(split) - 1, 0, -1):          # one level between neighbours
            for a, b in list(split[k]):
                for da in (-1, 0, 1):
                    for db in (-1, 0, 1):
                        pa, pb = (a + da) >> 1, (b + db) >> 1
                        if k == 1 and not (i0[0] <= pa < i1[0] and i0[1] <= pb < i1[1]): continue
                        if k > 1 and not (i0[0] <= (pa >> (k - 1)) < i1[0] and i0[1] <= (pb >> (k - 1)) < i1[1]): continue
                        split[k - 1].add((pa, pb))
        C = [L[0]]
        for k in range(len(split)):
            if not split[k]: break
            z = np.array(sorted(split[k]))
            C.append(np.concatenate([2 * z + np.array(o) for o in ((0, 0), (0, 1), (1, 0), (1, 1))]))
        return C

def leaves(C):
    """(lower corner index, level) of every leaf of a list of levels"""
    out = []
    for k, c in enumerate(C):
        if k + 1 < len(C):
            par = {(int(a), int(b)) for a, b in C[k + 1] >> 1}
            c = np.array([z for z in c if (int(z[0]), int(z[1])) not in par]).reshape(-1, 2)
        out.append((c, k))
    return out

def mark(rule, C, h):
    """the check: leaves of a finished tree that the rule would still split (count, and the largest number of levels missing)"""
    n, worst = 0, 0
    for c, k in leaves(C):
        H = h / 2 ** k
        m = rule.want(c * H, H)
        n += int(m.sum())
        cc, kk = c[m], k
        while len(cc) and kk < k + 12:
            kk += 1
            Hh = h / 2 ** kk
            cc = np.concatenate([2 * cc + np.array(o) for o in ((0, 0), (0, 1), (1, 0), (1, 1))])
            cc = cc[rule.want(cc * Hh, Hh)]
            if len(cc): worst = max(worst, kk - k)
            if len(cc) > 20000: break
    return n, worst

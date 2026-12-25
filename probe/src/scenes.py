"""plate and ball over the floor of a room of 8; quadrature of wet parts of a box."""
import itertools
import numpy as np
from cell3 import Scene, rect, leg, lin, rec, comp, root
import form


def cube(bx, n):
    x, w = leg(n); P, W = [], []
    for c in bx: L = c[:, 1] - c[:, 0]; P.append(np.stack(np.meshgrid(*[c[d, 0] + L[d] * x for d in range(3)], indexing='ij'), -1).reshape(-1, 3)); W.append(np.einsum('i,j,k->ijk', *[L[d] * w for d in range(3)]).ravel())
    return (np.concatenate(P), np.concatenate(W)) if P else (np.zeros((0, 3)), np.zeros(0))


class Plate(Scene):
    def __init__(s, gap, room=((0., 0., 0.), (8., 8., 8.))): Scene.__init__(s, gap, room, ((3., 3.), (5., 5.), .5))

    def rule(s, a, b, n, beta, eps): return cube(s.boxes(a, b, beta, eps), n)


class Ball(Scene):
    """radius 1, centre above the floor's middle."""
    def __init__(s, gap): Scene.__init__(s, gap, ((0., 0., 0.), (8., 8., 8.))); s.c = np.array([4., 4., gap + 1.])

    def pot(s, X):
        w = sum(rec(lin(X, d, s.r0[d])) + rec(lin(X, d, s.r1[d], -1.)) for d in range(3)); x = [lin(X, d, s.c[d]) for d in range(3)]; r2 = sum(form.mul(q, q) for q in x); q = r2.copy(); q[0] -= 1; return w, 2 * rec(form.mul(root(r2), q))   # surface integral of 1 / distance^3 over 2 pi

    def vol(s, lo, hi):
        lo, hi = np.maximum(lo, s.r0), np.minimum(hi, s.r1)
        if (hi <= lo).any(): return 0.
        far = np.linalg.norm(np.maximum(abs(lo - s.c), abs(hi - s.c))); return float(np.prod(hi - lo)) if far > 1 else 0.

    def rule(s, a, b, n, beta, eps):
        lo, hi = np.maximum(a, s.r0), np.minimum(b, s.r1)
        if (hi <= lo).any(): return np.zeros((0, 3)), np.zeros(0)
        P, W = [], []; x, w = leg(n + 1); st = [(np.stack([lo, hi], 1), 0)]
        while st:
            c, dep = st.pop(); L = c[:, 1] - c[:, 0]; near = np.maximum(np.maximum(c[:, 0] - s.c, s.c - c[:, 1]), 0); dn = np.linalg.norm(near) - 1; far = np.linalg.norm(np.maximum(abs(c[:, 0] - s.c), abs(c[:, 1] - s.c)))
            if far <= 1: continue
            if dn >= 0 and L.max() <= .6 * max(dn, .5): p, q = cube([c], n + 1); P.append(p); W.append(q); continue
            if dn < 0:                      # cut: columns along the axis nearest the normal
                m = c.mean(1) - s.c; d = int(np.argmax(abs(m))); u, v = [k for k in range(3) if k != d]; sg = np.sign(m[d]); U = np.stack(np.meshgrid(c[u, 0] + L[u] * x, c[v, 0] + L[v] * x, indexing='ij'), -1).reshape(-1, 2); ww = np.outer(w, w).ravel() * L[u] * L[v]
                cu = [np.hypot(max(c[u, 0] - s.c[u], s.c[u] - c[u, 1], 0), max(c[v, 0] - s.c[v], s.c[v] - c[v, 1], 0)), np.hypot(max(abs(c[u] - s.c[u])), max(abs(c[v] - s.c[v])))]; hs = [np.sqrt(max(1 - r * r, 0)) for r in cu]; lo_, hi_ = sorted(sg * (c[d] - s.c[d]))
                clean = cu[1] < .9 and lo_ <= hs[1] and hs[0] <= hi_ and lo_ > -.2
                if (clean and max(L[u], L[v]) <= .3) or dep > 11:
                    r2 = 1 - (U[:, 0] - s.c[u]) ** 2 - (U[:, 1] - s.c[v]) ** 2; t = np.clip(np.sqrt(np.maximum(r2, 0)) * (r2 > 0), max(lo_, 0) if r2.max() > 0 else lo_, hi_); t = np.where(r2 > 0, np.maximum(t, lo_), lo_); H = hi_ - t; p = np.zeros((len(U), len(x), 3)); p[:, :, u] = U[:, :1]; p[:, :, v] = U[:, 1:]; p[:, :, d] = s.c[d] + sg * (t[:, None] + H[:, None] * x); q = ww[:, None] * H[:, None] * w; k = q.ravel() > 0; P.append(p.reshape(-1, 3)[k]); W.append(q.ravel()[k]); continue
            # halve the longest side, along a column axis only when it does not cut the thin film under the ball
            d = int(np.argmax(L)); mid = c[d].mean(); p, q = c.copy(), c.copy(); p[d, 1] = mid; q[d, 0] = mid; st += [(p, dep + 1), (q, dep + 1)]
        return (np.concatenate(P), np.concatenate(W)) if P else (np.zeros((0, 3)), np.zeros(0))



class Holed(Plate):
    """the plate with a square hole of side w through its middle; motion 7 is the hole's free number: potential H x f(r) (-y, x, 0) round the hole's axis, f = 1 / r^2 where the solid is, smooth inside."""
    def __init__(s, gap, w, number=True): Plate.__init__(s, gap); s.q = w / 2; s.nm = 7 if number else 6; s.ia = np.array([4 - w / 2, 4 - w / 2, s.a[2]]); s.ib = np.array([4 + w / 2, 4 + w / 2, s.b[2]])

    def pot(s, X):
        w, p = Scene.pot(s, X); p = p - sum(rect(X, 2, z, s.ia, s.ib) for z in (s.a[2], s.b[2])) + sum(rect(X, d, v, s.ia, s.ib) for d in (0, 1) for v in (s.ia[d], s.ib[d])); return w, p

    def inhole(s, m): return bool((m[:2] > s.ia[:2]).all() and (m[:2] < s.ib[:2]).all())

    def wet(s, m): return s.inhole(m) and s.r0[2] < m[2] < s.r1[2] or Scene.wet(s, m)

    def vol(s, lo, hi): return Scene.vol(s, lo, hi) + np.prod(np.maximum(np.minimum(hi, s.ib) - np.maximum(lo, s.ia), 0))

    def loop(s, X):
        x, y = [lin(X, d, s.c[d])[:10] for d in (0, 1)]; r2 = form.mul(x, x, 10) + form.mul(y, y, 10); t = r2[0] / s.q ** 2; i = t < 1; z = np.where(i, 1., r2[0]); f = comp(r2, [np.where(i, 3 - 3 * t + t * t, 1 / z * s.q ** 2) / s.q ** 2, np.where(i, (-3 + 2 * t) / s.q ** 4, -1 / z ** 2), np.where(i, 1 / s.q ** 6, 1 / z ** 3)], 10); return -form.mul(f, y, 10), form.mul(f, x, 10), np.zeros_like(f)

    def rule(s, a, b, n, beta, eps):
        """boxes halved towards every edge of the solid: across it to its distance, along it to its ends."""
        E = [(A, B, u, i, j) for A, B in ((s.a, s.b), (s.ia, s.ib)) for u in range(3) for i in (0, 1) for j in (0, 1)]; iv = []; e0 = eps * min(s.g, .5)
        for d in range(3): br = sorted({a[d], b[d]} | {float(p) for p in (s.r0[d], s.r1[d], s.a[d], s.b[d], s.ia[d], s.ib[d]) if a[d] < p < b[d]}); iv.append(list(zip(br[:-1], br[1:])))
        st = [np.array(c) for c in itertools.product(*iv) if s.wet(np.array([(p + q) / 2 for p, q in c]))]; out = []
        while st:
            c = st.pop(); L = c[:, 1] - c[:, 0]; want = np.full(3, np.inf); gap = lambda d, p: max(c[d, 0] - p, p - c[d, 1], 0.)
            for A, B, u, i, j in E:
                v, w = (u + 1) % 3, (u + 2) % 3; dv, dw = gap(v, (A, B)[i][v]), gap(w, (A, B)[j][w]); al = max(A[u] - c[u, 1], c[u, 0] - B[u], 0.); t = max(np.sqrt(dv * dv + dw * dw + al * al), e0); want[v] = min(want[v], t); want[w] = min(want[w], t)
                for p in (A[u], B[u]): want[u] = min(want[u], max(np.sqrt(gap(u, p) ** 2 + dv * dv + dw * dw), e0))
            r = L / (beta * want); d = int(np.argmax(r))
            if r[d] > 1: m = c[d].mean(); p, q = c.copy(), c.copy(); p[d, 1] = m; q[d, 0] = m; st += [p, q]
            else: out.append(c)
        return cube(out, n)


ORG = np.array((.37, .21, -.3))

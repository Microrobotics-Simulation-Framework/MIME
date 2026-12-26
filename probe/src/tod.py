"""Today's form (velocity-pressure, smallest-memory solver, files unchanged) on a box of any size and turn over the floor of a room of 8. Rule for a turned box: columns along z over the polygons of the (x, y) square cut by the projected edges and by the lines where a face plane meets the cell's floor or lid.
Settings from the environment: SP=1 kept factors and merged cells in single precision, QRD=1 patch factors from an ordinary QR in doubles instead of long doubles."""
import os, itertools, time, resource, sys
import numpy as np
import rimrun, boxrig, lean, slots, geom
from facemap import FaceMap
from geom import G4, W4, G8, W8, GUARD
from boxrig import BoxRig

BY = {}                                                          # bytes kept, by maker


def counted(s, a):
    n = sys._getframe(1).f_code.co_name; BY[n + ':' + a.dtype.char] = BY.get(n + ':' + a.dtype.char, 0) + a.nbytes; return rimrun._call(s, a)


lean.Pool.__call__ = counted


def form(s, Y):
    W = slots.Echelon(Y) if os.environ.get('QRD') == '1' else lean.Factor(Y); W.a = s.store(W.a.astype(np.float32) if os.environ.get('SP') == '1' else W.a); return W


def put(s, D, sl):
    R, o, new = lean.pack(D); s.refactored += new
    if s.pool: R.a = s.store(R.a.astype(np.float32) if os.environ.get('SP') == '1' else R.a)
    s.roots.append(R); s.cols.append(s.store(np.asarray(sl)[o].astype(np.int32))); return o


lean.LSlots.form, lean.LSlots.put = form, put


def turn(ax, ay, az):
    R = np.eye(3)
    for d, a in enumerate((ax, ay, az)): c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); u, v = (d + 1) % 3, (d + 2) % 3; Q = np.eye(3); Q[u, u] = Q[v, v] = c; Q[u, v], Q[v, u] = -s, s; R = Q @ R
    return R


def split(P, n, c):
    """convex polygon P (k, 2) cut by the line n.x = c: the two sides"""
    t = P @ n - c; e = 1e-13
    if (t <= e).all(): return P, None
    if (t >= -e).all(): return None, P
    A, B = [], []
    for i in range(len(P)):
        j = (i + 1) % len(P); p, q = P[i], P[j]
        if t[i] <= e: A.append(p)
        if t[i] >= -e: B.append(p)
        if (t[i] < -e and t[j] > e) or (t[i] > e and t[j] < -e): x = p + (q - p) * (t[i] / (t[i] - t[j])); A.append(x); B.append(x)
    return np.array(A), np.array(B)


def polyrule(P, g, w):
    """points of a convex polygon: a square rule on a parallelogram-like quadrilateral, else fans of collapsed squares"""
    X, W = [], []; k = len(P)
    if k == 4:                                                   # bilinear map
        a, b = np.meshgrid(g, g, indexing='ij'); a, b = a.ravel(), b.ravel(); ww = np.outer(w, w).ravel(); x = np.outer((1 - a) * (1 - b), P[0]) + np.outer(a * (1 - b), P[1]) + np.outer(a * b, P[2]) + np.outer((1 - a) * b, P[3]); da = np.outer(1 - b, P[1] - P[0]) + np.outer(b, P[2] - P[3]); db = np.outer(1 - a, P[3] - P[0]) + np.outer(a, P[2] - P[1]); return x, ww * abs(da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0])
    a, b = np.meshgrid(g, g, indexing='ij'); a, b = a.ravel(), b.ravel(); ww = np.outer(w, w).ravel() * a
    for i in range(1, k - 1):
        u, v = P[i] - P[0], P[i + 1] - P[0]; J = abs(u[0] * v[1] - u[1] * v[0])
        if J > 1e-26: X.append(P[0] + np.outer(a * (1 - b), u) + np.outer(a * b, v)); W.append(ww * J)
    return (np.concatenate(X), np.concatenate(W)) if X else (np.zeros((0, 2)), np.zeros(0))


class Tod(rimrun.Rim):
    """box: centre c, half sides H, turn R (room coordinates + lo)"""
    def __init__(s, c, H, R, lo, L, beta, top, n0h=1.0):
        s.c, s.H, s.R = np.array(c, float), np.array(H, float), np.array(R, float); s.level = np.allclose(R, np.eye(3)); lo = np.array(lo, float)
        K = np.array(list(itertools.product((-1, 1), repeat=3))) * s.H @ s.R.T + s.c; BoxRig.__init__(s, [(K.min(0), K.max(0))], 0, [], lo=lo, hi=lo + 8); s.mid = s.c.copy(); s.L = L; s.ref = [set() for _ in range(L + 1)]
        N = np.vstack([s.R.T, -s.R.T]); s.N, s.D = N, np.concatenate([s.H + s.R.T @ s.c, s.H - s.R.T @ s.c]); E = []      # inside: N x <= D
        for u in range(3):
            v, w = (u + 1) % 3, (u + 2) % 3
            for i, j in itertools.product((-1, 1), repeat=2): m = np.zeros(3); m[v], m[w] = i * s.H[v], j * s.H[w]; a = m.copy(); b = m.copy(); a[u] = -s.H[u]; b[u] = s.H[u]; low = u != 2 and (j if v != 2 else i) != 0 and m[2] < 0; E.append((s.c + s.R @ a, s.c + s.R @ b, L if low else min(L, top)))
        s.E = E; C = np.array(list(itertools.product(range(s.n0), repeat=3)))
        for k in range(L):
            h = s.hk(k); a = s.org + h * C; hit = np.zeros(len(C), bool)
            for p, q, lev in E:
                if k < lev: hit |= segbox(p, q, a, a + h) < beta * h
            s.ref[k] = {tuple(map(int, i)) for i in C[hit]}; C = np.array([(2 * i[0] + x, 2 * i[1] + y, 2 * i[2] + z) for i in s.ref[k] for x, y, z in itertools.product((0, 1), repeat=3)])
        for k in range(L - 1, 0, -1):
            for i in s.ref[k]:
                for v in itertools.product((-1, 0, 1), repeat=3):
                    z = tuple(i[d] + v[d] for d in range(3))
                    if all(0 <= z[d] < s.n0 << k for d in range(3)): s.ref[k - 1].add(tuple(x >> 1 for x in z))

    def shares(s, X):
        ph, g = np.zeros(len(X)), np.zeros((len(X), 3))
        for d in range(3):
            for t, e in ((X[:, d] - s.lo[d], 1.), (s.hi[d] - X[:, d], -1.)): t = np.maximum(t, GUARD); ph += 1 / t; g[:, d] -= e / t ** 2
        y = (X - s.c) @ s.R; v = np.sign(y) * np.maximum(abs(y) - s.H, 0); t = np.maximum(np.linalg.norm(v, axis=1), GUARD); return ph, g, 1 / t, -(v @ s.R.T) / t[:, None] ** 3

    def vol_quad(s, x0, h):
        a, b = np.maximum(x0, s.lo), np.minimum(x0 + h, s.hi)
        if (b - a <= 1e-14).any(): return None
        K = np.array(list(itertools.product(*zip(a, b)))); m = K @ s.N.T - s.D
        if (m <= 1e-13).all(): return None
        if s.level and not os.environ.get('FORCE'): return BoxRig.vol_quad(s, x0, h)
        if (m >= -1e-13).all(0).any() or not s.meets(a, b): g = [a[d] + (b - a)[d] * G4 for d in range(3)]; return np.stack(np.meshgrid(*g, indexing='ij'), -1).reshape(-1, 3), np.prod(b - a) * np.einsum('i,j,k->ijk', W4, W4, W4).ravel(), False
        L = []; r = s.R; T = np.array(list(itertools.product((-1, 1), repeat=3)))
        for u in range(3):                                       # projected edges
            e = r[:2, u]
            if np.linalg.norm(e) < 1e-12: continue
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e); v, w = (u + 1) % 3, (u + 2) % 3
            for i, j in itertools.product((-1, 1), repeat=2): p = s.c + r[:, v] * i * s.H[v] + r[:, w] * j * s.H[w]; L.append((n, n @ p[:2]))
        for n, c in zip(s.N, s.D):
            q = np.linalg.norm(n[:2])
            if q > 1e-12:
                for z in (a[2], b[2]): L.append((n[:2] / q, (c - n[2] * z) / q))
        P = [np.array([[a[0], a[1]], [b[0], a[1]], [b[0], b[1]], [a[0], b[1]]])]
        for n, c in L:
            Q = []
            for p in P:
                for q in split(p, n, c):
                    if q is not None and len(q) > 2: Q.append(q)
            P = Q
        X, W = [], []
        for p in P:
            x, w = polyrule(p, G4, W4)
            if not len(w) or w.sum() < 1e-24: continue
            lo, hi = s.column(x); m = p.mean(0)[None]; lm, hm = s.column(m)
            iv = [(a[2], b[2])] if hm[0] <= max(lm[0], a[2]) or lm[0] >= b[2] else [(a[2], lo), (hi, b[2])]
            for p0, p1 in iv:
                p0, p1 = np.clip(np.broadcast_to(p0, len(x)), a[2], b[2]), np.clip(np.broadcast_to(p1, len(x)), a[2], b[2]); l = p1 - p0
                if l.max() <= 1e-15: continue
                l = np.maximum(l, 0); X.append(np.concatenate([np.repeat(x, len(G4), 0), (p0[:, None] + l[:, None] * G4).reshape(-1, 1)], 1)); W.append((w[:, None] * l[:, None] * W4).ravel())
        if not X: return None
        W = np.concatenate(W); k = W > 0; return np.concatenate(X)[k], W[k], True

    def meets(s, a, b):
        """does the open box a..b meet the body (separating axes)?"""
        c, h = (a + b) / 2 - s.c, (b - a) / 2; ax = [*np.eye(3), *s.R.T] + [np.cross(np.eye(3)[i], s.R[:, j]) for i in range(3) for j in range(3)]
        return all(abs(c @ n) < h @ abs(n) + s.H @ abs(s.R.T @ n) - 1e-13 for n in ax if n @ n > 1e-20)

    def column(s, x):
        lo, hi = np.full(len(x), -1e9), np.full(len(x), 1e9)
        for n, c in zip(s.N, s.D):
            t = c - x @ n[:2]
            if abs(n[2]) < 1e-12: out = t < 0; lo[out], hi[out] = 1e9, -1e9
            elif n[2] > 0: hi = np.minimum(hi, t / n[2])
            else: lo = np.maximum(lo, t / n[2])
        return lo, hi

    def face_quad(s, x0, L, d):
        if s.level and not os.environ.get('FORCE'): return rimrun.plrun.Moving.face_quad(s, x0, L, d)
        E = (np.zeros((0, 3)), np.zeros(0)); a, b = np.maximum(x0, s.lo), np.minimum(x0 + L, s.hi); u, v = (d + 1) % 3, (d + 2) % 3
        if d == 0: u, v = 1, 2
        if d == 1: u, v = 0, 2                                   # v = z on upright faces: the film is cut across
        if b[u] - a[u] <= 1e-14 or b[v] - a[v] <= 1e-14 or not s.lo[d] < x0[d] < s.hi[d]: return E, E
        N, D = s.N[:, [u, v]], s.D - s.N[:, d] * x0[d]; out = [[], []]
        br = {a[u], b[u]}                                        # breaks along u: corners of the section, its crossings of the two ends in v
        for i in range(6):
            for z in (a[v], b[v]):
                if abs(N[i, 0]) > 1e-12: br.add((D[i] - N[i, 1] * z) / N[i, 0])
            for j in range(i):
                q = N[i, 0] * N[j, 1] - N[i, 1] * N[j, 0]
                if abs(q) > 1e-12: br.add((D[i] * N[j, 1] - D[j] * N[i, 1]) / q)
        br = geom.merge(sorted(t for t in br if a[u] <= t <= b[u]), 1e-13)
        for p, q in zip(br[:-1], br[1:]):
            x = p + (q - p) * G8; w = (q - p) * W8; lo, hi = np.full(8, a[v]), np.full(8, b[v]); dry = False
            for n, c in zip(N, D):
                t = c - n[0] * x
                if abs(n[1]) < 1e-12: dry |= t.mean() < 0
                elif n[1] > 0: hi = np.minimum(hi, t / n[1])
                else: lo = np.maximum(lo, t / n[1])
            none = dry or (hi - lo).mean() <= 0; iv = [(0, a[v], b[v])] if none else [(0, a[v], lo), (0, hi, b[v]), (1, lo, hi)]
            for k, p0, p1 in iv:
                p0, p1 = np.broadcast_to(p0, 8), np.broadcast_to(p1, 8); l = np.maximum(p1 - p0, 0)
                if l.max() <= 1e-15: continue
                X = np.empty((64, 3)); X[:, d] = x0[d]; X[:, u] = np.repeat(x, 8); X[:, v] = (p0[:, None] + l[:, None] * G8).ravel(); W = (w[:, None] * l[:, None] * W8).ravel(); m = W > 0; out[k].append((X[m], W[m]))
        f = lambda o: (np.concatenate([p for p, _ in o]), np.concatenate([w for _, w in o])) if o else E
        return f(out[0]), f(out[1])


def segbox(p, q, a, b):
    """distance of the segment p q to the boxes a..b (halving along the convex function)"""
    f = lambda t: np.linalg.norm(np.maximum(np.maximum(a - (p + t[:, None] * (q - p)), p + t[:, None] * (q - p) - b), 0), axis=1); lo, hi = np.zeros(len(a)), np.ones(len(a))
    for _ in range(50): u, v = lo + (hi - lo) / 3, hi - (hi - lo) / 3; m = f(u) < f(v); hi = np.where(m, v, hi); lo = np.where(m, lo, u)
    return f((lo + hi) / 2)


def solve(sc, L, beta=.5, top=1, limit=60):
    """sc: gap, half, tilt, at, org (first lattice planes, in [-1, 0])"""
    BY.clear(); R = turn(*sc['tilt']); H = np.array(sc['half'], float); k = np.array(list(itertools.product((-1, 1), repeat=3))) * H @ R.T; lo = -4 - np.array(sc['org'], float) + np.array(sc.get('move', (0, 0, 0))); c = lo + [sc['at'][0], sc['at'][1], sc['gap'] - k[:, 2].min()]; c0 = time.process_time(); r = Tod(c, H, R, lo, L, beta, top)
    Y = lean.LDisc(r); Y.assemble(); nl, n, vol = Y.nl, Y.n, float(sum(l.vol for l in Y.leaves)); by = np.bincount([l.k for l in Y.leaves]).tolist(); P = lean.face_map(Y, FaceMap); d = P.fo.route(Y.net)[0], Y.gm; S = lean.LSlots(Y); c1 = time.process_time(); at_set = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    U, h, hit = lean.loop(S, Y, P, Y.load, d, limit, D0=Y.D0); c2 = time.process_time()
    return dict(R=np.asarray(h[-1]['E']).tolist(), L=L, beta=beta, top=top, leaves=nl, by_level=by, unknowns=n, vol=vol, wet=512 - 8 * float(np.prod(H)), bytes=dict(BY), kept=int(sum(BY.values())), steps=hit, ran=len(h) - 1, last=h[-1]['energy'], t=dict(set_up=c1 - c0, solve=c2 - c1), peak_set=at_set)
